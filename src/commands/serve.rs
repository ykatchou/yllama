use anyhow::Result;
use yllama_core::engine::{EngineKind, ReasoningLevel as CoreReasoning};

use crate::{commands::select_model, config::Config, instances, manifest, server, ReasoningLevel};

/// Is a server already bound to `cfg`'s port? Checks the process table as
/// well as `/health`, so a server still loading its model (503) counts too.
async fn already_running(cfg: &Config) -> Option<String> {
    if let Some(inst) = instances::on_port(cfg, cfg.port) {
        return Some(inst.model);
    }
    server::is_running(cfg).await.then(|| "?".to_string())
}

/// First port above `from` that no known server is using.
fn next_free_port(cfg: &Config, from: u16) -> u16 {
    let used: Vec<u16> = instances::discover(cfg).iter().map(|i| i.port).collect();
    (from.saturating_add(1)..u16::MAX)
        .find(|p| !used.contains(p))
        .unwrap_or(from)
}

fn report_already_running(cfg: &Config, running: &str, wanted: Option<&str>) {
    let what = if running == "?" {
        "A server".to_string()
    } else {
        format!("'{running}'")
    };
    println!("{what} is already running on {}:{}", cfg.host, cfg.port);
    if let Some(wanted) = wanted.filter(|w| *w != running) {
        println!(
            "To serve '{wanted}' alongside it, pick another port: \
             `yllama serve {wanted} --port {}`",
            next_free_port(cfg, cfg.port)
        );
    }
}

pub async fn run(
    cfg: &Config,
    model_name: Option<&str>,
    port: Option<u16>,
    foreground: bool,
    thinking: ReasoningLevel,
    cli_extra_args: &[String],
) -> Result<()> {
    // `--port N` is sugar for `-- --port N`; anything forwarded after `--`
    // still wins since it comes later.
    let cli_extra_args: Vec<String> = port
        .map(|p| vec!["--port".to_string(), p.to_string()])
        .unwrap_or_default()
        .into_iter()
        .chain(cli_extra_args.iter().cloned())
        .collect();
    let cli_extra_args = cli_extra_args.as_slice();

    // `--host` / `--port` in the forwarded flags move the bind address, so the
    // liveness probe has to look at the socket this invocation would use — not
    // the configured default. Checked before model selection so the common
    // "already up" case doesn't pop the interactive picker first; every
    // engine spells those two flags the same way.
    let cli_cfg = server::effective_config(cfg, EngineKind::default(), cli_extra_args);
    if let Some(running) = already_running(&cli_cfg).await {
        report_already_running(&cli_cfg, &running, model_name);
        return Ok(());
    }

    let entries = manifest::load()?;
    let (entry, default_to_set) = match model_name {
        Some(name) => {
            let e = manifest::find(&entries, name)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Model '{name}' not in manifest. \
                         Run `yllama models add <url>` and `yllama models download {name}` first."
                    )
                })?
                .clone();
            (e, None)
        }
        None => select_model::select_model(&entries)?,
    };

    // Persist "Set as default" if the user chose that option
    if let Some(default_name) = default_to_set {
        let mut entries = entries;
        if let Some(e) = entries.iter_mut().find(|e| e.name == default_name) {
            e.default_model = Some(default_name.clone());
            manifest::save(&entries)?;
            println!("'{default_name}' set as default model.");
        }
    }

    // Model-level defaults come first; CLI flags take precedence (appended
    // last). The engine adds what it can switch on by itself (speculative
    // decoding, vision).
    let plan = server::plan(
        cfg,
        &entry,
        Some(match thinking {
            ReasoningLevel::Off => CoreReasoning::Off,
            ReasoningLevel::Low => CoreReasoning::Low,
            ReasoningLevel::Medium => CoreReasoning::Medium,
            ReasoningLevel::High => CoreReasoning::High,
            ReasoningLevel::Max => CoreReasoning::Max,
        }),
        cli_extra_args,
    )?;
    server::print_notes(&plan);

    // The model's own `extra_args` can carry `--host`/`--port` too, so
    // re-probe if that moved the target.
    if (plan.cfg.host.as_str(), plan.cfg.port) != (cli_cfg.host.as_str(), cli_cfg.port) {
        if let Some(running) = already_running(&plan.cfg).await {
            report_already_running(&plan.cfg, &running, Some(&entry.name));
            return Ok(());
        }
    }

    println!(
        "Starting {} ({}) with model '{}'...",
        plan.bin, plan.engine, entry.name
    );
    println!("Command: {} {}", plan.bin, plan.args.join(" "));

    if foreground {
        // Ctrl-C reaches the server too (same process group); drop its
        // registry record on the way out.
        let port = plan.cfg.port;
        let _ = ctrlc::set_handler(move || {
            instances::unregister(port);
            std::process::exit(0);
        });
        let child = server::spawn_foreground(&plan)?;
        let pid = child.id();
        println!(
            "{} running in foreground (PID {pid}) — press Ctrl-C to stop",
            plan.bin
        );
        let res = server::wait_foreground(child, plan.engine);
        instances::unregister(port);
        res?;
    } else {
        let mut child = server::spawn_daemon(&plan)?;
        let pid = child.id();
        print!(
            "'{}' started on port {} (PID {pid}), waiting for ready...",
            entry.name, plan.cfg.port
        );
        use std::io::Write;
        let _ = std::io::stdout().flush();
        server::wait_for_ready(&plan, server::READY_TIMEOUT_SECS, &mut child).await?;
        println!(" ready at {}", plan.cfg.base_url());
    }

    Ok(())
}
