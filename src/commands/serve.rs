use anyhow::{bail, Result};
use yllama_core::serve::ServeNote;

use crate::{
    commands::select_model, config::Config, instances, llamacpp, manifest, ReasoningLevel,
};

/// Is a server already bound to `cfg`'s port? Checks the process table as
/// well as `/health`, so a server still loading its model (503) counts too.
async fn already_running(cfg: &Config) -> Option<String> {
    if let Some(inst) = instances::on_port(cfg, cfg.port) {
        return Some(inst.model);
    }
    llamacpp::is_running(cfg).await.then(|| "?".to_string())
}

/// First port above `from` that no known llama-server is using.
fn next_free_port(cfg: &Config, from: u16) -> u16 {
    let used: Vec<u16> = instances::discover(cfg).iter().map(|i| i.port).collect();
    (from.saturating_add(1)..u16::MAX)
        .find(|p| !used.contains(p))
        .unwrap_or(from)
}

fn report_already_running(cfg: &Config, running: &str, wanted: Option<&str>) {
    let what = if running == "?" {
        "llama-server".to_string()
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
    // "already up" case doesn't pop the interactive picker first.
    let cli_cfg = llamacpp::effective_config(cfg, cli_extra_args);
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

    let model_path = manifest::model_path(&entry);
    if !model_path.exists() {
        bail!(
            "Model file not found: {}\nRun `yllama models download {}` first.",
            model_path.display(),
            entry.name
        );
    }

    // Model-level defaults come first; CLI flags take precedence (appended
    // last). Speculative decoding and vision are switched on when available.
    let serve_args = yllama_core::serve::server_args(
        &manifest::store(),
        &entry,
        thinking != ReasoningLevel::Off,
        cli_extra_args,
    );
    for note in &serve_args.notes {
        match note {
            ServeNote::MtpBuiltin => {
                println!("MTP: built-in heads detected — enabling draft-mtp speculative decoding.")
            }
            ServeNote::Drafter { path, spec_type } => println!(
                "Speculative decoding: using drafter '{}' ({spec_type}).",
                path.display()
            ),
            ServeNote::Vision { path } => {
                println!("Vision: using projector '{}'.", path.display())
            }
            ServeNote::VisionMissing { path } => println!(
                "Vision: projector '{}' is registered but not on disk — \
                 serving text-only. Run `yllama models sync` to fetch it.",
                path.display()
            ),
        }
    }
    let all_extra = serve_args.args;

    if !all_extra.is_empty() {
        println!("Extra args: {}", all_extra.join(" "));
    }

    // The model's own `extra_args` can carry `--host`/`--port` too, so
    // re-resolve over the full set and re-probe if that moved the target.
    let effective = llamacpp::effective_config(cfg, &all_extra);
    if (effective.host.as_str(), effective.port) != (cli_cfg.host.as_str(), cli_cfg.port) {
        if let Some(running) = already_running(&effective).await {
            report_already_running(&effective, &running, Some(&entry.name));
            return Ok(());
        }
    }
    let cfg = &effective;

    println!("Starting llama-server with model '{}'...", entry.name);

    if foreground {
        // Ctrl-C reaches llama-server too (same process group); drop its
        // registry record on the way out.
        let port = cfg.port;
        let _ = ctrlc::set_handler(move || {
            instances::unregister(port);
            std::process::exit(0);
        });
        let child = llamacpp::spawn_foreground(cfg, &entry.name, &model_path, &all_extra)?;
        let pid = child.id();
        println!("llama-server running in foreground (PID {pid}) — press Ctrl-C to stop");
        let res = llamacpp::wait_foreground(child);
        instances::unregister(port);
        res?;
    } else {
        let mut child = llamacpp::spawn_daemon(cfg, &entry.name, &model_path, &all_extra)?;
        let pid = child.id();
        print!(
            "llama-server '{}' started on port {} (PID {pid}), waiting for ready...",
            entry.name, cfg.port
        );
        use std::io::Write;
        let _ = std::io::stdout().flush();
        llamacpp::wait_for_ready(cfg, 60, &mut child).await?;
        println!(" ready at http://{}:{}", cfg.host, cfg.port);
    }

    Ok(())
}
