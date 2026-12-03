use anyhow::{bail, Result};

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

    // Model-level defaults come first; CLI flags take precedence (appended last)
    let reasoning_flag = match thinking {
        ReasoningLevel::Off => vec!["--reasoning".to_string(), "off".to_string()],
        _ => vec!["--reasoning".to_string(), "on".to_string()],
    };
    let mut all_extra: Vec<String> = entry
        .extra_args
        .iter()
        .chain(reasoning_flag.iter())
        .chain(cli_extra_args.iter())
        .cloned()
        .collect();

    // Enable speculative decoding automatically when available, unless the
    // user already asked for a specific speculative decoding setup themselves.
    if !all_extra.iter().any(|a| a == "--spec-type") {
        if entry.mtp_builtin {
            println!("MTP: built-in heads detected — enabling draft-mtp speculative decoding.");
            all_extra.push("--spec-type".to_string());
            all_extra.push("draft-mtp".to_string());
        } else if entry.draft_downloaded {
            if let Some(draft_path) = manifest::draft_model_path(&entry) {
                if let Some(spec_type) = &entry.draft_spec_type {
                    if draft_path.exists() {
                        println!(
                            "Speculative decoding: using drafter '{}' ({spec_type}).",
                            draft_path.display()
                        );
                        all_extra.push("--model-draft".to_string());
                        all_extra.push(draft_path.to_string_lossy().into_owned());
                        all_extra.push("--spec-type".to_string());
                        all_extra.push(spec_type.clone());
                    }
                }
            }
        }
    }

    // llama-server only auto-fetches a projector for `-hf` downloads; served
    // from a local `-m` path it needs `--mmproj` spelled out, or the weights
    // load text-only and `/props` reports `modalities: {vision: false}`.
    let user_set_mmproj = all_extra
        .iter()
        .any(|a| matches!(a.as_str(), "--mmproj" | "-mm" | "--mmproj-url" | "-mmu"))
        || all_extra.iter().any(|a| a == "--no-mmproj");
    if !user_set_mmproj {
        if let Some(mmproj_path) = manifest::mmproj_path(&entry) {
            if manifest::vision_ready(&entry) {
                println!("Vision: using projector '{}'.", mmproj_path.display());
                all_extra.push("--mmproj".to_string());
                all_extra.push(mmproj_path.to_string_lossy().into_owned());
            } else {
                println!(
                    "Vision: projector '{}' is registered but not on disk — \
                     serving text-only. Run `yllama models sync` to fetch it.",
                    mmproj_path.display()
                );
            }
        }
    }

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
