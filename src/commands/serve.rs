use anyhow::{bail, Result};

use crate::{config::Config, commands::select_model, llamacpp, manifest, ReasoningLevel};

pub async fn run(
    cfg: &Config,
    model_name: Option<&str>,
    foreground: bool,
    thinking: ReasoningLevel,
    cli_extra_args: &[String],
) -> Result<()> {
    if foreground {
        // Set up signal handler so PID file is cleaned on Ctrl-C
        let pid_cleanup = llamacpp::pid_path();
        let _ = ctrlc::set_handler(move || {
            let _ = std::fs::remove_file(&pid_cleanup);
            std::process::exit(0);
        });
    }

    // `--host` / `--port` in the forwarded flags move the bind address, so the
    // liveness probe has to look at the socket this invocation would use — not
    // the configured default. Checked before model selection so the common
    // "already up" case doesn't pop the interactive picker first.
    let cli_cfg = llamacpp::effective_config(cfg, cli_extra_args);
    if llamacpp::is_running(&cli_cfg).await {
        println!(
            "llama-server is already running on {}:{}",
            cli_cfg.host, cli_cfg.port
        );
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
    if (effective.host.as_str(), effective.port) != (cli_cfg.host.as_str(), cli_cfg.port)
        && llamacpp::is_running(&effective).await
    {
        println!(
            "llama-server is already running on {}:{}",
            effective.host, effective.port
        );
        return Ok(());
    }

    // A single PID file means `yllama stop` / `yllama attach` follow whichever
    // server started last — say so rather than silently orphaning the other.
    if (effective.host.as_str(), effective.port) != (cfg.host.as_str(), cfg.port)
        && llamacpp::is_running(cfg).await
    {
        println!(
            "Note: another llama-server is still running on {}:{} — `yllama stop` \
             and `yllama attach` will target this new one.",
            cfg.host, cfg.port
        );
    }
    let cfg = &effective;

    println!("Starting llama-server with model '{}'...", entry.name);

    if foreground {
        let child = llamacpp::spawn_foreground(cfg, &model_path, &all_extra)?;
        let pid = child.id();
        llamacpp::write_pid(pid)?;
        println!(
            "llama-server running in foreground (PID {pid}) — press Ctrl-C to stop"
        );
        llamacpp::wait_foreground(child)?;
        llamacpp::clear_pid();
    } else {
        let mut child = llamacpp::spawn_daemon(cfg, &model_path, &all_extra)?;
        let pid = child.id();
        llamacpp::write_pid(pid)?;
        print!("llama-server started (PID {pid}), waiting for ready...");
        llamacpp::wait_for_ready(cfg, 60, &mut child).await?;
        println!(" ready at http://{}:{}", cfg.host, cfg.port);
    }

    Ok(())
}
