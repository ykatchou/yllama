use anyhow::{Context, Result};
use std::path::PathBuf;

use crate::{config::Config, deps, server};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));

    // Check that hermes binary is available
    deps::check_binary("hermes").with_context(|| "Hermes binary not found on PATH")?;

    // Ensure a server is running, auto-start one if needed
    let running = server::ensure_running(cfg).await?;
    let model_name = running.request_model();
    let base_url = running.base_url.clone();

    // Sync vibe config so the model is discoverable
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;

    // Update hermes config.yaml to point to the local server
    let hermes_dir = dirs::home_dir()
        .context("no home directory")?
        .join(".hermes")
        .join("config.yaml");
    println!("Configuring Hermes to use the local server at {base_url}/v1 ...");

    let hermes_config = if hermes_dir.exists() {
        std::fs::read_to_string(&hermes_dir)
            .with_context(|| format!("reading {}", hermes_dir.display()))?
    } else {
        String::new()
    };

    // Use a simple text-based update approach: read current YAML, update model section
    // Hermes uses a simple structure: model.default, model.provider, model.base_url
    let new_config = update_hermes_config(&hermes_config, &base_url, &model_name);
    if let Some(parent) = hermes_dir.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    std::fs::write(&hermes_dir, &new_config)
        .with_context(|| format!("writing {}", hermes_dir.display()))?;

    // Launch hermes chat with env vars pointing to the local server
    println!(
        "Launching Hermes in {} with model '{}'",
        folder.display(),
        model_name
    );
    use std::os::unix::process::CommandExt;
    let err = std::process::Command::new("hermes")
        .current_dir(&folder)
        .arg("chat")
        .args(extra_args)
        .env("HERMES_CONFIG", &hermes_dir)
        .exec();
    anyhow::bail!("Failed to exec hermes: {err}");
}

/// Update the hermes config.yaml to point to the local server.
/// Preserves existing structure while updating (and backfilling) the
/// `model:` section's `default`, `provider` and `base_url` keys.
fn update_hermes_config(current: &str, base_url: &str, model_name: &str) -> String {
    const KEYS: [&str; 3] = ["default", "provider", "base_url"];
    let value_for = |key: &str| -> String {
        match key {
            "default" => model_name.to_string(),
            "provider" => "custom".to_string(),
            "base_url" => format!("{base_url}/v1"),
            _ => unreachable!(),
        }
    };

    let mut lines: Vec<String> = Vec::new();
    let mut in_model_section = false;
    let mut seen: Vec<&str> = Vec::new();
    let mut found_section = false;

    let backfill = |lines: &mut Vec<String>, seen: &[&str]| {
        for key in KEYS {
            if !seen.contains(&key) {
                lines.push(format!("  {key}: {}", value_for(key)));
            }
        }
    };

    for line in current.lines() {
        let trimmed = line.trim();
        // A top-level `model:` header (bare, or an inline `model: {...}`)
        // opens the section.
        if !line.starts_with(' ') && trimmed.starts_with("model:") {
            in_model_section = true;
            found_section = true;
            seen.clear();
            lines.push("model:".to_string());
            continue;
        }
        if in_model_section {
            if let Some((key, _)) = trimmed.split_once(':') {
                if KEYS.contains(&key) {
                    if !seen.contains(&key) {
                        seen.push(key);
                    }
                    lines.push(format!("  {key}: {}", value_for(key)));
                    continue;
                }
            }
            if line.starts_with(' ') && !trimmed.is_empty() {
                // Unknown key inside the section: keep it verbatim.
                lines.push(line.to_string());
                continue;
            }
            // A top-level key or a blank line ends the section.
            backfill(&mut lines, &seen);
            in_model_section = false;
            lines.push(line.to_string());
        } else {
            lines.push(line.to_string());
        }
    }
    if in_model_section {
        backfill(&mut lines, &seen);
    }

    if !found_section {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        lines.push("model:".to_string());
        for key in KEYS {
            lines.push(format!("  {key}: {}", value_for(key)));
        }
    }

    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_existing_keys_and_preserves_the_rest() {
        let current = "agent:\n  name: hermes\nmodel:\n  default: old\n  provider: other\n  base_url: http://x\n  extra: keep-me\nother:\n  x: 1\n";
        let out = update_hermes_config(current, "http://127.0.0.1:4200", "qwen");
        assert!(out.contains("  default: qwen"));
        assert!(out.contains("  provider: custom"));
        assert!(out.contains("  base_url: http://127.0.0.1:4200/v1"));
        assert!(out.contains("  extra: keep-me"));
        assert!(out.contains("agent:\n  name: hermes"));
    }

    #[test]
    fn backfills_missing_keys_at_section_end() {
        let current = "model:\n  default: old\nother:\n  x: 1\n";
        let out = update_hermes_config(current, "http://h:1", "m");
        assert_eq!(
            out,
            "model:\n  default: m\n  provider: custom\n  base_url: http://h:1/v1\nother:\n  x: 1\n"
        );
    }

    #[test]
    fn backfills_at_eof() {
        let out = update_hermes_config("model:\n", "http://h:1", "m");
        assert_eq!(
            out,
            "model:\n  default: m\n  provider: custom\n  base_url: http://h:1/v1\n"
        );
    }

    #[test]
    fn appends_section_when_absent() {
        let out = update_hermes_config("agent:\n  name: hermes\n", "http://h:1", "m");
        assert!(out.starts_with("agent:\n  name: hermes\n\nmodel:\n"));
        assert!(out.contains("  base_url: http://h:1/v1"));
    }

    #[test]
    fn empty_config_gets_a_section() {
        let out = update_hermes_config("", "http://h:1", "m");
        assert_eq!(
            out,
            "model:\n  default: m\n  provider: custom\n  base_url: http://h:1/v1\n"
        );
    }
}
