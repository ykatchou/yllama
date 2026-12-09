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
        .expect("no home dir")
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
        .env("HERMES_CONFIG", hermes_dir.to_str().unwrap())
        .exec();
    anyhow::bail!("Failed to exec hermes: {err}");
}

/// Update the hermes config.yaml to point to the local server.
/// Preserves existing config structure while updating model settings.
fn update_hermes_config(current: &str, base_url: &str, model_name: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut in_model_section = false;

    for line in current.lines() {
        // Detect model: section (top-level)
        if line.starts_with("model:")
            && !line.contains("base_url")
            && !line.contains("default")
            && !line.contains("provider")
        {
            in_model_section = true;
            lines.push(line.to_string());
            continue;
        }

        if in_model_section {
            // Update base_url
            if line.starts_with("  base_url:") {
                lines.push(format!("  base_url: {}", base_url));
            }
            // Update default model
            else if line.starts_with("  default:") {
                lines.push(format!("  default: {}", model_name));
            }
            // Update provider
            else if line.starts_with("  provider:") {
                lines.push("  provider: custom".to_string());
            }
            // A top-level key (not indented) or a blank line ends the model section
            else if !line.starts_with(' ') || line.trim().is_empty() {
                in_model_section = false;
                lines.push(line.to_string());
            } else {
                lines.push(line.to_string());
            }
        } else {
            lines.push(line.to_string());
        }
    }

    // If model section was never found, add it
    if !in_model_section && !current.contains("model:") {
        lines.push(String::new());
        lines.push("model:".to_string());
        lines.push(format!("  default: {}", model_name));
        lines.push("  provider: custom".to_string());
        lines.push(format!("  base_url: {}/v1", base_url));
        lines.push(String::new());
    }

    lines.join("\n") + "\n"
}
