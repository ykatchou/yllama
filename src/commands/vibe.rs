use anyhow::{Context, Result};
use std::path::PathBuf;

use crate::{config::Config, deps, server};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));

    // Check that vibe binary is available
    deps::check_binary("vibe").with_context(|| "vibe binary not found on PATH")?;

    // Ensure a server is running, auto-start one if needed
    let running = server::ensure_running(cfg).await?;
    let model_name = running.model.clone();
    let base_url = running.base_url.clone();

    // Sync all configurations
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;

    // Launch vibe with env vars pointing to the local server
    println!(
        "Launching Vibe in {} with model '{}'",
        folder.display(),
        model_name
    );
    use std::os::unix::process::CommandExt;
    let err = std::process::Command::new("vibe")
        .current_dir(&folder)
        .env("LLAMA_HOST", &base_url)
        .args(extra_args)
        .exec();
    anyhow::bail!("Failed to exec vibe: {err}");
}
