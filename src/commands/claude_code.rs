use anyhow::{Context, Result};
use std::path::PathBuf;

use crate::{commands::select_model, config::Config, deps, llamacpp, manifest, vibe_config};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));

    // Check that claude binary is available
    deps::check_binary("claude")
        .or_else(|_| deps::check_binary("claude-code"))
        .with_context(|| "Claude Code binary not found on PATH")?;

    // Ensure server is running, auto-start if needed
    if !llamacpp::is_running(cfg).await {
        println!("llama-server is not running — starting it...");
        let entries = manifest::load()?;
        let (entry, _) = select_model::select_model(&entries)?;
        println!("Auto-starting llama-server with model '{}'...", entry.name);
        let model_path = manifest::model_path(&entry);
        let mut child = llamacpp::spawn_daemon(cfg, &entry.name, &model_path, &entry.extra_args)?;
        print!("Waiting for server to be ready...");
        llamacpp::wait_for_ready(cfg, 60, &mut child).await?;
        println!(" done.");
    }

    let base_url = format!("http://{}:{}", cfg.host, cfg.port);

    // Get the model name for the --model flag
    let entries = manifest::load()?;
    let models = vibe_config::fetch_models(&base_url)
        .await
        .unwrap_or_default();
    let ids: Vec<&str> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    let model_name = manifest::resolve_running_model_name(&ids, &entries)
        .context("no model found on running server")?;

    // Sync vibe config so Claude Code can discover the model
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;

    // Launch claude with env vars pointing to local llama.cpp
    println!(
        "Launching Claude Code in {} with model '{}'",
        folder.display(),
        model_name
    );
    use std::os::unix::process::CommandExt;
    let mut cmd = std::process::Command::new("claude");
    cmd.current_dir(&folder)
        .arg("--model")
        .arg(&model_name)
        .args(extra_args)
        .env("ANTHROPIC_BASE_URL", &base_url)
        .env("ANTHROPIC_AUTH_TOKEN", "local")
        // Tool search returns `tool_reference` content blocks, which the
        // llama.cpp chat templates (Qwen's at least) reject with a 500.
        .env("ENABLE_TOOL_SEARCH", "false");
    // Claude Code doesn't know a local model's window and assumes 1M tokens,
    // so it would compact far too late: give it the server's real size.
    if let Some(ctx) = llamacpp::fetch_props(&base_url)
        .await
        .as_ref()
        .and_then(llamacpp::context_size)
    {
        cmd.env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string());
    }
    let err = cmd.exec();
    anyhow::bail!("Failed to exec claude: {err}");
}
