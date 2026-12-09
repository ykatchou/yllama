use anyhow::{bail, Context, Result};
use std::path::PathBuf;

use crate::{config::Config, deps, server};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));

    // Check that claude binary is available
    deps::check_binary("claude")
        .or_else(|_| deps::check_binary("claude-code"))
        .with_context(|| "Claude Code binary not found on PATH")?;

    // Ensure a server is running, auto-start one if needed
    let running = server::ensure_running(cfg).await?;
    if !running.engine.engine().speaks_anthropic() {
        bail!(
            "The {} server on {} doesn't speak the Anthropic Messages API that \
             Claude Code needs. Serve a model with an engine that does (llama.cpp, omlx), \
             or put a LiteLLM proxy in front of it (`yllama litellm` writes its config).",
            running.engine,
            running.base_url
        );
    }
    let base_url = running.base_url.clone();
    let model_name = running.request_model();

    // Sync vibe config so Claude Code can discover the model
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;

    // Launch claude with env vars pointing to the local server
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
    if let Some(ctx) = running.info().await.context_size {
        cmd.env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string());
    }
    let err = cmd.exec();
    anyhow::bail!("Failed to exec claude: {err}");
}
