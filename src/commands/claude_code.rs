use anyhow::{bail, Result};
use std::path::PathBuf;

use crate::{commands::integration, config::Config};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let (folder, running) = integration::prepare(cfg, "claude", "Claude Code", folder).await?;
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
    // Claude Code doesn't know a local model's window and assumes 1M tokens,
    // so it would compact far too late: give it the server's real size.
    let ctx = running.info().await.context_size;
    println!(
        "Launching Claude Code in {} with model '{}'",
        folder.display(),
        model_name
    );
    integration::exec("claude", &folder, extra_args, |cmd| {
        cmd.arg("--model")
            .arg(&model_name)
            .env("ANTHROPIC_BASE_URL", &base_url)
            .env("ANTHROPIC_AUTH_TOKEN", "local")
            // Tool search returns `tool_reference` content blocks, which the
            // llama.cpp chat templates (Qwen's at least) reject with a 500.
            .env("ENABLE_TOOL_SEARCH", "false");
        if let Some(ctx) = ctx {
            cmd.env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string());
        }
    })
}
