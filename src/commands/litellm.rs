use anyhow::Result;
use std::path::PathBuf;
use yllama_core::litellm;

use crate::{config::Config, vibe_config};

pub async fn run(cfg: &Config, output: Option<PathBuf>) -> Result<()> {
    let base_url = format!("http://{}:{}", cfg.host, cfg.port);
    println!("Querying the server at {base_url}/v1/models ...");
    let models = vibe_config::fetch_models(&base_url).await?;
    if models.is_empty() {
        anyhow::bail!(
            "No models found on the server. Is a server running? Start one with `yllama serve`."
        );
    }

    let dest = output.unwrap_or_else(|| PathBuf::from("litellm_config.yaml"));
    let content = litellm::build_config(&base_url, &models);
    std::fs::write(&dest, &content)?;
    println!(
        "Written {} model(s) x {} alias(es) to {}",
        models.len(),
        litellm::PRESETS.len() + 1,
        dest.display()
    );
    println!();
    println!("Start the proxy with:");
    println!("  litellm --config {}", dest.display());
    println!();
    println!("Then switch modes from the client's model picker, e.g.:");
    if let Some(id) = models[0]["id"].as_str() {
        let base = litellm::alias_base(id);
        for p in litellm::PRESETS {
            println!("  /model {base}-{}", p.suffix);
        }
    }
    Ok(())
}
