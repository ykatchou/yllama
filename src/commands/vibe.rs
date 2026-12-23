use anyhow::Result;
use std::path::PathBuf;

use crate::{commands::integration, config::Config};

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let (folder, running) = integration::prepare(cfg, "vibe", "vibe", folder).await?;
    let model_name = running.model.clone();
    let base_url = running.base_url.clone();
    println!(
        "Launching Vibe in {} with model '{}'",
        folder.display(),
        model_name
    );
    integration::exec("vibe", &folder, extra_args, |cmd| {
        cmd.env("LLAMA_HOST", &base_url);
    })
}
