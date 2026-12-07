//! Interactive Hugging Face selection on top of `yllama_core::hf`.

use anyhow::{bail, Result};
use dialoguer::{theme::ColorfulTheme, Select};

use yllama_core::hf::{self, GgufRepo};
pub use yllama_core::hf::{
    find_drafter_in_repo, find_mmproj_in_repo, find_mtp_variant_url, list_gguf_files,
    repo_id_from_hf_url, search_models,
};

/// Return a download URL for the chosen GGUF file in `model_id`.
/// If the repo has no GGUF files, also tries `{model_id}-GGUF` and a HF search
/// for GGUF variants and asks the user to confirm a different repo.
pub async fn pick_gguf_url(model_id: &str) -> Result<String> {
    let (resolved_id, gguf_files) = match hf::find_gguf_repo(model_id).await? {
        GgufRepo::Found { repo_id, files } => {
            if repo_id != model_id {
                println!("No GGUF files in '{model_id}'. Found GGUF repo: '{repo_id}'.");
            }
            (
                repo_id,
                files.into_iter().map(|f| f.path).collect::<Vec<_>>(),
            )
        }
        GgufRepo::Candidates(candidates) => {
            println!("No GGUF files found. Searching Hugging Face for GGUF variants…");
            if candidates.is_empty() {
                bail!("No GGUF variant found for '{}'", model_id);
            }
            let options: Vec<String> = candidates.iter().map(|m| m.id.clone()).collect();
            let sel = Select::with_theme(&ColorfulTheme::default())
                .with_prompt("Select a GGUF repo")
                .items(&options)
                .default(0)
                .interact()?;
            let resolved_id = candidates[sel].id.clone();
            let files = list_gguf_files(&resolved_id).await?;
            if files.is_empty() {
                bail!("No GGUF files found in '{}'", resolved_id);
            }
            (resolved_id, files)
        }
    };

    // Let the user pick the quantisation when more than one file is available.
    let path = if gguf_files.len() == 1 {
        gguf_files.into_iter().next().unwrap()
    } else {
        let prompt = if model_id == resolved_id {
            format!("Select a GGUF file from '{}'", resolved_id)
        } else {
            format!(
                "Select a GGUF file from '{}' ({} variants found)",
                resolved_id,
                gguf_files.len()
            )
        };
        let sel = Select::with_theme(&ColorfulTheme::default())
            .with_prompt(prompt)
            .items(&gguf_files)
            .default(0)
            .interact()?;
        gguf_files[sel].clone()
    };

    Ok(hf::resolve_url(&resolved_id, &path))
}
