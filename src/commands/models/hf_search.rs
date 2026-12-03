use anyhow::{bail, Result};
use dialoguer::{theme::ColorfulTheme, Select};
use reqwest::Client;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct HfModel {
    pub id: String,
}

#[derive(Debug, Deserialize)]
struct HfFile {
    pub path: String,
}

pub async fn search_models(query: &str) -> Result<Vec<HfModel>> {
    let client = Client::new();
    let url = format!(
        "https://huggingface.co/api/models?search={}&sort=downloads&direction=-1",
        query
    );
    let response = client.get(url).send().await?;
    // The HF API returns a JSON array directly (not a wrapped object).
    let models: Vec<HfModel> = response.json().await?;
    Ok(models)
}

/// Fetch all GGUF file paths in a HF repo. Returns empty vec if repo not found.
pub async fn list_gguf_files(model_id: &str) -> Result<Vec<String>> {
    let client = Client::new();
    let url = format!("https://huggingface.co/api/models/{}/tree/main", model_id);
    let response = client.get(&url).send().await?;
    if !response.status().is_success() {
        return Ok(vec![]);
    }
    let files: Vec<HfFile> = response.json().await?;
    let gguf_paths: Vec<String> = files
        .into_iter()
        .filter(|f| f.path.ends_with(".gguf"))
        .map(|f| f.path)
        .collect();
    Ok(gguf_paths)
}

/// Return a download URL for the chosen GGUF file in `model_id`.
/// If the repo has no GGUF files, also tries `{model_id}-GGUF` and a HF search
/// for GGUF variants and asks the user to confirm a different repo.
pub async fn pick_gguf_url(model_id: &str) -> Result<String> {
    let mut gguf_files = list_gguf_files(model_id).await?;

    // If the original repo has no GGUFs, look for a well-known GGUF variant.
    let mut resolved_id = model_id.to_string();
    if gguf_files.is_empty() {
        let gguf_variant = format!("{}-GGUF", model_id);
        let variant_files = list_gguf_files(&gguf_variant).await?;
        if !variant_files.is_empty() {
            println!(
                "No GGUF files in '{}'. Found GGUF repo: '{}'.",
                model_id, gguf_variant
            );
            resolved_id = gguf_variant;
            gguf_files = variant_files;
        } else {
            // Fall back to a keyword search on HF
            println!("No GGUF files found. Searching Hugging Face for GGUF variants…");
            let model_name = model_id.split('/').next_back().unwrap_or(model_id);
            let candidates = search_models(&format!("{} GGUF", model_name)).await?;
            let gguf_candidates: Vec<HfModel> = candidates
                .into_iter()
                .filter(|m| m.id.to_lowercase().contains("gguf"))
                .collect();

            if gguf_candidates.is_empty() {
                bail!("No GGUF variant found for '{}'", model_id);
            }

            let options: Vec<String> = gguf_candidates.iter().map(|m| m.id.clone()).collect();
            let sel = Select::with_theme(&ColorfulTheme::default())
                .with_prompt("Select a GGUF repo")
                .items(&options)
                .default(0)
                .interact()?;

            resolved_id = gguf_candidates[sel].id.clone();
            gguf_files = list_gguf_files(&resolved_id).await?;
            if gguf_files.is_empty() {
                bail!("No GGUF files found in '{}'", resolved_id);
            }
        }
    }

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

    Ok(format!(
        "https://huggingface.co/{}/resolve/main/{}",
        resolved_id, path
    ))
}

/// Extract `owner/repo` from a HF resolve URL like
/// `https://huggingface.co/owner/repo/resolve/main/file.gguf`.
pub fn repo_id_from_hf_url(url: &str) -> Option<String> {
    let path = url
        .strip_prefix("https://huggingface.co/")
        .or_else(|| url.strip_prefix("http://huggingface.co/"))?;
    let parts: Vec<&str> = path.splitn(4, '/').collect();
    if parts.len() >= 2 {
        Some(format!("{}/{}", parts[0], parts[1]))
    } else {
        None
    }
}

/// Look for an MTP-enabled variant of `main_filename` in the conventional
/// `<repo>-MTP-GGUF` sibling repo — the pattern used by quantizers (unsloth,
/// ggml-org, ...) for architectures (e.g. Qwen3.6) whose main quants don't
/// include the MTP head. These sibling repos mirror the main repo's filenames
/// exactly but with the MTP tensors grafted in, so the same quant can be
/// loaded standalone with `--spec-type draft-mtp` — no separate draft file
/// or `--model-draft` flag involved.
///
/// Returns the sibling repo's download URL for the matching quant, if found.
pub async fn find_mtp_variant_url(repo_id: &str, main_filename: &str) -> Result<Option<String>> {
    if repo_id.ends_with("-MTP-GGUF") {
        return Ok(None); // already the MTP variant
    }
    let variant_id = match repo_id.strip_suffix("-GGUF") {
        Some(base) => format!("{base}-MTP-GGUF"),
        None => format!("{repo_id}-MTP-GGUF"),
    };
    let files = list_gguf_files(&variant_id).await?;
    if files.iter().any(|f| f == main_filename) {
        Ok(Some(format!(
            "https://huggingface.co/{}/resolve/main/{}",
            variant_id, main_filename
        )))
    } else {
        Ok(None)
    }
}

/// Filename substrings (checked case-insensitively) that identify a
/// speculative-decoding "drafter" GGUF, mapped to the `--spec-type` value
/// llama-server expects for that drafter architecture. Order matters: more
/// specific keywords are checked first.
const DRAFTER_KEYWORDS: &[(&str, &str)] = &[
    ("dflash", "draft-dflash"),
    ("dspark", "draft-dspark"),
    ("eagle3", "draft-eagle3"),
    ("mtp", "draft-mtp"),
];

/// Look for a small speculative-decoding drafter GGUF bundled in the same HF
/// repo as the main model — e.g. Muse-Glimmer-30B-GGUF ships
/// `dflash-kquant.gguf` alongside its regular quants. This is a genuinely
/// separate (much smaller) file paired via `--model-draft`, distinct from MTP
/// heads baked into the main file. `mmproj-*` files (vision projectors) are
/// skipped since they're unrelated.
///
/// Returns `(download_url, filename, spec_type)` for the drafter if found.
pub async fn find_drafter_in_repo(
    repo_id: &str,
    main_filename: &str,
) -> Result<Option<(String, String, String)>> {
    let files = list_gguf_files(repo_id).await?;
    for file in files {
        if file == main_filename {
            continue;
        }
        let lower = file.to_lowercase();
        if lower.contains("mmproj") {
            continue;
        }
        if let Some((_, spec_type)) = DRAFTER_KEYWORDS.iter().find(|(kw, _)| lower.contains(kw)) {
            return Ok(Some((
                format!("https://huggingface.co/{}/resolve/main/{}", repo_id, file),
                file,
                spec_type.to_string(),
            )));
        }
    }
    Ok(None)
}

/// Projector precision keywords in descending preference order. The
/// projector is two orders of magnitude smaller than the weights it pairs
/// with (675 MB against 4.5 GB for NuExtract3), so quantising it buys almost
/// nothing and costs image fidelity — take the highest precision on offer.
const MMPROJ_PRECISION: &[&str] = &["f32", "bf16", "f16", "q8_0"];

/// Rank a projector filename: lower is better. Files whose precision isn't
/// recognised sort after all the known ones.
fn mmproj_rank(filename: &str) -> usize {
    let lower = filename.to_lowercase();
    MMPROJ_PRECISION
        .iter()
        .position(|p| lower.contains(p))
        .unwrap_or(MMPROJ_PRECISION.len())
}

/// Pick the multimodal projector for a repo out of an already-fetched file
/// listing. Split out from [`find_mmproj_in_repo`] so the selection rule is
/// testable without network access.
fn pick_mmproj(files: &[String]) -> Option<String> {
    files
        .iter()
        .filter(|f| f.to_lowercase().contains("mmproj"))
        .min_by_key(|f| (mmproj_rank(f), f.len()))
        .cloned()
}

/// Look for the multimodal projector (`mmproj-*.gguf`) that a VLM repo ships
/// alongside its text weights — e.g. numind/NuExtract3-GGUF carries
/// `mmproj-NuExtract3-BF16.gguf`. llama-server only auto-fetches a projector
/// for `-hf` downloads; served from a local `-m` path it needs `--mmproj`
/// explicitly, and without it the model loads text-only and answers
/// `modalities: {vision: false}` on `/props`.
///
/// The presence of a projector in the repo is also what marks the model as a
/// VLM in the first place — the text GGUF carries no reliable flag of its own.
///
/// Returns `(download_url, filename)` for the projector if found.
pub async fn find_mmproj_in_repo(repo_id: &str) -> Result<Option<(String, String)>> {
    let files = list_gguf_files(repo_id).await?;
    Ok(pick_mmproj(&files).map(|file| {
        (
            format!("https://huggingface.co/{}/resolve/main/{}", repo_id, file),
            file,
        )
    }))
}

#[cfg(test)]
mod tests {
    use super::{pick_mmproj, repo_id_from_hf_url};

    #[test]
    fn repo_id_parsed_from_resolve_url() {
        assert_eq!(
            repo_id_from_hf_url(
                "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"
            ),
            Some("unsloth/Qwen3.6-35B-A3B-GGUF".to_string())
        );
    }

    #[test]
    fn repo_id_none_for_non_hf_url() {
        assert_eq!(repo_id_from_hf_url("https://example.com/model.gguf"), None);
    }

    #[test]
    fn mmproj_picked_out_of_repo_listing() {
        let files = vec![
            "NuExtract3-Q8_0.gguf".to_string(),
            "mmproj-NuExtract3-BF16.gguf".to_string(),
        ];
        assert_eq!(
            pick_mmproj(&files),
            Some("mmproj-NuExtract3-BF16.gguf".to_string())
        );
    }

    #[test]
    fn highest_precision_mmproj_wins() {
        let files = vec![
            "mmproj-model-Q8_0.gguf".to_string(),
            "mmproj-model-f16.gguf".to_string(),
            "mmproj-model-f32.gguf".to_string(),
        ];
        assert_eq!(
            pick_mmproj(&files),
            Some("mmproj-model-f32.gguf".to_string())
        );
    }

    #[test]
    fn no_mmproj_in_a_text_only_repo() {
        let files = vec![
            "Qwen3-4B-Q4_K_M.gguf".to_string(),
            "Qwen3-4B-Q8_0.gguf".to_string(),
        ];
        assert_eq!(pick_mmproj(&files), None);
    }
}
