//! Hugging Face lookups: search, repo listings, and the companion files
//! (MTP variants, drafters, vision projectors) that pair with a GGUF.

use anyhow::Result;
use reqwest::Client;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct HfModel {
    pub id: String,
    #[serde(default)]
    pub downloads: Option<u64>,
    #[serde(default)]
    pub likes: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HfFile {
    pub path: String,
    /// Size in bytes as reported by the tree API (the LFS object size for GGUFs).
    #[serde(default)]
    pub size: Option<u64>,
}

fn client() -> Result<Client> {
    Ok(Client::builder()
        .user_agent("yllama/0.1")
        .timeout(std::time::Duration::from_secs(30))
        .build()?)
}

pub fn resolve_url(repo_id: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo_id}/resolve/main/{file}")
}

pub async fn search_models(query: &str) -> Result<Vec<HfModel>> {
    let response = client()?
        .get("https://huggingface.co/api/models")
        .query(&[
            ("search", query),
            ("sort", "downloads"),
            ("direction", "-1"),
        ])
        .send()
        .await?;
    if !response.status().is_success() {
        anyhow::bail!("Hugging Face search failed: {}", response.status());
    }
    // The HF API returns a JSON array directly (not a wrapped object).
    Ok(response.json().await?)
}

/// Fetch the GGUF files (with sizes) in a HF repo. Empty if the repo is not found.
pub async fn list_gguf_files_with_size(model_id: &str) -> Result<Vec<HfFile>> {
    let url = format!("https://huggingface.co/api/models/{model_id}/tree/main");
    let response = client()?.get(&url).send().await?;
    if response.status().is_client_error() {
        // 404 etc.: the repo simply has no tree listing.
        return Ok(vec![]);
    }
    if !response.status().is_success() {
        anyhow::bail!("listing {model_id} failed: {}", response.status());
    }
    let files: Vec<HfFile> = response.json().await?;
    Ok(files
        .into_iter()
        .filter(|f| f.path.ends_with(".gguf"))
        .collect())
}

/// Fetch all GGUF file paths in a HF repo. Returns empty vec if repo not found.
pub async fn list_gguf_files(model_id: &str) -> Result<Vec<String>> {
    Ok(list_gguf_files_with_size(model_id)
        .await?
        .into_iter()
        .map(|f| f.path)
        .collect())
}

/// What the Hugging Face API says about a repo: enough to tell an MLX
/// checkpoint from a GGUF one, and every file in it with its size.
#[derive(Debug, Clone, Default)]
pub struct RepoInfo {
    pub library_name: Option<String>,
    pub tags: Vec<String>,
    pub files: Vec<HfFile>,
}

impl RepoInfo {
    /// An MLX checkpoint: tagged `mlx` (which every MLX conversion tool
    /// does), holding safetensors and no GGUF. Plain Hugging Face weights
    /// lack the tag, so they still go through the GGUF lookup.
    pub fn is_mlx(&self) -> bool {
        let tagged =
            self.library_name.as_deref() == Some("mlx") || self.tags.iter().any(|t| t == "mlx");
        tagged
            && self.files.iter().any(|f| f.path.ends_with(".safetensors"))
            && !self.files.iter().any(|f| f.path.ends_with(".gguf"))
    }

    /// The files a directory model needs: everything but the model card,
    /// git metadata and pictures.
    pub fn model_files(&self) -> Vec<&HfFile> {
        self.files
            .iter()
            .filter(|f| {
                let lower = f.path.to_ascii_lowercase();
                !(lower.ends_with(".md")
                    || lower == ".gitattributes"
                    || [".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"]
                        .iter()
                        .any(|ext| lower.ends_with(ext)))
            })
            .collect()
    }

    pub fn total_size(&self) -> u64 {
        self.model_files().iter().filter_map(|f| f.size).sum()
    }
}

/// Fetch a repo's metadata and file list. `None` if the repo is not found.
pub async fn repo_info(model_id: &str) -> Result<Option<RepoInfo>> {
    #[derive(Deserialize)]
    struct Sibling {
        rfilename: String,
        #[serde(default)]
        size: Option<u64>,
    }
    #[derive(Deserialize)]
    struct Raw {
        #[serde(default)]
        library_name: Option<String>,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default)]
        siblings: Vec<Sibling>,
    }
    let url = format!("https://huggingface.co/api/models/{model_id}");
    let response = client()?
        .get(&url)
        .query(&[("blobs", "true")])
        .send()
        .await?;
    if response.status().is_client_error() {
        // 404 etc.: no such repo.
        return Ok(None);
    }
    if !response.status().is_success() {
        anyhow::bail!("fetching {model_id} failed: {}", response.status());
    }
    let raw: Raw = response.json().await?;
    Ok(Some(RepoInfo {
        library_name: raw.library_name,
        tags: raw.tags,
        files: raw
            .siblings
            .into_iter()
            .map(|s| HfFile {
                path: s.rfilename,
                size: s.size,
            })
            .collect(),
    }))
}

/// Where the GGUF files for a model id live.
#[derive(Debug, Clone)]
pub enum GgufRepo {
    /// The repo itself (or its conventional `-GGUF` sibling) holds GGUFs.
    Found { repo_id: String, files: Vec<HfFile> },
    /// No GGUF in the repo nor in `<repo>-GGUF`: these search hits look like
    /// GGUF conversions and are worth offering to the user.
    Candidates(Vec<HfModel>),
}

/// Find the GGUFs for `model_id`, falling back to the `{model_id}-GGUF`
/// convention and then to a Hugging Face search for GGUF conversions.
pub async fn find_gguf_repo(model_id: &str) -> Result<GgufRepo> {
    let files = list_gguf_files_with_size(model_id).await?;
    if !files.is_empty() {
        return Ok(GgufRepo::Found {
            repo_id: model_id.to_string(),
            files,
        });
    }
    let variant = format!("{model_id}-GGUF");
    let files = list_gguf_files_with_size(&variant).await?;
    if !files.is_empty() {
        return Ok(GgufRepo::Found {
            repo_id: variant,
            files,
        });
    }
    let model_name = model_id.split('/').next_back().unwrap_or(model_id);
    let candidates = search_models(&format!("{model_name} GGUF"))
        .await?
        .into_iter()
        .filter(|m| m.id.to_lowercase().contains("gguf"))
        .collect();
    Ok(GgufRepo::Candidates(candidates))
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

/// Extract a `owner/repo` model ID from a plain HuggingFace repo page URL
/// like `https://huggingface.co/owner/repo` (no extra path segments after repo).
pub fn hf_repo_model_id(url: &str) -> Option<String> {
    let path = url
        .strip_prefix("https://huggingface.co/")
        .or_else(|| url.strip_prefix("http://huggingface.co/"))?;
    let parts: Vec<&str> = path.splitn(3, '/').collect();
    if parts.len() == 2 {
        Some(format!("{}/{}", parts[0], parts[1]))
    } else {
        None
    }
}

/// Returns true for `owner/repo` shorthand (no scheme, exactly one `/`, no spaces).
pub fn is_model_id(s: &str) -> bool {
    !s.contains(' ') && s.split('/').count() == 2 && !s.starts_with("http")
}

/// `/blob/` links are browser-facing; `/resolve/` serves the file.
pub fn normalize_download_url(url: &str) -> String {
    url.replace("/blob/", "/resolve/")
}

/// The last path segment of a download URL, without any query string.
pub fn filename_from_url(url: &str) -> Option<String> {
    url.split('?')
        .next()
        .unwrap_or(url)
        .split('/')
        .next_back()
        .filter(|s| !s.is_empty())
        .map(str::to_string)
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
        Ok(Some(resolve_url(&variant_id, main_filename)))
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

/// A speculative-decoding drafter GGUF found next to a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Drafter {
    pub url: String,
    pub filename: String,
    /// The `--spec-type` value llama-server expects for it.
    pub spec_type: String,
}

/// Pick the drafter out of an already-fetched repo listing.
pub fn pick_drafter(repo_id: &str, files: &[String], main_filename: &str) -> Option<Drafter> {
    files.iter().find_map(|file| {
        if file == main_filename {
            return None;
        }
        let lower = file.to_lowercase();
        if lower.contains("mmproj") {
            return None;
        }
        DRAFTER_KEYWORDS
            .iter()
            .find(|(kw, _)| lower.contains(kw))
            .map(|(_, spec_type)| Drafter {
                url: resolve_url(repo_id, file),
                filename: file.clone(),
                spec_type: spec_type.to_string(),
            })
    })
}

/// Look for a small speculative-decoding drafter GGUF bundled in the same HF
/// repo as the main model — e.g. Muse-Glimmer-30B-GGUF ships
/// `dflash-kquant.gguf` alongside its regular quants. This is a genuinely
/// separate (much smaller) file paired via `--model-draft`, distinct from MTP
/// heads baked into the main file. `mmproj-*` files (vision projectors) are
/// skipped since they're unrelated.
pub async fn find_drafter_in_repo(repo_id: &str, main_filename: &str) -> Result<Option<Drafter>> {
    let files = list_gguf_files(repo_id).await?;
    Ok(pick_drafter(repo_id, &files, main_filename))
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
pub fn pick_mmproj(files: &[String]) -> Option<String> {
    files
        .iter()
        .filter(|f| f.to_lowercase().contains("mmproj"))
        .min_by_key(|f| (mmproj_rank(f), f.len()))
        .cloned()
}

/// Look for the multimodal projector (`mmproj-*.gguf`) that a VLM repo ships
/// next to its weights, e.g. NuExtract3-GGUF's
/// `mmproj-NuExtract3-BF16.gguf`. llama-server only auto-fetches a projector
/// for `-hf` downloads; served from a local `-m` path it needs `--mmproj`
/// spelled out, so it has to be fetched alongside the weights.
///
/// Returns `(download_url, filename)` for the projector, if the repo has one.
pub async fn find_mmproj_in_repo(repo_id: &str) -> Result<Option<(String, String)>> {
    let files = list_gguf_files(repo_id).await?;
    Ok(pick_mmproj(&files).map(|file| (resolve_url(repo_id, &file), file)))
}

/// True for the non-first parts of a split GGUF (`-00002-of-00004.gguf`),
/// which llama.cpp loads automatically from the first part.
pub fn is_secondary_split(filename: &str) -> bool {
    let stem = filename.trim_end_matches(".gguf");
    let Some((head, total)) = stem.rsplit_once("-of-") else {
        return false;
    };
    let Some((_, part)) = head.rsplit_once('-') else {
        return false;
    };
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    digits(part) && digits(total) && part != "00001"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(library: Option<&str>, tags: &[&str], files: &[&str]) -> RepoInfo {
        RepoInfo {
            library_name: library.map(str::to_string),
            tags: tags.iter().map(|t| t.to_string()).collect(),
            files: files
                .iter()
                .map(|f| HfFile {
                    path: f.to_string(),
                    size: Some(10),
                })
                .collect(),
        }
    }

    #[test]
    fn mlx_repo_detection() {
        let files = ["config.json", "model.safetensors", "README.md"];
        assert!(repo(Some("mlx"), &[], &files).is_mlx());
        assert!(repo(None, &["mlx", "qwen4"], &files).is_mlx());
        // Original weights: safetensors but no mlx tag.
        assert!(!repo(Some("transformers"), &[], &files).is_mlx());
        // A GGUF repo that happens to carry the tag.
        assert!(!repo(Some("mlx"), &[], &["config.json", "m.gguf"]).is_mlx());
    }

    #[test]
    fn model_files_skip_card_and_pictures() {
        let r = repo(
            Some("mlx"),
            &[],
            &[
                "README.md",
                ".gitattributes",
                "logo.PNG",
                "config.json",
                "ngram/table.safetensors",
            ],
        );
        let kept: Vec<&str> = r.model_files().iter().map(|f| f.path.as_str()).collect();
        assert_eq!(kept, ["config.json", "ngram/table.safetensors"]);
        assert_eq!(r.total_size(), 20);
    }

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

    #[test]
    fn drafter_found_but_not_the_main_file_or_projector() {
        let files = vec![
            "Muse-Q4_K_M.gguf".to_string(),
            "mmproj-mtp-f16.gguf".to_string(),
            "dflash-kquant.gguf".to_string(),
        ];
        assert_eq!(
            pick_drafter("o/r", &files, "Muse-Q4_K_M.gguf"),
            Some(Drafter {
                url: "https://huggingface.co/o/r/resolve/main/dflash-kquant.gguf".into(),
                filename: "dflash-kquant.gguf".into(),
                spec_type: "draft-dflash".into(),
            })
        );
        assert_eq!(pick_drafter("o/r", &files[..2], "Muse-Q4_K_M.gguf"), None);
    }

    #[test]
    fn repo_page_url_and_shorthand() {
        assert_eq!(
            hf_repo_model_id("https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF"),
            Some("unsloth/Qwen3.6-35B-A3B-GGUF".to_string())
        );
        assert_eq!(
            hf_repo_model_id("https://huggingface.co/owner/repo/resolve/main/file.gguf"),
            None
        );
        assert!(is_model_id("owner/repo"));
        assert!(!is_model_id("https://huggingface.co/owner/repo"));
        assert!(!is_model_id("qwen 3"));
    }

    #[test]
    fn download_url_helpers() {
        assert_eq!(
            normalize_download_url("https://huggingface.co/o/r/blob/main/m.gguf"),
            "https://huggingface.co/o/r/resolve/main/m.gguf"
        );
        assert_eq!(
            filename_from_url(
                "https://huggingface.co/o/r/resolve/main/m-Q4_K_M.gguf?download=true"
            ),
            Some("m-Q4_K_M.gguf".to_string())
        );
        assert_eq!(filename_from_url("https://example.com/"), None);
    }

    #[test]
    fn split_parts_after_the_first_are_secondary() {
        assert!(!is_secondary_split("m-Q4_K_M.gguf"));
        assert!(!is_secondary_split("m-Q4_K_M-00001-of-00003.gguf"));
        assert!(is_secondary_split("m-Q4_K_M-00002-of-00003.gguf"));
    }
}
