use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::commands::models::download;
use crate::commands::models::hf_search;
use crate::manifest;
use dialoguer::{theme::ColorfulTheme, Confirm, Select};
use indicatif::{ProgressBar, ProgressStyle};
use yllama_core::engine::{EngineKind, ModelLayout};
use yllama_core::{gguf, hf, registry};

/// How a GGUF already on disk is brought into `~/.yllama/models/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMode {
    /// Duplicate the file into the models directory (on APFS/Btrfs this is a
    /// copy-on-write clone, so it is instant and costs no extra space).
    Copy,
    /// Point at the file where it lives, via a symlink.
    Link,
}

impl LocalMode {
    /// `--copy` / `--link` as passed on the CLI. Defaults to `Link`, which
    /// never duplicates tens of GB behind the user's back.
    pub fn from_flags(copy: bool, link: bool) -> Result<Option<Self>> {
        match (copy, link) {
            (true, true) => bail!("--copy and --link are mutually exclusive."),
            (true, false) => Ok(Some(LocalMode::Copy)),
            (false, true) => Ok(Some(LocalMode::Link)),
            (false, false) => Ok(None),
        }
    }
}

/// Expand a leading `~/`, which the shell leaves alone inside quotes.
fn expand_tilde(s: &str) -> PathBuf {
    match s.strip_prefix("~/") {
        Some(rest) => match dirs::home_dir() {
            Some(home) => home.join(rest),
            None => PathBuf::from(s),
        },
        None => PathBuf::from(s),
    }
}

/// Returns the path when `input` names a `.gguf` file that already exists on
/// disk, so it can be registered directly instead of being treated as a URL
/// or a HuggingFace search query.
fn local_gguf_path(input: &str) -> Option<PathBuf> {
    if input.starts_with("http") {
        return None;
    }
    let path = expand_tilde(input);
    let is_gguf = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    (is_gguf && path.is_file()).then_some(path)
}

use hf::{hf_repo_model_id, is_model_id};

/// The engine a directory model gets when `--engine` names none: oMLX, the
/// fastest MLX server and the one that speaks the Anthropic API.
const DEFAULT_DIRECTORY_ENGINE: EngineKind = EngineKind::Omlx;

pub async fn run(
    input: &str,
    name_override: Option<&str>,
    download_flag: bool,
    local_mode: Option<LocalMode>,
    engine: Option<EngineKind>,
) -> Result<()> {
    let wants_directory = engine.is_some_and(|e| e.engine().layout() == ModelLayout::Directory);
    if let Some(e) = engine.filter(|e| !wants_directory && *e != EngineKind::LlamaCpp) {
        bail!("--engine {e} is not supported here");
    }

    // A checkpoint directory already on disk.
    let local_dir = expand_tilde(input);
    let looks_like_path = ["/", ".", "~"].iter().any(|p| input.starts_with(p));
    if !input.starts_with("http")
        && local_dir.is_dir()
        && (looks_like_path || registry::is_model_dir(&local_dir))
    {
        if engine == Some(EngineKind::LlamaCpp) {
            bail!("llama.cpp serves .gguf files, not directories (got: {input})");
        }
        if local_mode == Some(LocalMode::Copy) {
            bail!("--copy is only for .gguf files; directories are always linked.");
        }
        return add_local_dir(
            &local_dir,
            name_override,
            engine.unwrap_or(DEFAULT_DIRECTORY_ENGINE),
        );
    }

    // A Hugging Face repo that holds an MLX checkpoint (or any repo, when
    // the engine asks for a directory).
    let repo_id = hf_repo_model_id(input).or_else(|| is_model_id(input).then(|| input.to_string()));
    if let Some(repo_id) = &repo_id {
        if engine != Some(EngineKind::LlamaCpp) {
            if let Some(info) = hf::repo_info(repo_id).await? {
                if wants_directory || info.is_mlx() {
                    return add_directory_repo(
                        repo_id,
                        &info,
                        name_override,
                        engine.unwrap_or(DEFAULT_DIRECTORY_ENGINE),
                        download_flag,
                    )
                    .await;
                }
            }
        }
    }
    if let Some(e) = engine.filter(|_| wants_directory) {
        bail!(
            "--engine {e} expects a Hugging Face repo (owner/repo) or a checkpoint \
             directory (got: {input})"
        );
    }

    match (local_gguf_path(input), local_mode) {
        (Some(path), mode) => {
            return add_local(&path, name_override, mode.unwrap_or(LocalMode::Link)).await
        }
        (None, Some(_)) => {
            bail!("--copy / --link expect a path to an existing .gguf file (got: {input})")
        }
        (None, None) => {}
    }

    let download_url = if let Some(model_id) = hf_repo_model_id(input) {
        // Plain HF repo URL — pick a GGUF file interactively.
        println!("Fetching GGUF files from '{}'…", model_id);
        let url = hf_search::pick_gguf_url(&model_id).await?;
        println!("Selected: {}", url);
        url
    } else if is_model_id(input) {
        // owner/repo shorthand — pick a GGUF file interactively.
        println!("Fetching GGUF files from '{}'…", input);
        let url = hf_search::pick_gguf_url(input).await?;
        println!("Selected: {}", url);
        url
    } else if !input.starts_with("http") {
        // Free-text search query.
        println!("Searching Hugging Face for '{}'...", input);
        let models = hf_search::search_models(input).await?;

        if models.is_empty() {
            bail!("No models found for query: {}", input);
        }

        let model_options: Vec<String> = models.iter().map(|m| m.id.clone()).collect();

        let selection = Select::with_theme(&ColorfulTheme::default())
            .with_prompt("Select a model")
            .items(&model_options)
            .default(0)
            .interact()?;

        let selected_model = &models[selection];
        println!("Selected model: {}", selected_model.id);

        let url = hf_search::pick_gguf_url(&selected_model.id).await?;
        println!("Selected: {}", url);
        url
    } else {
        // Direct file URL — /blob/ links are browser-facing, convert to /resolve/.
        hf::normalize_download_url(input)
    };

    let filename = hf::filename_from_url(&download_url)
        .ok_or_else(|| anyhow::anyhow!("Cannot derive filename from URL: {download_url}"))?;

    if !filename.ends_with(".gguf") {
        bail!("URL does not point to a .gguf file (got: {filename})");
    }

    let name = match name_override {
        Some(n) => n.to_string(),
        None => registry::default_name(&filename),
    };

    let entries = manifest::load()?;

    if let Some(entry) = manifest::find(&entries, &name) {
        // Model already registered — download if not already done.
        if entry.downloaded {
            println!("Model '{name}' already registered and downloaded.");
        } else if download_flag {
            println!("Model '{name}' already registered. Downloading now…\n");
            download::run(&name).await?;
            println!("\nModel '{name}' is ready. Run `yllama serve` to start inference.");
        } else {
            println!("Model '{name}' already registered. Run `yllama models download {name}` to download it.");
        }
        return Ok(());
    }

    println!(
        "Checking that llama.cpp can load this model, and for speculative decoding \
         and vision support..."
    );
    let inspection = registry::inspect_remote(&download_url).await?;
    if let Err(e) = &inspection.arch {
        // A probe that couldn't run is not evidence against the model.
        eprintln!("Could not probe the model header ({e}) — continuing.");
    }
    if let Some(reason) = inspection.unsupported_reason() {
        bail!("Refusing to register '{name}': {reason}");
    }

    let mut use_variant = false;
    if inspection.mtp_builtin {
        println!("MTP: built-in heads detected — will enable automatically at serve time.");
    } else if inspection.mtp_variant_url.is_some() {
        println!(
            "MTP: an MTP-enabled variant of this exact quant is available \
             (self-speculative decoding, same size, no extra download)."
        );
        use_variant = Confirm::with_theme(&ColorfulTheme::default())
            .with_prompt("Download the MTP-enabled variant instead?")
            .default(true)
            .interact()?;
    }

    if !inspection.mtp_builtin && !use_variant {
        match &inspection.drafter {
            Some(d) => println!(
                "Speculative decoding: found drafter '{}' ({}) \
                 bundled with this model — will download alongside the main file.",
                d.filename, d.spec_type
            ),
            None => println!("MTP / speculative decoding: not available for this model."),
        }
    }

    match &inspection.mmproj {
        Some((_, mmproj_filename)) => println!(
            "Vision: found projector '{mmproj_filename}' — will download alongside the \
             main file so images work at serve time."
        ),
        None => println!("Vision: text-only model (no mmproj projector in the repo)."),
    }

    registry::register(
        &manifest::store()?,
        inspection.into_entry(&name, use_variant),
    )?;
    println!("Added model '{name}'.");

    println!("Downloading '{name}' now…\n");
    download::run(&name).await?;
    println!("\nModel '{name}' is ready. Run `yllama serve` to start inference.");

    Ok(())
}

/// Register a Hugging Face repo as a directory model and download it.
async fn add_directory_repo(
    repo_id: &str,
    info: &hf::RepoInfo,
    name_override: Option<&str>,
    engine: EngineKind,
    download_flag: bool,
) -> Result<()> {
    let name = name_override
        .map(str::to_string)
        .unwrap_or_else(|| repo_id.rsplit('/').next().unwrap_or(repo_id).to_string());
    if manifest::find(&manifest::load()?, &name).is_none() {
        registry::register(
            &manifest::store()?,
            registry::directory_entry(&name, repo_id, engine),
        )?;
        println!(
            "Added model '{name}' ({engine}, {} files, {}).",
            info.model_files().len(),
            manifest::format_bytes(info.total_size())
        );
    } else {
        println!("Model '{name}' already registered.");
    }
    if download_flag {
        println!("Downloading '{name}' now…\n");
        download::run(&name).await?;
        println!("\nModel '{name}' is ready. Run `yllama serve {name}` to start inference.");
    } else {
        println!("Run `yllama models download {name}` to download it.");
    }
    Ok(())
}

/// Register a checkpoint directory already on disk, linked into the models
/// directory under the model's name.
fn add_local_dir(src: &Path, name_override: Option<&str>, engine: EngineKind) -> Result<()> {
    let src = src
        .canonicalize()
        .with_context(|| format!("resolving {}", src.display()))?;
    if !registry::is_model_dir(&src) {
        bail!(
            "{} holds no model checkpoint (config.json and *.safetensors).",
            src.display()
        );
    }
    let name = match name_override {
        Some(n) => n.to_string(),
        None => src
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .ok_or_else(|| anyhow::anyhow!("Cannot derive a name from {}", src.display()))?,
    };
    let mut entry = registry::directory_entry(&name, "", engine);
    entry.hf_url = String::new();
    entry.downloaded = true;
    entry.size_bytes = Some(registry::disk_size(&src));
    entry.local_source = Some(src.display().to_string());

    let dest = manifest::models_dir()?.join(&entry.filename);
    if std::fs::symlink_metadata(&dest).is_ok() {
        bail!(
            "{} already exists. Pick another name with --name.",
            dest.display()
        );
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let size = entry.size_bytes.unwrap_or(0);
    link_into_models_dir(&src, &dest)?;
    registry::register(&manifest::store()?, entry)?;
    println!("Linked {} -> {}", dest.display(), src.display());
    println!(
        "\nAdded model '{name}' ({engine}, {}). Run `yllama serve {name}` to start inference.",
        manifest::format_bytes(size)
    );
    Ok(())
}

/// Register a GGUF that is already on disk. The file is either copied or
/// symlinked into `models_dir()` so everything downstream (serve, litellm,
/// delete) keeps working off `manifest::model_path`; the user's original file
/// is never moved or removed.
async fn add_local(src: &Path, name_override: Option<&str>, mode: LocalMode) -> Result<()> {
    let src = src
        .canonicalize()
        .with_context(|| format!("resolving {}", src.display()))?;

    let filename = src
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow::anyhow!("Cannot derive a filename from {}", src.display()))?;

    let name = match name_override {
        Some(n) => n.to_string(),
        None => filename.trim_end_matches(".gguf").to_string(),
    };

    // Checked before anything is copied or linked — a file llama-server can
    // never load shouldn't cost the user a 7 GB copy first.
    println!("Checking that llama.cpp can load this model...");
    match gguf::architecture_local(&src) {
        Ok(arch) => {
            if let Some(reason) = gguf::unsupported_reason(&arch) {
                bail!("Refusing to register '{name}': {reason}");
            }
        }
        Err(e) => eprintln!("Could not read the model header ({e:#}) — continuing."),
    }

    let _lock = manifest::store()?.lock()?;
    let mut entries = manifest::load()?;
    if manifest::find(&entries, &name).is_some() {
        bail!(
            "Model '{name}' is already registered. Pick another name with --name, \
             or run `yllama models delete {name}` first."
        );
    }

    // Entries are keyed by filename inside models_dir(), so two of them
    // sharing one file would let `models delete` pull it out from under the
    // other.
    if let Some(other) = entries.iter().find(|e| e.filename == filename) {
        bail!(
            "'{filename}' is already registered as '{}'. Delete that entry first, \
             or rename the file to register it a second time.",
            other.name
        );
    }

    let models_dir = manifest::models_dir()?;
    let dest = models_dir.join(&filename);
    std::fs::create_dir_all(&models_dir)?;

    let size = std::fs::metadata(&src)?.len();

    if dest == src {
        // Already sitting in the models directory — just register it in place.
        println!(
            "'{filename}' is already in {} — registering in place.",
            manifest::models_dir()
                .map(|d| d.display().to_string())
                .unwrap_or_default()
        );
    } else if dest.exists() {
        bail!(
            "{} already exists (registered under a different name?). \
             Rename the file or use --name with a model whose filename differs.",
            dest.display()
        );
    } else {
        match mode {
            LocalMode::Copy => copy_into_models_dir(&src, &dest, size).await?,
            LocalMode::Link => {
                link_into_models_dir(&src, &dest)?;
                println!("Linked {} -> {}", dest.display(), src.display());
            }
        }
    }

    println!("Checking for MTP / speculative decoding support...");
    let mtp_builtin = gguf::has_builtin_mtp_local(&dest).unwrap_or(false);
    if mtp_builtin {
        println!("MTP: built-in heads detected — will enable automatically at serve time.");
    } else {
        println!("MTP / speculative decoding: not available for this model.");
    }

    println!("Checking for vision / multimodal support...");
    let mmproj_filename = match sibling_mmproj(&src) {
        Some(mmproj_src) => {
            println!("Vision: found projector {}", mmproj_src.display());
            match bring_in_mmproj(&mmproj_src, mode).await {
                Ok(filename) => Some(filename),
                Err(e) => {
                    // The main model is already registered and usable text-only;
                    // a projector that can't be linked shouldn't undo that.
                    eprintln!(
                        "Vision: could not register the projector ({e:#}) — \
                               continuing text-only."
                    );
                    None
                }
            }
        }
        None => {
            println!("Vision: text-only model (no mmproj-*.gguf next to the file).");
            None
        }
    };

    entries.push(registry::local_entry(
        &manifest::store()?,
        &name,
        &filename,
        &src.display().to_string(),
        mmproj_filename,
    )?);
    manifest::save(&entries)?;

    println!(
        "\nAdded model '{name}' ({}). Run `yllama serve {name}` to start inference.",
        manifest::format_bytes(size)
    );
    Ok(())
}

pub use registry::sibling_mmproj;

/// Copy or link a projector found on disk into `models_dir()`, returning its
/// filename there. An identical file already in place is left alone, so
/// re-registering a model is idempotent.
async fn bring_in_mmproj(src: &Path, mode: LocalMode) -> Result<String> {
    let filename = src
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow::anyhow!("Cannot derive a filename from {}", src.display()))?;
    let dest = manifest::models_dir()?.join(&filename);

    if dest == src || dest.exists() {
        println!("Vision: projector already in place at {}", dest.display());
        return Ok(filename);
    }

    match mode {
        LocalMode::Copy => {
            let size = std::fs::metadata(src)?.len();
            copy_into_models_dir(src, &dest, size).await?;
        }
        LocalMode::Link => {
            link_into_models_dir(src, &dest)?;
            println!("Linked {} -> {}", dest.display(), src.display());
        }
    }
    Ok(filename)
}

async fn copy_into_models_dir(src: &Path, dest: &Path, size: u64) -> Result<()> {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner} {msg}")
            .unwrap(),
    );
    pb.enable_steady_tick(Duration::from_millis(120));
    pb.set_message(format!(
        "Copying {} into {}",
        manifest::format_bytes(size),
        manifest::models_dir()
            .map(|d| d.display().to_string())
            .unwrap_or_default()
    ));

    let (from, to) = (src.to_path_buf(), dest.to_path_buf());
    let result = tokio::task::spawn_blocking(move || std::fs::copy(&from, &to)).await?;
    // A partial copy left behind by a failure would look like a valid model.
    if let Err(e) = result {
        pb.finish_and_clear();
        let _ = std::fs::remove_file(dest);
        return Err(anyhow::Error::new(e).context(format!(
            "copying {} to {}",
            src.display(),
            dest.display()
        )));
    }

    pb.finish_with_message(format!("Copied to {}", dest.display()));
    Ok(())
}

#[cfg(unix)]
pub fn link_into_models_dir(src: &Path, dest: &Path) -> Result<()> {
    std::os::unix::fs::symlink(src, dest)
        .with_context(|| format!("symlinking {} -> {}", dest.display(), src.display()))
}

#[cfg(windows)]
pub fn link_into_models_dir(src: &Path, dest: &Path) -> Result<()> {
    // Symlinks need Developer Mode or an elevated shell on Windows; a hard
    // link works unprivileged as long as both paths are on the same volume.
    std::os::windows::fs::symlink_file(src, dest)
        .or_else(|_| std::fs::hard_link(src, dest))
        .with_context(|| {
            format!(
                "linking {} -> {} (enable Developer Mode, or use --copy if the \
                 model lives on another drive)",
                dest.display(),
                src.display()
            )
        })
}

#[cfg(test)]
mod tests {
    use super::{hf_repo_model_id, is_model_id, local_gguf_path, sibling_mmproj, LocalMode};

    fn blob_to_resolve(url: &str) -> String {
        url.replace("/blob/", "/resolve/")
    }

    fn filename_from_url(url: &str) -> &str {
        url.split('?')
            .next()
            .unwrap_or(url)
            .split('/')
            .next_back()
            .unwrap_or("")
    }

    #[test]
    fn test_blob_converted_to_resolve() {
        let url = "https://huggingface.co/owner/repo/blob/main/model.gguf";
        assert_eq!(
            blob_to_resolve(url),
            "https://huggingface.co/owner/repo/resolve/main/model.gguf"
        );
    }

    #[test]
    fn test_resolve_url_unchanged() {
        let url = "https://huggingface.co/owner/repo/resolve/main/model.gguf";
        assert_eq!(blob_to_resolve(url), url);
    }

    #[test]
    fn test_filename_extracted() {
        let url = "https://huggingface.co/owner/repo/resolve/main/gemma-Q4_K_M.gguf";
        assert_eq!(filename_from_url(url), "gemma-Q4_K_M.gguf");
    }

    #[test]
    fn test_filename_strips_query_string() {
        let url = "https://example.com/model.gguf?download=true";
        assert_eq!(filename_from_url(url), "model.gguf");
    }

    #[test]
    fn test_name_derived_from_filename() {
        let filename = "gemma-Q4_K_M.gguf";
        assert_eq!(filename.trim_end_matches(".gguf"), "gemma-Q4_K_M");
    }

    #[test]
    fn test_is_model_id() {
        assert!(is_model_id("unsloth/Qwen3.6-35B-A3B-GGUF"));
        assert!(is_model_id("Qwen/Qwen3.6-35B-A3B"));
        assert!(!is_model_id("https://huggingface.co/owner/repo"));
        assert!(!is_model_id("some search query"));
        assert!(!is_model_id("no-slash"));
    }

    #[test]
    fn test_local_gguf_path_detects_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("my-model.gguf");
        std::fs::write(&file, b"GGUF").unwrap();
        assert_eq!(local_gguf_path(file.to_str().unwrap()), Some(file));
    }

    #[test]
    fn test_local_gguf_path_ignores_urls_and_queries() {
        // A URL is never a local path, even if one happened to exist.
        assert_eq!(
            local_gguf_path("https://huggingface.co/owner/repo/resolve/main/m.gguf"),
            None
        );
        // Search queries and owner/repo shorthand don't exist on disk.
        assert_eq!(local_gguf_path("gemma"), None);
        assert_eq!(local_gguf_path("unsloth/Qwen3.6-35B-A3B-GGUF"), None);
    }

    #[test]
    fn test_local_gguf_path_rejects_non_gguf_and_directories() {
        let dir = tempfile::tempdir().unwrap();
        let other = dir.path().join("notes.txt");
        std::fs::write(&other, b"x").unwrap();
        assert_eq!(local_gguf_path(other.to_str().unwrap()), None);
        assert_eq!(local_gguf_path(dir.path().to_str().unwrap()), None);
    }

    #[test]
    fn test_local_mode_from_flags() {
        assert_eq!(LocalMode::from_flags(false, false).unwrap(), None);
        assert_eq!(
            LocalMode::from_flags(true, false).unwrap(),
            Some(LocalMode::Copy)
        );
        assert_eq!(
            LocalMode::from_flags(false, true).unwrap(),
            Some(LocalMode::Link)
        );
        assert!(LocalMode::from_flags(true, true).is_err());
    }

    #[test]
    fn test_hf_repo_model_id() {
        assert_eq!(
            hf_repo_model_id("https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF"),
            Some("unsloth/Qwen3.6-35B-A3B-GGUF".to_string())
        );
        // URL with extra path segments is NOT a plain repo URL
        assert_eq!(
            hf_repo_model_id("https://huggingface.co/owner/repo/resolve/main/file.gguf"),
            None
        );
        assert_eq!(hf_repo_model_id("not-a-url"), None);
    }

    #[test]
    fn sibling_mmproj_found_next_to_the_weights() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("NuExtract3-Q8_0.gguf");
        let mmproj = dir.path().join("mmproj-NuExtract3-BF16.gguf");
        std::fs::write(&model, b"GGUF").unwrap();
        std::fs::write(&mmproj, b"GGUF").unwrap();
        assert_eq!(sibling_mmproj(&model), Some(mmproj));
    }

    #[test]
    fn sibling_mmproj_absent_for_a_text_only_model() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("Qwen3-4B-Q4_K_M.gguf");
        std::fs::write(&model, b"GGUF").unwrap();
        // A same-named non-GGUF file must not be mistaken for a projector.
        std::fs::write(dir.path().join("mmproj-notes.txt"), b"x").unwrap();
        assert_eq!(sibling_mmproj(&model), None);
    }
}
