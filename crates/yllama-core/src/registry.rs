//! Registering and removing models: what `yllama models add / delete / sync`
//! do, minus the printing and prompting, which stay in each front-end.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

use crate::engine::EngineKind;
use crate::gguf::{self, Arch};
use crate::hf::{self, Drafter};
use crate::manifest::{self, ModelEntry, ModelStore};

/// Everything worth knowing about a remote GGUF before registering it,
/// gathered without downloading it.
#[derive(Debug, Clone)]
pub struct RemoteInspection {
    pub download_url: String,
    pub filename: String,
    pub repo_id: Option<String>,
    /// `Err` holds why the header probe could not run; that is not evidence
    /// against the model.
    pub arch: std::result::Result<Arch, String>,
    /// MTP heads are baked into this very file.
    pub mtp_builtin: bool,
    /// Same quant with MTP heads, from the `<repo>-MTP-GGUF` sibling repo.
    pub mtp_variant_url: Option<String>,
    /// Separate drafter bundled in the repo (only looked up without MTP).
    pub drafter: Option<Drafter>,
    /// Vision projector `(url, filename)` bundled in the repo.
    pub mmproj: Option<(String, String)>,
}

impl RemoteInspection {
    /// Why llama.cpp can never load this file, if the probe proved it.
    pub fn unsupported_reason(&self) -> Option<String> {
        self.arch.as_ref().ok().and_then(gguf::unsupported_reason)
    }

    /// The manifest entry for this file. `use_mtp_variant` swaps the download
    /// for the MTP-enabled variant when there is one.
    pub fn into_entry(self, name: &str, use_mtp_variant: bool) -> ModelEntry {
        let (hf_url, mtp_builtin) = match (use_mtp_variant, self.mtp_variant_url) {
            (true, Some(url)) => (url, true),
            _ => (self.download_url, self.mtp_builtin),
        };
        // A drafter is pointless once MTP heads are available.
        let drafter = if mtp_builtin { None } else { self.drafter };
        ModelEntry {
            name: name.to_string(),
            engine: EngineKind::LlamaCpp,
            hf_url,
            filename: self.filename,
            downloaded: false,
            size_bytes: None,
            extra_args: vec![],
            default_model: None,
            mtp_checked: true,
            mtp_builtin,
            draft_url: drafter.as_ref().map(|d| d.url.clone()),
            draft_filename: drafter.as_ref().map(|d| d.filename.clone()),
            draft_spec_type: drafter.map(|d| d.spec_type),
            draft_downloaded: false,
            vision_checked: true,
            mmproj_url: self.mmproj.as_ref().map(|(u, _)| u.clone()),
            mmproj_filename: self.mmproj.map(|(_, f)| f),
            mmproj_downloaded: false,
            local_source: None,
        }
    }
}

/// The name a model gets when the user doesn't pick one.
pub fn default_name(filename: &str) -> String {
    filename.trim_end_matches(".gguf").to_string()
}

/// Probe a GGUF download URL: architecture, MTP heads or variant, drafter,
/// vision projector. Network failures in the optional probes are treated as
/// "not available".
pub async fn inspect_remote(url: &str) -> Result<RemoteInspection> {
    let download_url = hf::normalize_download_url(url);
    let filename = hf::filename_from_url(&download_url)
        .ok_or_else(|| anyhow::anyhow!("Cannot derive filename from URL: {download_url}"))?;
    if !filename.ends_with(".gguf") {
        bail!("URL does not point to a .gguf file (got: {filename})");
    }
    let repo_id = hf::repo_id_from_hf_url(&download_url);

    let arch = gguf::architecture(&download_url)
        .await
        .map_err(|e| format!("{e:#}"));
    let mtp_builtin = gguf::has_builtin_mtp(&download_url).await.unwrap_or(false);

    let mut mtp_variant_url = None;
    let mut drafter = None;
    let mut mmproj = None;
    if let Some(repo) = &repo_id {
        if !mtp_builtin {
            mtp_variant_url = hf::find_mtp_variant_url(repo, &filename)
                .await
                .unwrap_or(None);
            drafter = hf::find_drafter_in_repo(repo, &filename)
                .await
                .unwrap_or(None);
        }
        mmproj = hf::find_mmproj_in_repo(repo).await.unwrap_or(None);
    }

    Ok(RemoteInspection {
        download_url,
        filename,
        repo_id,
        arch,
        mtp_builtin,
        mtp_variant_url,
        drafter,
        mmproj,
    })
}

/// Add `entry` to the manifest, refusing duplicate names or filenames.
pub fn register(store: &ModelStore, entry: ModelEntry) -> Result<ModelEntry> {
    let mut entries = store.load()?;
    if manifest::find(&entries, &entry.name).is_some() {
        bail!("Model '{}' is already registered.", entry.name);
    }
    // Entries are keyed by filename inside the models directory, so two of
    // them sharing one file would let `models delete` pull it out from under
    // the other.
    if let Some(other) = entries.iter().find(|e| e.filename == entry.filename) {
        bail!(
            "'{}' is already registered as '{}'. Delete that entry first.",
            entry.filename,
            other.name
        );
    }
    entries.push(entry.clone());
    store.save(&entries)?;
    Ok(entry)
}

/// Checks run on a GGUF on disk before it is brought into the models
/// directory, so a file llama-server can never load isn't copied first.
pub fn check_local(src: &Path) -> Result<()> {
    match gguf::architecture_local(src) {
        Ok(arch) => match gguf::unsupported_reason(&arch) {
            Some(reason) => bail!("{reason}"),
            None => Ok(()),
        },
        // An unreadable header is not evidence against the model.
        Err(_) => Ok(()),
    }
}

/// Manifest entry for a GGUF that is already inside the models directory
/// (copied, linked, or imported there by the front-end). `source` is the
/// original location shown to the user; `mmproj_filename` a projector that
/// was brought in next to it.
pub fn local_entry(
    store: &ModelStore,
    name: &str,
    filename: &str,
    source: &str,
    mmproj_filename: Option<String>,
) -> Result<ModelEntry> {
    let path = store.dir().join(filename);
    let size = std::fs::metadata(&path)
        .with_context(|| format!("reading {}", path.display()))?
        .len();
    Ok(ModelEntry {
        name: name.to_string(),
        engine: EngineKind::LlamaCpp,
        hf_url: String::new(),
        filename: filename.to_string(),
        downloaded: true,
        size_bytes: Some(size),
        extra_args: vec![],
        default_model: None,
        mtp_checked: true,
        mtp_builtin: gguf::has_builtin_mtp_local(&path).unwrap_or(false),
        draft_url: None,
        draft_filename: None,
        draft_spec_type: None,
        draft_downloaded: false,
        vision_checked: true,
        mmproj_url: None,
        mmproj_downloaded: mmproj_filename.is_some(),
        mmproj_filename,
        local_source: Some(source.to_string()),
    })
}

/// Where a directory model lives inside the models directory.
pub fn directory_filename(name: &str) -> String {
    format!("mlx/{name}")
}

/// Manifest entry for a directory model (an MLX checkpoint) to download from
/// the Hugging Face repo `repo_id`. The directory is named after the model,
/// which is also the id multi-model servers (oMLX) know it by.
pub fn directory_entry(name: &str, repo_id: &str, engine: EngineKind) -> ModelEntry {
    ModelEntry {
        name: name.to_string(),
        engine,
        hf_url: format!("https://huggingface.co/{repo_id}"),
        filename: directory_filename(name),
        downloaded: false,
        size_bytes: None,
        extra_args: vec![],
        default_model: None,
        // MTP and vision are GGUF probes; directory engines read the
        // checkpoint themselves.
        mtp_checked: true,
        mtp_builtin: false,
        draft_url: None,
        draft_filename: None,
        draft_spec_type: None,
        draft_downloaded: false,
        vision_checked: true,
        mmproj_url: None,
        mmproj_filename: None,
        mmproj_downloaded: false,
        local_source: None,
    }
}

/// Size of a file, or of every file under a directory.
pub fn disk_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    std::fs::read_dir(path)
        .map(|entries| entries.flatten().map(|e| disk_size(&e.path())).sum())
        .unwrap_or(0)
}

/// Whether `dir` looks like a model checkpoint (`config.json` + safetensors).
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && std::fs::read_dir(dir).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        })
}

/// Find the multimodal projector that sits next to a locally-added GGUF.
/// VLM repos downloaded by hand (git clone, hf CLI) keep `mmproj-*.gguf` in
/// the same directory as the weights, and it is the only marker that the file
/// is a VLM at all.
pub fn sibling_mmproj(model_src: &Path) -> Option<PathBuf> {
    let dir = model_src.parent()?;
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase());
            name.is_some_and(|n| n.contains("mmproj") && n.ends_with(".gguf")) && p.is_file()
        })
        .collect();
    // Deterministic pick when a directory holds several precisions.
    candidates.sort();
    candidates.into_iter().next()
}

/// Change the name a model goes by. Only the manifest changes: the files keep
/// their names, so a server already running the model is not disturbed.
pub fn rename(store: &ModelStore, old: &str, new: &str) -> Result<()> {
    if new.is_empty() || new.starts_with('-') || new.contains(char::is_whitespace) {
        bail!("Invalid name '{new}': it can't be empty, start with '-' or contain spaces.");
    }
    // `stop`, `status` and `attach` read a number as a port or PID.
    if new.parse::<u32>().is_ok() {
        bail!("Invalid name '{new}': a number would be read as a port or PID.");
    }
    let mut entries = store.load()?;
    if manifest::find(&entries, old).is_none() {
        bail!("Model '{old}' not found in manifest.");
    }
    if manifest::find(&entries, new).is_some() {
        bail!("Model '{new}' is already registered.");
    }
    for e in entries.iter_mut() {
        if e.name == old {
            e.name = new.to_string();
        }
        if e.default_model.as_deref() == Some(old) {
            e.default_model = Some(new.to_string());
        }
    }
    store.save(&entries)
}

/// What [`delete`] removed.
#[derive(Debug, Clone, Default)]
pub struct DeleteReport {
    /// Files removed from the models directory.
    pub removed: Vec<PathBuf>,
    /// The projector was kept because another entry uses it.
    pub kept_shared_projector: Option<PathBuf>,
    /// The original file of a locally-registered model, left untouched.
    pub local_source: Option<String>,
}

/// Remove a model's files (weights, drafter, projector unless shared) and its
/// manifest entry. Partial downloads are removed too.
pub fn delete(store: &ModelStore, name: &str) -> Result<DeleteReport> {
    let mut entries = store.load()?;
    let pos = entries
        .iter()
        .position(|e| e.name == name)
        .ok_or_else(|| anyhow::anyhow!("Model '{name}' not found in manifest."))?;
    let mut report = DeleteReport {
        local_source: entries[pos].local_source.clone(),
        ..Default::default()
    };

    let mut remove = |path: PathBuf| -> Result<()> {
        // `symlink_metadata` so a link whose target is gone still gets cleaned
        // up, and a linked directory loses the link, never its contents.
        if let Ok(meta) = std::fs::symlink_metadata(&path) {
            if meta.is_dir() {
                std::fs::remove_dir_all(&path)?;
            } else {
                std::fs::remove_file(&path)?;
            }
            report.removed.push(path);
        }
        Ok(())
    };

    let main = store.model_path(&entries[pos]);
    remove(crate::download::partial_path(&main))?;
    remove(main)?;
    if let Some(draft) = store.draft_model_path(&entries[pos]) {
        remove(crate::download::partial_path(&draft))?;
        remove(draft)?;
    }

    // One projector serves every quant of the same VLM, so two entries can
    // legitimately point at the same mmproj file — only remove it once the
    // last entry using it goes away.
    if let Some(mmproj) = store.mmproj_path(&entries[pos]) {
        let filename = entries[pos].mmproj_filename.clone();
        let shared = entries
            .iter()
            .enumerate()
            .any(|(i, e)| i != pos && e.mmproj_filename == filename);
        if shared {
            report.kept_shared_projector = Some(mmproj);
        } else {
            remove(crate::download::partial_path(&mmproj))?;
            remove(mmproj)?;
        }
    }

    entries.remove(pos);
    store.save(&entries)?;
    Ok(report)
}

/// Files an entry has registered that aren't on disk, as `(label, path)`.
pub fn missing_files(store: &ModelStore, entry: &ModelEntry) -> Vec<(&'static str, PathBuf)> {
    let mut missing = Vec::new();
    let main = store.model_path(entry);
    if entry.downloaded && !main.exists() {
        missing.push(("the model file", main));
    }
    if let Some(draft) = store.draft_model_path(entry) {
        if entry.draft_downloaded && !draft.exists() {
            missing.push(("the drafter", draft));
        }
    }
    if let Some(mmproj) = store.mmproj_path(entry) {
        if entry.mmproj_downloaded && !mmproj.exists() {
            missing.push(("the vision projector", mmproj));
        }
    }
    missing
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inspection() -> RemoteInspection {
        RemoteInspection {
            download_url: "https://huggingface.co/o/r-GGUF/resolve/main/m-Q4_K_M.gguf".into(),
            filename: "m-Q4_K_M.gguf".into(),
            repo_id: Some("o/r-GGUF".into()),
            arch: Ok(Arch::Named("qwen3".into())),
            mtp_builtin: false,
            mtp_variant_url: Some(
                "https://huggingface.co/o/r-MTP-GGUF/resolve/main/m-Q4_K_M.gguf".into(),
            ),
            drafter: Some(Drafter {
                url: "https://huggingface.co/o/r-GGUF/resolve/main/dflash.gguf".into(),
                filename: "dflash.gguf".into(),
                spec_type: "draft-dflash".into(),
            }),
            mmproj: Some((
                "https://huggingface.co/o/r-GGUF/resolve/main/mmproj-f16.gguf".into(),
                "mmproj-f16.gguf".into(),
            )),
        }
    }

    #[test]
    fn mtp_variant_replaces_url_and_drops_drafter() {
        let e = inspection().into_entry("m", true);
        assert!(e.hf_url.contains("-MTP-GGUF"));
        assert!(e.mtp_builtin);
        assert_eq!(e.draft_url, None);
        assert_eq!(e.mmproj_filename.as_deref(), Some("mmproj-f16.gguf"));
    }

    #[test]
    fn plain_entry_keeps_drafter() {
        let e = inspection().into_entry("m", false);
        assert!(!e.hf_url.contains("-MTP-GGUF"));
        assert!(!e.mtp_builtin);
        assert_eq!(e.draft_spec_type.as_deref(), Some("draft-dflash"));
    }

    #[test]
    fn register_rejects_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path());
        register(&store, inspection().into_entry("m", false)).unwrap();
        assert!(register(&store, inspection().into_entry("m", false)).is_err());
        assert!(register(&store, inspection().into_entry("other", false)).is_err());
    }

    #[test]
    fn rename_keeps_the_file_and_the_default_mark() {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path());
        let mut other = inspection().into_entry("other", false);
        other.filename = "other.gguf".into();
        store
            .save(&[inspection().into_entry("long-name", false), other])
            .unwrap();
        store.set_default("long-name").unwrap();

        rename(&store, "long-name", "m").unwrap();
        let entries = store.load().unwrap();
        assert_eq!(entries[0].name, "m");
        assert_eq!(entries[0].filename, "m-Q4_K_M.gguf");
        assert_eq!(entries[0].default_model.as_deref(), Some("m"));

        assert!(rename(&store, "long-name", "x").is_err());
        for bad in ["other", "", "-m", "a b", "4200"] {
            assert!(rename(&store, "m", bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn delete_keeps_a_shared_projector() {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path());
        let mut a = inspection().into_entry("a", false);
        a.filename = "a.gguf".into();
        let mut b = inspection().into_entry("b", false);
        b.filename = "b.gguf".into();
        store.save(&[a, b]).unwrap();
        for f in ["a.gguf", "b.gguf", "mmproj-f16.gguf", "dflash.gguf.tmp"] {
            std::fs::write(dir.path().join(f), b"GGUF").unwrap();
        }

        let report = delete(&store, "a").unwrap();
        assert!(report.kept_shared_projector.is_some());
        assert!(!dir.path().join("a.gguf").exists());
        assert!(!dir.path().join("dflash.gguf.tmp").exists());
        assert!(dir.path().join("mmproj-f16.gguf").exists());

        delete(&store, "b").unwrap();
        assert!(!dir.path().join("mmproj-f16.gguf").exists());
        assert!(store.load().unwrap().is_empty());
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
}
