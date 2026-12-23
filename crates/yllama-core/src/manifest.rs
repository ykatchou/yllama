use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::engine::EngineKind;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    /// The engine that serves this model. Entries written before engines
    /// existed are llama.cpp GGUFs.
    #[serde(default, skip_serializing_if = "EngineKind::is_default")]
    pub engine: EngineKind,
    /// For a GGUF, the file's download URL. For a directory model (MLX), the
    /// Hugging Face repo URL (`https://huggingface.co/<owner>/<repo>`).
    pub hf_url: String,
    /// Relative to the models directory: a `.gguf` file, or for a directory
    /// model the directory holding its files.
    pub filename: String,
    pub downloaded: bool,
    pub size_bytes: Option<u64>,
    /// Default extra llama.cpp flags for this model (e.g. ["-ngl", "35", "-c", "8192"]).
    /// Merged with any flags passed on the CLI at serve time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,
    /// Whether speculative-decoding support (MTP or a separate drafter file)
    /// has been probed for this model yet. Old manifest entries default to
    /// `false` so `yllama models sync` knows to backfill them.
    #[serde(default)]
    pub mtp_checked: bool,
    /// True when the downloaded GGUF has MTP heads baked in (e.g. DeepSeek,
    /// GLM, or a `-MTP-GGUF` variant of a Qwen model) — self-speculative
    /// decoding is enabled automatically at serve time via `--spec-type
    /// draft-mtp`, no extra file needed.
    #[serde(default)]
    pub mtp_builtin: bool,
    /// Download URL for a separate speculative-decoding drafter GGUF bundled
    /// in the same HF repo (e.g. Muse-Glimmer's `dflash-kquant.gguf`), if one
    /// was found and the user opted to fetch it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_url: Option<String>,
    /// Filename of the drafter GGUF, relative to the models directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_filename: Option<String>,
    /// The `--spec-type` value the drafter requires (e.g. `draft-dflash`,
    /// `draft-dspark`, `draft-eagle3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_spec_type: Option<String>,
    /// Whether the drafter GGUF has been downloaded.
    #[serde(default)]
    pub draft_downloaded: bool,
    /// Whether vision / multimodal support has been probed for this model
    /// yet. Old manifest entries default to `false` so `yllama models sync`
    /// knows to backfill them.
    #[serde(default)]
    pub vision_checked: bool,
    /// Download URL for the multimodal projector (`mmproj-*.gguf`) that pairs
    /// with this model, when the model is a VLM. Without it llama-server
    /// loads the weights text-only and reports `modalities.vision: false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_url: Option<String>,
    /// Filename of the multimodal projector GGUF, relative to the models directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_filename: Option<String>,
    /// Whether the projector GGUF is present in the models directory.
    #[serde(default)]
    pub mmproj_downloaded: bool,
    /// For models registered from a file already on disk (`yllama models add
    /// <path.gguf>`), the absolute path the user pointed at. The entry in
    /// the models directory is then a copy or a symlink of it, and there is
    /// nothing to download — `hf_url` is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_source: Option<String>,
}

/// A models directory and the `manifest.json` that indexes it. The CLI uses
/// `~/.yllama/models`; the Android app uses its private files directory.
#[derive(Debug, Clone)]
pub struct ModelStore {
    dir: PathBuf,
}

impl ModelStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn manifest_path(&self) -> PathBuf {
        self.dir.join("manifest.json")
    }

    pub fn load(&self) -> Result<Vec<ModelEntry>> {
        let path = self.manifest_path();
        if !path.exists() {
            return Ok(vec![]);
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).context("parsing manifest.json")
    }

    /// Writes through a temporary file and a rename, so a crash mid-write
    /// never leaves a truncated manifest behind.
    pub fn save(&self, entries: &[ModelEntry]) -> Result<()> {
        let path = self.manifest_path();
        std::fs::create_dir_all(&self.dir)?;
        let text = serde_json::to_string_pretty(entries)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))
    }

    /// Hold the manifest lock for a read-modify-write sequence, so two
    /// concurrent writers (e.g. two downloads finishing) can't clobber
    /// each other's changes. Waits up to ~5s for a busy lock.
    pub fn lock(&self) -> Result<ManifestLock> {
        std::fs::create_dir_all(&self.dir)?;
        let path = self.dir.join("manifest.lock");
        for _ in 0..100 {
            // A lock file older than 30s belongs to a dead process.
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta
                    .modified()
                    .ok()
                    .and_then(|t| t.elapsed().ok())
                    .is_some_and(|age| age > std::time::Duration::from_secs(30))
                {
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
            }
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(_) => return Ok(ManifestLock { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(e) => return Err(e).with_context(|| format!("locking {}", path.display())),
            }
        }
        anyhow::bail!("manifest is locked by another yllama process; try again shortly")
    }

    pub fn model_path(&self, entry: &ModelEntry) -> PathBuf {
        self.dir.join(&entry.filename)
    }

    /// Path to the entry's separate drafter GGUF, if one is registered.
    /// Does not check whether the file has actually been downloaded yet.
    pub fn draft_model_path(&self, entry: &ModelEntry) -> Option<PathBuf> {
        entry.draft_filename.as_ref().map(|f| self.dir.join(f))
    }

    /// Path to the entry's multimodal projector GGUF, if one is registered.
    /// Does not check whether the file has actually been fetched yet.
    pub fn mmproj_path(&self, entry: &ModelEntry) -> Option<PathBuf> {
        entry.mmproj_filename.as_ref().map(|f| self.dir.join(f))
    }

    /// True when the model is a VLM whose projector is on disk, i.e. serving it
    /// will actually accept images.
    pub fn vision_ready(&self, entry: &ModelEntry) -> bool {
        entry.mmproj_downloaded
            && self
                .mmproj_path(entry)
                .is_some_and(|p| std::fs::symlink_metadata(&p).is_ok() && p.exists())
    }

    /// The first downloaded model (with its file on disk) in manifest order.
    pub fn find_active_model<'a>(&self, entries: &'a [ModelEntry]) -> Option<&'a ModelEntry> {
        entries
            .iter()
            .find(|e| e.downloaded && self.model_path(e).exists())
    }

    /// Resolve the currently running model name from the server's `/v1/models` response.
    /// Falls back to `find_active_model` if no match is found.
    pub fn resolve_running_model_name(
        &self,
        live_model_ids: &[&str],
        entries: &[ModelEntry],
    ) -> Option<String> {
        for live_id in live_model_ids {
            // Strongest evidence first: a short name can be a substring of
            // another model's id.
            let entry = entries
                .iter()
                .find(|e| e.name == *live_id)
                .or_else(|| {
                    entries
                        .iter()
                        .find(|e| e.filename.contains(live_id) || live_id.ends_with(&e.filename))
                })
                .or_else(|| entries.iter().find(|e| live_id.contains(&e.name)));
            if let Some(entry) = entry {
                return Some(entry.name.clone());
            }
        }
        self.find_active_model(entries).map(|e| e.name.clone())
    }
}

/// RAII guard for the manifest lock; releasing removes the lock file.
/// Stale locks (a killed process) are reclaimed by the retry loop's
/// timeout — a lock older than a few seconds is treated as abandoned by
/// `lock()`'s caller after the wait expires.
pub struct ManifestLock {
    path: PathBuf,
}

impl Drop for ManifestLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub fn find<'a>(entries: &'a [ModelEntry], name: &str) -> Option<&'a ModelEntry> {
    entries.iter().find(|e| e.name == name)
}

/// True for entries registered from a local file rather than a download.
pub fn is_local(entry: &ModelEntry) -> bool {
    entry.local_source.is_some()
}

/// Format bytes into a human-readable string (GB / MB / B).
pub fn format_bytes(b: u64) -> String {
    const GB: u64 = 1_073_741_824;
    const MB: u64 = 1_048_576;
    if b >= GB {
        format!("{:.1} GB", b as f64 / GB as f64)
    } else if b >= MB {
        format!("{:.1} MB", b as f64 / MB as f64)
    } else {
        format!("{b} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn entry(name: &str) -> ModelEntry {
        serde_json::from_value(serde_json::json!({
            "name": name,
            "hf_url": format!("https://huggingface.co/o/r/resolve/main/{name}.gguf"),
            "filename": format!("{name}.gguf"),
            "downloaded": false,
            "size_bytes": null,
        }))
        .unwrap()
    }

    #[test]
    fn save_then_load_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path().join("models"));
        assert!(store.load().unwrap().is_empty());
        store.save(&[entry("a"), entry("b")]).unwrap();
        let names: Vec<String> = store.load().unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["a", "b"]);
        assert!(!dir.path().join("models/manifest.json.tmp").exists());
    }

    #[test]
    fn running_model_matches_by_file_before_name_substring() {
        let store = ModelStore::new("/models");
        let mut short = entry("Qwen3-Embedding");
        short.name = "Qwen3".into();
        let mut renamed = entry("Qwen3-30B");
        renamed.name = "big".into();
        let entries = [short, renamed];
        for id in ["Qwen3-30B.gguf", "/models/Qwen3-30B.gguf", "big"] {
            assert_eq!(
                store.resolve_running_model_name(&[id], &entries).as_deref(),
                Some("big")
            );
        }
    }

    #[test]
    fn bytes_are_human_readable() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(5 * 1_048_576), "5.0 MB");
        assert_eq!(format_bytes(3 * 1_073_741_824 / 2), "1.5 GB");
    }
}
