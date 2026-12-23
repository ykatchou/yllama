//! The CLI's models directory (`~/.yllama/models`), on top of
//! `yllama_core::manifest`. Kept as free functions so call sites stay short.

use anyhow::Result;
use std::path::PathBuf;

pub use yllama_core::manifest::{find, format_bytes, is_local, ModelEntry, ModelStore};

use crate::config::yllama_dir;

pub fn store() -> Result<ModelStore> {
    Ok(ModelStore::new(models_dir()?))
}

pub fn models_dir() -> Result<PathBuf> {
    Ok(yllama_dir()?.join("models"))
}

pub fn load() -> Result<Vec<ModelEntry>> {
    store()?.load()
}

pub fn save(entries: &[ModelEntry]) -> Result<()> {
    store()?.save(entries)
}

pub fn model_path(entry: &ModelEntry) -> Result<PathBuf> {
    Ok(store()?.model_path(entry))
}

/// Path to the entry's multimodal projector GGUF, if one is registered.
pub fn mmproj_path(entry: &ModelEntry) -> Option<PathBuf> {
    store().ok()?.mmproj_path(entry)
}

/// Resolve the currently running model name from the server's `/v1/models` response.
pub fn resolve_running_model_name(
    live_model_ids: &[&str],
    entries: &[ModelEntry],
) -> Option<String> {
    store()
        .ok()?
        .resolve_running_model_name(live_model_ids, entries)
}

/// True when the model is a VLM whose projector is on disk.
pub fn vision_ready(entry: &ModelEntry) -> bool {
    store().is_ok_and(|s| s.vision_ready(entry))
}
