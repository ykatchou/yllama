//! The CLI's models directory (`~/.yllama/models`), on top of
//! `yllama_core::manifest`. Kept as free functions so call sites stay short.

use anyhow::Result;
use std::path::PathBuf;

pub use yllama_core::manifest::{find, format_bytes, is_local, ModelEntry, ModelStore};

use crate::config::yllama_dir;

pub fn store() -> ModelStore {
    ModelStore::new(models_dir())
}

pub fn models_dir() -> PathBuf {
    yllama_dir().join("models")
}

pub fn load() -> Result<Vec<ModelEntry>> {
    store().load()
}

pub fn save(entries: &[ModelEntry]) -> Result<()> {
    store().save(entries)
}

pub fn model_path(entry: &ModelEntry) -> PathBuf {
    store().model_path(entry)
}

/// Path to the entry's multimodal projector GGUF, if one is registered.
pub fn mmproj_path(entry: &ModelEntry) -> Option<PathBuf> {
    store().mmproj_path(entry)
}

/// Return the active model: first, the user's marked default (if downloaded);
/// otherwise the first downloaded model in manifest order.
#[allow(dead_code)]
pub fn find_active_model(entries: &[ModelEntry]) -> Option<&ModelEntry> {
    store().find_active_model(entries)
}

/// Resolve the currently running model name from the server's `/v1/models` response.
pub fn resolve_running_model_name(
    live_model_ids: &[&str],
    entries: &[ModelEntry],
) -> Option<String> {
    store().resolve_running_model_name(live_model_ids, entries)
}

/// True when the model is a VLM whose projector is on disk.
pub fn vision_ready(entry: &ModelEntry) -> bool {
    store().vision_ready(entry)
}
