//! The llama-server command line for a registered model: per-model flags,
//! reasoning, speculative decoding and vision, merged the same way by every
//! front-end. Spawning and supervising the process stays front-end specific.

use std::path::PathBuf;

use crate::manifest::{ModelEntry, ModelStore};

/// Something worth telling the user about the flags that were added.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeNote {
    /// Built-in MTP heads: `--spec-type draft-mtp` added.
    MtpBuiltin,
    /// Separate drafter: `--model-draft <path> --spec-type <spec_type>` added.
    Drafter { path: PathBuf, spec_type: String },
    /// Vision projector: `--mmproj <path>` added.
    Vision { path: PathBuf },
    /// A projector is registered but not on disk: serving text-only.
    VisionMissing { path: PathBuf },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeArgs {
    /// Flags to append after `-m <model>` (host/port/threads are up to the caller).
    pub args: Vec<String>,
    pub notes: Vec<ServeNote>,
}

/// Merge the model's own `extra_args`, the reasoning switch and the caller's
/// flags (which win, coming last), then enable speculative decoding and vision
/// when the files for them are on disk and the caller didn't configure them.
pub fn server_args(
    store: &ModelStore,
    entry: &ModelEntry,
    reasoning: bool,
    extra: &[String],
) -> ServeArgs {
    server_args_with(store, entry, Some(reasoning), extra)
}

/// [`server_args`], with `None` leaving reasoning to llama-server's default
/// (no `--reasoning` flag at all).
pub fn server_args_with(
    store: &ModelStore,
    entry: &ModelEntry,
    reasoning: Option<bool>,
    extra: &[String],
) -> ServeArgs {
    let reasoning_flag = reasoning
        .map(|on| ["--reasoning", if on { "on" } else { "off" }])
        .into_iter()
        .flatten();
    let mut args: Vec<String> = entry
        .extra_args
        .iter()
        .map(String::as_str)
        .chain(reasoning_flag)
        .chain(extra.iter().map(String::as_str))
        .map(str::to_string)
        .collect();
    let mut notes = Vec::new();

    if !args.iter().any(|a| a == "--spec-type") {
        if entry.mtp_builtin {
            notes.push(ServeNote::MtpBuiltin);
            args.extend(["--spec-type".to_string(), "draft-mtp".to_string()]);
        } else if entry.draft_downloaded {
            if let (Some(path), Some(spec_type)) =
                (store.draft_model_path(entry), &entry.draft_spec_type)
            {
                if path.exists() {
                    args.extend([
                        "--model-draft".to_string(),
                        path.to_string_lossy().into_owned(),
                        "--spec-type".to_string(),
                        spec_type.clone(),
                    ]);
                    notes.push(ServeNote::Drafter {
                        path,
                        spec_type: spec_type.clone(),
                    });
                }
            }
        }
    }

    // llama-server only auto-fetches a projector for `-hf` downloads; served
    // from a local `-m` path it needs `--mmproj` spelled out, or the weights
    // load text-only and `/props` reports `modalities: {vision: false}`.
    let user_set_mmproj = args.iter().any(|a| {
        matches!(
            a.as_str(),
            "--mmproj" | "-mm" | "--mmproj-url" | "-mmu" | "--no-mmproj"
        )
    });
    if !user_set_mmproj {
        if let Some(path) = store.mmproj_path(entry) {
            if store.vision_ready(entry) {
                args.extend(["--mmproj".to_string(), path.to_string_lossy().into_owned()]);
                notes.push(ServeNote::Vision { path });
            } else {
                notes.push(ServeNote::VisionMissing { path });
            }
        }
    }

    ServeArgs { args, notes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> ModelEntry {
        serde_json::from_value(serde_json::json!({
            "name": "m", "hf_url": "", "filename": "m.gguf",
            "downloaded": true, "size_bytes": 1,
            "extra_args": ["-c", "8192"],
        }))
        .unwrap()
    }

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn model_flags_then_reasoning_then_caller_flags() {
        let store = ModelStore::new("/models");
        let out = server_args(&store, &entry(), false, &strs(&["-c", "4096"]));
        assert_eq!(
            out.args,
            strs(&["-c", "8192", "--reasoning", "off", "-c", "4096"])
        );
        assert!(out.notes.is_empty());
    }

    #[test]
    fn builtin_mtp_unless_caller_picked_a_spec_type() {
        let store = ModelStore::new("/models");
        let mut e = entry();
        e.mtp_builtin = true;
        let out = server_args(&store, &e, true, &[]);
        assert!(out.args.ends_with(&strs(&["--spec-type", "draft-mtp"])));
        assert_eq!(out.notes, [ServeNote::MtpBuiltin]);

        let out = server_args(&store, &e, true, &strs(&["--spec-type", "none"]));
        assert_eq!(out.args.iter().filter(|a| *a == "--spec-type").count(), 1);
    }

    #[test]
    fn projector_added_only_when_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let store = ModelStore::new(dir.path());
        let mut e = entry();
        e.mmproj_filename = Some("mmproj.gguf".into());
        e.mmproj_downloaded = true;

        let out = server_args(&store, &e, true, &[]);
        assert!(matches!(out.notes[..], [ServeNote::VisionMissing { .. }]));
        assert!(!out.args.contains(&"--mmproj".to_string()));

        std::fs::write(dir.path().join("mmproj.gguf"), b"GGUF").unwrap();
        let out = server_args(&store, &e, true, &[]);
        assert!(out.args.contains(&"--mmproj".to_string()));
    }
}
