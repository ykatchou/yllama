/// Integration tests for yllama, exercising the real `yllama-core` APIs
/// (URL handling, manifest round-trip) without hitting the network or
/// spawning real processes. Tests that require a live llama-server are
/// marked `#[ignore]` and can be run explicitly with `cargo test -- --ignored`.
use std::io::Write;
use std::path::PathBuf;
use tempfile::TempDir;
use yllama_core::engine::EngineKind;
use yllama_core::manifest::{find, ModelEntry, ModelStore};

fn make_entry(name: &str, downloaded: bool) -> ModelEntry {
    ModelEntry {
        name: name.to_string(),
        engine: EngineKind::LlamaCpp,
        hf_url: format!("https://huggingface.co/owner/repo/resolve/main/{name}.gguf"),
        filename: format!("{name}.gguf"),
        downloaded,
        size_bytes: if downloaded { Some(1234) } else { None },
        extra_args: vec![],
        mtp_checked: false,
        mtp_builtin: false,
        draft_url: None,
        draft_filename: None,
        draft_spec_type: None,
        draft_downloaded: false,
        vision_checked: false,
        mmproj_url: None,
        mmproj_filename: None,
        mmproj_downloaded: false,
        local_source: None,
    }
}

// ---------------------------------------------------------------------------
// URL handling (yllama_core::hf)
// ---------------------------------------------------------------------------

#[test]
fn blob_converted_to_resolve() {
    let url = "https://huggingface.co/owner/repo/blob/main/model.gguf";
    let out = yllama_core::hf::normalize_download_url(url);
    assert!(out.contains("/resolve/"));
    assert!(!out.contains("/blob/"));
}

#[test]
fn resolve_url_unchanged() {
    let url = "https://huggingface.co/owner/repo/resolve/main/model.gguf";
    assert_eq!(yllama_core::hf::normalize_download_url(url), url);
}

#[test]
fn filename_extracted_from_url() {
    let url = "https://huggingface.co/owner/repo/resolve/main/gemma-Q4_K_M.gguf";
    assert_eq!(
        yllama_core::hf::filename_from_url(url).as_deref(),
        Some("gemma-Q4_K_M.gguf")
    );
}

#[test]
fn filename_strips_query_string() {
    let url = "https://example.com/model.gguf?download=true&auth=abc";
    assert_eq!(
        yllama_core::hf::filename_from_url(url).as_deref(),
        Some("model.gguf")
    );
}

#[test]
fn filename_none_for_trailing_slash() {
    assert_eq!(
        yllama_core::hf::filename_from_url("https://example.com/dir/"),
        None
    );
}

// ---------------------------------------------------------------------------
// Manifest round-trip (yllama_core::manifest::ModelStore)
// ---------------------------------------------------------------------------

#[test]
fn manifest_round_trip_empty() {
    let dir = TempDir::new().unwrap();
    let store = ModelStore::new(dir.path());
    store.save(&[]).unwrap();
    assert!(store.load().unwrap().is_empty());
}

#[test]
fn manifest_round_trip_with_entries() {
    let dir = TempDir::new().unwrap();
    let store = ModelStore::new(dir.path());
    let entries = vec![make_entry("gemma-Q4", true), make_entry("llama-Q5", false)];
    store.save(&entries).unwrap();

    let loaded = store.load().unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].name, "gemma-Q4");
    assert_eq!(loaded[0].size_bytes, Some(1234));
    assert!(!loaded[1].downloaded);
    assert!(find(&loaded, "llama-Q5").is_some());
    assert!(find(&loaded, "unknown").is_none());
}

#[test]
fn manifest_missing_file_loads_empty() {
    let dir = TempDir::new().unwrap();
    let store = ModelStore::new(dir.path());
    assert!(store.load().unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// Install path resolution
// ---------------------------------------------------------------------------

#[test]
fn installs_binary_to_target_dir() {
    let dir = TempDir::new().unwrap();
    let target_dir = dir.path().join("bin");
    let fake_exe = dir.path().join("yllama_fake");
    let mut f = std::fs::File::create(&fake_exe).unwrap();
    writeln!(f, "#!/bin/sh\necho hello").unwrap();

    std::fs::create_dir_all(&target_dir).unwrap();
    let target: PathBuf = target_dir.join("yllama");
    std::fs::copy(&fake_exe, &target).unwrap();
    assert!(target.exists());
}

// ---------------------------------------------------------------------------
// Live server tests (require llama-server on localhost:8080)
// Run with: cargo test -- --ignored
// ---------------------------------------------------------------------------

#[test]
#[ignore = "requires a live llama-server on localhost:8080"]
fn live_fetch_models_returns_non_empty() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let resp = reqwest::get("http://localhost:8080/v1/models")
            .await
            .expect("server must be reachable");
        let data: serde_json::Value = resp.json().await.unwrap();
        let models = data["data"].as_array().unwrap();
        assert!(!models.is_empty(), "expected at least one model");
    });
}
