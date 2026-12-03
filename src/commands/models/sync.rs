use anyhow::Result;
use dialoguer::{theme::ColorfulTheme, Confirm};
use std::collections::BTreeSet;
use std::path::Path;

use crate::commands::models::{add, download, hf_search};
use crate::gguf;
use crate::manifest;

/// Reconcile the manifest with what the model repos and the models directory
/// actually hold:
///
/// 1. MTP / speculative-decoding detection for models registered before that
///    support existed (offering an MTP-enabled variant, or a bundled drafter).
/// 2. Vision detection — a VLM's `mmproj-*.gguf` projector is what makes
///    `/props` report `modalities: {vision: false}` or `true`, and models
///    registered before this existed have none recorded.
/// 3. Any registered file missing from disk is re-fetched, so a models
///    directory that was pruned by hand heals instead of failing at serve time.
pub async fn run() -> Result<()> {
    let mut entries = manifest::load()?;
    if entries.is_empty() {
        println!("No models registered. Use `yllama models add <hf-url>` to add one.");
        return Ok(());
    }

    let mut mtp_checked = 0usize;
    let mut vision_checked = 0usize;
    // A model can need a download from more than one pass; keep it once.
    let mut needs_download: BTreeSet<String> = BTreeSet::new();

    for i in 0..entries.len() {
        if !entries[i].mtp_checked && !manifest::is_local(&entries[i]) {
            mtp_checked += 1;
            check_mtp(&mut entries, i, &mut needs_download).await?;
            manifest::save(&entries)?;
        }

        if !entries[i].vision_checked {
            vision_checked += 1;
            check_vision(&mut entries, i, &mut needs_download).await?;
            manifest::save(&entries)?;
        }
    }

    // Repair pass: files the manifest claims are present but aren't.
    for entry in &entries {
        if manifest::is_local(entry) {
            continue;
        }
        for (label, path) in missing_files(entry) {
            println!("'{}': {label} is missing from disk ({}).", entry.name, path);
            needs_download.insert(entry.name.clone());
        }
    }

    for name in &needs_download {
        println!("\nFetching files for '{name}'...");
        download::run(name).await?;
    }

    println!();
    if mtp_checked == 0 && vision_checked == 0 && needs_download.is_empty() {
        println!("Everything is in sync — nothing to check or fetch.");
    } else {
        println!(
            "Checked {mtp_checked} model(s) for MTP / speculative decoding and \
             {vision_checked} for vision support; fetched files for {}.",
            needs_download.len()
        );
    }

    Ok(())
}

/// Files an entry has registered that aren't on disk, as `(label, path)`.
fn missing_files(entry: &manifest::ModelEntry) -> Vec<(&'static str, String)> {
    let mut missing = Vec::new();
    let main = manifest::model_path(entry);
    if entry.downloaded && !main.exists() {
        missing.push(("the model file", main.display().to_string()));
    }
    if let Some(draft) = manifest::draft_model_path(entry) {
        if entry.draft_downloaded && !draft.exists() {
            missing.push(("the drafter", draft.display().to_string()));
        }
    }
    if let Some(mmproj) = manifest::mmproj_path(entry) {
        if entry.mmproj_downloaded && !mmproj.exists() {
            missing.push(("the vision projector", mmproj.display().to_string()));
        }
    }
    missing
}

/// Backfill MTP / speculative-decoding detection for one entry. For a model
/// that isn't downloaded yet and has an MTP-enabled variant available, offers
/// to fetch that variant instead of the plain one; for any model with a
/// bundled drafter file, offers to download it alongside the main weights.
async fn check_mtp(
    entries: &mut [manifest::ModelEntry],
    i: usize,
    needs_download: &mut BTreeSet<String>,
) -> Result<()> {
    let name = entries[i].name.clone();
    let hf_url = entries[i].hf_url.clone();
    let filename = entries[i].filename.clone();
    let downloaded = entries[i].downloaded;

    println!("Checking '{name}' for MTP / speculative decoding support...");
    let mut mtp_builtin = gguf::has_builtin_mtp(&hf_url).await.unwrap_or(false);
    let repo_id = hf_search::repo_id_from_hf_url(&hf_url);

    if mtp_builtin {
        println!("  MTP: built-in heads detected.");
    } else if let Some(repo_id) = &repo_id {
        if let Some(variant_url) = hf_search::find_mtp_variant_url(repo_id, &filename)
            .await
            .unwrap_or(None)
        {
            if downloaded {
                println!(
                    "  MTP: an MTP-enabled variant is available for '{name}', but it's \
                     already downloaded. Re-run `yllama models add <mtp-url>` under a new \
                     name to switch."
                );
            } else {
                println!(
                    "  MTP: an MTP-enabled variant of '{name}' is available \
                     (self-speculative decoding, same size)."
                );
                let use_variant = Confirm::with_theme(&ColorfulTheme::default())
                    .with_prompt(format!("Use the MTP-enabled variant for '{name}'?"))
                    .default(true)
                    .interact()?;
                if use_variant {
                    entries[i].hf_url = variant_url;
                    mtp_builtin = true;
                    needs_download.insert(name.clone());
                }
            }
        }
    }

    if !mtp_builtin {
        let draft = match &repo_id {
            Some(repo_id) => hf_search::find_drafter_in_repo(repo_id, &filename)
                .await
                .unwrap_or(None),
            None => None,
        };
        match draft {
            Some((draft_url, draft_filename, spec_type)) => {
                println!("  Speculative decoding: found drafter '{draft_filename}' ({spec_type}).");
                let fetch_it = Confirm::with_theme(&ColorfulTheme::default())
                    .with_prompt(format!("Download the drafter for '{name}'?"))
                    .default(true)
                    .interact()?;
                if fetch_it {
                    entries[i].draft_url = Some(draft_url);
                    entries[i].draft_filename = Some(draft_filename);
                    entries[i].draft_spec_type = Some(spec_type);
                    needs_download.insert(name.clone());
                }
            }
            None => println!("  MTP / speculative decoding: not available."),
        }
    }

    entries[i].mtp_builtin = mtp_builtin;
    entries[i].mtp_checked = true;
    Ok(())
}

/// Backfill vision detection for one entry. A VLM without its projector on
/// disk answers text-only, so unlike the optional MTP extras the projector is
/// fetched without asking — it's what the model needs to do what it claims.
async fn check_vision(
    entries: &mut [manifest::ModelEntry],
    i: usize,
    needs_download: &mut BTreeSet<String>,
) -> Result<()> {
    let name = entries[i].name.clone();
    println!("Checking '{name}' for vision / multimodal support...");

    // Already have a projector sitting in the models dir under this entry?
    if let Some(mmproj) = manifest::mmproj_path(&entries[i]) {
        if mmproj.exists() {
            entries[i].mmproj_downloaded = true;
            entries[i].vision_checked = true;
            println!(
                "  Vision: projector already present at {}.",
                mmproj.display()
            );
            return Ok(());
        }
    }

    match entries[i].local_source.clone() {
        // Registered from disk — the projector, if any, is next to the file
        // the user pointed at.
        Some(source) => match add::sibling_mmproj(Path::new(&source)) {
            Some(mmproj_src) => {
                println!("  Vision: found projector {}", mmproj_src.display());
                match link_local_mmproj(&mmproj_src) {
                    Ok(filename) => {
                        entries[i].mmproj_filename = Some(filename);
                        entries[i].mmproj_downloaded = true;
                    }
                    Err(e) => eprintln!("  Vision: could not link the projector ({e:#})."),
                }
            }
            None => println!("  Vision: text-only (no mmproj-*.gguf next to the file)."),
        },
        None => {
            let repo_id = hf_search::repo_id_from_hf_url(&entries[i].hf_url);
            let mmproj = match &repo_id {
                Some(repo_id) => hf_search::find_mmproj_in_repo(repo_id)
                    .await
                    .unwrap_or(None),
                None => None,
            };
            match mmproj {
                Some((mmproj_url, mmproj_filename)) => {
                    println!(
                        "  Vision: found projector '{mmproj_filename}' — fetching it so \
                         '{name}' can accept images."
                    );
                    entries[i].mmproj_url = Some(mmproj_url);
                    entries[i].mmproj_filename = Some(mmproj_filename);
                    entries[i].mmproj_downloaded = false;
                    needs_download.insert(name.clone());
                }
                None => println!("  Vision: text-only (no mmproj projector in the repo)."),
            }
        }
    }

    entries[i].vision_checked = true;
    Ok(())
}

/// Symlink a projector found beside a locally-registered model into the
/// models directory, mirroring how `models add --link` handles the weights.
fn link_local_mmproj(src: &Path) -> Result<String> {
    let filename = src
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow::anyhow!("Cannot derive a filename from {}", src.display()))?;
    let dest = manifest::models_dir().join(&filename);
    if dest.exists() {
        println!(
            "  Vision: projector already in place at {}.",
            dest.display()
        );
        return Ok(filename);
    }
    std::fs::create_dir_all(manifest::models_dir())?;
    add::link_into_models_dir(src, &dest)?;
    println!("  Linked {} -> {}", dest.display(), src.display());
    Ok(filename)
}
