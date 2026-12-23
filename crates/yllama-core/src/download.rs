//! Resumable downloads of a model and its companion files (drafter,
//! vision projector), reporting progress through a callback so each
//! front-end renders it its own way (progress bar, notification, ...).

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use std::path::Path;
use tokio::io::AsyncWriteExt;

use crate::engine::ModelLayout;
use crate::manifest::{self, ModelStore};

/// Which file of a model is being fetched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Model,
    Drafter,
    Projector,
}

#[derive(Debug, Clone)]
pub enum DownloadEvent {
    /// The file is already complete on disk; nothing to fetch.
    AlreadyPresent {
        kind: FileKind,
        label: String,
        size: u64,
    },
    /// The transfer started. `resumed_from` > 0 when continuing a partial file.
    Started {
        kind: FileKind,
        label: String,
        url: String,
        resumed_from: u64,
        /// Total size when the server reports it.
        total: Option<u64>,
    },
    Progress {
        kind: FileKind,
        downloaded: u64,
        total: Option<u64>,
    },
    Finished {
        kind: FileKind,
        label: String,
        size: u64,
    },
}

/// Returned (wrapped in `anyhow::Error`) when the progress callback asks to stop.
/// The partial file is kept so the next attempt resumes.
#[derive(Debug)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("download cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// What [`download_model`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadOutcome {
    /// Registered from a local file: there is nothing to download.
    LocalFile { source: String },
    /// Every file the entry needs is on disk.
    Ready,
}

/// Progress callback: return `false` to cancel the download.
pub type OnEvent<'a> = dyn FnMut(&DownloadEvent) -> bool + Send + 'a;

/// Download every file `name` needs (weights, drafter, projector), skipping the
/// ones already on disk, and record them as downloaded in the manifest.
pub async fn download_model(
    store: &ModelStore,
    name: &str,
    on_event: &mut OnEvent<'_>,
) -> Result<DownloadOutcome> {
    let entries = store.load()?;
    let entry = manifest::find(&entries, name)
        .ok_or_else(|| {
            anyhow::anyhow!("Model '{name}' not found. Run `yllama models add <url>` first.")
        })?
        .clone();

    if let Some(source) = &entry.local_source {
        return Ok(DownloadOutcome::LocalFile {
            source: source.clone(),
        });
    }

    let dest = store.model_path(&entry);
    if entry.engine.engine().layout() == ModelLayout::Directory {
        download_directory(store, &entry, &dest, on_event).await?;
        return Ok(DownloadOutcome::Ready);
    }
    if entry.downloaded && dest.exists() {
        let size = tokio::fs::metadata(&dest).await?.len();
        on_event(&DownloadEvent::AlreadyPresent {
            kind: FileKind::Model,
            label: entry.name.clone(),
            size,
        });
    } else {
        let size =
            download_with_resume(&entry.hf_url, &dest, FileKind::Model, &entry.name, on_event)
                .await?;
        update(store, name, |e| {
            e.downloaded = true;
            e.size_bytes = Some(size);
        })?;
    }

    if let (Some(url), Some(filename)) = (&entry.draft_url, &entry.draft_filename) {
        let path = store.dir().join(filename);
        // Re-fetch when the flag says downloaded but the file is gone, so a
        // half-cleaned models dir heals itself instead of failing at serve time.
        if !entry.draft_downloaded || !path.exists() {
            download_with_resume(url, &path, FileKind::Drafter, filename, on_event).await?;
            update(store, name, |e| e.draft_downloaded = true)?;
        }
    }

    if let (Some(url), Some(filename)) = (&entry.mmproj_url, &entry.mmproj_filename) {
        let path = store.dir().join(filename);
        if !entry.mmproj_downloaded || !path.exists() {
            download_with_resume(url, &path, FileKind::Projector, filename, on_event).await?;
            update(store, name, |e| e.mmproj_downloaded = true)?;
        }
    }

    Ok(DownloadOutcome::Ready)
}

/// Fetch every file of a directory model's Hugging Face repo into `dest`,
/// skipping the ones already there, so an interrupted download resumes.
async fn download_directory(
    store: &ModelStore,
    entry: &manifest::ModelEntry,
    dest: &Path,
    on_event: &mut OnEvent<'_>,
) -> Result<()> {
    let repo_id = crate::hf::hf_repo_model_id(&entry.hf_url)
        .with_context(|| format!("'{}' is not a Hugging Face repo URL", entry.hf_url))?;
    let info = crate::hf::repo_info(&repo_id)
        .await?
        .with_context(|| format!("Hugging Face repo '{repo_id}' not found"))?;
    let files = info.model_files();
    if files.is_empty() {
        bail!("Hugging Face repo '{repo_id}' has no files to download");
    }

    let mut fetched = false;
    for file in files {
        let path = dest.join(&file.path);
        if path.exists() {
            continue;
        }
        let url = crate::hf::resolve_url(&repo_id, &file.path);
        download_with_resume(&url, &path, FileKind::Model, &file.path, on_event).await?;
        fetched = true;
    }
    let size = crate::registry::disk_size(dest);
    if !fetched {
        on_event(&DownloadEvent::AlreadyPresent {
            kind: FileKind::Model,
            label: entry.name.clone(),
            size,
        });
    }
    update(store, &entry.name, |e| {
        e.downloaded = true;
        e.size_bytes = Some(size);
    })
}

/// Re-read the manifest before writing, so a concurrent change to another
/// entry (e.g. a second download finishing) isn't overwritten.
fn update(store: &ModelStore, name: &str, f: impl Fn(&mut manifest::ModelEntry)) -> Result<()> {
    let _lock = store.lock()?;
    let mut entries = store.load()?;
    for e in entries.iter_mut().filter(|e| e.name == name) {
        f(e);
    }
    store.save(&entries)
}

/// The byte offset a `Content-Range: bytes <start>-<end>/<total>` header
/// starts at, if it parses.
fn parse_content_range_start(value: &str) -> Option<u64> {
    let rest = value.strip_prefix("bytes ")?;
    rest.split_once('-')?.0.parse().ok()
}

/// Path of the partial download for `dest`.
pub fn partial_path(dest: &Path) -> std::path::PathBuf {
    dest.with_extension("gguf.tmp")
}

/// Download `url` to `dest`, resuming from a `.gguf.tmp` sibling file if one
/// exists from an interrupted previous attempt. Returns the final size.
pub async fn download_with_resume(
    url: &str,
    dest: &Path,
    kind: FileKind,
    label: &str,
    on_event: &mut OnEvent<'_>,
) -> Result<u64> {
    if dest.exists() {
        let size = tokio::fs::metadata(dest).await?.len();
        on_event(&DownloadEvent::AlreadyPresent {
            kind,
            label: label.to_string(),
            size,
        });
        return Ok(size);
    }

    let tmp_path = partial_path(dest);
    let resume_offset = match tokio::fs::metadata(&tmp_path).await {
        Ok(m) => m.len(),
        Err(_) => 0,
    };

    let client = reqwest::Client::builder()
        .user_agent("yllama/0.1")
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()?;

    // Fetch, validating a 206's Content-Range against the resume offset.
    // A mismatched start means the partial file is untrustworthy: discard
    // it and fetch the whole file again.
    let mut resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("GET {url}"))?;
    if resume_offset > 0 && resp.status().as_u16() == 206 {
        match resp
            .headers()
            .get("Content-Range")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_content_range_start)
        {
            Some(start) if start == resume_offset => {}
            _ => {
                tokio::fs::remove_file(&tmp_path).await.ok();
                resp = client
                    .get(url)
                    .send()
                    .await
                    .with_context(|| format!("GET {url} (restart)"))?;
            }
        }
    }
    if !resp.status().is_success() && resp.status().as_u16() != 206 {
        bail!("Download failed: HTTP {}", resp.status());
    }

    // A 200 to a ranged request means the server ignored the range: start over.
    let resuming = resume_offset > 0 && resp.status().as_u16() == 206;
    let start = if resuming { resume_offset } else { 0 };
    let total = resp.content_length().map(|len| len + start);

    on_event(&DownloadEvent::Started {
        kind,
        label: label.to_string(),
        url: url.to_string(),
        resumed_from: start,
        total,
    });

    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut file = if resuming {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&tmp_path)
            .await
            .with_context(|| format!("opening {}", tmp_path.display()))?
    } else {
        tokio::fs::File::create(&tmp_path)
            .await
            .with_context(|| format!("creating {}", tmp_path.display()))?
    };

    let mut downloaded = start;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("reading response chunk")?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;
        let keep_going = on_event(&DownloadEvent::Progress {
            kind,
            downloaded,
            total,
        });
        if !keep_going {
            file.flush().await?;
            return Err(Cancelled.into());
        }
    }
    file.flush().await?;
    drop(file);

    // A short body must not be promoted to a "complete" file: keep the
    // partial and let the next attempt resume from it.
    if let Some(total) = total {
        if downloaded != total {
            bail!(
                "Download of {url} incomplete ({downloaded} of {total} bytes); \
                 the partial file is kept for resume"
            );
        }
    }
    tokio::fs::rename(&tmp_path, dest).await?;
    let size = tokio::fs::metadata(dest).await?.len();
    on_event(&DownloadEvent::Finished {
        kind,
        label: label.to_string(),
        size,
    });
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    const BODY: &[u8] = b"0123456789abcdefghij"; // 20 bytes

    /// One-shot HTTP server: reads one request, replies per `mode`, then
    /// exits. Modes: "range" honors Range; "wrong-start" answers 206 from
    /// 0; "ignore" answers 200 with the whole body; "short" truncates.
    fn serve_once(mode: String) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap();
            let request = String::from_utf8_lossy(&buf[..n]);
            let range = request
                .lines()
                .find(|l| l.to_lowercase().starts_with("range:"))
                .and_then(|l| l.split_once(':').map(|(_, v)| v.trim().to_string()));
            let (status, body): (&str, Vec<u8>) = match mode.as_str() {
                "range" => match range.as_deref() {
                    Some(r) if r.starts_with("bytes=") => {
                        let start: usize = r[6..].split('-').next().unwrap().parse().unwrap();
                        ("206 Partial Content", BODY[start..].to_vec())
                    }
                    _ => ("200 OK", BODY.to_vec()),
                },
                "wrong-start" => ("206 Partial Content", BODY.to_vec()),
                "ignore" => ("200 OK", BODY.to_vec()),
                "short" => ("200 OK", BODY[..10].to_vec()),
                _ => unreachable!(),
            };
            let header = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(header.as_bytes()).unwrap();
            stream.write_all(&body).unwrap();
        });
        port
    }

    fn events() -> impl FnMut(&DownloadEvent) -> bool {
        |_| true
    }

    #[tokio::test]
    async fn fresh_download_writes_the_body() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let port = serve_once("range".into());
        let mut on_event = events();
        let size = download_with_resume(
            &format!("http://127.0.0.1:{port}/m"),
            &dest,
            FileKind::Model,
            "m",
            &mut on_event,
        )
        .await
        .unwrap();
        assert_eq!(size, BODY.len() as u64);
        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
    }

    #[tokio::test]
    async fn resume_appends_from_the_partial() {
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        std::fs::write(partial_path(&dest), &BODY[..10]).unwrap();
        let port = serve_once("range".into());
        let mut on_event = events();
        let size = download_with_resume(
            &format!("http://127.0.0.1:{port}/m"),
            &dest,
            FileKind::Model,
            "m",
            &mut on_event,
        )
        .await
        .unwrap();
        assert_eq!(size, BODY.len() as u64);
        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
    }

    #[tokio::test]
    async fn mismatched_content_range_restarts_from_zero() {
        // First request gets a bogus 206; the restart must fetch the whole
        // body. serve_once answers one request, so serve a second listener
        // for the restart via two sequential accepts on one listener.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for (i, res) in listener.incoming().enumerate().take(2) {
                let mut stream = res.unwrap();
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap();
                let _ = n;
                let (status, body) = if i == 0 {
                    ("206 Partial Content", BODY.to_vec())
                } else {
                    ("200 OK", BODY.to_vec())
                };
                let header = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream.write_all(header.as_bytes()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        std::fs::write(partial_path(&dest), &BODY[..10]).unwrap();
        let mut on_event = events();
        let size = download_with_resume(
            &format!("http://127.0.0.1:{port}/m"),
            &dest,
            FileKind::Model,
            "m",
            &mut on_event,
        )
        .await
        .unwrap();
        assert_eq!(size, BODY.len() as u64);
        assert_eq!(std::fs::read(&dest).unwrap(), BODY);
    }

    #[tokio::test]
    async fn truncated_body_keeps_the_partial_and_errors() {
        // Server declares 20 bytes but sends 10 and closes: the transfer
        // must fail without promoting the partial to a complete file.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf).unwrap();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\nConnection: close\r\n\r\n")
                .unwrap();
            stream.write_all(&BODY[..10]).unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let mut on_event = events();
        let result = download_with_resume(
            &format!("http://127.0.0.1:{port}/m"),
            &dest,
            FileKind::Model,
            "m",
            &mut on_event,
        )
        .await;
        assert!(result.is_err());
        assert!(!dest.exists());
        assert_eq!(std::fs::read(partial_path(&dest)).unwrap().len(), 10);
    }
}
