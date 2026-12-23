use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use yllama_core::download::{self, DownloadEvent, DownloadOutcome, FileKind};

use crate::manifest;

/// Download a registered model (and its drafter / projector) with progress bars.
pub async fn run(name: &str) -> Result<()> {
    let mut bar: Option<ProgressBar> = None;
    let mut on_event = |ev: &DownloadEvent| {
        match ev {
            DownloadEvent::AlreadyPresent { kind, label, .. } => {
                if *kind == FileKind::Model {
                    println!(
                        "Model '{label}' is already downloaded at {}",
                        manifest::models_dir()
                            .map(|d| d.display().to_string())
                            .unwrap_or_default()
                    );
                }
            }
            DownloadEvent::Started {
                kind,
                label,
                url,
                resumed_from,
                total,
            } => {
                match kind {
                    FileKind::Model => {}
                    FileKind::Drafter => println!("\nDownloading drafter '{label}'..."),
                    FileKind::Projector => println!("\nDownloading vision projector '{label}'..."),
                }
                if *resumed_from > 0 {
                    let remaining = total
                        .map(|t| {
                            format!(
                                ", {} remaining",
                                manifest::format_bytes(t.saturating_sub(*resumed_from))
                            )
                        })
                        .unwrap_or_default();
                    println!(
                        "Resuming '{label}' — {} already downloaded{remaining}",
                        manifest::format_bytes(*resumed_from)
                    );
                }
                println!("Downloading '{label}' from {url}");
                bar = Some(new_bar(label, *resumed_from, *total));
            }
            DownloadEvent::Progress { downloaded, .. } => {
                if let Some(pb) = &bar {
                    pb.set_position(*downloaded);
                }
            }
            DownloadEvent::Finished { label, size, .. } => {
                if let Some(pb) = bar.take() {
                    pb.finish_with_message(format!(
                        "Saved {label} ({:.1} GB)",
                        *size as f64 / 1_073_741_824.0
                    ));
                }
            }
        }
        true
    };

    match download::download_model(&manifest::store()?, name, &mut on_event).await? {
        DownloadOutcome::LocalFile { source } => println!(
            "Model '{name}' was registered from a local file ({source}) — nothing to download."
        ),
        DownloadOutcome::Ready => {}
    }
    Ok(())
}

fn new_bar(label: &str, start: u64, total: Option<u64>) -> ProgressBar {
    let pb = match total {
        Some(total) => {
            let pb = ProgressBar::new(total);
            pb.set_style(
                ProgressStyle::default_bar()
                    .template(
                        "{msg}\n[{bar:50.cyan/blue}] {bytes}/{total_bytes} \
                         ({bytes_per_sec}, eta {eta})",
                    )
                    .unwrap()
                    .progress_chars("=> "),
            );
            pb
        }
        None => {
            let pb = ProgressBar::new_spinner();
            pb.set_style(
                ProgressStyle::default_spinner()
                    .template("{spinner} {msg}  {bytes} downloaded")
                    .unwrap(),
            );
            pb
        }
    };
    pb.set_position(start);
    pb.reset_eta();
    pb.set_message(format!("Downloading {label}"));
    pb
}
