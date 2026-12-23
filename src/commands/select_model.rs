use anyhow::{bail, Result};
use dialoguer::{theme::ColorfulTheme, Select};
use std::io::IsTerminal;

use crate::manifest::{self, ModelEntry};

/// Pick a downloaded model:
/// - 0 downloaded → error
/// - 1 downloaded → returns it silently
/// - 2+ downloaded → interactive TUI picker
/// - Non-TTY + 2+ models → warns and picks the first downloaded
pub fn select_model(entries: &[ModelEntry]) -> Result<ModelEntry> {
    let downloaded: Vec<&ModelEntry> = entries
        .iter()
        .filter(|e| e.downloaded && manifest::model_path(e).is_ok_and(|p| p.exists()))
        .collect();

    match downloaded.len() {
        0 => bail!(
            "No downloaded models found. \
             Run `yllama models add <url>` then `yllama models download <name>` to add one."
        ),
        1 => Ok(downloaded[0].clone()),
        _ => {
            let is_tty = std::io::stdout().is_terminal();

            let items: Vec<String> = downloaded
                .iter()
                .map(|e| {
                    let size = manifest::format_bytes(e.size_bytes.unwrap_or(0));
                    format!("{}  [{size}]", e.name)
                })
                .collect();

            let selection = if is_tty {
                Select::with_theme(&ColorfulTheme::default())
                    .with_prompt("Select a model")
                    .items(&items)
                    .default(0)
                    .interact()?
            } else {
                eprintln!(
                    "Warning: terminal is not interactive. \
                     Using the first downloaded model: '{}'",
                    downloaded[0].name
                );
                0
            };

            Ok(downloaded[selection].clone())
        }
    }
}
