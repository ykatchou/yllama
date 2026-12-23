use anyhow::Result;
use yllama_core::registry;

use crate::manifest;

pub fn run(name: &str) -> Result<()> {
    let report = registry::delete(&manifest::store()?, name)?;
    if report.removed.is_empty() {
        println!("No file on disk (already removed or never downloaded).");
    }
    for path in &report.removed {
        println!("Deleted {}", path.display());
    }
    if let Some(source) = &report.local_source {
        println!("Left the original file untouched: {source}");
    }
    if let Some(path) = &report.kept_shared_projector {
        println!(
            "Kept {} — another registered model uses the same projector.",
            path.display()
        );
    }
    println!("Removed '{name}' from manifest.");
    Ok(())
}
