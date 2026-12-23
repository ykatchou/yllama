use anyhow::Result;
use yllama_core::registry;

use crate::{instances, manifest};

pub fn run(old: &str, new: &str) -> Result<()> {
    registry::rename(&manifest::store()?, old, new)?;
    println!("Renamed '{old}' to '{new}'.");
    // Servers already running keep answering to `status` / `stop` / `attach`
    // under the model's current name.
    for port in instances::rename_model(old, new)? {
        println!("Updated the running server on port {port}.");
    }
    Ok(())
}
