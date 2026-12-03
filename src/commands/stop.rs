use anyhow::{bail, Result};

use crate::{config::Config, instances, llamacpp};

/// `yllama stop [target] [--all]`.
pub fn run(cfg: &Config, target: Option<&str>, all: bool) -> Result<()> {
    let running = instances::discover(cfg);
    if all {
        if running.is_empty() {
            println!("No llama-server running.");
            return Ok(());
        }
        let mut failed = 0;
        for inst in &running {
            if let Err(e) = llamacpp::stop_instance(inst) {
                eprintln!("{e:#}");
                failed += 1;
            }
        }
        if failed > 0 {
            bail!("{failed} of {} servers could not be stopped", running.len());
        }
        return Ok(());
    }
    llamacpp::stop_instance(instances::select(&running, target)?)
}
