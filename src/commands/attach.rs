use anyhow::{bail, Result};

use crate::{config::Config, llamacpp};
use std::process::Command;

pub fn run(cfg: &Config) -> Result<()> {
    let Some((pid, source)) = llamacpp::resolve_pid(cfg) else {
        bail!(
            "No running llama-server found (no PID file, and nothing listening on {}:{}).\n\
             Start one with `yllama serve`.",
            cfg.host,
            cfg.port
        );
    };

    println!("Attaching to llama-server (PID {pid})...");
    let log_path = llamacpp::log_path();

    if !log_path.exists() {
        bail!(
            "Log file not found at {}\n\
             The server may not have started yet. Run `yllama attach` after `yllama serve`.",
            log_path.display()
        );
    }
    if let llamacpp::PidSource::Port(port) = source {
        // Found by port, so this server wasn't started by this yllama install
        // (or its PID file is gone) — the log we're about to tail may be from
        // an entirely different run.
        eprintln!(
            "Note: no PID file — this is whatever is listening on port {port}. \
             {} may belong to an earlier server.",
            log_path.display()
        );
    }

    let status = Command::new("tail")
        .arg("-f")
        .arg(&log_path)
        .status()?;

    if !status.success() {
        bail!("Failed to attach to log file: {}", log_path.display());
    }

    Ok(())
}
