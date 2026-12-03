use anyhow::{bail, Result};
use std::process::Command;

use crate::{config::Config, instances};

/// `yllama attach [target]` — follow one server's log.
pub fn run(cfg: &Config, target: Option<&str>) -> Result<()> {
    let all = instances::discover(cfg);
    let inst = instances::select(&all, target)?;

    let Some(log_path) = &inst.log else {
        if inst.tracked {
            bail!(
                "'{}' on port {} runs in the foreground — its output is in the \
                 terminal that started it.",
                inst.model,
                inst.port
            );
        }
        bail!(
            "'{}' on port {} (PID {}) wasn't started by yllama, so there is no log \
             to follow. Restart it with `yllama serve {} --port {}`.",
            inst.model,
            inst.port,
            inst.pid,
            inst.model,
            inst.port
        );
    };
    if !log_path.exists() {
        bail!("Log file not found at {}", log_path.display());
    }

    println!(
        "Attaching to '{}' on port {} (PID {}) — Ctrl-C to detach...",
        inst.model, inst.port, inst.pid
    );
    let status = Command::new("tail").arg("-f").arg(log_path).status()?;
    if !status.success() {
        bail!("Failed to attach to log file: {}", log_path.display());
    }
    Ok(())
}
