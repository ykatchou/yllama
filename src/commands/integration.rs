//! Shared plumbing for the agent integrations (vibe, claude, pi, hermes):
//! check the binary, ensure a server, sync configs, then exec.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::{config::Config, deps, server};

/// The folder to launch in, the agent binary's presence, a running server,
/// and synced configs. `label` names the agent in the "binary not found"
/// message (e.g. "Claude Code").
pub async fn prepare(
    cfg: &Config,
    bin: &str,
    label: &str,
    folder: Option<PathBuf>,
) -> Result<(PathBuf, server::Running)> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));
    deps::check_binary(bin).with_context(|| format!("{label} binary not found on PATH"))?;
    let running = server::ensure_running(cfg).await?;
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;
    Ok((folder, running))
}

/// Exec `bin` in `folder` with `extra_args`, after `configure` adds the
/// agent-specific args and env vars. Never returns on success.
pub fn exec(
    bin: &str,
    folder: &Path,
    extra_args: &[String],
    configure: impl FnOnce(&mut std::process::Command),
) -> Result<()> {
    use std::os::unix::process::CommandExt;
    let mut cmd = std::process::Command::new(bin);
    cmd.current_dir(folder).args(extra_args);
    configure(&mut cmd);
    let err = cmd.exec();
    anyhow::bail!("Failed to exec {bin}: {err}");
}
