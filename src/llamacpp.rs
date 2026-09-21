use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::config::{yllama_dir, Config};
use crate::deps;

/// Inspect llama-server's log output for known failure patterns and return
/// an actionable hint the user can act on immediately.
pub fn diagnose_error(log: &str) -> Option<String> {
    // An *empty* architecture means the GGUF has no metadata block at all —
    // typically a ComfyUI/stable-diffusion export. No llama.cpp build can load
    // it, so the "upgrade" advice below would send the user in circles.
    if log.contains("unknown model architecture: ''") {
        return Some(
            "That GGUF carries no architecture metadata, so llama-server can't identify\nit as a model. Quants exported for ComfyUI / stable-diffusion.cpp look like this\n(image-generation models): tensors kept, metadata dropped.\n\nUpgrading llama.cpp will not help — it has no code path for these. Run it with\nstable-diffusion.cpp or ComfyUI, and `yllama models delete <name>` to drop it\nfrom the cache."
                .to_string(),
        );
    }

    if log.contains("unknown model architecture") {
        let upgrade_cmd = if cfg!(target_os = "macos") {
            "brew upgrade llama.cpp"
        } else if cfg!(target_os = "linux") {
            "sudo apt update && sudo apt install --only-upgrade llama.cpp  # or: sudo dnf upgrade llama.cpp"
        } else {
            "rebuild/reinstall llama.cpp from https://github.com/ggerganov/llama.cpp"
        };
        Some(format!(
            "That GGUF's architecture isn't recognized by your installed llama-server.\n  \
             This usually means llama.cpp is out of date — try:\n\n  \
             {upgrade_cmd}\n\n  \
             ...then run this command again."
        ))
    } else {
        None
    }
}

pub fn pid_path() -> PathBuf {
    yllama_dir().join("llamacpp.pid")
}

pub fn log_path() -> PathBuf {
    yllama_dir().join("llamacpp.log")
}

pub async fn is_running(cfg: &Config) -> bool {
    let url = format!("http://{}:{}/health", cfg.host, cfg.port);
    reqwest::get(&url)
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

pub fn read_pid() -> Option<u32> {
    std::fs::read_to_string(pid_path())
        .ok()
        .and_then(|s| s.trim().parse().ok())
}

/// Is this PID a live process we're allowed to signal?
pub fn pid_alive(pid: u32) -> bool {
    // PID 0 means "my whole process group" to kill(2) — a corrupt PID file
    // must never let us signal ourselves.
    if pid == 0 {
        return false;
    }
    // kill(pid, 0) — no signal sent, just the existence/permission check.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

/// Ask the OS which process is listening on `port`. Covers the servers we
/// lost track of: PID file deleted, `~/.yllama` wiped, a server started by
/// hand, or a foreground `yllama start` killed without its Ctrl-C handler
/// running.
pub fn find_pid_by_port(port: u16) -> Option<u32> {
    let out = std::process::Command::new("lsof")
        .args(["-ti", &format!("tcp:{port}"), "-sTCP:LISTEN"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.trim().parse().ok())
}

/// Where a resolved PID came from — the caller words its output differently
/// for a server it didn't start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PidSource {
    PidFile,
    Port(u16),
}

/// Find the running llama-server: the PID file when it still points at a live
/// process, otherwise whatever is listening on the configured port. A stale
/// PID file is removed on the way through so it stops shadowing the probe.
pub fn resolve_pid(cfg: &Config) -> Option<(u32, PidSource)> {
    match read_pid() {
        Some(pid) if pid_alive(pid) => Some((pid, PidSource::PidFile)),
        Some(_) => {
            clear_pid();
            find_pid_by_port(cfg.port).map(|pid| (pid, PidSource::Port(cfg.port)))
        }
        None => find_pid_by_port(cfg.port).map(|pid| (pid, PidSource::Port(cfg.port))),
    }
}

pub fn write_pid(pid: u32) -> Result<()> {
    std::fs::create_dir_all(yllama_dir())?;
    std::fs::write(pid_path(), pid.to_string()).context("writing PID file")
}

pub fn clear_pid() {
    let _ = std::fs::remove_file(pid_path());
}

fn base_cmd(cfg: &Config, model_path: &Path, extra_args: &[String]) -> std::process::Command {
    let mut cmd = std::process::Command::new(&cfg.server_bin);
    let threads = (num_cpus::get() as i32 - 2).max(1);
    cmd.arg("-m").arg(model_path);
    // `cfg` already folds in any `--host`/`--port` from extra_args, so emit
    // ours only when the user isn't passing their own copy of the flag.
    let overrides = |flag: &str| {
        extra_args
            .iter()
            .any(|a| a == flag || a.starts_with(&format!("{flag}=")))
    };
    if !overrides("--host") {
        cmd.arg("--host").arg(&cfg.host);
    }
    if !overrides("--port") {
        cmd.arg("--port").arg(cfg.port.to_string());
    }
    cmd.arg("-t").arg(threads.to_string());
    for arg in extra_args {
        cmd.arg(arg);
    }
    cmd
}

/// Spawn llama-server as a detached background daemon.
/// Returns the Child (kept open only so the caller can poll `try_wait()`
/// while waiting for readiness — it's safe to drop once that's done, since
/// the process runs in its own session). Stdout/stderr go to llamacpp.log.
pub fn spawn_daemon(cfg: &Config, model_path: &Path, extra_args: &[String]) -> Result<std::process::Child> {
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;
    use std::fs::OpenOptions;

    // Check that the binary exists before trying to spawn
    deps::check_binary(&cfg.server_bin).with_context(|| {
        format!(
            "llama-server binary not found. \
             yllama serve only requires llama.cpp — integrations (vibe, claude) need more."
        )
    })?;

    let mut cmd = base_cmd(cfg, model_path, extra_args);
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path())?;

    cmd.stdin(Stdio::null())
        .stdout(log_file.try_clone()?)
        .stderr(log_file);

    // New session — server outlives the terminal that started it
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }

    cmd.spawn()
        .with_context(|| format!("launching {}", cfg.server_bin))
}

/// Spawn llama-server in the foreground (inherits stdin/stdout; stderr is
/// piped so it can be tee'd to the terminal while also being inspected for
/// known failure patterns).
/// Returns the Child so the caller can wait on it.
pub fn spawn_foreground(
    cfg: &Config,
    model_path: &Path,
    extra_args: &[String],
) -> Result<std::process::Child> {
    use std::process::Stdio;

    // Check that the binary exists before trying to spawn
    deps::check_binary(&cfg.server_bin).with_context(|| {
        format!(
            "llama-server binary not found. \
             yllama start only requires llama.cpp — integrations (vibe, claude) need more."
        )
    })?;

    base_cmd(cfg, model_path, extra_args)
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("launching {}", cfg.server_bin))
}

/// Wait for a foreground llama-server child to exit, echoing its stderr to
/// the terminal live and, if it exits with a failure, printing an
/// actionable hint when the failure matches a known pattern.
pub fn wait_foreground(mut child: std::process::Child) -> Result<()> {
    let stderr = child.stderr.take();
    let captured = Arc::new(Mutex::new(String::new()));
    let handle = stderr.map(|stderr| {
        let captured = Arc::clone(&captured);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            let mut buf = captured.lock().unwrap();
            for line in reader.lines().map_while(std::io::Result::ok) {
                eprintln!("{line}");
                buf.push_str(&line);
                buf.push('\n');
            }
        })
    });

    let status = child.wait().context("waiting for llama-server")?;
    if let Some(handle) = handle {
        let _ = handle.join();
    }

    if !status.success() {
        if let Some(hint) = diagnose_error(&captured.lock().unwrap()) {
            eprintln!("\n{hint}");
        }
    }

    Ok(())
}

pub fn kill_server(cfg: &Config) -> Result<()> {
    let Some((pid, source)) = resolve_pid(cfg) else {
        bail!(
            "No running llama-server found (no PID file, and nothing listening on {}:{}).\n\
             Start one with `yllama serve`.",
            cfg.host,
            cfg.port
        );
    };
    if let PidSource::Port(port) = source {
        println!("No PID file — stopping the server listening on port {port} (PID {pid}).");
    }

    // SIGTERM first so llama-server can shut down cleanly; escalate only if it
    // is still around after a grace period.
    if unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } != 0 {
        let err = std::io::Error::last_os_error();
        clear_pid();
        bail!("Failed to stop PID {pid}: {err}");
    }

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while pid_alive(pid) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if pid_alive(pid) {
        eprintln!("llama-server (PID {pid}) ignored SIGTERM after 10s — sending SIGKILL.");
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    }

    clear_pid();
    println!("Stopped llama-server (PID {pid})");
    Ok(())
}

/// Poll until the daemon's health endpoint responds, or bail early (with a
/// diagnosis, if we recognize the failure) if the process exits first.
pub async fn wait_for_ready(
    cfg: &Config,
    timeout_secs: u64,
    child: &mut std::process::Child,
) -> Result<()> {
    use std::time::{Duration, Instant};
    let url = format!("http://{}:{}/health", cfg.host, cfg.port);
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    while Instant::now() < deadline {
        if let Ok(r) = reqwest::get(&url).await {
            if r.status().is_success() {
                return Ok(());
            }
        }
        if let Ok(Some(_status)) = child.try_wait() {
            let log = std::fs::read_to_string(log_path()).unwrap_or_default();
            if let Some(hint) = diagnose_error(&log) {
                eprintln!("\n{hint}");
            }
            bail!(
                "llama-server exited before becoming ready — see {}",
                log_path().display()
            );
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!("llama-server did not become ready within {timeout_secs}s")
}

/// llama-server flags forwarded after `--` can move the bind address
/// (`--host` / `--port`). Fold those overrides into a copy of the config so
/// the "already running" probe, the readiness poll and the printed URL all
/// point at the socket the server will actually listen on.
pub fn effective_config(cfg: &Config, extra_args: &[String]) -> Config {
    let mut host = cfg.host.clone();
    let mut port = cfg.port;

    let mut args = extra_args.iter();
    while let Some(arg) = args.next() {
        // llama.cpp accepts both `--port 4202` and `--port=4202`
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f, Some(v.to_string())),
            None => (arg.as_str(), None),
        };
        match flag {
            "--host" => {
                if let Some(v) = inline.or_else(|| args.next().cloned()) {
                    host = v;
                }
            }
            "--port" => {
                if let Some(v) = inline.or_else(|| args.next().cloned()) {
                    if let Ok(p) = v.parse::<u16>() {
                        port = p;
                    }
                }
            }
            _ => {}
        }
    }

    Config {
        server_bin: cfg.server_bin.clone(),
        host,
        port,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_overrides_keeps_config() {
        let cfg = Config::default();
        let eff = effective_config(&cfg, &args(&["-ngl", "99", "-c", "20000"]));
        assert_eq!((eff.host.as_str(), eff.port), (cfg.host.as_str(), cfg.port));
    }

    #[test]
    fn picks_up_host_and_port() {
        let eff = effective_config(
            &Config::default(),
            &args(&["-ngl", "99", "--port", "4202", "--host", "0.0.0.0"]),
        );
        assert_eq!((eff.host.as_str(), eff.port), ("0.0.0.0", 4202));
    }

    #[test]
    fn picks_up_inline_form_and_last_wins() {
        let eff = effective_config(&Config::default(), &args(&["--port=4201", "--port=4202"]));
        assert_eq!(eff.port, 4202);
    }

    #[test]
    fn pid_alive_tracks_this_process() {
        assert!(pid_alive(std::process::id()));
        // 0 means "this process group" to kill(2) — never treat it as a server.
        assert!(!pid_alive(0));
    }

    #[test]
    fn no_listener_on_unused_port() {
        // Port 0 is never bound to a listening socket.
        assert_eq!(find_pid_by_port(0), None);
    }

    #[test]
    fn ignores_unparsable_port() {
        let cfg = Config::default();
        let eff = effective_config(&cfg, &args(&["--port", "nope"]));
        assert_eq!(eff.port, cfg.port);
    }
}
