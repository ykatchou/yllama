use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::config::Config;
use crate::{deps, instances};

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

pub async fn is_running(cfg: &Config) -> bool {
    let url = format!("http://{}:{}/health", cfg.host, cfg.port);
    reqwest::get(&url)
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

/// llama-server's `/props` (chat template, context size, modalities), or
/// `None` when the server is unreachable or answers with an error.
pub async fn fetch_props(base_url: &str) -> Option<serde_json::Value> {
    let resp = reqwest::get(format!("{base_url}/props")).await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json().await.ok()
}

/// Context size of one slot, as `/props` reports it.
pub fn context_size(props: &serde_json::Value) -> Option<u64> {
    props["default_generation_settings"]["n_ctx"].as_u64()
}

/// Is this PID a live process we're allowed to signal?
pub fn pid_alive(pid: u32) -> bool {
    // PID 0 means "my whole process group" to kill(2) — a corrupt record
    // must never let us signal ourselves.
    if pid == 0 {
        return false;
    }
    // kill(pid, 0) — no signal sent, just the existence/permission check.
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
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

/// Spawn llama-server as a detached background daemon and record it in the
/// instance registry. Returns the Child (kept open only so the caller can
/// poll `try_wait()` while waiting for readiness — it's safe to drop once
/// that's done, since the process runs in its own session). Stdout/stderr go
/// to the per-port log, truncated so a failure diagnosis never reads an
/// earlier run's output.
pub fn spawn_daemon(
    cfg: &Config,
    model_name: &str,
    model_path: &Path,
    extra_args: &[String],
) -> Result<std::process::Child> {
    use std::fs::OpenOptions;
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    // Check that the binary exists before trying to spawn
    deps::check_binary(&cfg.server_bin).with_context(|| {
        "llama-server binary not found. \
             yllama serve only requires llama.cpp — integrations (vibe, claude) need more."
            .to_string()
    })?;

    let mut cmd = base_cmd(cfg, model_path, extra_args);
    let log = instances::log_path(cfg.port);
    std::fs::create_dir_all(log.parent().unwrap())?;
    let log_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log)
        .with_context(|| format!("opening {}", log.display()))?;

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

    let child = cmd
        .spawn()
        .with_context(|| format!("launching {}", cfg.server_bin))?;
    instances::register(&record(
        cfg,
        model_name,
        model_path,
        extra_args,
        child.id(),
        Some(log),
    ))?;
    Ok(child)
}

fn record(
    cfg: &Config,
    model_name: &str,
    model_path: &Path,
    extra_args: &[String],
    pid: u32,
    log: Option<PathBuf>,
) -> instances::Record {
    instances::Record {
        pid,
        host: cfg.host.clone(),
        port: cfg.port,
        model: model_name.to_string(),
        model_path: model_path.to_path_buf(),
        args: extra_args.to_vec(),
        log,
    }
}

/// Spawn llama-server in the foreground (inherits stdin/stdout; stderr is
/// piped so it can be tee'd to the terminal while also being inspected for
/// known failure patterns).
/// Recorded in the instance registry (without a log file) so `yllama list`
/// shows it. Returns the Child so the caller can wait on it.
pub fn spawn_foreground(
    cfg: &Config,
    model_name: &str,
    model_path: &Path,
    extra_args: &[String],
) -> Result<std::process::Child> {
    use std::process::Stdio;

    // Check that the binary exists before trying to spawn
    deps::check_binary(&cfg.server_bin).with_context(|| {
        "llama-server binary not found. \
             yllama start only requires llama.cpp — integrations (vibe, claude) need more."
            .to_string()
    })?;

    let child = base_cmd(cfg, model_path, extra_args)
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("launching {}", cfg.server_bin))?;
    instances::register(&record(
        cfg,
        model_name,
        model_path,
        extra_args,
        child.id(),
        None,
    ))?;
    Ok(child)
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

/// Stop one server: SIGTERM first so llama-server can shut down cleanly,
/// SIGKILL if it is still around after a grace period.
pub fn stop_instance(inst: &instances::Instance) -> Result<()> {
    let pid = inst.pid;
    if unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) } != 0 {
        let err = std::io::Error::last_os_error();
        if !pid_alive(pid) {
            instances::unregister(inst.port);
        }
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

    if inst.tracked {
        instances::unregister(inst.port);
    }
    println!(
        "Stopped llama-server '{}' on port {} (PID {pid})",
        inst.model, inst.port
    );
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
            instances::unregister(cfg.port);
            let log_path = instances::log_path(cfg.port);
            let log = std::fs::read_to_string(&log_path).unwrap_or_default();
            if let Some(hint) = diagnose_error(&log) {
                eprintln!("\n{hint}");
            }
            bail!(
                "llama-server exited before becoming ready — see {}",
                log_path.display()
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
    fn ignores_unparsable_port() {
        let cfg = Config::default();
        let eff = effective_config(&cfg, &args(&["--port", "nope"]));
        assert_eq!(eff.port, cfg.port);
    }
}
