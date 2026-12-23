//! Launching and supervising model servers. What a server's command line
//! looks like is up to its engine (`yllama_core::engine`); running it as a
//! daemon or in the foreground, recording it, waiting for it and stopping it
//! is the same for all of them.

use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use yllama_core::engine::{EngineKind, LaunchSpec, ServerInfo};
use yllama_core::serve::ServeNote;

use crate::commands::select_model;
use crate::config::Config;
use crate::manifest::{self, ModelEntry};
use crate::{instances, vibe_config};

/// How long a freshly spawned server gets to load its model.
pub const READY_TIMEOUT_SECS: u64 = 120;

/// Everything needed to start one server.
#[derive(Debug, Clone)]
pub struct Plan {
    pub engine: EngineKind,
    pub bin: String,
    /// Manifest name of the model.
    pub model: String,
    pub model_path: PathBuf,
    /// The full command line, program excluded.
    pub args: Vec<String>,
    /// The configuration with the bind address the server will really use.
    pub cfg: Config,
    pub notes: Vec<ServeNote>,
    /// Engine-specific remarks.
    pub hints: Vec<String>,
}

/// The command line for serving `entry` on `cfg`'s address. `extra` holds
/// the caller's flags (they win over the model's defaults); `reasoning`
/// `None` keeps the engine's default.
pub fn plan(
    cfg: &Config,
    entry: &ModelEntry,
    reasoning: Option<yllama_core::engine::ReasoningLevel>,
    extra: &[String],
) -> Result<Plan> {
    let engine = entry.engine.engine();
    let model_path = manifest::model_path(entry)?;
    if !model_path.exists() {
        bail!(
            "Model file not found: {}\nRun `yllama models download {}` first.",
            model_path.display(),
            entry.name
        );
    }
    let threads = (num_cpus::get() as i32 - 2).max(1) as usize;
    let launch = engine.launch(
        &manifest::store()?,
        entry,
        &LaunchSpec {
            model: &model_path,
            host: &cfg.host,
            port: cfg.port,
            threads: Some(threads),
            reasoning,
            extra,
        },
    );
    Ok(Plan {
        engine: entry.engine,
        bin: cfg.bin(entry.engine),
        model: entry.name.clone(),
        model_path,
        cfg: effective_config(cfg, entry.engine, &launch.args),
        args: launch.args,
        notes: launch.notes,
        hints: launch.hints,
    })
}

/// Tell the user about the features an engine switched on by itself.
pub fn print_notes(plan: &Plan) {
    for hint in &plan.hints {
        println!("{hint}");
    }
    for note in &plan.notes {
        match note {
            ServeNote::MtpBuiltin => {
                println!("MTP: built-in heads detected — enabling draft-mtp speculative decoding.")
            }
            ServeNote::Drafter { path, spec_type } => println!(
                "Speculative decoding: using drafter '{}' ({spec_type}).",
                path.display()
            ),
            ServeNote::Vision { path } => {
                println!("Vision: using projector '{}'.", path.display())
            }
            ServeNote::VisionMissing { path } => println!(
                "Vision: projector '{}' is registered but not on disk — \
                 serving text-only. Run `yllama models sync` to fetch it.",
                path.display()
            ),
        }
    }
}

/// Server flags can move the bind address (`--host` / `--port`). Fold those
/// overrides into a copy of the config so the "already running" probe, the
/// readiness poll and the printed URL all point at the socket the server
/// will actually listen on.
pub fn effective_config(cfg: &Config, engine: EngineKind, args: &[String]) -> Config {
    let (host, port) = engine.engine().bind_override(args);
    Config {
        host: host.unwrap_or_else(|| cfg.host.clone()),
        port: port.unwrap_or(cfg.port),
        ..cfg.clone()
    }
}

/// Fail with install instructions when the engine's executable is missing.
pub fn check_engine(cfg: &Config, engine: EngineKind) -> Result<()> {
    let bin = cfg.bin(engine);
    if which::which(&bin).is_err() {
        bail!(
            "`{bin}` ({engine} engine) not found on PATH.\n\n{}",
            engine.engine().install_hint()
        );
    }
    Ok(())
}

/// Does anything answer on `cfg`'s address? Every engine so far serves
/// `/health`; a model still loading (503) counts as not running yet.
pub async fn is_running(cfg: &Config) -> bool {
    instances::http_client()
        .get(format!("{}/health", cfg.base_url()))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

/// What a running server reports about itself, completed from the model's
/// own files for what it doesn't.
pub async fn server_info(
    engine: EngineKind,
    base_url: &str,
    model_path: Option<&Path>,
) -> ServerInfo {
    let engine = engine.engine();
    let mut live = ServerInfo::default();
    if let Some(path) = engine.info_path() {
        if let Ok(resp) = instances::http_client()
            .get(format!("{base_url}{path}"))
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.json::<serde_json::Value>().await {
                    live = engine.parse_info(&body);
                }
            }
        }
    }
    let local = model_path.map(|p| engine.local_info(p)).unwrap_or_default();
    live.or(local)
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

fn command(plan: &Plan) -> std::process::Command {
    let mut cmd = std::process::Command::new(&plan.bin);
    cmd.args(&plan.args);
    cmd
}

fn record(plan: &Plan, pid: u32, log: Option<PathBuf>) -> instances::Record {
    instances::Record {
        pid,
        engine: plan.engine,
        host: plan.cfg.host.clone(),
        port: plan.cfg.port,
        model: plan.model.clone(),
        model_path: plan.model_path.clone(),
        args: plan.args.clone(),
        log,
    }
}

/// Spawn the server as a detached background daemon and record it in the
/// instance registry. Returns the Child (kept open only so the caller can
/// poll `try_wait()` while waiting for readiness — it's safe to drop once
/// that's done, since the process runs in its own session). Stdout/stderr go
/// to the per-port log, truncated so a failure diagnosis never reads an
/// earlier run's output.
pub fn spawn_daemon(plan: &Plan) -> Result<std::process::Child> {
    use std::fs::OpenOptions;
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    check_engine(&plan.cfg, plan.engine)?;

    let mut cmd = command(plan);
    let log = instances::log_path(plan.cfg.port)?;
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

    let mut child = cmd
        .spawn()
        .with_context(|| format!("launching {}", plan.bin))?;
    if let Err(e) = instances::register(&record(plan, child.id(), Some(log))) {
        // Don't orphan a server yllama then can't track or stop.
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    Ok(child)
}

/// Spawn the server in the foreground (inherits stdin/stdout; stderr is
/// piped so it can be tee'd to the terminal while also being inspected for
/// known failure patterns). Recorded in the instance registry (without a log
/// file) so `yllama list` shows it. Returns the Child so the caller can wait
/// on it.
pub fn spawn_foreground(plan: &Plan) -> Result<std::process::Child> {
    use std::process::Stdio;

    check_engine(&plan.cfg, plan.engine)?;

    let mut child = command(plan)
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("launching {}", plan.bin))?;
    if let Err(e) = instances::register(&record(plan, child.id(), None)) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    Ok(child)
}

/// Wait for a foreground server to exit, echoing its stderr to the terminal
/// live and, if it exits with a failure, printing an actionable hint when
/// the failure matches a known pattern.
pub fn wait_foreground(mut child: std::process::Child, engine: EngineKind) -> Result<()> {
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

    let status = child.wait().context("waiting for the server")?;
    if let Some(handle) = handle {
        let _ = handle.join();
    }

    if !status.success() {
        if let Some(hint) = engine.engine().diagnose(&captured.lock().unwrap()) {
            eprintln!("\n{hint}");
        }
    }

    Ok(())
}

/// Stop one server: SIGTERM first so it can shut down cleanly, SIGKILL if
/// it is still around after a grace period.
pub fn stop_instance(cfg: &Config, inst: &instances::Instance) -> Result<()> {
    let pid = inst.pid;
    // The record may be stale and the OS may have recycled the PID — only
    // signal a process that is still a server.
    if !instances::is_server_pid(cfg, pid) {
        if inst.tracked {
            instances::unregister(inst.port);
        }
        bail!("PID {pid} is no longer a server process; record pruned.");
    }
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
        eprintln!(
            "{} server (PID {pid}) ignored SIGTERM after 10s — sending SIGKILL.",
            inst.engine
        );
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while pid_alive(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if pid_alive(pid) {
            bail!("PID {pid} is still running after SIGKILL — stop it manually.");
        }
    }

    if inst.tracked {
        instances::unregister(inst.port);
    }
    println!(
        "Stopped {} server '{}' on port {} (PID {pid})",
        inst.engine, inst.model, inst.port
    );
    Ok(())
}

/// Poll until the engine's readiness endpoint answers, or bail early (with a
/// diagnosis, if we recognize the failure) if the process exits first.
pub async fn wait_for_ready(
    plan: &Plan,
    timeout_secs: u64,
    child: &mut std::process::Child,
) -> Result<()> {
    use std::time::{Duration, Instant};
    let engine = plan.engine.engine();
    let url = format!("{}{}", plan.cfg.base_url(), engine.ready_path());
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let client = instances::http_client();
    while Instant::now() < deadline {
        if let Ok(r) = client.get(&url).send().await {
            if r.status().is_success() {
                return Ok(());
            }
        }
        if let Ok(Some(_status)) = child.try_wait() {
            instances::unregister(plan.cfg.port);
            let log_path = instances::log_path(plan.cfg.port).unwrap_or_default();
            let log = std::fs::read_to_string(&log_path).unwrap_or_default();
            if let Some(hint) = engine.diagnose(&log) {
                eprintln!("\n{hint}");
            }
            bail!(
                "{} exited before becoming ready — see {}",
                plan.bin,
                log_path.display()
            );
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!("{} did not become ready within {timeout_secs}s", plan.bin)
}

/// The server an integration (vibe, claude, pi, …) talks to.
#[derive(Debug, Clone)]
pub struct Running {
    pub base_url: String,
    /// Manifest name of the model it serves.
    pub model: String,
    pub engine: EngineKind,
    /// The model's file or directory, when known.
    pub model_path: Option<PathBuf>,
}

impl Running {
    /// The model id requests must carry (see [`Engine::request_model`]).
    pub fn request_model(&self) -> String {
        self.engine
            .engine()
            .request_model(&self.model, self.model_path.as_deref())
    }

    pub async fn info(&self) -> ServerInfo {
        server_info(self.engine, &self.base_url, self.model_path.as_deref()).await
    }
}

/// The `Running` for a server already answering on `cfg`'s address, if any.
async fn try_running(cfg: &Config) -> Result<Option<Running>> {
    if !is_running(cfg).await {
        return Ok(None);
    }
    let base_url = cfg.base_url();
    if let Some(inst) = instances::on_port(cfg, cfg.port) {
        return Ok(Some(Running {
            base_url,
            model: inst.model,
            engine: inst.engine,
            model_path: inst.model_path,
        }));
    }
    // Something we can't see in the process table (another user, a
    // container): ask it which model it serves.
    let models = vibe_config::fetch_models(&base_url).await?;
    let entries = manifest::load()?;
    let ids: Vec<&str> = models.iter().filter_map(|m| m["id"].as_str()).collect();
    let model = manifest::resolve_running_model_name(&ids, &entries)
        .context("no model found on running server")?;
    let entry = manifest::find(&entries, &model);
    Ok(Some(Running {
        base_url,
        engine: entry.map(|e| e.engine).unwrap_or_default(),
        model_path: entry.and_then(|e| manifest::model_path(e).ok()),
        model,
    }))
}

/// The server on `cfg`'s address, started in the background (after picking
/// a model) when nothing answers there yet.
pub async fn ensure_running(cfg: &Config) -> Result<Running> {
    if let Some(running) = try_running(cfg).await? {
        return Ok(running);
    }
    // A concurrent invocation may have started a server between the
    // first check and here; don't spawn a duplicate on the same port.
    if let Some(running) = try_running(cfg).await? {
        return Ok(running);
    }
    let base_url = cfg.base_url();
    println!("No server on {base_url} — starting one...");
    let entries = manifest::load()?;
    let entry = select_model::select_model(&entries)?;
    let plan = plan(cfg, &entry, None, &[])?;
    print_notes(&plan);
    println!(
        "Auto-starting {} ({}) with model '{}'...",
        plan.bin, plan.engine, entry.name
    );
    let mut child = spawn_daemon(&plan)?;
    print!("Waiting for server to be ready...");
    use std::io::Write;
    let _ = std::io::stdout().flush();
    wait_for_ready(&plan, READY_TIMEOUT_SECS, &mut child).await?;
    println!(" done.");
    Ok(Running {
        base_url: plan.cfg.base_url(),
        model: plan.model,
        engine: plan.engine,
        model_path: Some(plan.model_path),
    })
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
        let eff = effective_config(
            &cfg,
            EngineKind::LlamaCpp,
            &args(&["-ngl", "99", "-c", "20000"]),
        );
        assert_eq!((eff.host.as_str(), eff.port), (cfg.host.as_str(), cfg.port));
    }

    #[test]
    fn picks_up_host_and_port() {
        let eff = effective_config(
            &Config::default(),
            EngineKind::LlamaCpp,
            &args(&["-ngl", "99", "--port", "4202", "--host", "0.0.0.0"]),
        );
        assert_eq!((eff.host.as_str(), eff.port), ("0.0.0.0", 4202));
    }

    #[test]
    fn picks_up_inline_form_and_last_wins() {
        let eff = effective_config(
            &Config::default(),
            EngineKind::Mlx,
            &args(&["--port=4201", "--port=4202"]),
        );
        assert_eq!(eff.port, 4202);
    }

    #[test]
    fn ignores_unparsable_port() {
        let cfg = Config::default();
        let eff = effective_config(&cfg, EngineKind::LlamaCpp, &args(&["--port", "nope"]));
        assert_eq!(eff.port, cfg.port);
    }

    #[test]
    fn pid_alive_tracks_this_process() {
        assert!(pid_alive(std::process::id()));
        // 0 means "this process group" to kill(2) — never treat it as a server.
        assert!(!pid_alive(0));
    }
}
