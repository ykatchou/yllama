//! Registry of running model servers — one per port, whatever their engine.
//!
//! Every server yllama starts gets a record in `~/.yllama/instances/<port>.json`
//! (engine, model name, PID, bind address, log file). The registry is only a
//! hint: the process table is the source of truth. `discover` cross-checks
//! every record against the live server processes of every engine, drops
//! records whose process is gone, and reports servers yllama never recorded
//! (started by hand, or by an older yllama that used a single PID file) as
//! untracked.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Duration;

use yllama_core::engine::EngineKind;

use crate::config::{yllama_dir, Config};
use crate::{manifest, server};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub pid: u32,
    /// Records written before engines existed are llama.cpp servers.
    #[serde(default)]
    pub engine: EngineKind,
    pub host: String,
    pub port: u16,
    /// Manifest name of the model being served.
    pub model: String,
    pub model_path: PathBuf,
    /// The server's command line, program excluded. (Older records hold
    /// only the flags passed on top of `-m/--host/--port/-t`.)
    #[serde(default)]
    pub args: Vec<String>,
    /// `None` for a foreground server, whose output goes to the terminal.
    #[serde(default)]
    pub log: Option<PathBuf>,
}

/// A running server, as seen by `yllama list`.
#[derive(Debug, Clone)]
pub struct Instance {
    pub pid: u32,
    pub engine: EngineKind,
    pub host: String,
    pub port: u16,
    pub model: String,
    /// The model's file or directory, when known.
    pub model_path: Option<PathBuf>,
    pub args: Vec<String>,
    pub log: Option<PathBuf>,
    /// Seconds since the process started, from `ps`.
    pub uptime_secs: Option<u64>,
    /// False when yllama has no record of starting it.
    pub tracked: bool,
}

impl Instance {
    pub fn url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

pub fn instances_dir() -> Result<PathBuf> {
    Ok(yllama_dir()?.join("instances"))
}

fn record_path(port: u16) -> Result<PathBuf> {
    Ok(instances_dir()?.join(format!("{port}.json")))
}

/// Per-port log file, so two daemons never interleave their output.
pub fn log_path(port: u16) -> Result<PathBuf> {
    Ok(yllama_dir()?.join("logs").join(format!("{port}.log")))
}

pub fn register(rec: &Record) -> Result<()> {
    std::fs::create_dir_all(instances_dir()?)?;
    // Write to a temp file and rename, so a crash mid-write never leaves a
    // half-written record that `discover` would drop as corrupt.
    let path = record_path(rec.port)?;
    let tmp = instances_dir()?.join(format!("{}.json.tmp", rec.port));
    std::fs::write(&tmp, serde_json::to_string_pretty(rec)?)
        .with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &path)
        .with_context(|| format!("renaming {} -> {}", tmp.display(), path.display()))
}

pub fn unregister(port: u16) {
    if let Ok(path) = record_path(port) {
        let _ = std::fs::remove_file(path);
    }
}

fn load_records() -> Vec<Record> {
    let Some(dir) = instances_dir().ok().and_then(|d| std::fs::read_dir(d).ok()) else {
        return vec![];
    };
    dir.filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|s| serde_json::from_str(&s).ok())
        .collect()
}

/// Follow a model rename in the records of the servers running it. Returns
/// the ports whose record changed.
pub fn rename_model(old: &str, new: &str) -> Result<Vec<u16>> {
    let mut ports = Vec::new();
    for mut rec in load_records().into_iter().filter(|r| r.model == old) {
        rec.model = new.to_string();
        register(&rec)?;
        ports.push(rec.port);
    }
    Ok(ports)
}

/// A server process found in the process table.
#[derive(Debug, Clone, PartialEq)]
struct Proc {
    pid: u32,
    engine: EngineKind,
    uptime_secs: Option<u64>,
    /// Server arguments, program (and interpreter) excluded.
    args: Vec<String>,
}

/// `ps` reports elapsed time as `[[dd-]hh:]mm:ss`.
fn parse_etime(s: &str) -> Option<u64> {
    let (days, rest) = match s.split_once('-') {
        Some((d, r)) => (d.parse::<u64>().ok()?, r),
        None => (0, s),
    };
    let parts: Vec<u64> = rest
        .split(':')
        .map(|p| p.parse().ok())
        .collect::<Option<_>>()?;
    let (h, m, sec) = match parts.as_slice() {
        [m, s] => (0, *m, *s),
        [h, m, s] => (*h, *m, *s),
        _ => return None,
    };
    Some(days * 86_400 + h * 3_600 + m * 60 + sec)
}

/// Parse `ps -axo pid=,etime=,command=` output, keeping the processes one
/// of `engines` (engine, configured executable) recognises as its server.
fn parse_ps(output: &str, engines: &[(EngineKind, String)]) -> Vec<Proc> {
    output
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let pid = fields.next()?.parse().ok()?;
            let etime = fields.next()?;
            let argv: Vec<String> = fields.map(str::to_string).collect();
            engines.iter().find_map(|(kind, bin)| {
                let start = kind.engine().match_process(&argv, bin)?;
                Some(Proc {
                    pid,
                    engine: *kind,
                    uptime_secs: parse_etime(etime),
                    args: argv[start..].to_vec(),
                })
            })
        })
        .collect()
}

/// The server processes in the process table. An `Err` means `ps` itself
/// failed — callers must not mistake that for "no servers running".
fn scan_processes(cfg: &Config) -> Result<Vec<Proc>> {
    let out = std::process::Command::new("ps")
        .args(["-axo", "pid=,etime=,command="])
        .output()
        .context("running `ps`")?;
    let engines: Vec<(EngineKind, String)> =
        EngineKind::ALL.iter().map(|&k| (k, cfg.bin(k))).collect();
    Ok(parse_ps(&String::from_utf8_lossy(&out.stdout), &engines))
}

/// Whether `pid` is currently a recognised server process (not just alive).
pub fn is_server_pid(cfg: &Config, pid: u32) -> bool {
    scan_processes(cfg).is_ok_and(|procs| procs.iter().any(|p| p.pid == pid))
}

/// Best-effort model name for a server yllama didn't record: the manifest
/// name when the model path is one of ours, the file stem otherwise.
fn guess_model(
    engine: EngineKind,
    args: &[String],
    entries: &[manifest::ModelEntry],
) -> (String, Option<PathBuf>) {
    let Some(path) = engine.engine().model_arg(args) else {
        return ("?".to_string(), None);
    };
    let path = PathBuf::from(path);
    let name = entries
        .iter()
        .find(|e| e.engine == engine && path.ends_with(&e.filename))
        .map(|e| e.name.clone())
        .unwrap_or_else(|| {
            let file = path
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            file.trim_end_matches(".gguf").to_string()
        });
    (name, Some(path))
}

/// Every server currently running, sorted by port. Prunes registry
/// records whose process has exited. If `ps` itself fails, the records
/// are returned unpruned rather than treated as all dead.
pub fn discover(cfg: &Config) -> Vec<Instance> {
    let Ok(procs) = scan_processes(cfg) else {
        return load_records()
            .into_iter()
            .map(|rec| Instance {
                pid: rec.pid,
                engine: rec.engine,
                host: rec.host,
                port: rec.port,
                model: rec.model,
                model_path: Some(rec.model_path),
                args: rec.args,
                log: rec.log,
                uptime_secs: None,
                tracked: true,
            })
            .collect();
    };
    let entries = manifest::load().unwrap_or_default();
    let mut out = Vec::new();

    for rec in load_records() {
        // The PID must still be a server: a dead PID, or one the OS has
        // since handed to an unrelated process, means the record is stale.
        match procs.iter().find(|p| p.pid == rec.pid) {
            Some(p) => out.push(Instance {
                pid: rec.pid,
                engine: p.engine,
                host: rec.host,
                port: rec.port,
                model: rec.model,
                model_path: Some(rec.model_path),
                args: rec.args,
                log: rec.log,
                uptime_secs: p.uptime_secs,
                tracked: true,
            }),
            None => unregister(rec.port),
        }
    }

    for p in procs {
        if out.iter().any(|i| i.pid == p.pid) {
            continue;
        }
        let eff = server::effective_config(cfg, p.engine, &p.args);
        let (model, model_path) = guess_model(p.engine, &p.args, &entries);
        out.push(Instance {
            pid: p.pid,
            engine: p.engine,
            host: eff.host,
            port: eff.port,
            model,
            model_path,
            args: p.args,
            log: None,
            uptime_secs: p.uptime_secs,
            tracked: false,
        });
    }

    out.sort_by_key(|i| (i.port, i.pid));
    out
}

/// The instance listening on `port`, if any.
pub fn on_port(cfg: &Config, port: u16) -> Option<Instance> {
    discover(cfg).into_iter().find(|i| i.port == port)
}

/// Pick the instance a command acts on. `target` is a port, a PID or a
/// model name; with no target there must be exactly one server running.
pub fn select<'a>(instances: &'a [Instance], target: Option<&str>) -> Result<&'a Instance> {
    let Some(target) = target else {
        return match instances {
            [] => bail!("No server is running. Start one with `yllama serve <model>`."),
            [one] => Ok(one),
            many => bail!(
                "{} servers are running — say which one (port or model name):\n{}",
                many.len(),
                many.iter()
                    .map(|i| format!("  {}  {}", i.port, i.model))
                    .collect::<Vec<_>>()
                    .join("\n")
            ),
        };
    };

    if let Ok(n) = target.parse::<u32>() {
        if let Some(i) = instances.iter().find(|i| u32::from(i.port) == n) {
            return Ok(i);
        }
        if let Some(i) = instances.iter().find(|i| i.pid == n) {
            return Ok(i);
        }
        bail!("No server on port {n} (nor with PID {n}). See `yllama list`.");
    }

    let matches: Vec<&Instance> = instances.iter().filter(|i| i.model == target).collect();
    match matches.as_slice() {
        [] => bail!("No running server is serving '{target}'. See `yllama list`."),
        [one] => Ok(one),
        many => bail!(
            "'{target}' is running on several ports ({}) — pick one by port.",
            many.iter()
                .map(|i| i.port.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// What the server's readiness endpoint says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Health {
    Ready,
    /// 503 — the model is still loading.
    Loading,
    /// The process is up but nothing answers on its port yet.
    Unreachable,
    Error(u16),
}

impl std::fmt::Display for Health {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Health::Ready => write!(f, "ready"),
            Health::Loading => write!(f, "loading"),
            Health::Unreachable => write!(f, "unreachable"),
            Health::Error(code) => write!(f, "error ({code})"),
        }
    }
}

pub fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .expect("building HTTP client")
}

pub async fn health(client: &reqwest::Client, inst: &Instance) -> Health {
    let path = inst.engine.engine().ready_path();
    match client.get(format!("{}{path}", inst.url())).send().await {
        Ok(r) if r.status().is_success() => Health::Ready,
        Ok(r) if r.status().as_u16() == 503 => Health::Loading,
        Ok(r) => Health::Error(r.status().as_u16()),
        Err(_) => Health::Unreachable,
    }
}

/// `3d4h`, `2h05m`, `7m12s`, `40s`.
pub fn format_uptime(secs: u64) -> String {
    let (d, h, m, s) = (secs / 86_400, secs / 3_600 % 24, secs / 60 % 60, secs % 60);
    if d > 0 {
        format!("{d}d{h}h")
    } else if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inst(port: u16, pid: u32, model: &str) -> Instance {
        Instance {
            pid,
            engine: EngineKind::LlamaCpp,
            host: "127.0.0.1".into(),
            port,
            model: model.into(),
            model_path: None,
            args: vec![],
            log: None,
            uptime_secs: None,
            tracked: true,
        }
    }

    #[test]
    fn etime_formats() {
        assert_eq!(parse_etime("00:07"), Some(7));
        assert_eq!(parse_etime("13:56:28"), Some(13 * 3600 + 56 * 60 + 28));
        assert_eq!(parse_etime("2-01:00:00"), Some(2 * 86_400 + 3600));
        assert_eq!(parse_etime("garbage"), None);
    }

    fn engines() -> Vec<(EngineKind, String)> {
        EngineKind::ALL
            .iter()
            .map(|&k| (k, k.engine().default_bin().to_string()))
            .collect()
    }

    #[test]
    fn ps_keeps_only_server_processes() {
        let ps = " 3835 13:56:28 llama-server -m /m/a.gguf --port 4201\n\
                   4000    00:10 /opt/homebrew/bin/llama-server -m /m/b.gguf\n\
                   4001    00:10 grep llama-server\n\
                   4002    00:10 /usr/bin/llama-server-helper x\n\
                   4003    01:00 /usr/bin/python3 /u/.local/bin/mlx_lm.server --model /m/q --port 4202\n";
        let procs = parse_ps(ps, &engines());
        assert_eq!(
            procs.iter().map(|p| (p.pid, p.engine)).collect::<Vec<_>>(),
            [
                (3835, EngineKind::LlamaCpp),
                (4000, EngineKind::LlamaCpp),
                (4003, EngineKind::Mlx)
            ]
        );
        assert_eq!(procs[0].args, ["-m", "/m/a.gguf", "--port", "4201"]);
        assert_eq!(procs[0].uptime_secs, Some(13 * 3600 + 56 * 60 + 28));
        assert_eq!(procs[2].args, ["--model", "/m/q", "--port", "4202"]);
        // A configured absolute path matches on the binary name.
        let custom = [(
            EngineKind::LlamaCpp,
            "/usr/local/bin/llama-server".to_string(),
        )];
        assert_eq!(parse_ps(ps, &custom).len(), 2);
    }

    #[test]
    fn untracked_model_name_from_model_flag() {
        let args: Vec<String> = ["-m", "/x/Voxtral-Q4.gguf", "--port", "1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (name, path) = guess_model(EngineKind::LlamaCpp, &args, &[]);
        assert_eq!(name, "Voxtral-Q4");
        assert_eq!(path, Some(PathBuf::from("/x/Voxtral-Q4.gguf")));
        assert_eq!(guess_model(EngineKind::LlamaCpp, &[], &[]).0, "?");

        let entry: manifest::ModelEntry = serde_json::from_value(serde_json::json!({
            "name": "qwen-mlx", "engine": "mlx", "hf_url": "",
            "filename": "mlx/Qwen-4bit", "downloaded": true, "size_bytes": 1,
        }))
        .unwrap();
        let args: Vec<String> = ["--model", "/home/.yllama/models/mlx/Qwen-4bit"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(guess_model(EngineKind::Mlx, &args, &[entry]).0, "qwen-mlx");
    }

    #[test]
    fn select_by_port_pid_and_name() {
        let all = [
            inst(4200, 10, "qwen"),
            inst(4201, 11, "gemma"),
            inst(4202, 12, "gemma"),
        ];
        assert_eq!(select(&all, Some("4201")).unwrap().port, 4201);
        assert_eq!(select(&all, Some("10")).unwrap().port, 4200);
        assert_eq!(select(&all, Some("qwen")).unwrap().port, 4200);
        assert!(select(&all, Some("gemma")).is_err(), "ambiguous name");
        assert!(select(&all, Some("nope")).is_err());
        assert!(select(&all, None).is_err(), "several running, no target");
        assert_eq!(select(&all[..1], None).unwrap().port, 4200);
        assert!(select(&[], None).is_err());
    }

    #[test]
    fn uptime_is_compact() {
        assert_eq!(format_uptime(40), "40s");
        assert_eq!(format_uptime(432), "7m12s");
        assert_eq!(format_uptime(7_500), "2h05m");
        assert_eq!(format_uptime(3 * 86_400 + 4 * 3600), "3d4h");
    }
}
