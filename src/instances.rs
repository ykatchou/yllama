//! Registry of running llama-server instances — one per port.
//!
//! Every server yllama starts gets a record in `~/.yllama/instances/<port>.json`
//! (model name, PID, bind address, log file). The registry is only a hint: the
//! process table is the source of truth. `discover` cross-checks every record
//! against the live `llama-server` processes, drops records whose process is
//! gone, and reports servers yllama never recorded (started by hand, or by an
//! older yllama that used a single PID file) as untracked.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::config::{yllama_dir, Config};
use crate::{llamacpp, manifest};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    /// Manifest name of the model being served.
    pub model: String,
    pub model_path: PathBuf,
    /// Flags passed to llama-server on top of `-m/--host/--port/-t`.
    #[serde(default)]
    pub args: Vec<String>,
    /// `None` for a foreground server, whose output goes to the terminal.
    #[serde(default)]
    pub log: Option<PathBuf>,
}

/// A running llama-server, as seen by `yllama list`.
#[derive(Debug, Clone)]
pub struct Instance {
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub model: String,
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

pub fn instances_dir() -> PathBuf {
    yllama_dir().join("instances")
}

fn record_path(port: u16) -> PathBuf {
    instances_dir().join(format!("{port}.json"))
}

/// Per-port log file, so two daemons never interleave their output.
pub fn log_path(port: u16) -> PathBuf {
    yllama_dir().join("logs").join(format!("{port}.log"))
}

pub fn register(rec: &Record) -> Result<()> {
    std::fs::create_dir_all(instances_dir())?;
    let path = record_path(rec.port);
    std::fs::write(&path, serde_json::to_string_pretty(rec)?)
        .with_context(|| format!("writing {}", path.display()))
}

pub fn unregister(port: u16) {
    let _ = std::fs::remove_file(record_path(port));
}

fn load_records() -> Vec<Record> {
    let Ok(dir) = std::fs::read_dir(instances_dir()) else {
        return vec![];
    };
    dir.filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .filter_map(|e| std::fs::read_to_string(e.path()).ok())
        .filter_map(|s| serde_json::from_str(&s).ok())
        .collect()
}

/// A llama-server process found in the process table.
#[derive(Debug, Clone, PartialEq)]
struct Proc {
    pid: u32,
    uptime_secs: Option<u64>,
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

/// Parse `ps -axo pid=,etime=,command=` output, keeping the processes whose
/// executable is `server_bin`.
fn parse_ps(output: &str, server_bin: &str) -> Vec<Proc> {
    let bin_name = Path::new(server_bin)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| server_bin.to_string());
    output
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let pid = fields.next()?.parse().ok()?;
            let etime = fields.next()?;
            let exe = fields.next()?;
            let exe_name = Path::new(exe).file_name()?.to_string_lossy();
            if exe_name != bin_name {
                return None;
            }
            Some(Proc {
                pid,
                uptime_secs: parse_etime(etime),
                args: fields.map(str::to_string).collect(),
            })
        })
        .collect()
}

fn scan_processes(cfg: &Config) -> Vec<Proc> {
    let Ok(out) = std::process::Command::new("ps")
        .args(["-axo", "pid=,etime=,command="])
        .output()
    else {
        return vec![];
    };
    parse_ps(&String::from_utf8_lossy(&out.stdout), &cfg.server_bin)
}

/// The value following `-m` / `--model` on a llama-server command line.
fn model_arg(args: &[String]) -> Option<&str> {
    args.iter()
        .position(|a| a == "-m" || a == "--model")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

/// Best-effort model name for a server yllama didn't record: the manifest
/// name when the `-m` file is one of ours, the file stem otherwise.
fn guess_model_name(args: &[String], entries: &[manifest::ModelEntry]) -> String {
    let Some(path) = model_arg(args) else {
        return "?".to_string();
    };
    let file = Path::new(path)
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    entries
        .iter()
        .find(|e| e.filename == file)
        .map(|e| e.name.clone())
        .unwrap_or_else(|| file.trim_end_matches(".gguf").to_string())
}

/// Every llama-server currently running, sorted by port. Prunes registry
/// records whose process has exited.
pub fn discover(cfg: &Config) -> Vec<Instance> {
    let procs = scan_processes(cfg);
    let entries = manifest::load().unwrap_or_default();
    let mut out = Vec::new();

    for rec in load_records() {
        // The PID must still be a llama-server: a dead PID, or one the OS has
        // since handed to an unrelated process, means the record is stale.
        match procs.iter().find(|p| p.pid == rec.pid) {
            Some(p) => out.push(Instance {
                pid: rec.pid,
                host: rec.host,
                port: rec.port,
                model: rec.model,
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
        let eff = llamacpp::effective_config(cfg, &p.args);
        out.push(Instance {
            pid: p.pid,
            host: eff.host,
            port: eff.port,
            model: guess_model_name(&p.args, &entries),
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
            [] => bail!("No llama-server is running. Start one with `yllama serve <model>`."),
            [one] => Ok(one),
            many => bail!(
                "{} llama-servers are running — say which one (port or model name):\n{}",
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
        bail!("No llama-server on port {n} (nor with PID {n}). See `yllama list`.");
    }

    let matches: Vec<&Instance> = instances.iter().filter(|i| i.model == target).collect();
    match matches.as_slice() {
        [] => bail!("No running llama-server is serving '{target}'. See `yllama list`."),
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

/// What the server's `/health` endpoint says.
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
    match client.get(format!("{}/health", inst.url())).send().await {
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
            host: "127.0.0.1".into(),
            port,
            model: model.into(),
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

    #[test]
    fn ps_keeps_only_server_processes() {
        let ps = " 3835 13:56:28 llama-server -m /m/a.gguf --port 4201\n\
                   4000    00:10 /opt/homebrew/bin/llama-server -m /m/b.gguf\n\
                   4001    00:10 grep llama-server\n\
                   4002    00:10 /usr/bin/llama-server-helper x\n";
        let procs = parse_ps(ps, "llama-server");
        assert_eq!(
            procs.iter().map(|p| p.pid).collect::<Vec<_>>(),
            [3835, 4000]
        );
        assert_eq!(procs[0].args, ["-m", "/m/a.gguf", "--port", "4201"]);
        assert_eq!(procs[0].uptime_secs, Some(13 * 3600 + 56 * 60 + 28));
        // A configured absolute path matches on the binary name.
        assert_eq!(parse_ps(ps, "/usr/local/bin/llama-server").len(), 2);
    }

    #[test]
    fn untracked_model_name_from_m_flag() {
        let args: Vec<String> = ["-m", "/x/Voxtral-Q4.gguf", "--port", "1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(guess_model_name(&args, &[]), "Voxtral-Q4");
        assert_eq!(guess_model_name(&[], &[]), "?");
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
