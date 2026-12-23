//! Inference engines: the server programs yllama can launch for a model.
//!
//! An [`Engine`] owns everything that differs from one server to the next:
//! its command line, the endpoint that says it is ready, what it reports
//! about itself, how to recognise it in the process table and how to explain
//! its failures. Spawning, logging, the instance registry and stopping are
//! the same for every engine and stay with the front-end.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::manifest::{ModelEntry, ModelStore};
use crate::serve::ServeNote;

mod llamacpp;
mod mlx;
mod omlx;

pub use llamacpp::LlamaCpp;
pub use mlx::Mlx;
pub use omlx::Omlx;

/// Which engine serves a model. Stored in the manifest and the instance
/// records; entries written before engines existed are llama.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EngineKind {
    #[default]
    #[serde(rename = "llama.cpp")]
    LlamaCpp,
    #[serde(rename = "mlx")]
    Mlx,
    #[serde(rename = "omlx")]
    Omlx,
}

impl EngineKind {
    pub const ALL: [EngineKind; 3] = [EngineKind::LlamaCpp, EngineKind::Mlx, EngineKind::Omlx];

    /// The id used in the manifest, the config file and on the command line.
    pub fn id(self) -> &'static str {
        match self {
            EngineKind::LlamaCpp => "llama.cpp",
            EngineKind::Mlx => "mlx",
            EngineKind::Omlx => "omlx",
        }
    }

    pub fn engine(self) -> &'static dyn Engine {
        match self {
            EngineKind::LlamaCpp => &LlamaCpp,
            EngineKind::Mlx => &Mlx,
            EngineKind::Omlx => &Omlx,
        }
    }

    /// True for the default value — lets serde skip the field so manifests
    /// that only hold llama.cpp models keep their old shape.
    pub fn is_default(&self) -> bool {
        *self == EngineKind::default()
    }
}

impl fmt::Display for EngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

impl FromStr for EngineKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "llama.cpp" | "llamacpp" | "llama-cpp" | "llama" => Ok(EngineKind::LlamaCpp),
            "mlx" | "mlx-lm" | "mlx_lm" => Ok(EngineKind::Mlx),
            "omlx" => Ok(EngineKind::Omlx),
            _ => anyhow::bail!(
                "unknown engine '{s}' (expected one of: {})",
                EngineKind::ALL.map(EngineKind::id).join(", ")
            ),
        }
    }
}

/// How an engine expects a model on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelLayout {
    /// One GGUF file, with optional companion GGUFs (projector, drafter).
    GgufFile,
    /// A directory: `config.json`, `*.safetensors`, tokenizer files.
    Directory,
}

/// Reasoning effort requested via `--thinking`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningLevel {
    Off,
    Low,
    Medium,
    High,
    Max,
}

impl ReasoningLevel {
    /// The value llama-server's `--reasoning-effort` accepts for this level.
    pub fn effort_name(self) -> &'static str {
        match self {
            ReasoningLevel::Off => "off",
            ReasoningLevel::Low => "low",
            ReasoningLevel::Medium => "medium",
            ReasoningLevel::High => "high",
            ReasoningLevel::Max => "max",
        }
    }
}

/// What a front-end asks an engine to launch.
#[derive(Debug, Clone)]
pub struct LaunchSpec<'a> {
    /// The model file or directory, as [`ModelStore::model_path`] gives it.
    pub model: &'a Path,
    pub host: &'a str,
    pub port: u16,
    /// CPU threads, for engines that take the setting.
    pub threads: Option<usize>,
    /// Reasoning effort; `None` leaves the engine's own default.
    pub reasoning: Option<ReasoningLevel>,
    /// Flags from the caller (CLI after `--`), forwarded verbatim and placed
    /// last so they win over the model's own defaults.
    pub extra: &'a [String],
}

/// An engine's full command line (program excluded) plus what is worth
/// telling the user about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub args: Vec<String>,
    pub notes: Vec<ServeNote>,
    /// Engine-specific remarks, printed as is.
    pub hints: Vec<String>,
}

/// What a running server says about itself, the same shape for every engine.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerInfo {
    /// Context size of one slot.
    pub context_size: Option<u64>,
    pub slots: Option<u64>,
    pub vision: Option<bool>,
    pub chat_template: Option<String>,
}

impl ServerInfo {
    /// Fill the fields `self` lacks from `other`.
    pub fn or(self, other: ServerInfo) -> ServerInfo {
        ServerInfo {
            context_size: self.context_size.or(other.context_size),
            slots: self.slots.or(other.slots),
            vision: self.vision.or(other.vision),
            chat_template: self.chat_template.or(other.chat_template),
        }
    }
}

pub trait Engine: Sync {
    fn kind(&self) -> EngineKind;

    /// Executable looked up on PATH when the config names none.
    fn default_bin(&self) -> &'static str;

    fn layout(&self) -> ModelLayout;

    /// The command line for `spec` (program excluded). `entry` carries the
    /// model's default flags and companion files.
    fn launch(&self, store: &ModelStore, entry: &ModelEntry, spec: &LaunchSpec) -> Launch;

    /// The host and port a list of server flags binds to, when it sets them.
    /// Later occurrences win.
    fn bind_override(&self, args: &[String]) -> (Option<String>, Option<u16>) {
        let mut host = None;
        let mut port = None;
        for (flag, value) in flag_values(args) {
            match flag {
                "--host" => host = Some(value.to_string()),
                "--port" => {
                    if let Ok(p) = value.parse() {
                        port = Some(p);
                    }
                }
                _ => {}
            }
        }
        (host, port)
    }

    /// If `argv` (a `ps` command line) is this engine's server, the index of
    /// its first server argument. `bin` is the configured executable.
    fn match_process(&self, argv: &[String], bin: &str) -> Option<usize> {
        let exe = argv.first()?;
        (basename(exe) == basename(bin)).then_some(1)
    }

    /// The model id clients must send in requests to this server. `name` is
    /// the manifest name, `model` the model's file or directory. llama.cpp
    /// serves one model and ignores the id; multi-model servers route on it.
    fn request_model(&self, name: &str, _model: Option<&Path>) -> String {
        name.to_string()
    }

    /// The model path in a server's arguments.
    fn model_arg<'a>(&self, args: &'a [String]) -> Option<&'a str>;

    /// Path that answers 2xx once the model is loaded and requests are served.
    fn ready_path(&self) -> &'static str;

    /// Endpoint that describes the server, if the engine has one.
    fn info_path(&self) -> Option<&'static str> {
        None
    }

    /// Read what [`Engine::info_path`] returned.
    fn parse_info(&self, _body: &serde_json::Value) -> ServerInfo {
        ServerInfo::default()
    }

    /// What can be learned from the model files alone, for what the server
    /// doesn't report (merged under [`Engine::parse_info`]'s answer).
    fn local_info(&self, _model: &Path) -> ServerInfo {
        ServerInfo::default()
    }

    /// Whether the server answers the Anthropic Messages API (`/v1/messages`).
    fn speaks_anthropic(&self) -> bool;

    /// An actionable hint for a failure found in the server's output.
    fn diagnose(&self, _log: &str) -> Option<String> {
        None
    }

    /// How to install the engine, shown when its executable is missing.
    fn install_hint(&self) -> String;
}

/// `(flag, value)` pairs for `--flag value` and `--flag=value`.
pub(crate) fn flag_values(args: &[String]) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some((flag, value)) = arg.split_once('=') {
            out.push((flag, value));
        } else if let Some(value) = args.get(i + 1) {
            out.push((arg, value.as_str()));
        }
        i += 1;
    }
    out
}

pub(crate) fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|a| {
        let flag = a.split_once('=').map_or(a.as_str(), |(f, _)| f);
        names.contains(&flag)
    })
}

pub(crate) fn basename(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn engine_kind_round_trips() {
        for kind in EngineKind::ALL {
            assert_eq!(kind.id().parse::<EngineKind>().unwrap(), kind);
            assert_eq!(kind.engine().kind(), kind);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(serde_json::from_str::<EngineKind>(&json).unwrap(), kind);
        }
        assert!("vllm".parse::<EngineKind>().is_err());
    }

    #[test]
    fn bind_override_reads_both_forms_and_last_wins() {
        let e = EngineKind::LlamaCpp.engine();
        assert_eq!(e.bind_override(&strs(&["-ngl", "99"])), (None, None));
        assert_eq!(
            e.bind_override(&strs(&["--port", "4202", "--host", "0.0.0.0"])),
            (Some("0.0.0.0".into()), Some(4202))
        );
        assert_eq!(
            e.bind_override(&strs(&["--port=4201", "--port=4202"])),
            (None, Some(4202))
        );
        assert_eq!(e.bind_override(&strs(&["--port", "nope"])), (None, None));
    }
}
