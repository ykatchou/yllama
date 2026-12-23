use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use yllama_core::engine::EngineKind;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    /// llama.cpp's executable. Kept from before engines existed; the same
    /// as `[engines."llama.cpp"] bin`, which wins when both are set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_bin: Option<String>,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default = "default_host")]
    pub host: String,
    /// Per-engine settings, keyed by engine id (`"llama.cpp"`, `"mlx"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub engines: BTreeMap<String, EngineConfig>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineConfig {
    /// Executable name or path; the engine's own default when omitted.
    pub bin: Option<String>,
}

fn default_port() -> u16 {
    4200
}
fn default_host() -> String {
    "127.0.0.1".to_string()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            server_bin: None,
            port: default_port(),
            host: default_host(),
            engines: BTreeMap::new(),
        }
    }
}

impl Config {
    /// The executable to launch for `kind`.
    pub fn bin(&self, kind: EngineKind) -> String {
        let configured = self.engines.get(kind.id()).and_then(|e| e.bin.clone());
        let legacy = (kind == EngineKind::LlamaCpp)
            .then(|| self.server_bin.clone())
            .flatten();
        configured
            .or(legacy)
            .unwrap_or_else(|| kind.engine().default_bin().to_string())
    }

    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }
}

pub fn yllama_dir() -> Result<PathBuf> {
    Ok(dirs::home_dir()
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .ok_or_else(|| anyhow::anyhow!("cannot determine home directory; set $HOME"))?
        .join(".yllama"))
}

pub fn load() -> Result<Config> {
    let path = yllama_dir()?.join("config.toml");
    if !path.exists() {
        return Ok(Config::default());
    }
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).context("parsing ~/.yllama/config.toml")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_bins_default_legacy_and_override() {
        let cfg = Config::default();
        assert_eq!(cfg.bin(EngineKind::LlamaCpp), "llama-server");
        assert_eq!(cfg.bin(EngineKind::Mlx), "mlx_lm.server");

        let cfg: Config = toml::from_str(r#"server_bin = "/opt/llama-server""#).unwrap();
        assert_eq!(cfg.bin(EngineKind::LlamaCpp), "/opt/llama-server");
        assert_eq!(cfg.bin(EngineKind::Mlx), "mlx_lm.server");

        let cfg: Config = toml::from_str(
            r#"
            server_bin = "/opt/llama-server"
            [engines."llama.cpp"]
            bin = "/new/llama-server"
            [engines.mlx]
            bin = "/venv/bin/mlx_lm.server"
            "#,
        )
        .unwrap();
        assert_eq!(cfg.bin(EngineKind::LlamaCpp), "/new/llama-server");
        assert_eq!(cfg.bin(EngineKind::Mlx), "/venv/bin/mlx_lm.server");
    }
}
