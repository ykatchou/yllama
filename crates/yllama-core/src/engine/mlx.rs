//! Apple's MLX via mlx-lm's `mlx_lm.server`: a model is a directory
//! (`config.json`, `*.safetensors`, tokenizer), Apple Silicon only.
//! OpenAI Chat Completions only — no Anthropic Messages API.

use std::path::Path;

use super::{
    basename, has_flag, Engine, EngineKind, Launch, LaunchSpec, ModelLayout, ReasoningLevel,
    ServerInfo,
};
use crate::manifest::{ModelEntry, ModelStore};

pub struct Mlx;

/// mlx_lm.server caps a request that names no `max_tokens` at 512 tokens,
/// which truncates agents mid-answer. llama-server has no such cap; match it
/// closely enough.
const DEFAULT_MAX_TOKENS: &str = "32768";

impl Mlx {
    /// The context window the model was trained for, from its `config.json`
    /// (`text_config` for multimodal checkpoints). mlx_lm.server doesn't
    /// report one: its KV cache simply grows.
    pub fn context_from_config(model_dir: &Path) -> Option<u64> {
        let text = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
        let config: serde_json::Value = serde_json::from_str(&text).ok()?;
        config["max_position_embeddings"]
            .as_u64()
            .or_else(|| config["text_config"]["max_position_embeddings"].as_u64())
    }
}

impl Mlx {
    /// The chat template shipped with the model: `chat_template.jinja`, or
    /// the `chat_template` key of `tokenizer_config.json`.
    pub fn chat_template(model_dir: &Path) -> Option<String> {
        if let Ok(t) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
            return Some(t);
        }
        let text = std::fs::read_to_string(model_dir.join("tokenizer_config.json")).ok()?;
        let config: serde_json::Value = serde_json::from_str(&text).ok()?;
        config["chat_template"].as_str().map(str::to_string)
    }
}

impl Engine for Mlx {
    fn kind(&self) -> EngineKind {
        EngineKind::Mlx
    }

    fn default_bin(&self) -> &'static str {
        "mlx_lm.server"
    }

    fn layout(&self) -> ModelLayout {
        ModelLayout::Directory
    }

    fn launch(&self, _store: &ModelStore, entry: &ModelEntry, spec: &LaunchSpec) -> Launch {
        let flags: Vec<String> = entry.extra_args.iter().chain(spec.extra).cloned().collect();

        let mut args = vec![
            "--model".to_string(),
            spec.model.to_string_lossy().into_owned(),
        ];
        if !has_flag(&flags, &["--host"]) {
            args.extend(["--host".to_string(), spec.host.to_string()]);
        }
        if !has_flag(&flags, &["--port"]) {
            args.extend(["--port".to_string(), spec.port.to_string()]);
        }
        if !has_flag(&flags, &["--max-tokens"]) {
            args.extend(["--max-tokens".to_string(), DEFAULT_MAX_TOKENS.to_string()]);
        }
        // Thinking is a chat-template switch here, not a server flag. Templates
        // that know it (Qwen3.x and kin) think by default, so only "off" needs
        // saying; others ignore the extra variable.
        if spec.reasoning == Some(ReasoningLevel::Off)
            && !has_flag(&flags, &["--chat-template-args"])
        {
            args.extend([
                "--chat-template-args".to_string(),
                r#"{"enable_thinking":false}"#.to_string(),
            ]);
        }
        args.extend(flags);
        Launch {
            args,
            notes: vec![],
            hints: vec![],
        }
    }

    /// `mlx_lm.server` is a Python entry point: `ps` shows the interpreter
    /// first (`python3 …/bin/mlx_lm.server …`), or `python -m mlx_lm.server`.
    fn match_process(&self, argv: &[String], bin: &str) -> Option<usize> {
        let script = basename(bin);
        for (i, arg) in argv.iter().enumerate().take(3) {
            if basename(arg) == script {
                return Some(i + 1);
            }
            if arg == "-m" && argv.get(i + 1).map(String::as_str) == Some("mlx_lm.server") {
                return Some(i + 2);
            }
        }
        None
    }

    /// mlx_lm.server loads whatever a request names that isn't the model it
    /// holds (an HF repo id, a path): naming the served path keeps it on it.
    fn request_model(&self, name: &str, model: Option<&Path>) -> String {
        model.map_or_else(|| name.to_string(), |m| m.to_string_lossy().into_owned())
    }

    fn model_arg<'a>(&self, args: &'a [String]) -> Option<&'a str> {
        args.iter()
            .position(|a| a == "--model")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
            .or_else(|| args.iter().find_map(|a| a.strip_prefix("--model=")))
    }

    fn ready_path(&self) -> &'static str {
        "/health"
    }

    fn local_info(&self, model: &Path) -> ServerInfo {
        ServerInfo {
            context_size: Self::context_from_config(model),
            slots: None,
            // mlx-lm is text-only; VLMs need mlx-vlm.
            vision: Some(false),
            chat_template: Self::chat_template(model),
        }
    }

    fn speaks_anthropic(&self) -> bool {
        false
    }

    fn diagnose(&self, log: &str) -> Option<String> {
        if log.contains("No module named 'mlx") || log.contains("libmlx") {
            return Some(
                "MLX itself failed to load. It only runs on Apple Silicon (arm64 macOS);\n\
                 reinstall it with `uv tool install --force mlx-lm`."
                    .to_string(),
            );
        }
        if log.contains("Model type") && log.contains("not supported") {
            return Some(
                "This mlx-lm doesn't know the model's architecture yet — upgrade it:\n\n  \
                 uv tool upgrade mlx-lm   # or: pip install -U mlx-lm"
                    .to_string(),
            );
        }
        None
    }

    fn install_hint(&self) -> String {
        "mlx-lm (Apple Silicon only):\n\n  \
         uv tool install mlx-lm      # or: pipx install mlx-lm / pip install mlx-lm\n\n  \
         Verify: `mlx_lm.server --help` should display usage info."
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn entry(extra: &[&str]) -> ModelEntry {
        serde_json::from_value(serde_json::json!({
            "name": "q", "hf_url": "", "filename": "mlx/q",
            "downloaded": true, "size_bytes": 1, "engine": "mlx",
            "extra_args": extra,
        }))
        .unwrap()
    }

    fn spec<'a>(reasoning: Option<ReasoningLevel>, extra: &'a [String]) -> LaunchSpec<'a> {
        LaunchSpec {
            model: Path::new("/models/mlx/q"),
            host: "127.0.0.1",
            port: 4200,
            threads: Some(6),
            reasoning,
            extra,
        }
    }

    #[test]
    fn launch_without_reasoning_turns_thinking_off() {
        let store = ModelStore::new("/models");
        let extra = strs(&["--temp", "0.7"]);
        let launch = Mlx.launch(
            &store,
            &entry(&["--top-k", "20"]),
            &spec(Some(ReasoningLevel::Off), &extra),
        );
        assert_eq!(
            launch.args,
            strs(&[
                "--model",
                "/models/mlx/q",
                "--host",
                "127.0.0.1",
                "--port",
                "4200",
                "--max-tokens",
                "32768",
                "--chat-template-args",
                r#"{"enable_thinking":false}"#,
                "--top-k",
                "20",
                "--temp",
                "0.7",
            ])
        );
    }

    #[test]
    fn launch_with_reasoning_and_caller_overrides() {
        let store = ModelStore::new("/models");
        let extra = strs(&["--port", "4300", "--max-tokens", "1000"]);
        let launch = Mlx.launch(
            &store,
            &entry(&[]),
            &spec(Some(ReasoningLevel::High), &extra),
        );
        assert!(!launch.args.contains(&"4200".to_string()));
        assert!(!launch.args.contains(&"32768".to_string()));
        assert!(!launch.args.contains(&"--chat-template-args".to_string()));
    }

    #[test]
    fn recognises_python_entry_points() {
        let shebang = strs(&[
            "/opt/homebrew/Cellar/python/bin/python3.12",
            "/Users/me/.local/bin/mlx_lm.server",
            "--model",
            "/m/q",
        ]);
        assert_eq!(Mlx.match_process(&shebang, "mlx_lm.server"), Some(2));
        assert_eq!(Mlx.model_arg(&shebang[2..]), Some("/m/q"));

        let module = strs(&["python", "-m", "mlx_lm.server", "--model=/m/q"]);
        assert_eq!(Mlx.match_process(&module, "mlx_lm.server"), Some(3));
        assert_eq!(Mlx.model_arg(&module[3..]), Some("/m/q"));

        let other = strs(&["python", "-m", "http.server"]);
        assert_eq!(Mlx.match_process(&other, "mlx_lm.server"), None);
    }

    #[test]
    fn context_from_config_json() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Mlx::context_from_config(dir.path()), None);
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config": {"max_position_embeddings": 262144}}"#,
        )
        .unwrap();
        assert_eq!(Mlx::context_from_config(dir.path()), Some(262144));
    }

    #[test]
    fn chat_template_from_tokenizer_config() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Mlx::chat_template(dir.path()), None);
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template": "{% if enable_thinking %}x{% endif %}"}"#,
        )
        .unwrap();
        let info = Mlx.local_info(dir.path());
        assert!(info.chat_template.unwrap().contains("enable_thinking"));
        assert_eq!(info.vision, Some(false));
    }
}
