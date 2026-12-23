//! oMLX (jundot/omlx): an MLX server for Apple Silicon with continuous
//! batching, a paged SSD prompt cache, native MTP and per-model settings.
//! It serves a *directory of models* (`--model-dir`, one subdirectory per
//! model, the subdirectory name being the model id) and loads a model on the
//! first request that names it. OpenAI and Anthropic APIs.

use std::path::Path;

use super::{
    basename, has_flag, Engine, EngineKind, Launch, LaunchSpec, Mlx, ModelLayout, ReasoningLevel,
    ServerInfo,
};
use crate::manifest::{ModelEntry, ModelStore};

pub struct Omlx;

/// What oMLX names its process once it has started (`setproctitle`).
const PROCESS_TITLE: &str = "omlx-server";

impl Engine for Omlx {
    fn kind(&self) -> EngineKind {
        EngineKind::Omlx
    }

    fn default_bin(&self) -> &'static str {
        "omlx"
    }

    fn layout(&self) -> ModelLayout {
        ModelLayout::Directory
    }

    fn launch(&self, _store: &ModelStore, entry: &ModelEntry, spec: &LaunchSpec) -> Launch {
        let flags: Vec<String> = entry.extra_args.iter().chain(spec.extra).cloned().collect();

        let mut args = vec!["serve".to_string()];
        if !has_flag(&flags, &["--model-dir"]) {
            // The model's parent: oMLX scans it for model subdirectories.
            let dir = spec.model.parent().unwrap_or(spec.model);
            args.extend([
                "--model-dir".to_string(),
                dir.to_string_lossy().into_owned(),
            ]);
        }
        if !has_flag(&flags, &["--host"]) {
            args.extend(["--host".to_string(), spec.host.to_string()]);
        }
        if !has_flag(&flags, &["--port"]) {
            args.extend(["--port".to_string(), spec.port.to_string()]);
        }
        // No web UI: yllama runs it as a background service.
        if !has_flag(&flags, &["--headless"]) {
            args.push("--headless".to_string());
        }
        args.extend(flags);

        let mut hints =
            vec!["oMLX loads the model on its first request, so that one is slow.".to_string()];
        if spec.reasoning == Some(ReasoningLevel::Off) {
            hints.push(
                "oMLX sets thinking per model (`enable_thinking` in \
                 ~/.omlx/model_settings.json) or per request — not at launch."
                    .to_string(),
            );
        }
        Launch {
            args,
            notes: vec![],
            hints,
        }
    }

    /// Before `setproctitle` runs, `ps` shows the Python entry point
    /// (`python3.11 …/bin/omlx serve …`); after, only `omlx-server`.
    fn match_process(&self, argv: &[String], bin: &str) -> Option<usize> {
        if basename(argv.first()?) == PROCESS_TITLE {
            return Some(1);
        }
        let script = basename(bin);
        argv.iter().take(3).enumerate().find_map(|(i, arg)| {
            (basename(arg) == script && argv.get(i + 1).map(String::as_str) == Some("serve"))
                .then_some(i + 2)
        })
    }

    /// Only the models directory is on the command line, not the model.
    fn model_arg<'a>(&self, _args: &'a [String]) -> Option<&'a str> {
        None
    }

    /// The subdirectory name inside `--model-dir`.
    fn request_model(&self, name: &str, model: Option<&Path>) -> String {
        model
            .and_then(|m| m.file_name())
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| name.to_string())
    }

    /// 503 while pinned models preload, 200 once requests are served.
    fn ready_path(&self) -> &'static str {
        "/health"
    }

    fn local_info(&self, model: &Path) -> ServerInfo {
        ServerInfo {
            context_size: Mlx::context_from_config(model),
            slots: None,
            vision: None,
            chat_template: Mlx::chat_template(model),
        }
    }

    fn speaks_anthropic(&self) -> bool {
        true
    }

    fn diagnose(&self, log: &str) -> Option<String> {
        if log.contains("not supported") && log.contains("odel type") {
            return Some(
                "This oMLX doesn't know the model's architecture yet — upgrade it:\n\n  \
                 brew upgrade jundot/omlx/omlx"
                    .to_string(),
            );
        }
        None
    }

    fn install_hint(&self) -> String {
        "oMLX (Apple Silicon, macOS 15+):\n\n  \
         brew tap jundot/omlx https://github.com/jundot/omlx\n  \
         brew trust jundot/omlx\n  \
         brew install jundot/omlx/omlx\n\n  \
         Verify: `omlx serve --help` should display usage info."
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
            "name": "q", "hf_url": "", "filename": "mlx/Qwen4-oQ4e",
            "downloaded": true, "size_bytes": 1, "engine": "omlx",
            "extra_args": extra,
        }))
        .unwrap()
    }

    fn spec<'a>(extra: &'a [String]) -> LaunchSpec<'a> {
        LaunchSpec {
            model: Path::new("/models/mlx/Qwen4-oQ4e"),
            host: "127.0.0.1",
            port: 4200,
            threads: Some(6),
            reasoning: Some(ReasoningLevel::Off),
            extra,
        }
    }

    #[test]
    fn launch_serves_the_parent_directory() {
        let store = ModelStore::new("/models");
        let extra = strs(&["--max-concurrent-requests", "2"]);
        let launch = Omlx.launch(&store, &entry(&[]), &spec(&extra));
        assert_eq!(
            launch.args,
            strs(&[
                "serve",
                "--model-dir",
                "/models/mlx",
                "--host",
                "127.0.0.1",
                "--port",
                "4200",
                "--headless",
                "--max-concurrent-requests",
                "2",
            ])
        );
        assert_eq!(launch.hints.len(), 2);
    }

    #[test]
    fn caller_flags_override_defaults() {
        let store = ModelStore::new("/models");
        let extra = strs(&["--port=4300", "--model-dir", "/elsewhere"]);
        let launch = Omlx.launch(&store, &entry(&[]), &spec(&extra));
        assert!(!launch.args.contains(&"4200".to_string()));
        assert!(!launch.args.contains(&"/models/mlx".to_string()));
        assert_eq!(Omlx.bind_override(&launch.args).1, Some(4300));
    }

    #[test]
    fn requests_name_the_model_directory() {
        let path = Path::new("/models/mlx/Qwen4-oQ4e");
        assert_eq!(Omlx.request_model("q", Some(path)), "Qwen4-oQ4e");
        assert_eq!(Omlx.request_model("q", None), "q");
    }

    #[test]
    fn recognises_the_process_before_and_after_retitling() {
        assert_eq!(Omlx.match_process(&strs(&["omlx-server"]), "omlx"), Some(1));
        let script = strs(&[
            "/opt/homebrew/opt/python@3.11/bin/python3.11",
            "/opt/homebrew/bin/omlx",
            "serve",
            "--port",
            "4200",
        ]);
        assert_eq!(Omlx.match_process(&script, "omlx"), Some(3));
        let other = strs(&["/opt/homebrew/bin/omlx", "stop"]);
        assert_eq!(Omlx.match_process(&other, "omlx"), None);
    }
}
