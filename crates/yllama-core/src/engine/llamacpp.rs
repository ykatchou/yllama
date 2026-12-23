//! llama.cpp's `llama-server`: GGUF models, `/health`, `/props`.

#[cfg(test)]
use super::ReasoningLevel;
use super::{has_flag, Engine, EngineKind, Launch, LaunchSpec, ModelLayout, ServerInfo};
use crate::manifest::{ModelEntry, ModelStore};
use crate::serve;

pub struct LlamaCpp;

impl Engine for LlamaCpp {
    fn kind(&self) -> EngineKind {
        EngineKind::LlamaCpp
    }

    fn default_bin(&self) -> &'static str {
        "llama-server"
    }

    fn layout(&self) -> ModelLayout {
        ModelLayout::GgufFile
    }

    fn launch(&self, store: &ModelStore, entry: &ModelEntry, spec: &LaunchSpec) -> Launch {
        // Model defaults, reasoning, caller flags, then MTP / drafter / projector.
        let merged = serve::server_args_with(store, entry, spec.reasoning, spec.extra);

        let mut args = vec!["-m".to_string(), spec.model.to_string_lossy().into_owned()];
        // The caller resolves the bind address over the same flags, so ours
        // are only needed when the flags don't carry their own.
        if !has_flag(&merged.args, &["--host"]) {
            args.extend(["--host".to_string(), spec.host.to_string()]);
        }
        if !has_flag(&merged.args, &["--port"]) {
            args.extend(["--port".to_string(), spec.port.to_string()]);
        }
        if let Some(threads) = spec.threads {
            args.extend(["-t".to_string(), threads.to_string()]);
        }
        args.extend(merged.args);
        Launch {
            args,
            notes: merged.notes,
            hints: vec![],
        }
    }

    fn model_arg<'a>(&self, args: &'a [String]) -> Option<&'a str> {
        args.iter()
            .position(|a| a == "-m" || a == "--model")
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    fn ready_path(&self) -> &'static str {
        // 503 while the model loads, 200 once it serves.
        "/health"
    }

    fn info_path(&self) -> Option<&'static str> {
        Some("/props")
    }

    fn parse_info(&self, props: &serde_json::Value) -> ServerInfo {
        ServerInfo {
            context_size: props["default_generation_settings"]["n_ctx"].as_u64(),
            slots: props["total_slots"].as_u64(),
            vision: props["modalities"]["vision"].as_bool(),
            chat_template: props["chat_template"].as_str().map(str::to_string),
        }
    }

    fn speaks_anthropic(&self) -> bool {
        true
    }

    fn diagnose(&self, log: &str) -> Option<String> {
        // An *empty* architecture means the GGUF has no metadata block at all —
        // typically a ComfyUI/stable-diffusion export. No llama.cpp build can load
        // it, so the "upgrade" advice below would send the user in circles.
        if log.contains("unknown model architecture: ''") {
            return Some(
                "That GGUF carries no architecture metadata, so llama-server can't identify\nit as a model. Quants exported for ComfyUI / stable-diffusion.cpp look like this\n(image-generation models): tensors kept, metadata dropped.\n\nUpgrading llama.cpp will not help — it has no code path for these. Run it with\nstable-diffusion.cpp or ComfyUI, and `yllama models delete <name>` to drop it\nfrom the cache."
                    .to_string(),
            );
        }

        if !log.contains("unknown model architecture") {
            return None;
        }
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
    }

    fn install_hint(&self) -> String {
        const FROM_SOURCE: &str =
            "git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp\n  \
             cmake -B build && cmake --build build --config Release -t llama-server";
        let (platform, install_cmd) = if cfg!(target_os = "macos") {
            ("macOS", "brew install llama.cpp")
        } else if cfg!(target_os = "linux") {
            (
                "Linux",
                "sudo apt install llama.cpp   # Debian/Ubuntu\n  sudo dnf install llama.cpp   # Fedora",
            )
        } else {
            ("your OS", "install llama.cpp")
        };
        format!(
            "llama.cpp ({platform}):\n\n  {install_cmd}\n\n\
             Alternatively, build from source:\n  {FROM_SOURCE}\n  \
             and put build/bin/llama-server on your PATH.\n\n  \
             Verify: `llama-server --help` should display usage info."
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn entry() -> ModelEntry {
        serde_json::from_value(serde_json::json!({
            "name": "m", "hf_url": "", "filename": "m.gguf",
            "downloaded": true, "size_bytes": 1,
        }))
        .unwrap()
    }

    fn spec<'a>(extra: &'a [String]) -> LaunchSpec<'a> {
        LaunchSpec {
            model: Path::new("/models/m.gguf"),
            host: "127.0.0.1",
            port: 4200,
            threads: Some(6),
            reasoning: Some(ReasoningLevel::Off),
            extra,
        }
    }

    #[test]
    fn launch_puts_model_bind_and_threads_first() {
        let store = ModelStore::new("/models");
        let extra = strs(&["-c", "4096"]);
        let launch = LlamaCpp.launch(&store, &entry(), &spec(&extra));
        assert_eq!(
            launch.args,
            strs(&[
                "-m",
                "/models/m.gguf",
                "--host",
                "127.0.0.1",
                "--port",
                "4200",
                "-t",
                "6",
                "--reasoning",
                "off",
                "-c",
                "4096"
            ])
        );
    }

    #[test]
    fn caller_port_replaces_ours() {
        let store = ModelStore::new("/models");
        let extra = strs(&["--port=4300"]);
        let launch = LlamaCpp.launch(&store, &entry(), &spec(&extra));
        assert!(!launch.args.contains(&"4200".to_string()));
        assert!(launch.args.contains(&"--port=4300".to_string()));
    }

    #[test]
    fn process_and_model_arg() {
        let argv = strs(&["/opt/homebrew/bin/llama-server", "-m", "/m/a.gguf"]);
        assert_eq!(LlamaCpp.match_process(&argv, "llama-server"), Some(1));
        assert_eq!(
            LlamaCpp.match_process(&argv, "/usr/bin/llama-server"),
            Some(1)
        );
        let helper = strs(&["/usr/bin/llama-server-helper", "x"]);
        assert_eq!(LlamaCpp.match_process(&helper, "llama-server"), None);
        assert_eq!(LlamaCpp.model_arg(&argv[1..]), Some("/m/a.gguf"));
    }

    #[test]
    fn props_become_server_info() {
        let info = LlamaCpp.parse_info(&serde_json::json!({
            "default_generation_settings": {"n_ctx": 8192},
            "total_slots": 2,
            "modalities": {"vision": true},
            "chat_template": "{{ x }}",
        }));
        assert_eq!(info.context_size, Some(8192));
        assert_eq!(info.slots, Some(2));
        assert_eq!(info.vision, Some(true));
        assert_eq!(info.chat_template.as_deref(), Some("{{ x }}"));
    }

    #[test]
    fn diagnose_known_failures() {
        assert!(LlamaCpp
            .diagnose("unknown model architecture: ''")
            .unwrap()
            .contains("stable-diffusion.cpp"));
        assert!(LlamaCpp
            .diagnose("unknown model architecture: 'qwen9'")
            .unwrap()
            .contains("out of date"));
        assert!(LlamaCpp.diagnose("all good").is_none());
    }
}
