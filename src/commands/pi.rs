use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::{commands::select_model, config::Config, deps, llamacpp, manifest, vibe_config};

/// Provider id written into pi's `models.json` and passed as `--provider`.
const PROVIDER: &str = "yllama";

pub async fn run(cfg: &Config, folder: Option<PathBuf>, extra_args: &[String]) -> Result<()> {
    let folder = folder.unwrap_or_else(|| std::env::current_dir().expect("no cwd"));

    // Check that pi binary is available
    deps::check_binary("pi").with_context(|| "pi binary not found on PATH")?;

    // Ensure server is running, auto-start if needed
    let model_name = if !llamacpp::is_running(cfg).await {
        println!("llama-server is not running — starting it...");
        let entries = manifest::load()?;
        let (entry, _) = select_model::select_model(&entries)?;
        println!("Auto-starting llama-server with model '{}'...", entry.name);
        let model_path = manifest::model_path(&entry);
        let mut child = llamacpp::spawn_daemon(cfg, &entry.name, &model_path, &entry.extra_args)?;
        print!("Waiting for server to be ready...");
        llamacpp::wait_for_ready(cfg, 60, &mut child).await?;
        println!(" done.");
        entry.name
    } else {
        // Server is already running — query live model from server
        let base_url = format!("http://{}:{}", cfg.host, cfg.port);
        let models = vibe_config::fetch_models(&base_url).await?;
        let entries = manifest::load()?;
        let ids: Vec<&str> = models.iter().filter_map(|m| m["id"].as_str()).collect();
        manifest::resolve_running_model_name(&ids, &entries)
            .context("no model found on running server")?
    };

    let base_url = format!("http://{}:{}", cfg.host, cfg.port);

    // Sync vibe config so the model is discoverable
    println!("Syncing configurations...");
    crate::commands::sync::run(cfg).await?;

    // pi's built-in `openai` provider speaks the Responses API, whose newer
    // input items (`additional_tools`, `configuration_update`) llama-server
    // rejects; its `llama.cpp` provider needs llama-server's router mode,
    // which yllama does not run. So declare our own provider in a private
    // PI_CODING_AGENT_DIR, on Chat Completions.
    let props = llamacpp::fetch_props(&base_url)
        .await
        .unwrap_or(Value::Null);
    let agent_dir = std::env::temp_dir().join("yllama-pi-config").join("agent");
    std::fs::create_dir_all(&agent_dir)
        .with_context(|| format!("creating {}", agent_dir.display()))?;
    let models_json_path = agent_dir.join("models.json");
    std::fs::write(
        &models_json_path,
        serde_json::to_string_pretty(&models_json(&base_url, &model_name, &props))?,
    )
    .with_context(|| format!("writing {}", models_json_path.display()))?;

    println!(
        "Launching pi in {} with model '{}'",
        folder.display(),
        model_name
    );
    use std::os::unix::process::CommandExt;
    let err = std::process::Command::new("pi")
        .current_dir(&folder)
        .arg("--provider")
        .arg(PROVIDER)
        .arg("--model")
        .arg(&model_name)
        .args(extra_args)
        .env("PI_CODING_AGENT_DIR", &agent_dir)
        .exec();
    anyhow::bail!("Failed to exec pi: {err}");
}

/// pi `models.json` declaring the running llama-server as provider
/// [`PROVIDER`]. Mirrors what pi's own `llama.cpp` provider sends to a router
/// server: Chat Completions, thinking toggled through the chat template's
/// `enable_thinking` rather than `reasoning_effort` (Qwen templates accept only
/// some effort values and ignore "off"), and the context size the server runs with.
fn models_json(base_url: &str, model_name: &str, props: &Value) -> Value {
    let template = props["chat_template"].as_str().unwrap_or_default();
    let reasoning = template.contains("enable_thinking");
    let vision = props["modalities"]["vision"].as_bool().unwrap_or(false);

    let mut compat = json!({
        "supportsStore": false,
        "supportsReasoningEffort": false,
        "supportsUsageInStreaming": true,
        "supportsStrictMode": false,
        "maxTokensField": "max_tokens",
    });
    let mut model = json!({
        "id": model_name,
        "reasoning": reasoning,
        "input": if vision { json!(["text", "image"]) } else { json!(["text"]) },
    });
    if let Some(ctx) = llamacpp::context_size(props) {
        model["contextWindow"] = json!(ctx);
        model["maxTokens"] = json!(ctx);
    }
    if reasoning {
        compat["thinkingFormat"] = json!("qwen-chat-template");
        model["thinkingLevelMap"] = json!({
            "off": "off", "minimal": null, "low": null,
            "medium": "medium", "high": null, "xhigh": null,
        });
    }
    model["compat"] = compat;

    json!({
        "providers": {
            PROVIDER: {
                "baseUrl": format!("{base_url}/v1"),
                "api": "openai-completions",
                "apiKey": "sk-local",
                "models": [model],
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(v: &Value) -> &Value {
        &v["providers"][PROVIDER]["models"][0]
    }

    #[test]
    fn uses_chat_completions_on_the_server() {
        let v = models_json("http://127.0.0.1:4200", "m", &Value::Null);
        let p = &v["providers"][PROVIDER];
        assert_eq!(p["api"], "openai-completions");
        assert_eq!(p["baseUrl"], "http://127.0.0.1:4200/v1");
        assert_eq!(model(&v)["id"], "m");
    }

    #[test]
    fn thinking_template_toggles_through_chat_template() {
        let props = json!({
            "chat_template": "{% if enable_thinking %}<think>{% endif %}",
            "default_generation_settings": { "n_ctx": 200192 },
            "modalities": { "vision": true },
        });
        let v = models_json("http://h:1", "m", &props);
        let m = model(&v);
        assert_eq!(m["reasoning"], true);
        assert_eq!(m["compat"]["thinkingFormat"], "qwen-chat-template");
        assert_eq!(m["compat"]["supportsReasoningEffort"], false);
        assert_eq!(m["thinkingLevelMap"]["off"], "off");
        assert_eq!(m["contextWindow"], 200192);
        assert_eq!(m["input"], json!(["text", "image"]));
    }

    #[test]
    fn plain_template_has_no_thinking_settings() {
        let props = json!({ "chat_template": "{{ messages }}" });
        let v = models_json("http://h:1", "m", &props);
        let m = model(&v);
        assert_eq!(m["reasoning"], false);
        assert!(m["thinkingLevelMap"].is_null());
        assert!(m["compat"]["thinkingFormat"].is_null());
        assert!(m["contextWindow"].is_null());
        assert_eq!(m["input"], json!(["text"]));
    }
}
