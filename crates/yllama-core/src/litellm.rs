//! LiteLLM proxy config generation.
//!
//! llama.cpp keeps `enable_thinking` and the sampler settings on the
//! *request*, not the loaded weights, so one running server can serve both
//! presets. Each preset becomes a `model_name` the client picks from its own
//! model list — that makes the model picker in Claude Code / pi the mode
//! switch, with no server restart and no reload of the GGUF.

/// A named sampling + reasoning bundle exposed as its own LiteLLM alias.
pub struct Preset {
    /// Suffix appended to the upstream model id to form the alias.
    pub suffix: &'static str,
    /// `enable_thinking` value forwarded to the chat template.
    pub thinking: bool,
    /// Reasoning effort, only meaningful when `thinking` is true. The Qwen3.x
    /// template accepts `xhigh` | `medium` | `low` and raises on anything else.
    pub reasoning_effort: Option<&'static str>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub repeat_penalty: f64,
}

/// Qwen3.x recommended presets. Thinking mode wants high entropy (long CoT
/// self-corrects, and reasoning legitimately repeats terms, so no presence
/// penalty). Instruct mode has no reasoning pass to catch a wrong turn, so it
/// samples tighter and leans on a presence penalty to stop long-form looping.
pub const PRESETS: &[Preset] = &[
    Preset {
        suffix: "think",
        thinking: true,
        reasoning_effort: Some("xhigh"),
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 0.0,
        repeat_penalty: 1.0,
    },
    Preset {
        suffix: "instruct",
        thinking: false,
        reasoning_effort: None,
        temperature: 0.7,
        top_p: 0.80,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 1.5,
        repeat_penalty: 1.0,
    },
];

/// llama.cpp reports the loaded model's id as its full filesystem path (e.g.
/// `/Users/me/.yllama/models/Qwen3.8-27B-UD-Q4_K_M.gguf`). That is unusable as
/// a LiteLLM `model_name`, since the alias has to be typeable in a client's
/// `/model` picker. Reduce it to the bare file stem; ids that are not paths are
/// passed through untouched. The server accepts any `model` field on the
/// request (it only ever has one set of weights loaded), so the shortened name
/// is safe to send upstream too.
pub fn alias_base(id: &str) -> &str {
    id.rsplit('/')
        .next()
        .unwrap_or(id)
        .strip_suffix(".gguf")
        .unwrap_or_else(|| id.rsplit('/').next().unwrap_or(id))
}

/// Emit the plain passthrough alias plus one alias per preset, for every model
/// the server reports.
pub fn build_config(base_url: &str, models: &[serde_json::Value]) -> String {
    let mut lines = vec!["model_list:".to_string()];

    for m in models {
        let base = alias_base(m["id"].as_str().unwrap_or("unknown"));

        // Plain passthrough: server-side defaults, no sampling overrides.
        lines.push(format!("  - model_name: {base}"));
        lines.push("    litellm_params:".to_string());
        lines.push(format!("      model: openai/{base}"));
        lines.push(format!("      api_base: {base_url}/v1"));
        lines.push("      api_key: \"none\"".to_string());

        for p in PRESETS {
            lines.push(format!("  - model_name: {base}-{}", p.suffix));
            lines.push("    litellm_params:".to_string());
            lines.push(format!("      model: openai/{base}"));
            lines.push(format!("      api_base: {base_url}/v1"));
            lines.push("      api_key: \"none\"".to_string());
            // OpenAI-standard params: safe at the top level, where LiteLLM
            // recognises them and `drop_params` leaves them alone.
            lines.push(format!("      temperature: {:?}", p.temperature));
            lines.push(format!("      top_p: {:?}", p.top_p));
            lines.push(format!("      presence_penalty: {:?}", p.presence_penalty));
            // Everything llama.cpp-specific goes in extra_body — `drop_params`
            // would strip these as unknown if they sat at the top level.
            lines.push("      extra_body:".to_string());
            lines.push(format!("        top_k: {}", p.top_k));
            lines.push(format!("        min_p: {:?}", p.min_p));
            lines.push(format!("        repeat_penalty: {:?}", p.repeat_penalty));
            if let Some(effort) = p.reasoning_effort {
                lines.push(format!("        reasoning_effort: {effort}"));
            }
            lines.push("        chat_template_kwargs:".to_string());
            lines.push(format!("          enable_thinking: {}", p.thinking));
        }
    }

    lines.push(String::new());
    lines.push("litellm_settings:".to_string());
    lines.push("  drop_params: true".to_string());
    lines.push(String::new());

    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config(ids: &[&str]) -> String {
        build_config(
            "http://localhost:8080",
            &ids.iter().map(|id| json!({ "id": id })).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn generates_model_list() {
        let cfg = config(&["gemma-4-26B", "llama-3.2-3B"]);
        assert!(cfg.contains("model_list:"));
        assert!(cfg.contains("model_name: gemma-4-26B"));
        assert!(cfg.contains("model_name: llama-3.2-3B"));
    }

    #[test]
    fn uses_openai_model_prefix_and_v1_base() {
        let cfg = config(&["my-model"]);
        assert!(cfg.contains("model: openai/my-model"));
        assert!(cfg.contains("api_base: http://localhost:8080/v1"));
        assert!(cfg.contains("drop_params: true"));
    }

    #[test]
    fn empty_model_list() {
        let cfg = config(&[]);
        assert!(cfg.contains("model_list:"));
        assert!(!cfg.contains("model_name:"));
    }

    #[test]
    fn emits_one_alias_per_preset_plus_passthrough() {
        let cfg = config(&["my-model"]);
        assert!(cfg.contains("model_name: my-model\n"));
        assert!(cfg.contains("model_name: my-model-think"));
        assert!(cfg.contains("model_name: my-model-instruct"));
        assert_eq!(cfg.matches("model_name:").count(), 3);
    }

    #[test]
    fn presets_carry_opposing_thinking_flags() {
        let cfg = config(&["m"]);
        assert!(cfg.contains("enable_thinking: true"));
        assert!(cfg.contains("enable_thinking: false"));
    }

    #[test]
    fn thinking_preset_uses_high_entropy_sampling() {
        let cfg = config(&["m"]);
        let think = cfg.split("model_name: m-think").nth(1).unwrap();
        let think = think.split("model_name:").next().unwrap();
        assert!(think.contains("temperature: 1.0"));
        assert!(think.contains("top_p: 0.95"));
        assert!(think.contains("presence_penalty: 0.0"));
        assert!(think.contains("reasoning_effort: xhigh"));
    }

    #[test]
    fn instruct_preset_uses_tight_sampling_and_presence_penalty() {
        let cfg = config(&["m"]);
        let inst = cfg.split("model_name: m-instruct").nth(1).unwrap();
        assert!(inst.contains("temperature: 0.7"));
        assert!(inst.contains("top_p: 0.8"));
        assert!(inst.contains("presence_penalty: 1.5"));
        assert!(!inst.contains("reasoning_effort"));
    }

    #[test]
    fn both_presets_override_min_p_default() {
        // llama.cpp defaults min_p to 0.05; both Qwen presets want 0.0
        let cfg = config(&["m"]);
        assert_eq!(cfg.matches("min_p: 0.0").count(), 2);
        assert!(!cfg.contains("min_p: 0.05"));
    }

    #[test]
    fn llamacpp_only_params_live_in_extra_body() {
        let cfg = config(&["m"]);
        for chunk in cfg.split("      extra_body:").skip(1) {
            let chunk = chunk.split("  - model_name:").next().unwrap();
            assert!(chunk.contains("top_k:"));
            assert!(chunk.contains("min_p:"));
            assert!(chunk.contains("chat_template_kwargs:"));
        }
        assert!(cfg.contains("      temperature: "));
        assert!(cfg.contains("      presence_penalty: "));
    }

    #[test]
    fn alias_base_strips_path_and_gguf_extension() {
        assert_eq!(
            alias_base("/Users/me/.yllama/models/Qwen3.8-27B-UD-Q4_K_M.gguf"),
            "Qwen3.8-27B-UD-Q4_K_M"
        );
        assert_eq!(alias_base("my-model"), "my-model");
        assert_eq!(alias_base("/tmp/models/foo"), "foo");
    }

    #[test]
    fn aliases_are_typeable_for_a_model_picker() {
        let cfg = config(&["/Users/me/.yllama/models/Qwen3.8-27B-UD-Q4_K_M.gguf"]);
        assert!(cfg.contains("model_name: Qwen3.8-27B-UD-Q4_K_M-think"));
        assert!(!cfg.contains("model_name: /Users"));
        assert!(!cfg.contains("openai//"));
    }
}
