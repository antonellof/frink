//! Codex: a provider of this session's own, given with `-c`.
//!
//! <https://developers.openai.com/codex/config-reference>. `-c` wins over
//! `~/.codex/config.toml`, and nothing is written there. The key is never
//! in an argument: the provider names the variable that holds it.

use super::{Launch, Session, Target, KEY_ENV};

/// A TOML basic string, which every JSON string is.
fn toml(value: &str) -> String {
    serde_json::Value::from(value).to_string()
}

pub(super) fn prepare(target: &Target, _: &Session) -> Launch {
    let provider = |field: &str| format!("model_providers.frink.{field}");
    let mut settings = vec![
        ("model".to_string(), toml(&target.model)),
        ("model_provider".into(), toml("frink")),
        (provider("name"), toml("Frink")),
        (provider("base_url"), toml(&target.v1())),
        (provider("wire_api"), toml("responses")),
        (provider("requires_openai_auth"), "false".into()),
        (provider("supports_websockets"), "false".into()),
        // An hour: a long prompt on a local model may be silent for
        // minutes, and asking again would start it over.
        (provider("stream_idle_timeout_ms"), "3600000".into()),
        ("web_search".into(), toml("disabled")),
        ("check_for_update_on_startup".into(), "false".into()),
        ("analytics.enabled".into(), "false".into()),
        ("feedback.enabled".into(), "false".into()),
    ];
    if let Some(context) = target.context {
        settings.push(("model_context_window".into(), context.to_string()));
        settings.push((
            "model_auto_compact_token_limit".into(),
            (context * 4 / 5).to_string(),
        ));
    }
    let mut env = Vec::new();
    if let Some(key) = &target.key {
        settings.push((provider("env_key"), toml(KEY_ENV)));
        env.push((KEY_ENV, key.clone()));
    }
    Launch {
        program: "codex",
        args: settings
            .into_iter()
            .flat_map(|(name, value)| ["-c".to_string(), format!("{name}={value}")])
            .collect(),
        env,
        env_remove: Vec::new(),
        files: Vec::new(),
    }
}
