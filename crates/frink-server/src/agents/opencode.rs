//! opencode: its configuration in `OPENCODE_CONFIG_CONTENT`, which wins
//! over the user's and the project's files.
//!
//! <https://opencode.ai/docs/config> and <https://opencode.ai/docs/providers>.
//! The two major versions name the same settings differently. Version 2
//! normally hands the session to a server of its own that keeps running
//! in the background and never sees this environment, so it is told
//! `--standalone`, which version 1 does not have.

use serde_json::{json, Value};

use super::{Launch, Session, Target, KEY_ENV};

/// The one to assume when the program does not say: what its install
/// command gives.
const CURRENT_MAJOR: u32 = 2;

fn version_1(target: &Target, key: &str, limit: Option<Value>) -> Value {
    let name = format!("frink/{}", target.model);
    let mut model = json!({"name": target.model, "tool_call": true});
    if let Some(limit) = limit {
        model["limit"] = limit;
    }
    if target.images {
        model["attachment"] = json!(true);
        model["modalities"] = json!({"input": ["text", "image"], "output": ["text"]});
    }
    json!({
        "$schema": "https://opencode.ai/config.json",
        "model": name,
        // Titles, which may otherwise go to a small model of another provider.
        "small_model": name,
        "enabled_providers": ["frink"],
        "autoupdate": false,
        "share": "disabled",
        "provider": {"frink": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Frink",
            // Its own limits are five minutes, which a long prompt may pass.
            "options": {
                "baseURL": target.v1(),
                "apiKey": key,
                "timeout": false,
                "headerTimeout": false,
                "chunkTimeout": false,
            },
            "models": {target.model.as_str(): model},
        }},
    })
}

fn version_2(target: &Target, key: &str, limit: Option<Value>) -> Value {
    let name = format!("frink/{}", target.model);
    let mut input = vec!["text"];
    if target.images {
        input.push("image");
    }
    let mut model = json!({
        "name": target.model,
        "capabilities": {"tools": true, "input": input, "output": ["text"]},
    });
    if let Some(limit) = limit {
        model["limit"] = limit;
    }
    json!({
        "$schema": "https://opencode.ai/config.json",
        "model": name,
        "agents": {"title": {"model": name}},
        "update": "disable",
        "share": "disabled",
        "providers": {"frink": {
            "name": "Frink",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": target.v1(),
                "apiKey": key,
                "headerTimeout": false,
                "chunkTimeout": false,
            },
            "models": {target.model.as_str(): model},
        }},
    })
}

pub(super) fn prepare(target: &Target, session: &Session) -> Launch {
    let key = match target.key {
        Some(_) => format!("{{env:{KEY_ENV}}}"),
        None => target.key_or_none().to_string(),
    };
    let limit = target
        .context
        .zip(target.output())
        .map(|(context, output)| json!({"context": context, "output": output}));
    let current = session.major.unwrap_or(CURRENT_MAJOR) >= 2;
    let config = if current {
        version_2(target, &key, limit)
    } else {
        version_1(target, &key, limit)
    };
    let mut env = vec![
        ("OPENCODE_CONFIG_CONTENT", config.to_string()),
        ("OPENCODE_DISABLE_AUTOUPDATE", "1".to_string()),
        ("OPENCODE_DISABLE_MODELS_FETCH", "1".to_string()),
        ("OPENCODE_DISABLE_FREE_MODELS", "1".to_string()),
    ];
    if let Some(key) = &target.key {
        env.push((KEY_ENV, key.clone()));
    }
    Launch {
        program: "opencode",
        args: Vec::from_iter(current.then(|| "--standalone".to_string())),
        env,
        env_remove: Vec::new(),
        files: Vec::new(),
    }
}
