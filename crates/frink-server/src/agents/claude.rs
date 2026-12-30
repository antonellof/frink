//! Claude Code: the environment, and a `--settings` file that repeats it.
//!
//! <https://code.claude.com/docs/en/env-vars> and
//! <https://code.claude.com/docs/en/model-config>. An `env` block in the
//! user's settings file wins over the environment, and `--settings` wins
//! over that block, so the variables are given in both places.

use serde_json::{json, Map, Value};

use super::{Launch, Session, SessionFile, Target};

const SETTINGS: &str = "claude-settings.json";

/// Every name a request can be made under. All are the one local model.
const MODELS: &[&str] = &[
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
    "CLAUDE_CODE_AUTO_MODE_MODEL",
];

const FIXED: &[(&str, &str)] = &[
    // An agent file that names a model of its own gets the local one too.
    ("CLAUDE_CODE_SUBAGENT_MODEL_FORCE", "1"),
    // Update checks, telemetry, error reports, feedback, release notes.
    ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ("DISABLE_TELEMETRY", "1"),
    ("DISABLE_ERROR_REPORTING", "1"),
    ("DISABLE_AUTOUPDATER", "1"),
    ("CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL", "1"),
    // A title costs a request of its own.
    ("CLAUDE_CODE_DISABLE_TERMINAL_TITLE", "1"),
    // A line that changes at the start of every prompt, which would have
    // the server read the whole conversation again.
    ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0"),
    ("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1"),
    // A long prompt on a local model may be silent for minutes.
    ("API_TIMEOUT_MS", "0"),
    ("API_FORCE_IDLE_TIMEOUT", "0"),
];

/// Set to nothing, which Claude Code reads as unset, so that the user's
/// settings file cannot send the session elsewhere or add a key to it.
const CLEARED: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_CUSTOM_HEADERS",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_ANTHROPIC_AWS",
    "CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
];

/// The name to ask for. Claude Code knows the context of a model by its
/// name, and takes the server's word only for a name it does not know.
/// The server answers whatever name a request has.
pub(crate) fn model_name(served: &str) -> &str {
    let lower = served.to_ascii_lowercase();
    let known = ["claude", "opus", "sonnet", "haiku", "fable", "[1m]"];
    if known.iter().any(|word| lower.contains(word)) {
        "local"
    } else {
        served
    }
}

/// All of the environment but the key.
pub(crate) fn environment(target: &Target) -> Vec<(&'static str, String)> {
    let model = model_name(&target.model);
    let mut env = vec![("ANTHROPIC_BASE_URL", target.base.clone())];
    env.extend(MODELS.iter().map(|name| (*name, model.to_string())));
    if let Some(context) = target.context {
        env.push(("CLAUDE_CODE_MAX_CONTEXT_TOKENS", context.to_string()));
    }
    if let Some(output) = target.output() {
        env.push(("CLAUDE_CODE_MAX_OUTPUT_TOKENS", output.to_string()));
    }
    env.extend(FIXED.iter().map(|(name, value)| (*name, value.to_string())));
    env
}

pub(super) fn prepare(target: &Target, session: &Session) -> Launch {
    let model = model_name(&target.model);
    let mut env = environment(target);
    env.push(("ANTHROPIC_AUTH_TOKEN", target.key_or_none().to_string()));

    let mut block: Map<String, Value> = env
        .iter()
        .map(|(name, value)| (name.to_string(), json!(value)))
        .collect();
    block.extend(CLEARED.iter().map(|name| (name.to_string(), json!(""))));
    let settings = json!({"model": model, "env": block});

    Launch {
        program: "claude",
        args: vec![
            "--settings".into(),
            session.dir.join(SETTINGS).display().to_string(),
        ],
        env,
        env_remove: CLEARED.to_vec(),
        files: vec![SessionFile {
            name: SETTINGS,
            contents: format!("{settings:#}\n"),
        }],
    }
}
