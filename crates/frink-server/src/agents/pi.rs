//! pi: a provider registered by an extension that `-e` loads for this
//! session.
//!
//! Its documentation, `custom-provider.md`. The other place for a
//! provider is `models.json` in the user's own folder, which is not ours
//! to write.

use serde_json::{json, Value};

use super::{Launch, Session, SessionFile, Target, KEY_ENV, NO_KEY};

const EXTENSION: &str = "frink-provider.ts";

/// Told to pi when the server does not say: its own fallback.
const UNKNOWN_CONTEXT: usize = 128_000;

/// The provider as `pi.registerProvider` takes it.
pub(crate) fn provider(target: &Target) -> Value {
    let mut input = vec!["text"];
    if target.images {
        input.push("image");
    }
    json!({
        "name": "Frink",
        "baseUrl": target.v1(),
        // `$NAME` is read from the environment when a request is made.
        "apiKey": match target.key {
            Some(_) => format!("${KEY_ENV}"),
            None => NO_KEY.to_string(),
        },
        "api": "openai-completions",
        "models": [{
            "id": target.model,
            "name": target.model,
            "reasoning": false,
            "input": input,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "contextWindow": target.context.unwrap_or(UNKNOWN_CONTEXT),
            "maxTokens": target.output().unwrap_or(16_384),
        }],
    })
}

pub(crate) fn environment(target: &Target) -> Vec<(&'static str, String)> {
    // Its update checks and its list of models come from its own site.
    let mut env = vec![("PI_OFFLINE", "1".to_string())];
    if let Some(key) = &target.key {
        env.push((KEY_ENV, key.clone()));
    }
    env
}

pub(super) fn prepare(target: &Target, session: &Session) -> Launch {
    Launch {
        program: "pi",
        args: [
            "-e",
            &session.dir.join(EXTENSION).display().to_string(),
            "--provider",
            "frink",
            "--model",
            &target.model,
        ]
        .map(str::to_string)
        .to_vec(),
        env: environment(target),
        env_remove: Vec::new(),
        files: vec![SessionFile {
            name: EXTENSION,
            contents: format!(
                "export default function (pi) {{\n  pi.registerProvider(\"frink\", {:#});\n}}\n",
                provider(target)
            ),
        }],
    }
}
