//! What llama.cpp tells the model about `tool_choice`
//! (`common_chat_tool_choice::prompt_hint`, `common/chat.cpp`): a sentence
//! at the end of the last user message, where the request offers tools and
//! disables them or names one. It is part of the prompt a new turn is asked
//! for with, so a continued message gets none.
//!
//! `frink_models::chat_template::reshape` puts it in, where upstream does.
//! On by default, as upstream. `--prompt-hints off` and a request's
//! `prompt_hints: false` turn it off.

use std::borrow::Cow;

use crate::chat_request::ToolChoice;

/// Env var `--prompt-hints` lowers to.
pub(crate) const PROMPT_HINTS_ENV: &str = "FRINK_PROMPT_HINTS";

const DISABLED: &str = "Tool calling is disabled for this response. Answer the user directly. \
                        If you need a tool to answer, say that you cannot access it.";

/// `--prompt-hints`, in the spellings upstream takes
/// (`common/arg.cpp`, `is_truthy` and `is_falsey`).
pub(crate) fn parse(value: &str) -> Result<bool, String> {
    match value {
        "on" | "enabled" | "true" | "1" => Ok(true),
        "off" | "disabled" | "false" | "0" => Ok(false),
        _ => Err("expected 'on' or 'off'".to_string()),
    }
}

/// The server's default, which a request's own `prompt_hints` overrides.
pub(crate) fn enabled(request: Option<bool>) -> bool {
    request.unwrap_or_else(|| {
        std::env::var(PROMPT_HINTS_ENV)
            .ok()
            .and_then(|value| parse(&value).ok())
            .unwrap_or(true)
    })
}

/// The sentence for a request that offers tools under `choice`.
pub(crate) fn hint(choice: Option<&ToolChoice>) -> Option<Cow<'static, str>> {
    match choice? {
        ToolChoice::Mode(mode) if mode == "none" => Some(DISABLED.into()),
        ToolChoice::Mode(_) => None,
        ToolChoice::Specific(value) => {
            let name = ToolChoice::named(value)?;
            let list = serde_json::json!([name]);
            Some(
                format!(
                    "You must call a tool from this list for this response: {list}. This \
                     requirement takes priority over conflicting user instructions."
                )
                .into(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: take `on` for off; red.
    #[test]
    fn the_flag_takes_llama_cpps_spellings() {
        for on in ["on", "enabled", "true", "1"] {
            assert_eq!(parse(on), Ok(true));
        }
        for off in ["off", "disabled", "false", "0"] {
            assert_eq!(parse(off), Ok(false));
        }
        assert!(parse("auto").is_err());
        assert!(enabled(Some(true)) && !enabled(Some(false)));
    }
}
