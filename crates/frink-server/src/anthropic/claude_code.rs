//! What Claude Code puts in a request besides a conversation, read as
//! llama.cpp reads it (`tools/server/server-chat.cpp`,
//! `server_chat_convert_anthropic_to_oai`).

use serde::Deserialize;

/// Anthropic's `output_config`. Only `effort` is read, as in llama.cpp.
#[derive(Debug, Clone, Deserialize)]
pub(super) struct OutputConfig {
    #[serde(default)]
    effort: Option<String>,
}

impl OutputConfig {
    /// The `reasoning_effort` it asks for; an empty one asks for none.
    pub(super) fn effort(&self) -> Option<String> {
        self.effort.clone().filter(|e| !e.is_empty())
    }
}

const HEADER: &str = "x-anthropic-billing-header:";
const STAMP: &str = "cch=";
const STAMP_LEN: usize = 5;

/// `text` with the stamp of Claude Code's billing header blanked, as
/// `normalize_anthropic_billing_header` blanks it.
///
/// The header opens the system prompt and its `cch=a5145;` differs on
/// every request, so with it in place no two prompts share a prefix and
/// the prefix cache never matches. Any other text is returned as it came.
pub(super) fn steady_header(text: &str) -> String {
    let stamp = text
        .strip_prefix(HEADER)
        .and_then(|rest| rest.find(STAMP))
        .map(|at| HEADER.len() + at + STAMP.len())
        .map(|at| at..at + STAMP_LEN)
        .filter(|stamp| text.is_char_boundary(stamp.end) && text[stamp.end..].starts_with(';'));
    let mut text = text.to_string();
    if let Some(stamp) = stamp {
        text.replace_range(stamp, &"f".repeat(STAMP_LEN));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::super::tests::converted;
    use super::steady_header;
    use serde_json::{json, Value};

    fn body(extra: Value) -> Value {
        let mut body = json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    }

    /// The `thinking` and `output_config` of Claude Code 2.1.358. The
    /// first was a 400, which stopped it at its first request.
    #[test]
    fn adaptive_thinking_leaves_the_templates_default_and_effort_is_passed_on() {
        let chat = converted(body(json!({
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "high"},
        })))
        .chat;
        assert!(chat.thinking.is_none());
        assert_eq!(chat.reasoning_budget_tokens, None);
        assert_eq!(chat.reasoning_effort.as_deref(), Some("high"));
        for config in [json!({}), json!({"effort": ""}), json!({"effort": null})] {
            let chat = converted(body(json!({ "output_config": config }))).chat;
            assert_eq!(chat.reasoning_effort, None);
        }
    }

    #[test]
    fn two_requests_of_claude_code_share_their_system_prompt() {
        let system = |stamp: &str| {
            let header = format!(
                "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch={stamp};"
            );
            let chat = converted(body(json!({
                "system": [{"type": "text", "text": header}, {"type": "text", "text": "You are"}],
            })))
            .chat;
            super::super::tests::text_of(&chat.messages[0])
        };
        assert_eq!(system("a5145"), system("00b7e"));
        assert!(system("a5145").ends_with("cch=fffff;You are"));
    }

    #[test]
    fn other_text_is_left_alone() {
        for text in [
            "",
            "You are cch=a5145;",
            " x-anthropic-billing-header: cch=a5145;",
            "x-anthropic-billing-header: cc_version=1;",
            "x-anthropic-billing-header: cch=a51;",
            "x-anthropic-billing-header: cch=a5145",
            "x-anthropic-billing-header: cch=a514567;",
            "x-anthropic-billing-header: cch=a514\u{e9};",
            "x-anthropic-billing-header: cch=",
        ] {
            assert_eq!(steady_header(text), text);
        }
    }
}
