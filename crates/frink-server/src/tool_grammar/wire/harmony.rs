//! gpt-oss's harmony messages, as llama.cpp's own grammar for them
//! writes a turn (`common/parsers/gpt-oss.cpp`).
//!
//! A call is a message addressed to a function, in the role header or in
//! the channel's:
//!
//! ```text
//! <|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{…}
//! <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{…}
//! ```
//!
//! The grammar is not lazy, and it starts with the `<|start|>assistant`
//! the prompt ends in ([`harmony::PROMPT`]), which is fed to it first. Under
//! `auto` it is free text up to a call's recipient. A forced turn is
//! thoughts and preambles, then the call. The turn ends with the call's
//! JSON: what follows is the model's `<|call|>`.

use serde_json::Value;

use frink_models::grammar::json_schema::GrammarBuilder;

use super::{object_expected, parameters, Start, Turn};
use crate::policy::parser::harmony;
use crate::tool_grammar::exclude::{bind, text_excluding, text_until};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

const IN_ROLE: &str = "tool-call-in-role-rest";
const IN_CHANNEL: &str = "tool-call-in-channel-rest";

pub(super) fn harmony_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    let (prompt, to) = (harmony::PROMPT, harmony::TO_FUNCTION);
    let mut openers = vec![(format!("{prompt}{to}"), IN_ROLE)];
    for channel in harmony::CHANNELS {
        let open = harmony::CHANNEL_OPEN;
        openers.push((format!("{prompt}{open}{channel}{to}"), IN_CHANNEL));
    }
    // The automata first: their states name each other, and the rules
    // bound last.
    let root = if turn.forced {
        let content = text_excluding(builder, "message-content", &[harmony::END])?;
        forced_turn(builder, &content, &openers)
    } else {
        let literals: Vec<(&str, &str)> = openers
            .iter()
            .map(|(text, rest)| (text.as_str(), *rest))
            .collect();
        text_until(builder, "trigger", &literals, true)?
    };

    let channel = harmony::CHANNELS
        .map(|name| format!("\"{name}\""))
        .join(" | ");
    let channel = builder.add_rule(
        "harmony-channel",
        &format!(r#""{}" ({channel})"#, escape(harmony::CHANNEL_OPEN)),
    );
    let constrain = builder.add_rule(
        "harmony-constrain",
        &format!(
            r#"([ ]+ "{}"? [A-Za-z0-9_-]+)?"#,
            escape(harmony::CONSTRAIN)
        ),
    );
    let (mut in_role, mut in_channel) = (Vec::new(), Vec::new());
    for (i, tool) in tools.iter().enumerate() {
        let schema = parameters(tool);
        // Arguments that are no object are not read back.
        if !matches!(
            schema.get("type").and_then(Value::as_str),
            Some("object") | None
        ) {
            return Err(object_expected(tool.name));
        }
        let args = builder
            .add_schema_value(&format!("tool-{i}-schema"), schema)
            .map_err(|e| schema_refused(tool.name, &e))?;
        let message = builder.add_rule(
            &format!("tool-{i}-message"),
            &format!(r#"{constrain} "{}" {args}"#, escape(harmony::MESSAGE_OPEN)),
        );
        in_role.push(format!(r#""{}" {channel} {message}"#, escape(tool.name)));
        in_channel.push(format!(r#""{}" {message}"#, escape(tool.name)));
    }
    bind(builder, IN_ROLE, &in_role.join(" | "))?;
    bind(builder, IN_CHANNEL, &in_channel.join(" | "))?;
    Ok((root, Start::Prompt(harmony::PROMPT)))
}

/// Any thoughts and preambles, then the call. gpt-oss-20b sometimes
/// writes a commentary header with no message in front of its thought.
fn forced_turn(builder: &mut GrammarBuilder, content: &str, openers: &[(String, &str)]) -> String {
    let open = escape(harmony::CHANNEL_OPEN);
    let message = format!(
        r#""{}" {content} "{}""#,
        escape(harmony::MESSAGE_OPEN),
        escape(harmony::END)
    );
    let any = builder.add_rule(
        "harmony-any",
        &format!(
            r#""{open}commentary" {message} | ("{open}commentary" " to=assistant"?)? "{open}analysis" {message}"#
        ),
    );
    let calls: Vec<String> = openers
        .iter()
        .map(|(text, rest)| format!(r#""{}" {rest}"#, escape(text)))
        .collect();
    format!(
        r#"("{}" {any})* ({})"#,
        escape(harmony::PROMPT),
        calls.join(" | ")
    )
}
