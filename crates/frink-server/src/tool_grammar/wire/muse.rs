//! Muse's turn, as llama.cpp's own grammar for it writes one
//! (`common/parsers/muse.cpp`): never lazy, and begun with the prompt.
//! Under `auto` it is thoughts and preambles, then the calls or the answer,
//! which calls may follow. A forced turn is at most one thought and the
//! calls.
//!
//! The arguments stand in any order, any number of times: upstream's rule
//! does not ask for the required ones. Every literal comes from
//! [`crate::policy::parser::muse`], which reads the reply back.

use frink_models::grammar::json_schema::GrammarBuilder;

use super::{check_key, parameters, Start, Turn};
use crate::policy::parser::muse::{
    ANSWER, BLOCK, CALL_OPEN, END, INVOKE, MESSAGE, PARAM, PREAMBLE, PROMPT, THOUGHT, TO,
};
use crate::policy::parser::value_types::{arguments, Types};
use crate::tool_grammar::exclude::{text_excluding, text_until};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

const ARG_TEXT: &str = "arg-text";

pub(super) fn muse_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    // First: the automata's states name each other.
    let text = text_excluding(builder, "message-text", &[END])?;
    text_until(builder, ARG_TEXT, &[(PARAM.1, "")], false)?;

    let mut calls = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let schema = parameters(tool);
        let mut args = Vec::new();
        for (n, (key, property, _)) in arguments(schema).into_iter().enumerate() {
            check_key(tool.name, key)?;
            let value = if Types::of(property, schema).has(Types::STRING) {
                ARG_TEXT.to_string()
            } else {
                let json = builder
                    .add_schema_value_in(&format!("tool-{i}-arg-{n}-schema"), property, schema)
                    .map_err(|e| schema_refused(tool.name, &e))?;
                format!("{json} {}", literal(PARAM.1))
            };
            let open = literal(&format!("{} name=\"{key}\">", PARAM.0));
            args.push(builder.add_rule(&format!("tool-{i}-arg-{n}"), &format!("{open} {value}")));
        }
        let args = match args.is_empty() {
            true => String::new(),
            false => format!("(({}) space)*", args.join(" | ")),
        };
        let body = format!(
            "{} space {} space space {args} space {} space {}",
            literal(&format!("{CALL_OPEN}{}{MESSAGE}{}", tool.name, BLOCK.0)),
            literal(&format!("{} name=\"{}\">", INVOKE.0, tool.name)),
            literal(INVOKE.1),
            literal(BLOCK.1),
        );
        calls.push(builder.add_rule(&format!("tool-{i}-call"), &body));
    }
    let call = builder.add_rule("tool-call", &calls.join(" | "));
    let calls = if turn.parallel {
        format!("{call} ({} {call})*", literal(END))
    } else {
        call
    };
    let calls = builder.add_rule("tool-calls", &calls);

    let aside = |to: &str| {
        format!(
            "{} {text} {}",
            literal(&format!("{TO}{to}{MESSAGE}")),
            literal(END)
        )
    };
    let start = literal(PROMPT);
    let thought = aside(THOUGHT);
    let root = if turn.forced {
        format!("({start} {thought})? {calls}")
    } else {
        format!(
            "({start} ({thought} | {}))* ({calls} | {start} {}? {} {text} ({} {calls})?)",
            aside(PREAMBLE),
            literal(&format!("{TO}{ANSWER}")),
            literal(MESSAGE),
            literal(END),
        )
    };
    Ok((root, Start::Prompt(PROMPT)))
}

fn literal(text: &str) -> String {
    format!(r#""{}""#, escape(text))
}
