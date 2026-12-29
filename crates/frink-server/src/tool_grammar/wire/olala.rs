//! Olala's turn, as llama.cpp's own grammar for it writes one
//! (`common/parsers/olala.cpp`): not lazy, and begun with the prompt.
//! Under `auto` it is free text up to the header of the tools channel. A
//! forced turn is the thought, maybe an answer, and the calls.
//!
//! Every literal comes from [`crate::policy::parser::olala`], which reads
//! the reply back.

use frink_models::grammar::json_schema::GrammarBuilder;

use super::{parameters, Start, Turn};
use crate::policy::parser::olala::{
    ANALYSIS_OPEN, ARGS, CALL_CLOSE, CALL_OPEN, CHANNEL_CLOSE, FINAL_OPEN, LIST_CLOSE, LIST_OPEN,
    NAME, PROMPT, TOOLS_OPEN,
};
use crate::tool_grammar::exclude::{bind, text_until};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

/// What follows the header of the tools channel.
const CALLS: &str = "tools-rest";

pub(super) fn olala_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    let root = if turn.forced {
        let text = text_until(builder, "channel-text", &[(CHANNEL_CLOSE, "")], false)?;
        format!(
            r#""{}" "{}" {text} ("{}" {text})? "{}" {CALLS}"#,
            escape(PROMPT),
            escape(ANALYSIS_OPEN),
            escape(FINAL_OPEN),
            escape(TOOLS_OPEN)
        )
    } else {
        text_until(builder, "trigger", &[(TOOLS_OPEN, CALLS)], true)?
    };
    let mut alternatives = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let args = builder
            .add_schema_value(&format!("tool-{i}-schema"), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(
            r#""{}" [^"]* "\">" space "{}{}{}" space "{}" {args} "{}" space "{CALL_CLOSE}""#,
            escape(CALL_OPEN),
            NAME.0,
            escape(tool.name),
            NAME.1,
            ARGS.0,
            ARGS.1,
        );
        alternatives.push(builder.add_rule(&format!("tool-{i}-call"), &body));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    // Upstream's `auto` lets the list be empty.
    let calls = match (turn.forced, turn.parallel) {
        (true, true) => format!("({call} space)+"),
        (true, false) => format!("{call} space"),
        (false, true) => format!("({call} space)*"),
        (false, false) => format!("({call} space)?"),
    };
    bind(
        builder,
        CALLS,
        &format!(
            r#"space "{LIST_OPEN}" space {calls} "{LIST_CLOSE}" space "{}""#,
            escape(CHANNEL_CLOSE)
        ),
    )?;
    Ok((root, Start::Prompt(PROMPT)))
}
