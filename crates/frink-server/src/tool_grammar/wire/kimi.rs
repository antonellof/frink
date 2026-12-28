//! Kimi K2's call: the opener, the id that names the tool, the arguments
//! marker, and the arguments as JSON.
//!
//! Every literal here comes from [`crate::policy::parser::kimi`], which
//! reads the same call back.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, parameters, trigger, Turn};
use crate::policy::parser::kimi::{ARGS, CALL_CLOSE, CALL_OPEN, NAMESPACE, SECTION_CLOSE};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

/// `p.repeat(CALL_BEGIN + tool_choice, …) + p.optional(SECTION_END)`
/// (`common/parsers/kimi-k2.cpp`). The section's opener comes before the
/// trigger, in the free text.
pub(super) fn kimi_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(
            r#""{}{}:" [0-9]+ "{}" {args} "{}"?"#,
            escape(NAMESPACE),
            escape(tool.name),
            escape(ARGS),
            escape(CALL_CLOSE),
        );
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    let (repeat, triggers) = if turn.forced {
        ("", trigger(CALL_OPEN)?)
    } else {
        (
            if turn.parallel { "*" } else { "?" },
            auto_trigger(CALL_OPEN)?,
        )
    };
    let root = format!(
        r#"("{}" {call}){repeat} "{}"?"#,
        escape(CALL_OPEN),
        escape(SECTION_CLOSE)
    );
    Ok((root, triggers))
}
