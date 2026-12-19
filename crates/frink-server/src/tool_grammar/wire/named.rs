//! Ministral 3's call: the opener, the name, the arguments marker, and
//! the arguments as JSON, with nothing between them.
//!
//! Every literal here comes from [`crate::policy::parser::ministral3`],
//! which reads the same call back.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;
use serde_json::Value;

use super::{auto_trigger, object_expected, parameters, trigger, Turn};
use crate::policy::parser::ministral3::{ARGS, CALL_OPEN};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

/// `[TOOL_CALLS]NAME[ARGS]{…}`, upstream's `tool_choice`
/// (`common/parsers/ministral3.cpp`), repeated under `auto` as its
/// `p.repeat("[TOOL_CALLS]" + tool_choice, 0, max_calls)` is.
pub(super) fn named_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn,
) -> Result<(String, LazyTriggers), ApiError> {
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let schema = parameters(tool);
        match schema.get("type").and_then(Value::as_str) {
            Some("object") | None => {}
            // The reader hands back `{` for arguments that are not an
            // object, as upstream's does.
            Some(_) => return Err(object_expected(tool.name)),
        }
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), schema)
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(r#""{}{}" {args}"#, escape(tool.name), escape(ARGS));
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    let one = format!(r#""{}" {call}"#, escape(CALL_OPEN));
    Ok(match turn {
        Turn::Forced => (one, trigger(CALL_OPEN)?),
        Turn::Auto { parallel } => (
            format!("({one}){}", if parallel { "*" } else { "?" }),
            auto_trigger(CALL_OPEN)?,
        ),
    })
}
