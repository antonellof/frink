//! Inkling's call block, from the marker that makes a block a call.
//!
//! Every literal here comes from [`crate::policy::parser::inkling`],
//! which reads the same call back.

use serde_json::Value;

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{object_expected, parameters, trigger};
use crate::policy::parser::inkling::{END, TOOL_JSON};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

/// `<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>`.
///
/// The trigger is `<|content_invoke_tool_json|>` rather than the
/// header: `<|message_model|>` opens thinking and text blocks too, and a
/// trigger on it would force a call where the model meant to think. The
/// name the model writes between the two is left free, which costs
/// nothing: the call takes its name from the JSON, and this writes that
/// one. Spelled compactly, as the template renders a replayed call.
pub(super) fn inkling_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
) -> Result<(String, LazyTriggers), ApiError> {
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let schema = parameters(tool);
        match schema.get("type").and_then(Value::as_str) {
            Some("object") | None => {}
            // The reader hands back `{}` for `args` that are not an
            // object, as upstream's does, so forcing one would serve a
            // call with its arguments thrown away.
            Some(_) => return Err(object_expected(tool.name)),
        }
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), schema)
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(
            r#""{{\"name\":\"{name}\",\"args\":" {args} "}}""#,
            name = escape(tool.name),
        );
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    let root = format!(
        r#""{open}" {call} "{close}""#,
        open = escape(TOOL_JSON),
        close = escape(END),
    );
    Ok((root, trigger(TOOL_JSON)?))
}
