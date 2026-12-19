//! The families whose payload is a JSON object behind a marker:
//! hermes/qwen2.5, llama 3 and mistral.
//!
//! Their arguments are the tool's `parameters` schema run straight
//! through the JSON Schema converter, because the wire spelling of a
//! value and the schema's own spelling of it are the same thing here.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, block, parameters, trigger};
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::{schema_refused, ToolSpec};
use crate::ApiError;

/// `OPEN {"name": …, "arguments": …} CLOSE`, the shape whose payload is
/// a JSON object.
pub(super) fn json_root(
    builder: &mut GrammarBuilder,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    array: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let markers = format.markers();
    let call = call_rule(builder, tools)?;
    let payload = if array {
        builder.add_rule("tool-call-list", &format!(r#""[" space {call} space "]""#))
    } else {
        call
    };
    Ok((
        block(
            markers.open,
            &format!("space {payload} space"),
            markers.close,
        ),
        trigger(markers.open)?,
    ))
}

/// The marker a Hermes turn's lazy grammar waits for: the block opener
/// with the newline every such template writes after it, which is where
/// upstream's template analysis ends the marker.
pub(in crate::tool_grammar) const HERMES_AUTO_OPEN: &str = "<tool_call>\n";

/// Hermes blocks under `tool_choice: "auto"`, as
/// `common_chat_peg_builder::standard_json_tools` writes them
/// (`common/chat-peg-parser.cpp`) inside
/// `one_or_more(tools + space)` (`common/chat-auto-parser-generator.cpp`):
/// a block holds one call, or several with commas between them when
/// `parallel`, and blocks repeat either way.
pub(super) fn hermes_auto_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let call = call_rule(builder, tools)?;
    let more = if parallel {
        format!(r#" (space "," space {call})*"#)
    } else {
        String::new()
    };
    let body = block(
        HERMES_AUTO_OPEN,
        &format!("space {call}{more} space"),
        ToolCallFormat::Qwen25.markers().close,
    );
    let one = builder.add_rule("tool-call-block", &body);
    Ok((
        // Upstream's two trigger rules, the block and the repeated one.
        format!("{one} | ({one}? space)+"),
        auto_trigger(HERMES_AUTO_OPEN)?,
    ))
}

/// `{"name": …, "arguments": …}` for any of `tools`.
fn call_rule(builder: &mut GrammarBuilder, tools: &[ToolSpec<'_>]) -> Result<String, ApiError> {
    let mut alternatives = Vec::with_capacity(tools.len());
    for tool in tools {
        let args = builder
            .add_schema_value(&format!("tool-{}-args", tool.name), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let body = format!(
            r#""{{" space "\"name\"" space ":" space "\"{name}\"" space "," space "\"arguments\"" space ":" space {args} space "}}""#,
            name = tool.name,
        );
        alternatives.push(builder.add_rule(&format!("tool-{}-call", tool.name), &body));
    }

    Ok(builder.add_rule("tool-call", &alternatives.join(" | ")))
}
