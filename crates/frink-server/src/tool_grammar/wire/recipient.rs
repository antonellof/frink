//! Functionary v3.2's turn: text for `all`, then calls that each begin with
//! `>>>` and the tool's name. Not lazy, and begun with the prompt, whose
//! `>>>` is the first part's.
//!
//! Upstream's rule leaves out every `>>>` but the prompt's
//! (`common/parsers/functionary-v3-2.cpp`), so it can write no call after
//! text and no second one. This is the turn the template writes.

use frink_models::grammar::json_schema::GrammarBuilder;

use super::{parameters, Start, Turn};
use crate::policy::parser::recipient::{ALL, OPEN, PROMPT};
use crate::tool_grammar::exclude::{bind, text_until};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

pub(super) fn recipient_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    // A `>>>` in the text begins a call, as it fires upstream's trigger. So
    // no other tool can be called after it.
    let text = text_until(builder, "text", &[(OPEN, "calls")], !turn.forced)?;
    let mut alternatives = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let args = builder
            .add_schema_value(&format!("tool-{i}-schema"), parameters(tool))
            .map_err(|e| schema_refused(tool.name, &e))?;
        let call = format!(r#""{}\n" {args}"#, escape(tool.name));
        alternatives.push(builder.add_rule(&format!("tool-{i}-call"), &call));
    }
    let call = builder.add_rule("tool-call", &alternatives.join(" | "));
    let more = if turn.parallel {
        format!(r#" ("{OPEN}" {call})*"#)
    } else {
        String::new()
    };
    bind(builder, "calls", &format!("{call}{more}"))?;
    let root = format!(r#""{}" ("{}" {text} | calls)"#, escape(PROMPT), escape(ALL));
    Ok((root, Start::Prompt(PROMPT)))
}
