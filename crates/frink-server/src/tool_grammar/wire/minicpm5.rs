//! MiniCPM5's calls, with the rule of `common/parsers/minicpm5.cpp`: the
//! arguments in any order and number, one that may be text bare or in a
//! CDATA block, another as JSON.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::{auto_trigger, check_key, parameters, trigger, Turn};
use crate::policy::parser::minicpm5::{
    CALL_CLOSE, CALL_OPEN, CDATA_CLOSE, CDATA_OPEN, PARAM_CLOSE, PARAM_OPEN,
};
use crate::policy::parser::value_types::{arguments, Types};
use crate::tool_grammar::exclude::text_until;
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

pub(super) fn minicpm5_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, LazyTriggers), ApiError> {
    // First: the automata's states name each other.
    let bare = text_until(builder, "arg-text", &[(PARAM_CLOSE, "")], false)?;
    let block = text_until(builder, "arg-cdata", &[(CDATA_CLOSE, "")], false)?;
    let close = format!(r#""{}""#, escape(PARAM_CLOSE));
    let text = builder.add_rule(
        "arg-string",
        &format!(r#""{}" {block} {close} | {bare}"#, escape(CDATA_OPEN)),
    );

    let mut calls = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let schema = parameters(tool);
        let mut args = Vec::new();
        for (n, (key, property, _)) in arguments(schema).into_iter().enumerate() {
            check_key(tool.name, key)?;
            let value = if Types::of(property, schema).may_be_string() {
                text.clone()
            } else {
                let json = builder
                    .add_schema_value_in(&format!("tool-{i}-arg-{n}-schema"), property, schema)
                    .map_err(|e| schema_refused(tool.name, &e))?;
                format!("{json} {close}")
            };
            let body = format!("{} {value}", named(PARAM_OPEN, key));
            args.push(builder.add_rule(&format!("tool-{i}-arg-{n}"), &body));
        }
        let args = match args.is_empty() {
            true => String::new(),
            false => format!("(({}) space)*", args.join(" | ")),
        };
        let body = format!(
            r#"{} space {args} space "{}""#,
            named(CALL_OPEN, tool.name),
            escape(CALL_CLOSE)
        );
        calls.push(builder.add_rule(&format!("tool-{i}"), &body));
    }
    let call = builder.add_rule("tool-call", &calls.join(" | "));
    let more = if turn.parallel && !turn.forced {
        "+"
    } else {
        ""
    };
    let triggers = if turn.forced {
        trigger(CALL_OPEN)?
    } else {
        auto_trigger(CALL_OPEN)?
    };
    Ok((format!("({call} space){more}"), triggers))
}

fn named(open: &str, name: &str) -> String {
    format!(r#""{} name=\"{}\">""#, escape(open), escape(name))
}
