//! The calls of Ling 3 and K2 Horizon under `tool_choice: "auto"`, as
//! `common/parsers/{ling3,k2-horizon}.cpp` write them. The arguments are
//! GLM's pairs of tags and the rule is Qwen3-Coder's: the required ones
//! stand in any order, and one of no stated type may be text. Space may
//! stand between any two tags.
//!
//! Ling 3's calls stand alone, and text may follow them, up to the token
//! that ends the turn. K2 Horizon's stand in a section that ends the turn,
//! and a newline ends the name of each.

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;

use super::coder::permute;
use super::{auto_trigger, check_key, parameters};
use crate::policy::parser::tool_call::{Markers, NameStyle};
use crate::policy::parser::value_types::{arguments, Types};
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::exclude::{text_excluding, text_until};
use crate::tool_grammar::{escape, internal, schema_refused, ToolSpec};
use crate::ApiError;

const ROLE_END: &str = "<|role_end|>";
const ARG_TEXT: &str = "arg-text";

pub(super) fn keyed_root(
    builder: &mut GrammarBuilder,
    format: ToolCallFormat,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let keyed = format!("{} names no argument in a pair", format.as_str());
    let Markers {
        open,
        close,
        invoke,
        param: Some(param),
        ..
    } = format.markers()
    else {
        return Err(internal(keyed));
    };
    let NameStyle::Paired {
        key_close,
        value_open,
    } = param.name
    else {
        return Err(internal(keyed));
    };
    let (call_open, call_close) = invoke.map_or((open, close), |tag| (tag.open, tag.close));
    // First: the automata's states name each other.
    text_until(builder, ARG_TEXT, &[(param.close, "")], false)?;
    let tail = match invoke {
        Some(_) => None,
        None => Some(text_excluding(builder, "tail", &[ROLE_END])?),
    };

    let mut calls = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let schema = parameters(tool);
        let (mut required, mut optional) = (Vec::new(), Vec::new());
        for (n, (key, property, needed)) in arguments(schema).into_iter().enumerate() {
            check_key(tool.name, key)?;
            let value = if Types::of(property, schema).has(Types::STRING) {
                ARG_TEXT.to_string()
            } else {
                let json = builder
                    .add_schema_value_in(&format!("tool-{i}-arg-{n}-schema"), property, schema)
                    .map_err(|e| schema_refused(tool.name, &e))?;
                format!("{json} {}", literal(param.close))
            };
            let name = literal(&format!("{}{key}{key_close}", param.open));
            let body = format!("space {name} space {} {value}", literal(value_open));
            let rule = builder.add_rule(&format!("tool-{i}-arg-{n}"), &body);
            if needed { &mut required } else { &mut optional }.push(rule);
        }
        let mut body = match invoke {
            Some(_) => vec![literal(&format!("{call_open}{}\n", tool.name))],
            None => vec![
                literal(&format!("{call_open}{}", tool.name)),
                "space".into(),
            ],
        };
        body.extend(permute(builder, &format!("tool-{i}-args"), &required));
        if !optional.is_empty() {
            body.push(format!("({})*", optional.join(" | ")));
        }
        body.push(format!("space {}", literal(call_close)));
        calls.push(builder.add_rule(&format!("tool-{i}"), &body.join(" ")));
    }
    let any = builder.add_rule("tool-any", &calls.join(" | "));
    let more = if parallel {
        format!(" (space {any})*")
    } else {
        String::new()
    };
    let root = match tail {
        Some(tail) => format!("{any}{more} space {tail} {}?", literal(ROLE_END)),
        None => format!(
            "{} space {any}{more} space {}",
            literal(open),
            literal(close)
        ),
    };
    Ok((root, auto_trigger(open)?))
}

fn literal(text: &str) -> String {
    format!(r#""{}""#, escape(text))
}
