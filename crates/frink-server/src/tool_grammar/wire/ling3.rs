//! Ling 3's call under `tool_choice: "auto"`, as `common/parsers/ling3.cpp`
//! writes one. Its tags are GLM's and its rule is Qwen3-Coder's: the
//! required arguments stand in any order, and one of no stated type may be
//! text. Space may stand between any two tags, and text may follow the
//! calls, up to the token that ends the turn.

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

pub(super) fn ling3_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let Markers {
        open,
        close,
        param: Some(param),
        ..
    } = ToolCallFormat::Ling3.markers()
    else {
        return Err(internal("ling3 declares no parameter tag".to_string()));
    };
    let NameStyle::Paired {
        key_close,
        value_open,
    } = param.name
    else {
        return Err(internal("ling3 names its arguments in a pair".to_string()));
    };
    // First: the automata's states name each other.
    text_until(builder, ARG_TEXT, &[(param.close, "")], false)?;
    let tail = text_excluding(builder, "tail", &[ROLE_END])?;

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
        let mut body = vec![literal(&format!("{open}{}", tool.name)), "space".into()];
        body.extend(permute(builder, &format!("tool-{i}-args"), &required));
        if !optional.is_empty() {
            body.push(format!("({})*", optional.join(" | ")));
        }
        body.push(format!("space {}", literal(close)));
        calls.push(builder.add_rule(&format!("tool-{i}"), &body.join(" ")));
    }
    let any = builder.add_rule("tool-any", &calls.join(" | "));
    let more = if parallel {
        format!(" (space {any})*")
    } else {
        String::new()
    };
    Ok((
        format!("{any}{more} space {tail} {}?", literal(ROLE_END)),
        auto_trigger(open)?,
    ))
}

fn literal(text: &str) -> String {
    format!(r#""{}""#, escape(text))
}
