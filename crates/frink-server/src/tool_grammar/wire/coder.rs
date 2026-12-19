//! Qwen3-Coder's call, as llama.cpp's own grammar for it writes one
//! (`common/parsers/qwen3-coder.cpp`): one tag per line.
//!
//! ```text
//! <tool_call>
//! <function=get_weather>
//! <parameter=city>
//! Rome
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! # One grammar for `auto` and for a forced call
//!
//! The grammar is not lazy. Its root is free text up to the first
//! opener ([`text_until`]), so it runs from the first token and the call
//! begins where the text completes `<tool_call>`. Under `auto` the turn
//! may also end in that text; a forced call is the same rule without
//! that end. It runs inside a thought too, where a `<tool_call>` ends
//! the thought, as in llama.cpp.
//!
//! # What an argument may hold
//!
//! One that may be a string is free text up to the newline, closing tag
//! and newline that end it. So a string's `enum`, `pattern` or length is
//! not enforced, as in llama.cpp. Every other one is the JSON of its
//! schema. The required ones come first, in any order up to
//! [`MAX_PERMUTE`] of them, then the optional ones, in any order and any
//! number of times.

use frink_models::grammar::json_schema::GrammarBuilder;
use serde_json::Value;

use super::{check_key, parameters, Turn};
use crate::policy::parser::tool_call::Markers;
use crate::policy::parser::value_types::Types;
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::exclude::{bind, text_until};
use crate::tool_grammar::{escape, internal, schema_refused, ToolSpec};
use crate::ApiError;

/// `COMMON_CHAT_MAX_PERMUTE`: more required arguments than this keep the
/// order the schema lists them in.
const MAX_PERMUTE: usize = 6;

const FREE_TEXT: &str = "trigger";
const ARG_TEXT: &str = "arg-text";

pub(super) fn coder_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn,
) -> Result<String, ApiError> {
    let Markers {
        open,
        close,
        invoke: Some(invoke),
        param: Some(param),
        value_close: Some(value_close),
        // About reading a value this grammar writes in one layout.
        trim_newlines: _,
        undeclared: _,
    } = ToolCallFormat::Qwen3Coder.markers()
    else {
        return Err(internal(
            "qwen3_coder's framing has no function tag, parameter tag or value closer".to_string(),
        ));
    };

    // The automata first: their states name each other, and the free
    // text names the rules bound last.
    let openers: Vec<String> = tools
        .iter()
        .map(|tool| format!("{}{}>", invoke.open, tool.name))
        .collect();
    let rests: Vec<String> = (0..tools.len())
        .map(|i| format!("tool-calls-{i}-rest"))
        .collect();
    let mut literals = vec![(open, "tool-calls-rest")];
    if turn.bare_invoke {
        literals.extend(
            openers
                .iter()
                .map(String::as_str)
                .zip(rests.iter().map(String::as_str)),
        );
    }
    let root = text_until(builder, FREE_TEXT, &literals, !turn.forced)?;
    text_until(builder, ARG_TEXT, &[(value_close, "")], false)?;

    let mut bodies = Vec::with_capacity(tools.len());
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
                format!(r#""\n" {json} "{}""#, escape(value_close))
            };
            let body = format!(r#""{}{}>" {value}"#, escape(param.open), escape(key));
            let rule = builder.add_rule(&format!("tool-{i}-arg-{n}"), &body);
            if needed { &mut required } else { &mut optional }.push(rule);
        }
        let mut body = String::from(r#""\n""#);
        if let Some(args) = permute(builder, &format!("tool-{i}-args"), &required) {
            body.push_str(&format!(" {args}"));
        }
        if !optional.is_empty() {
            body.push_str(&format!(" ({})*", optional.join(" | ")));
        }
        body.push_str(&format!(r#" "{}\n""#, escape(invoke.close)));
        bodies.push(builder.add_rule(&format!("tool-{i}-body"), &body));
    }

    let any: Vec<String> = openers
        .iter()
        .zip(&bodies)
        .map(|(opener, body)| format!(r#""{}" {body}"#, escape(opener)))
        .collect();
    let any = builder.add_rule("tool-any", &any.join(" | "));
    let close = format!(r#""{}" space"#, escape(close));
    let call = builder.add_rule(
        "tool-call",
        &format!(r#""{}\n" {any} {close}"#, escape(open)),
    );
    let more = if turn.parallel {
        format!(" {call}*")
    } else {
        String::new()
    };
    bind(
        builder,
        "tool-calls-rest",
        &format!(r#""\n" {any} {close}{more}"#),
    )?;
    if turn.bare_invoke {
        for (rest, body) in rests.iter().zip(&bodies) {
            bind(builder, rest, &format!("{body} {close}{more}"))?;
        }
    }
    Ok(root)
}

/// `permute` (`common/chat-peg-parser.cpp`): every one of `rules` once,
/// in any order. One rule per set still to come, so the states are the
/// subsets and not the orders.
fn permute(builder: &mut GrammarBuilder, prefix: &str, rules: &[String]) -> Option<String> {
    if rules.is_empty() {
        return None;
    }
    if rules.len() == 1 || rules.len() > MAX_PERMUTE {
        return Some(rules.join(" "));
    }
    let mut named = vec![String::new(); 1 << rules.len()];
    for set in 1..named.len() {
        let alternatives: Vec<String> = (0..rules.len())
            .filter(|i| set & (1 << i) != 0)
            .map(|i| {
                let left = &named[set & !(1 << i)];
                format!("{} {left}", rules[i]).trim_end().to_string()
            })
            .collect();
        named[set] = builder.add_rule(&format!("{prefix}-{set}"), &alternatives.join(" | "));
    }
    named.pop()
}

/// The tool's arguments: name, schema, and whether it is required.
/// Empty for a schema upstream does not read as an object
/// (`build_node_impl`, `common/json-schema.cpp`), whose call then takes
/// none.
fn arguments(schema: &Value) -> Vec<(&str, &Value, bool)> {
    let has = |key: &str| schema.get(key).is_some();
    let shaped = has("properties")
        || schema
            .get("additionalProperties")
            .is_some_and(|v| *v != Value::Bool(true));
    let object = !has("$ref")
        && (has("properties") || !(has("oneOf") || has("anyOf")))
        && !has("const")
        && !has("enum")
        && match schema.get("type") {
            None | Some(Value::Null) => shaped,
            Some(Value::String(t)) => t == "object" && (shaped || !has("allOf")),
            Some(_) => false,
        };
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    if !object {
        return Vec::new();
    }
    let required = schema.get("required").and_then(Value::as_array);
    properties
        .iter()
        .map(|(key, property)| {
            let needed = required.is_some_and(|names| names.iter().any(|n| n == key.as_str()));
            (key.as_str(), property, needed)
        })
        .collect()
}
