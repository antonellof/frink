//! MiniMax-M3's call under `tool_choice: "auto"`, as
//! `common/parsers/minimax-m3.cpp` writes one: an invoke, and one element
//! per argument named after it, whose value is again elements where the
//! schema is an object or an array.
//!
//! The kind of a value is read as upstream reads it (`build_node_impl`,
//! `common/json-schema.cpp`). A `$ref` is followed only to ask whether the
//! value may be a string; its value is JSON otherwise, so a schema that
//! refers to itself ends here.

use std::collections::HashMap;

use frink_models::grammar::json_schema::GrammarBuilder;
use frink_models::grammar::LazyTriggers;
use serde_json::Value;

use super::{auto_trigger, check_key, parameters};
use crate::policy::parser::tool_call::{Markers, M3_ITEM};
use crate::policy::parser::value_types::{arguments, Kind, Types};
use crate::policy::parser::ToolCallFormat;
use crate::tool_grammar::exclude::text_until;
use crate::tool_grammar::{escape, internal, schema_refused, ToolSpec};
use crate::ApiError;

/// `NAME`'s opening and closing tag.
fn tags(name: &str) -> (String, String) {
    let param = ToolCallFormat::MiniMaxM3.markers().param;
    let param = param.expect("MiniMax-M3 names its arguments with a tag");
    (
        format!("{}{name}>", param.open),
        format!("{}{name}>", param.close),
    )
}

/// What opens the call of `name`.
fn invoke_open(name: &str) -> String {
    let invoke = ToolCallFormat::MiniMaxM3.markers().invoke;
    let invoke = invoke.expect("MiniMax-M3 names its call with a tag");
    format!("{} name=\"{name}\">", invoke.open)
}

/// Whether `call`, what a template renders for a call of `tool` with the
/// string argument `key`, is this rule's.
pub(in crate::tool_grammar) fn is_m3_call(
    call: &str,
    tool: &str,
    (key, value): (&str, &str),
) -> bool {
    let (open, close) = tags(key);
    call.contains(&format!("{}{open}{value}{close}", invoke_open(tool)))
}

pub(super) fn m3_auto_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    parallel: bool,
) -> Result<(String, LazyTriggers), ApiError> {
    let Markers {
        open,
        close,
        invoke: Some(invoke),
        ..
    } = ToolCallFormat::MiniMaxM3.markers()
    else {
        return Err(internal("MiniMax-M3 declares no invoke tag".to_string()));
    };
    let mut calls = Vec::with_capacity(tools.len());
    for (i, tool) in tools.iter().enumerate() {
        let document = parameters(tool);
        let mut values = Values {
            builder,
            tool: tool.name,
            document,
            texts: HashMap::new(),
            prefix: format!("arg-text-{i}"),
        };
        let members = values.members(&format!("tool-{i}-arg"), arguments(document))?;
        let body = format!(
            "{} space {members} space {}",
            literal(&invoke_open(tool.name)),
            literal(invoke.close),
        );
        calls.push(builder.add_rule(&format!("tool-{i}"), &body));
    }
    let any = builder.add_rule("tool-any", &calls.join(" | "));
    let more = if parallel {
        format!("(space {any})* ")
    } else {
        String::new()
    };
    Ok((
        format!(
            "{} space {any} {more}space {}",
            literal(open),
            literal(close)
        ),
        auto_trigger(open)?,
    ))
}

fn literal(text: &str) -> String {
    format!(r#""{}""#, escape(text))
}

/// The value rules of one tool.
struct Values<'a> {
    builder: &'a mut GrammarBuilder,
    tool: &'a str,
    document: &'a Value,
    /// The rule for text up to a closing tag, by that tag.
    texts: HashMap<String, String>,
    prefix: String,
}

impl Values<'_> {
    /// The required ones in the schema's order, then any number of the
    /// optional ones in any order.
    fn members(
        &mut self,
        prefix: &str,
        properties: Vec<(&str, &Value, bool)>,
    ) -> Result<String, ApiError> {
        let (mut required, mut optional) = (Vec::new(), Vec::new());
        for (n, (key, property, needed)) in properties.into_iter().enumerate() {
            check_key(self.tool, key)?;
            let rule = self.element(&format!("{prefix}-{n}"), key, property)?;
            if needed { &mut required } else { &mut optional }.push(rule);
        }
        let mut members = required.join(" space ");
        if !optional.is_empty() {
            members.push_str(&format!(" (space ({}))*", optional.join(" | ")));
        }
        Ok(members)
    }

    fn element(&mut self, rule: &str, name: &str, schema: &Value) -> Result<String, ApiError> {
        let (open, close) = tags(name);
        let value = self.value(rule, schema, &close)?;
        let body = format!("{} {value}", literal(&open));
        Ok(self.builder.add_rule(rule, &body))
    }

    /// A value and the tag that closes it.
    fn value(&mut self, rule: &str, schema: &Value, close: &str) -> Result<String, ApiError> {
        if Types::of(schema, self.document).may_be_string() {
            return self.text(close);
        }
        let end = literal(close);
        Ok(match Kind::of(schema) {
            Kind::AnyOf(children) => {
                let mut choices = Vec::with_capacity(children.len());
                for (n, child) in children.iter().enumerate() {
                    choices.push(self.value(&format!("{rule}-{n}"), child, close)?);
                }
                format!("({})", choices.join(" | "))
            }
            Kind::Object(properties) => {
                format!("{} space {end}", self.members(rule, properties)?)
            }
            Kind::Array(items) => {
                let item = self.element(&format!("{rule}-item"), M3_ITEM, items)?;
                format!("(space {item})* space {end}")
            }
            Kind::Json => {
                let json = self
                    .builder
                    .add_schema_value_in(&format!("{rule}-schema"), schema, self.document)
                    .map_err(|e| schema_refused(self.tool, &e))?;
                format!("{json} {end}")
            }
        })
    }

    fn text(&mut self, close: &str) -> Result<String, ApiError> {
        if let Some(rule) = self.texts.get(close) {
            return Ok(rule.clone());
        }
        let prefix = format!("{}-{}", self.prefix, self.texts.len());
        let rule = text_until(self.builder, &prefix, &[(close, "")], false)?;
        self.texts.insert(close.to_string(), rule.clone());
        Ok(rule)
    }
}
