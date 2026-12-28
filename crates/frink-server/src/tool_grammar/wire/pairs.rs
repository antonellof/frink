//! Gemma 4's calls, as llama.cpp's own grammar for them writes a turn
//! (`common/parsers/gemma4.cpp`).
//!
//! ```text
//! <|tool_call>call:get_weather{city:<|"|>Rome<|"|>,days:3}<tool_call|>
//! ```
//!
//! The grammar is not lazy. Under `auto` it is free text up to a call's
//! opener; a forced turn is one thought, or none, and then the call. The
//! thought may still be open when the call begins.
//!
//! The arguments are not JSON, so the schema converter cannot write
//! them. [`Shapes`] is upstream's `gemma4_schema_parser`: it holds an
//! object to its properties' names, to which of them are required and to
//! the order the template sorts them in, and an array to its items,
//! however deep. **It does not hold a scalar to its type**: `days` above
//! may be a string.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use frink_models::grammar::json_schema::{GrammarBuilder, GrammarSize};
use frink_models::grammar::SchemaError;

use super::{parameters, Start, Turn};
use crate::policy::parser::gemma;
use crate::tool_grammar::exclude::{bind, text_excluding, text_until};
use crate::tool_grammar::{escape, schema_refused, ToolSpec};
use crate::ApiError;

const CALLS: &str = "tool-calls-rest";
const VALUE: &str = "gemma4-value";
const DICT: &str = "gemma4-dict";
const PAIR: &str = "gemma4-dict-kv";

pub(super) fn pairs_root(
    builder: &mut GrammarBuilder,
    tools: &[ToolSpec<'_>],
    turn: Turn<'_>,
) -> Result<(String, Start), ApiError> {
    let open = escape(gemma::BLOCK_OPEN);
    // The automata first: their states name each other, and the rules
    // bound last.
    let root = if turn.forced {
        let ends = [gemma::CHANNEL_CLOSE, gemma::BLOCK_OPEN];
        let text = text_excluding(builder, "thought-text", &ends)?;
        let thought = builder.add_rule(
            "thought",
            &format!(
                r#""{}thought" space {text} "{}"?"#,
                escape(gemma::CHANNEL_OPEN),
                escape(gemma::CHANNEL_CLOSE)
            ),
        );
        let start = escape(gemma::PROMPT);
        format!(r#"("{start}")? {thought}? "{open}" {CALLS}"#)
    } else {
        text_until(builder, "trigger", &[(gemma::BLOCK_OPEN, CALLS)], true)?
    };
    value_rules(builder)?;

    let mut names = Vec::with_capacity(tools.len());
    let mut size = GrammarSize::default();
    for (i, tool) in tools.iter().enumerate() {
        let args = match Shapes::of(parameters(tool), &format!("tool-{i}-args"), &mut size) {
            Ok((args, rules)) => {
                for (name, body) in rules {
                    bind(builder, &name, &body)?;
                }
                args
            }
            Err(Refusal::TooLarge(e)) => return Err(schema_refused(tool.name, &e)),
            Err(Refusal::Unread(why)) => {
                tracing::warn!(
                    "the calls of tool {:?} may hold any arguments: {why}",
                    tool.name
                );
                DICT.to_string()
            }
        };
        let body = format!(r#""{}" {args}"#, escape(tool.name));
        names.push(builder.add_rule(&format!("tool-{i}"), &body));
    }
    let call = builder.add_rule(
        "tool-call-body",
        &format!(
            r#""{}" ({}) "{}""#,
            escape(gemma::CALL_KEY),
            names.join(" | "),
            escape(gemma::BLOCK_CLOSE)
        ),
    );
    let more = if turn.parallel {
        format!(r#" ("{open}" {call})*"#)
    } else {
        String::new()
    };
    bind(builder, CALLS, &format!("{call}{more}"))?;
    Ok((root, Start::Prompt(gemma::PROMPT)))
}

/// Any value, in Gemma's spelling.
fn value_rules(builder: &mut GrammarBuilder) -> Result<(), ApiError> {
    let quote = escape(gemma::QUOTE);
    let text = text_excluding(builder, "gemma4-text", &[gemma::QUOTE])?;
    let string = format!(r#""{quote}" {text} "{quote}""#);
    let list = |open: &str, item: &str, close: &str| {
        format!(r#""{open}" space ("{close}" | {item} ("," space {item})* space "{close}")"#)
    };
    for (name, body) in [
        (
            "gemma4-number",
            r#""-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?"#.to_string(),
        ),
        (
            "gemma4-dict-key",
            format!(r#"({string} | "\"" [^"]+ "\"" | "'" [^']+ "'" | [^:}}]+) ":""#),
        ),
        (PAIR, format!("gemma4-dict-key space {VALUE}")),
        (DICT, list("{", PAIR, "}")),
        ("gemma4-array", list("[", VALUE, "]")),
        (
            VALUE,
            format!(
                r#"{string} | {DICT} | gemma4-array | gemma4-number | "true" | "false" | "null""#
            ),
        ),
    ] {
        bind(builder, name, &body)?;
    }
    Ok(())
}

/// Why a schema has no rules.
#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    /// Read as "any object", as upstream reads every schema its model of
    /// one (`common/json-schema.cpp`) has no node for.
    Unread(String),
    /// Past [`GrammarSize`]'s limits, which upstream does not have.
    TooLarge(SchemaError),
}

impl From<SchemaError> for Refusal {
    fn from(e: SchemaError) -> Self {
        Refusal::TooLarge(e)
    }
}

fn unread<T>(why: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal::Unread(why.into()))
}

/// `COMMON_RECURSIVE_LIMIT`.
const DEPTH: usize = 128;

/// A schema, as far as the shape of a value follows from it.
#[derive(Debug, Clone)]
enum Node {
    /// Any value: every scalar, and what says nothing.
    Value,
    Ref(String),
    AnyOf(Vec<Node>),
    AllOf(Vec<Node>),
    Array(Box<Node>),
    Tuple(Vec<Node>),
    Object {
        /// Name, value, and whether it is required.
        properties: Vec<(String, Node, bool)>,
        open: bool,
    },
}

/// The nodes of one tool's `parameters`, and then their rules.
struct Shapes<'a> {
    root: &'a Value,
    prefix: &'a str,
    /// Every `$ref`'s target, `None` while it is being read.
    targets: BTreeMap<String, Option<Node>>,
    /// The rule of each target already written.
    named: BTreeMap<String, String>,
    rules: Vec<(String, String)>,
    /// Of all the tools of the request.
    size: &'a mut GrammarSize,
}

impl<'a> Shapes<'a> {
    /// The rule of the whole argument list, and the rules it needs.
    fn of(
        schema: &'a Value,
        prefix: &'a str,
        size: &'a mut GrammarSize,
    ) -> Result<(String, Vec<(String, String)>), Refusal> {
        let mut shapes = Shapes {
            root: schema,
            prefix,
            targets: BTreeMap::new(),
            named: BTreeMap::new(),
            rules: Vec::new(),
            size,
        };
        let node = shapes.node(schema, 1)?;
        if !matches!(node, Node::Object { .. }) {
            return Ok((DICT.to_string(), Vec::new()));
        }
        let rule = shapes.rule(&node, prefix, 1)?;
        Ok((rule, shapes.rules))
    }

    fn node(&mut self, schema: &Value, depth: usize) -> Result<Node, Refusal> {
        self.node_as(schema, None, depth)
    }

    /// The node of `schema` with `one_type` as its `"type"`, where
    /// upstream copies the schema for each entry of a list of types.
    fn node_as(
        &mut self,
        schema: &Value,
        one_type: Option<&Value>,
        depth: usize,
    ) -> Result<Node, Refusal> {
        self.size.node()?;
        if depth > DEPTH {
            return unread("its schema is nested too deep");
        }
        let whole = schema;
        let schema = match schema {
            Value::Bool(true) => return Ok(Node::Value),
            Value::Object(schema) => schema,
            _ => return unread("a schema is no object"),
        };
        if let Some(reference) = schema.get("$ref") {
            return self.reference(reference, depth);
        }
        if !schema.contains_key("properties") {
            if let Some(any) = schema.get("oneOf").or_else(|| schema.get("anyOf")) {
                return Ok(Node::AnyOf(self.nodes(any, depth)?));
            }
        }
        let kind = match one_type.or_else(|| schema.get("type")) {
            Some(Value::Array(types)) => {
                let mut any = Vec::with_capacity(types.len());
                for one in types {
                    any.push(self.node_as(whole, Some(one), depth + 1)?);
                }
                return match any.is_empty() {
                    true => unread("a \"type\" lists nothing"),
                    false => Ok(Node::AnyOf(any)),
                };
            }
            kind => kind,
        };
        if schema.contains_key("const") {
            return Ok(Node::Value);
        }
        if let Some(members) = schema.get("enum") {
            return match members.as_array().is_some_and(|m| !m.is_empty()) {
                true => Ok(Node::Value),
                false => unread("an \"enum\" lists nothing"),
            };
        }
        let kind = match kind {
            None | Some(Value::Null) => "",
            Some(Value::String(kind)) => kind.as_str(),
            Some(_) => return unread("a \"type\" is no string"),
        };
        let has_properties = schema.contains_key("properties")
            || schema
                .get("additionalProperties")
                .is_some_and(|open| open != &Value::Bool(true));
        let all_of = schema.get("allOf");
        match (kind, all_of) {
            ("" | "object", _) if has_properties => self.object(schema, depth),
            ("" | "object" | "string", Some(all)) => Ok(Node::AllOf(self.nodes(all, depth)?)),
            ("object", None) => self.object(schema, depth),
            ("", None) if schema.contains_key("items") || schema.contains_key("prefixItems") => {
                self.array(schema, depth)
            }
            ("array", _) => self.array(schema, depth),
            ("", None) => {
                let text = ["pattern", "minLength", "maxLength"];
                if text.iter().any(|key| schema.contains_key(*key)) {
                    text_limits(schema)?;
                }
                no_text_format(schema)
            }
            ("string", None) => {
                text_limits(schema)?;
                no_text_format(schema)
            }
            ("integer", _) => {
                for (bound, instead) in [
                    ("minimum", "exclusiveMinimum"),
                    ("maximum", "exclusiveMaximum"),
                ] {
                    let bound = schema.get(bound).or_else(|| schema.get(instead));
                    if bound.is_some_and(|bound| !bound.is_number()) {
                        return unread("a bound is no number");
                    }
                }
                Ok(Node::Value)
            }
            ("number" | "boolean" | "null", _) => Ok(Node::Value),
            (other, _) => unread(format!("{other:?} is no type")),
        }
    }

    fn nodes(&mut self, schemas: &Value, depth: usize) -> Result<Vec<Node>, Refusal> {
        match schemas.as_array() {
            Some(schemas) if !schemas.is_empty() => {
                schemas.iter().map(|s| self.node(s, depth + 1)).collect()
            }
            _ => unread("a list of schemas holds none"),
        }
    }

    fn reference(&mut self, reference: &Value, depth: usize) -> Result<Node, Refusal> {
        let Some(path) = reference.as_str().filter(|r| r.starts_with("#/")) else {
            return unread(format!("{reference} is no reference into the schema"));
        };
        if !self.targets.contains_key(path) {
            // Taken first, so a cycle back here stops.
            self.targets.insert(path.to_string(), None);
            let mut target = self.root;
            for step in path[2..].split('/') {
                let next = match target {
                    Value::Array(items) => step.parse().ok().and_then(|at: usize| items.get(at)),
                    other => other.get(step),
                };
                match next {
                    Some(next) => target = next,
                    None => return unread(format!("{path:?} names nothing in the schema")),
                }
            }
            let target = self.node(target, depth + 1)?;
            self.targets.insert(path.to_string(), Some(target));
        }
        Ok(Node::Ref(path.to_string()))
    }

    fn object(&mut self, schema: &Map<String, Value>, depth: usize) -> Result<Node, Refusal> {
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut properties = Vec::new();
        match schema.get("properties") {
            None => {}
            Some(Value::Object(map)) => {
                for (name, property) in map {
                    let value = self.node(property, depth + 1)?;
                    properties.push((name.clone(), value, required.contains(&name.as_str())));
                }
            }
            Some(_) => return unread("\"properties\" is no object"),
        }
        // As the template sorts them.
        properties.sort_by_key(|(name, ..)| name.to_ascii_lowercase());
        let open = match schema.get("additionalProperties") {
            None => !schema.contains_key("properties"),
            Some(Value::Bool(open)) => *open,
            Some(one @ Value::Object(_)) => {
                self.node(one, depth + 1)?;
                true
            }
            Some(_) => return unread("\"additionalProperties\" is no schema"),
        };
        Ok(Node::Object { properties, open })
    }

    fn array(&mut self, schema: &Map<String, Value>, depth: usize) -> Result<Node, Refusal> {
        match schema.get("items").or_else(|| schema.get("prefixItems")) {
            Some(Value::Array(items)) => {
                let items = items.iter().map(|item| self.node(item, depth + 1));
                Ok(Node::Tuple(items.collect::<Result<_, _>>()?))
            }
            items => {
                let item = match items {
                    Some(item) => self.node(item, depth + 1)?,
                    None => Node::Value,
                };
                counts(schema, ["minItems", "maxItems"])?;
                Ok(Node::Array(Box::new(item)))
            }
        }
    }

    /// Whether `node` says more of a value than that it is one.
    fn shaped(node: &Node) -> bool {
        match node {
            Node::Value => false,
            Node::AnyOf(nodes) => nodes.iter().any(Self::shaped),
            Node::AllOf(nodes) => matches!(&nodes[..], [one] if Self::shaped(one)),
            Node::Ref(_) | Node::Array(_) | Node::Tuple(_) | Node::Object { .. } => true,
        }
    }

    fn bound(&mut self, name: &str, body: String) -> String {
        self.size.rule(name, &body);
        self.rules.push((name.to_string(), body));
        name.to_string()
    }

    /// What to write for a value of `node`, its own rules under `name`.
    fn rule(&mut self, node: &Node, name: &str, depth: usize) -> Result<String, Refusal> {
        self.size.check()?;
        if depth > DEPTH {
            return unread("its schema is nested too deep");
        }
        let depth = depth + 1;
        let body = match node {
            Node::AnyOf(nodes) | Node::AllOf(nodes) if nodes.len() == 1 => {
                return self.rule(&nodes[0], name, depth);
            }
            Node::Value | Node::AllOf(_) => return Ok(VALUE.to_string()),
            node if !Self::shaped(node) => return Ok(VALUE.to_string()),
            Node::Ref(path) => {
                if let Some(rule) = self.named.get(path) {
                    return Ok(rule.clone());
                }
                let rule = format!("{}-ref-{}", self.prefix, self.named.len());
                self.named.insert(path.clone(), rule.clone());
                let Some(target) = self.targets.get(path).cloned().flatten() else {
                    return unread(format!("{path:?} was not read"));
                };
                let body = self.rule(&target, &format!("{rule}-value"), depth)?;
                return Ok(self.bound(&rule, body));
            }
            Node::AnyOf(nodes) => {
                let mut any = Vec::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    if Self::shaped(node) {
                        any.push(self.rule(node, &format!("{name}-{i}"), depth)?);
                    }
                }
                if any.len() < nodes.len() {
                    any.push(VALUE.to_string());
                }
                any.join(" | ")
            }
            Node::Array(item) => {
                let item = self.rule(item, &format!("{name}-item"), depth)?;
                format!(r#""[" space ("]" | {item} ("," space {item})* space "]")"#)
            }
            Node::Tuple(items) => {
                let mut list = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    list.push(self.rule(item, &format!("{name}-{i}"), depth)?);
                }
                format!(r#""[" space {} space "]""#, list.join(r#" "," space "#))
            }
            Node::Object { properties, open } if properties.is_empty() => {
                if *open {
                    return Ok(DICT.to_string());
                }
                r#""{" space "}""#.to_string()
            }
            Node::Object { properties, open } => {
                let members = self.members(properties, *open, name, depth)?;
                format!(r#""{{" space {members} space "}}""#)
            }
        };
        Ok(self.bound(name, body))
    }

    /// The members of an object, in order. A comma belongs to the member
    /// after it, so an optional one is left out together with its own.
    ///
    /// Built from the end: `rest` is what may follow once a member was
    /// written, `first` what the list may be while none was.
    fn members(
        &mut self,
        properties: &[(String, Node, bool)],
        open: bool,
        name: &str,
        depth: usize,
    ) -> Result<String, Refusal> {
        let mut rest = if open {
            format!(r#"("," space {PAIR})*"#)
        } else {
            String::new()
        };
        let mut first = open.then(|| format!("({PAIR} {rest})?"));
        for (i, (key, value, required)) in properties.iter().enumerate().rev() {
            let value = self.rule(value, &format!("{name}-{i}"), depth)?;
            let pair = format!("{} space {value}", key_rule(key));
            let alone = format!("{pair} {rest}");
            let (after, begins) = match (required, first) {
                (true, _) => (format!(r#""," space {pair} {rest}"#), alone),
                (false, first) => (
                    format!(r#"("," space {pair})? {rest}"#),
                    match first {
                        Some(first) => format!("({alone} | {first})"),
                        None => format!("({alone})?"),
                    },
                ),
            };
            if i > 0 {
                rest = self.bound(&format!("{name}-rest-{i}"), after);
            }
            first = Some(begins);
        }
        Ok(first.unwrap_or_default())
    }
}

/// The template writes every key bare. The model keeps that for
/// identifiers, and puts any other in one of three quotes.
fn key_rule(key: &str) -> String {
    let name = escape(key);
    let identifier = key.starts_with(|c: char| !c.is_ascii_digit())
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if identifier {
        return format!(r#""{name}:""#);
    }
    let mut any = Vec::new();
    if !key.is_empty() && !key.contains([':', '}']) && !key.starts_with(['\'', '"', '<']) {
        any.push(format!(r#""{name}""#));
    }
    let quote = escape(gemma::QUOTE);
    any.push(format!(r#""{quote}{name}{quote}""#));
    if !key.contains('\'') {
        any.push(format!(r#""'{name}'""#));
    }
    if !key.contains('"') {
        any.push(format!(r#""\"{name}\"""#));
    }
    format!(r#"({}) ":""#, any.join(" | "))
}

fn counts(schema: &Map<String, Value>, keys: [&str; 2]) -> Result<(), Refusal> {
    for key in keys {
        if schema
            .get(key)
            .is_some_and(|count| count.as_u64().is_none())
        {
            return unread(format!("{key:?} is no count"));
        }
    }
    Ok(())
}

fn text_limits(schema: &Map<String, Value>) -> Result<(), Refusal> {
    if schema.get("pattern").is_some_and(|p| !p.is_string()) {
        return unread("a \"pattern\" is no string");
    }
    counts(schema, ["minLength", "maxLength"])
}

fn no_text_format(schema: &Map<String, Value>) -> Result<Node, Refusal> {
    match schema.get("format") {
        Some(format) if !format.is_string() => unread("a \"format\" is no string"),
        _ => Ok(Node::Value),
    }
}
