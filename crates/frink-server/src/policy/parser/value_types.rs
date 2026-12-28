//! The JSON types a value of a schema may have, as llama.cpp reads them
//! (`common_chat_schema::value_types`, `common/json-schema.cpp`).
//!
//! Qwen3-Coder and the tagged families write every argument as text. The
//! grammar asks here whether an argument may be any text or must be JSON,
//! and the reader asks what the text then means, so the two cannot
//! disagree. Upstream answers for an argument of no stated type in two
//! ways: Qwen3-Coder's may be a string ([`Types::has`]), another's may not
//! ([`Types::may_be_string`]).

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Types(u8);

impl Types {
    const NONE: Types = Types(0);
    pub(crate) const STRING: Types = Types(1);
    const NULL: Types = Types(2);
    const BOOLEAN: Types = Types(4);
    /// Integers too: the reader takes any number where either may stand.
    const NUMBER: Types = Types(8);
    const ARRAY: Types = Types(16);
    const OBJECT: Types = Types(32);
    const ALL: Types = Types(63);
    /// A string the schema names, and not one that only nothing rules out.
    const NAMED_STRING: Types = Types(64 | 1);

    /// Of `schema`, a part of `document`, which its `$ref`s point into.
    pub(crate) fn of(schema: &Value, document: &Value) -> Types {
        walk(schema, document, &mut Vec::new())
    }

    /// `common_chat_schema::may_be_string`: whether a tagged argument is
    /// bare text. One the schema says nothing about is JSON.
    pub(crate) fn may_be_string(self) -> bool {
        self.has(Types::NAMED_STRING)
    }

    pub(crate) fn has(self, other: Types) -> bool {
        self.0 & other.0 == other.0
    }

    fn of_value(value: &Value) -> Types {
        match value {
            Value::Null => Types::NULL,
            Value::Bool(_) => Types::BOOLEAN,
            Value::Number(_) => Types::NUMBER,
            Value::String(_) => Types::NAMED_STRING,
            Value::Array(_) => Types::ARRAY,
            Value::Object(_) => Types::OBJECT,
        }
    }

    /// What `text` means where a value of these types is written as bare
    /// text: JSON of one of them that is no string, else the text, where
    /// a string may stand. There, whitespace around the JSON makes it
    /// text: upstream's JSON alternatives take none, and its string one
    /// takes the rest. `None` is text no value of these types has.
    pub(crate) fn read(self, text: &str) -> Option<Value> {
        let spaced = text.trim_matches([' ', '\t', '\n', '\r']).len() != text.len();
        let json = serde_json::from_str::<Value>(text)
            .ok()
            .filter(|_| !(spaced && self.has(Types::STRING)))
            .filter(|value| !value.is_string() && self.has(Types::of_value(value)));
        json.or_else(|| {
            self.has(Types::STRING)
                .then(|| Value::String(text.to_string()))
        })
    }

    fn any(all: impl Iterator<Item = Types>) -> Types {
        all.fold(Types::NONE, |a, b| Types(a.0 | b.0))
    }

    fn every(all: impl Iterator<Item = Types>) -> Types {
        // A child that says nothing names no string and rules none out.
        let (mut types, mut named) = (Types::ALL.0, None);
        for child in all {
            types &= child.0;
            if child != Types::ALL {
                named = Some(named.unwrap_or(true) && child.may_be_string());
            }
        }
        let named = if named == Some(true) {
            Types::NAMED_STRING.0
        } else {
            0
        };
        Types(types | named)
    }
}

/// In the order `build_node_impl` decides a node's kind. `seen` holds
/// the `$ref`s being followed; a cycle adds no type.
fn walk<'a>(schema: &'a Value, document: &'a Value, seen: &mut Vec<&'a str>) -> Types {
    let Some(object) = schema.as_object() else {
        return if *schema == Value::Bool(true) {
            Types::ALL
        } else {
            Types::NONE
        };
    };
    let list = |key: &str| object.get(key).and_then(Value::as_array);
    if let Some(reference) = object.get("$ref") {
        let target = reference.as_str().and_then(|reference| {
            let target = document.pointer(reference.strip_prefix('#')?)?;
            (!seen.contains(&reference)).then_some((reference, target))
        });
        let Some((reference, target)) = target else {
            return Types::NONE;
        };
        seen.push(reference);
        let found = walk(target, document, seen);
        seen.pop();
        return found;
    }
    let properties = object.contains_key("properties");
    if let Some(children) = list("oneOf")
        .or_else(|| list("anyOf"))
        .filter(|_| !properties)
    {
        return Types::any(children.iter().map(|c| walk(c, document, seen)));
    }
    // `const` and `enum` decide over a single `type`, and over each of a
    // list of them.
    if let Some(value) = object.get("const") {
        return Types::of_value(value);
    }
    if let Some(values) = list("enum") {
        return Types::any(values.iter().map(Types::of_value));
    }
    let shaped = properties
        || object
            .get("additionalProperties")
            .is_some_and(|v| *v != Value::Bool(true));
    let mut one = |declared: Option<&str>| {
        let all_of = list("allOf").filter(|_| match declared {
            None | Some("object") => !shaped,
            Some("string") => true,
            Some(_) => false,
        });
        if let Some(children) = all_of {
            return Types::every(children.iter().map(|c| walk(c, document, seen)));
        }
        match declared {
            None if shaped => Types::OBJECT,
            None if object.contains_key("items") || object.contains_key("prefixItems") => {
                Types::ARRAY
            }
            None if ["pattern", "minLength", "maxLength"]
                .iter()
                .any(|key| object.contains_key(*key))
                || object.get("format").is_some_and(is_string_format) =>
            {
                Types::NAMED_STRING
            }
            None => Types::ALL,
            Some("string") => Types::NAMED_STRING,
            Some("null") => Types::NULL,
            Some("boolean") => Types::BOOLEAN,
            Some("integer" | "number") => Types::NUMBER,
            Some("array") => Types::ARRAY,
            Some("object") => Types::OBJECT,
            Some(_) => Types::NONE,
        }
    };
    match object.get("type") {
        Some(Value::Array(types)) => Types::any(types.iter().map(|t| one(t.as_str()))),
        Some(declared) => one(declared.as_str()),
        None => one(None),
    }
}

/// `get_format`: a format named otherwise says nothing.
fn is_string_format(format: &Value) -> bool {
    matches!(
        format.as_str(),
        Some(
            "date"
                | "time"
                | "date-time"
                | "uuid"
                | "uuid1"
                | "uuid2"
                | "uuid3"
                | "uuid4"
                | "uuid5"
        )
    )
}

/// The tool's arguments: name, schema, and whether it is required.
/// Empty for a schema upstream does not read as an object
/// (`build_node_impl`, `common/json-schema.cpp`), whose call then takes
/// none.
pub(crate) fn arguments(schema: &Value) -> Vec<(&str, &Value, bool)> {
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

/// How MiniMax-M3 writes a value that is no string, for its grammar and its
/// reader (`common_chat_schema::kind`).
pub(crate) enum Kind<'a> {
    AnyOf(Vec<Value>),
    /// An object that names its properties.
    Object(Vec<(&'a str, &'a Value, bool)>),
    /// The schema of its items.
    Array(&'a Value),
    Json,
}

impl Kind<'_> {
    pub(crate) fn of(schema: &Value) -> Kind<'_> {
        static ANY: Value = Value::Bool(true);
        let has = |key: &str| schema.get(key).is_some();
        if has("$ref") {
            return Kind::Json;
        }
        if let Some(Value::Array(children)) = schema
            .get("oneOf")
            .or_else(|| schema.get("anyOf"))
            .filter(|_| !has("properties"))
        {
            return Kind::AnyOf(children.clone());
        }
        if let Some(Value::Array(types)) = schema.get("type") {
            let of_type = |one: &Value| {
                let mut child = schema.clone();
                child["type"] = one.clone();
                child
            };
            // A type named twice adds nothing, and nested would double the
            // work at every level.
            let mut distinct: Vec<&Value> = Vec::new();
            for one in types {
                if !distinct.contains(&one) {
                    distinct.push(one);
                }
            }
            return Kind::AnyOf(distinct.into_iter().map(of_type).collect());
        }
        let properties = arguments(schema);
        if !properties.is_empty() {
            return Kind::Object(properties);
        }
        if has("const") || has("enum") {
            return Kind::Json;
        }
        let items = schema.get("items").or_else(|| schema.get("prefixItems"));
        let array = match schema.get("type").and_then(Value::as_str) {
            Some(declared) => declared == "array",
            None => {
                let shaped = schema
                    .get("additionalProperties")
                    .is_some_and(|v| *v != Value::Bool(true));
                items.is_some() && !shaped && !has("properties") && !has("allOf")
            }
        };
        match items {
            // A tuple.
            Some(Value::Array(_)) => Kind::Json,
            _ if array => Kind::Array(items.unwrap_or(&ANY)),
            _ => Kind::Json,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The kinds `build_node_impl` tells apart, in its order.
    #[test]
    fn the_types_of_a_schema_are_those_upstream_reads() {
        let document = json!({"$defs": {
            "s": {"type": "string"}, "n": {"type": "integer"},
            "loop": {"$ref": "#/$defs/loop"},
        }});
        let or = |a: Types, b: Types| Types(a.0 | b.0);
        for (types, schema) in [
            (
                Types::NAMED_STRING,
                json!({"type": "string", "enum": ["a"]}),
            ),
            (Types::ALL, json!({"description": "anything"})),
            (Types::ALL, json!(true)),
            (Types::ALL, json!({"not": {"type": "string"}})),
            (Types::ALL, json!({"format": "email"})),
            (Types::NAMED_STRING, json!({"format": "date"})),
            (Types::NAMED_STRING, json!({"const": "x"})),
            (Types::NUMBER, json!({"const": 1})),
            (
                or(Types::NUMBER, Types::NAMED_STRING),
                json!({"enum": [1, "x"]}),
            ),
            (
                or(Types::NULL, Types::NAMED_STRING),
                json!({"type": ["null", "string"]}),
            ),
            (
                or(Types::NULL, Types::ARRAY),
                json!({"type": ["null", "array"]}),
            ),
            (
                or(Types::NULL, Types::NAMED_STRING),
                json!({"anyOf": [{"type": "null"}, {"$ref": "#/$defs/s"}]}),
            ),
            (
                Types::NAMED_STRING,
                json!({"allOf": [{}, {"type": "string"}]}),
            ),
            (
                Types::NONE,
                json!({"allOf": [{"type": "null"}, {"type": "string"}]}),
            ),
            (Types::NUMBER, json!({"$ref": "#/$defs/n"})),
            (Types::NONE, json!({"$ref": "#/$defs/loop"})),
            (
                Types::OBJECT,
                json!({"properties": {}, "anyOf": [{"type": "string"}]}),
            ),
            (Types::ARRAY, json!({"items": {}})),
        ] {
            assert_eq!(Types::of(&schema, &document), types, "{schema}");
        }
    }

    /// `build_node_impl` for a value that is no string. Sabotage, each red:
    /// follow a `$ref`; read a tuple or an array of no stated type as
    /// something else; keep a type named twice.
    #[test]
    fn a_value_is_written_as_the_kind_upstream_reads() {
        fn spell(kind: Kind<'_>) -> String {
            match kind {
                Kind::AnyOf(children) => {
                    let of: Vec<_> = children.iter().map(|c| spell(Kind::of(c))).collect();
                    format!("any of {}", of.join(", "))
                }
                Kind::Object(properties) => format!("object of {}", properties.len()),
                Kind::Array(items) => format!("array of {items}"),
                Kind::Json => "json".to_string(),
            }
        }
        for (schema, kind) in [
            (json!({"type": "array", "items": {}}), "array of {}"),
            (json!({"type": "array"}), "array of true"),
            (json!({"items": {}}), "array of {}"),
            (json!({"prefixItems": {}}), "array of {}"),
            (json!({"items": {}, "allOf": []}), "json"),
            (json!({"items": {}, "additionalProperties": false}), "json"),
            (json!({"type": "integer", "items": {}}), "json"),
            (json!({"type": "array", "items": [{}, {}]}), "json"),
            (json!({"$ref": "#/a", "type": "array"}), "json"),
            (json!({"const": [1], "type": "array"}), "json"),
            (json!({"type": "object"}), "json"),
            (json!({"properties": {"a": {}}}), "object of 1"),
            (
                json!({"properties": {"a": {}}, "anyOf": [{}]}),
                "object of 1",
            ),
            (
                json!({"oneOf": [{"type": "array"}, {"type": "null"}]}),
                "any of array of true, json",
            ),
            (
                json!({"type": ["array", "array", "null"], "items": {}}),
                "any of array of {}, json",
            ),
        ] {
            assert_eq!(spell(Kind::of(&schema)), kind, "{schema}");
        }
    }
}
