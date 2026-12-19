//! Schemas and grammars a client can send, on half the stack of a server's
//! worker thread. An overflow aborts the process, and with it every other
//! request, so this has a test binary of its own (#939).
//!
//! Sabotage: raise `GrammarSize::MAX_DEPTH`, the pattern's `MAX_GROUPS` or
//! the parser's `MAX_NESTING` out of reach; the binary aborts. Do not stop
//! at a finished rule in `detect_left_recursion`; a test does not end.

use frink_models::grammar::{json_schema_to_grammar_value, Grammar, GrammarError, SchemaError};
use serde_json::{json, Map, Value};

fn on_a_small_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(1 << 20)
        .spawn(test)
        .expect("a thread")
        .join()
        .expect("the test passes");
}

fn compiles(schema: &Value) {
    let text = json_schema_to_grammar_value(schema).expect("the schema converts");
    Grammar::from_str_with_root(&text, "root").expect("the grammar starts");
}

fn too_large(schema: &Value) -> String {
    match json_schema_to_grammar_value(schema) {
        Err(SchemaError::TooLarge { why }) => why,
        other => panic!("{:.200}", format!("{other:?}")),
    }
}

/// `n` definitions, each made from a reference to the next.
fn chain(n: usize, link: impl Fn(Value) -> Value) -> Value {
    let mut defs = Map::new();
    for i in 0..n {
        let next = json!({"$ref": format!("#/$defs/d{}", i + 1)});
        defs.insert(format!("d{i}"), link(next));
    }
    defs.insert(format!("d{n}"), json!({"type": "string"}));
    let first = json!({"$ref": "#/$defs/d0"});
    json!({"type": "object", "properties": {"x": first}, "$defs": defs})
}

#[test]
fn an_object_of_many_optional_properties() {
    on_a_small_stack(|| {
        let object = |n: usize| {
            let names = (0..n).map(|i| (format!("p{i}"), json!({"type": "string"})));
            let properties: Map<String, Value> = names.collect();
            json!({"type": "object", "properties": properties, "additionalProperties": false})
        };
        compiles(&object(19_000));
        // Under another rule the parser counts them all as one repetition.
        compiles(&json!({"type": "array", "items": object(900)}));
        too_large(&json!({"type": "array", "items": object(19_000)}));
    });
}

#[test]
fn a_long_property_name_beside_open_properties() {
    on_a_small_stack(|| {
        let object = |n: usize, open: bool| {
            let name = "a".repeat(n);
            json!({
                "type": "object",
                "properties": {name: {"type": "string"}},
                "additionalProperties": open,
            })
        };
        compiles(&object(900, true));
        compiles(&object(100_000, false));
        assert!(too_large(&object(100_000, true)).contains("\"aaaa"));
    });
}

#[test]
fn a_long_chain_of_references() {
    on_a_small_stack(|| {
        let union = |next: Value| json!({"anyOf": [next]});
        let object = |next: Value| json!({"type": "object", "additionalProperties": next});
        compiles(&chain(250, |next| next));
        compiles(&chain(120, union));
        compiles(&chain(120, object));
        too_large(&chain(15_000, |next| next));
        too_large(&chain(5_000, union));
        too_large(&chain(5_000, object));
    });
}

/// Each reference holds a copy of its target, and a target has any number
/// of spellings.
///
/// Sabotage: leave the check of `copied` out of `refs::walk`; red.
#[test]
fn many_references_to_one_large_target() {
    on_a_small_stack(|| {
        let refs = |n: usize| {
            let spelled = |i: usize| json!({"$ref": format!("#/$defs/l/{}", "0".repeat(i + 1))});
            let all: Vec<Value> = (0..n).map(spelled).collect();
            let large = json!({"type": "string", "description": "d".repeat(100_000)});
            json!({
                "type": "object",
                "properties": {"x": {"anyOf": all}},
                "$defs": {"l": [large]},
            })
        };
        compiles(&refs(50));
        too_large(&refs(200));
    });
}

#[test]
fn a_pattern_of_nested_groups() {
    on_a_small_stack(|| {
        let nested = |n: usize| {
            let pattern = format!("^{}a{}$", "(".repeat(n), ")".repeat(n));
            json!({"type": "string", "pattern": pattern})
        };
        compiles(&nested(200));
        too_large(&nested(50_000));
    });
}

#[test]
fn a_grammar_of_nested_groups() {
    on_a_small_stack(|| {
        let nested = |n: usize| format!("root ::= {}\"a\"{}", "(".repeat(n), ")".repeat(n));
        let start = |n: usize| Grammar::from_str_with_root(&nested(n), "root");
        start(1000).expect("within the limit");
        assert!(matches!(
            start(50_000),
            Err(GrammarError::NestedTooDeep { .. })
        ));
    });
}

#[test]
fn a_long_chain_of_rules_is_searched_for_left_recursion_once() {
    on_a_small_stack(|| {
        let chain = |n: usize, body: fn(usize) -> String, last: &str| {
            let rules: String = (0..n)
                .map(|i| format!("r{i} ::= {}\n", body(i + 1)))
                .collect();
            let text = format!("root ::= r0\n{rules}r{n} ::= {last}\n");
            Grammar::from_str_with_root(&text, "root")
        };
        chain(100_000, |next| format!("r{next}"), "\"a\"").expect("no left recursion");
        chain(60, |next| format!("r{next} | r{next}"), "\"a\"").expect("no left recursion");
        for body in [
            |next| format!("r{next}"),
            |next| format!("\"b\"? r{next} | \"c\""),
        ] {
            assert!(matches!(
                chain(1000, body, "\"a\" | r0"),
                Err(GrammarError::LeftRecursion { .. })
            ));
        }
    });
}
