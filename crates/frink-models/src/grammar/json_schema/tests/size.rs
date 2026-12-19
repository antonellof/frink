//! The limits of [`super::super::GrammarSize`], and the numbered names. What
//! could overflow a stack is in `tests/grammar_stack.rs`.

use super::super::{json_schema_to_grammar_value, GrammarBuilder, SchemaError};

/// A list of types is converted once per type, so lists nested `n` deep
/// made `2^n` copies of the innermost schema (#939).
///
/// Do not sabotage this one: it would take the machine's memory. The next
/// two hold each limit alone, on schemas that stay small without it.
#[test]
fn nested_type_lists_are_refused_before_they_grow() {
    let nested = |levels: usize| {
        (0..levels).fold(serde_json::json!({"type": "string"}), |inner, _| {
            serde_json::json!({"type": ["object", "object"], "properties": {"a": inner}})
        })
    };
    assert!(json_schema_to_grammar_value(&nested(8)).is_ok());
    assert!(matches!(
        json_schema_to_grammar_value(&nested(40)),
        Err(SchemaError::TooLarge { .. })
    ));
}

/// Sabotage: do not count in `GrammarSize::node`; red.
#[test]
fn a_type_list_is_limited_in_length() {
    let list = |n: usize| serde_json::json!({"type": vec!["string"; n]});
    assert!(json_schema_to_grammar_value(&list(10_000)).is_ok());
    assert!(matches!(
        json_schema_to_grammar_value(&list(20_000)),
        Err(SchemaError::TooLarge { .. })
    ));
}

/// One list over text that every entry repeats.
///
/// Sabotage: count no text in `GrammarSize::rule`; red.
#[test]
fn a_long_type_list_over_a_large_schema_is_refused() {
    let words: Vec<String> = (0..20_000).map(|i| format!("word number {i}")).collect();
    let once = serde_json::json!({"type": "string", "enum": words});
    assert!(json_schema_to_grammar_value(&once).is_ok());
    let many = serde_json::json!({"type": vec!["string"; 200], "enum": words});
    assert!(matches!(
        json_schema_to_grammar_value(&many),
        Err(SchemaError::TooLarge { .. })
    ));
}

/// Large for a schema written by hand, and far from the limits.
#[test]
fn a_large_ordinary_schema_converts() {
    let field = |i: usize| {
        let value = serde_json::json!({"type": ["string", "null"], "description": "d"});
        (format!("field_{i}"), value)
    };
    let group = |i: usize| {
        let names: Vec<String> = (0..40).map(|i| field(i).0).collect();
        let fields: serde_json::Map<_, _> = (0..40).map(field).collect();
        let value = serde_json::json!({
            "type": "object", "properties": fields, "required": names,
        });
        (format!("group_{i}"), value)
    };
    let groups: serde_json::Map<_, _> = (0..100).map(group).collect();
    let names: Vec<String> = (0..100).map(|i| group(i).0).collect();
    let schema = serde_json::json!({"type": "object", "properties": groups, "required": names});
    json_schema_to_grammar_value(&schema).expect("12,101 schemas");
}

/// Names that collapse to one rule name are told apart by a number, the
/// lowest that is free. The search does not start over for each.
///
/// Sabotage: do not look in `Suffixes::bodies`; red.
#[test]
fn colliding_rule_names_take_the_lowest_free_number() {
    let mut b = GrammarBuilder::new();
    assert_eq!(b.add_rule("x1", "\"taken\""), "x1");
    for (body, name) in [("a", "x"), ("b", "x0"), ("c", "x2"), ("d", "x3")] {
        assert_eq!(b.add_rule("x", &format!("\"{body}\"")), name);
    }
    for (body, name) in [("d", "x3"), ("taken", "x1"), ("a", "x"), ("b", "x0")] {
        assert_eq!(b.add_rule("x", &format!("\"{body}\"")), name);
    }
    assert_eq!(b.add_rule("x", "\"e\""), "x4");
}

/// A length limit the parser cannot unroll is the ordinary way to its
/// repetition limit, so the refusal names the keywords first. llama.cpp's
/// parser has the same limit.
///
/// Sabotage: give both of the parser's limits one cause; red.
#[test]
fn a_long_length_limit_is_refused_by_its_keyword() {
    let string = |max: u64| serde_json::json!({"type": "string", "maxLength": max});
    assert!(json_schema_to_grammar_value(&string(1999)).is_ok());
    let list = serde_json::json!({"type": "array", "items": {}, "maxItems": 5000});
    for schema in [string(5000), list] {
        let Err(SchemaError::TooLarge { why }) = json_schema_to_grammar_value(&schema) else {
            panic!("{schema} was not refused as too large");
        };
        assert!(
            why.contains("\"maxLength\"") && why.contains("\"maxItems\""),
            "{why}"
        );
        assert!(!why.contains("additionalProperties"), "{why}");
    }
}
