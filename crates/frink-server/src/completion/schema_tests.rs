//! Every field llama-server's native schema reads, held to a decision
//! (#955): served, refused by name where it asks for something, or without
//! effect on this route upstream too.

use axum::http::StatusCode;
use serde_json::{json, Value};

use super::{CompletionRequest, UNSUPPORTED};

/// Written by `scripts/llama_cpp_native_fields.py`.
const SCHEMA: &str = include_str!("../../tests/llama_cpp_native_fields.txt");

/// What upstream reads and this route ignores, because its native answer is
/// the same whatever the value. `server-task.cpp` and `sampling.cpp` at the
/// pin.
const WITHOUT_EFFECT: &[(&str, &str)] = &[
    ("verbose", "`__verbose` is added to the OpenAI shapes only"),
    ("stream_options", "holds `include_usage` alone"),
    (
        "stream_options.include_usage",
        "read by the OpenAI chat stream only",
    ),
    ("mirostat_tau", "read under `mirostat` only, refused"),
    ("mirostat_eta", "read under `mirostat` only, refused"),
    (
        "adaptive_target",
        "read by `adaptive_p` only, which `samplers` refuses",
    ),
    (
        "adaptive_decay",
        "read by `adaptive_p` only, which `samplers` refuses",
    ),
    (
        "reasoning_format",
        "splits the reply of the OpenAI shapes; `content` here is the text as generated",
    ),
    (
        "reasoning_budget_start_tag",
        "read under a budget, a lazy grammar or `reasoning_control`, all refused",
    ),
    (
        "reasoning_budget_end_tags",
        "read under a budget, a lazy grammar or `reasoning_control`, all refused",
    ),
    (
        "reasoning_budget_end_tag",
        "the other name of `reasoning_budget_end_tags`",
    ),
    (
        "reasoning_budget_message",
        "read under a budget, a lazy grammar or `reasoning_control`, all refused",
    ),
    (
        "continue_final_message",
        "checked and dropped: a raw prompt has no final message",
    ),
];

/// Refused here, read by upstream outside its schema.
const OUTSIDE_THE_SCHEMA: &[&str] = &["id_slot"];

fn rows() -> impl Iterator<Item = Vec<&'static str>> {
    SCHEMA
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| l.split(',').collect())
}

fn request(body: Value) -> CompletionRequest {
    serde_json::from_value(body).expect("the wire parses")
}

/// Whether a field of [`CompletionRequest`] takes `name`: what no field
/// takes is left in `extra`.
fn has_a_field(name: &str) -> bool {
    let mut body = json!({"prompt": "hi"});
    body[name] = Value::Null;
    !request(body).extra.contains_key(name)
}

/// Sabotage: drop a row of `UNSUPPORTED`, of `WITHOUT_EFFECT`, or a field
/// of `CompletionRequest`; each is red and names the field.
#[test]
fn every_name_in_llama_cpps_schema_has_one_decision() {
    let names: Vec<&str> = rows().flatten().collect();
    assert!(names.len() > 60, "the list was read: {}", names.len());
    for name in &names {
        let decisions = [
            has_a_field(name),
            UNSUPPORTED.iter().any(|o| o.field == *name),
            WITHOUT_EFFECT.iter().any(|(field, _)| field == name),
        ];
        assert_eq!(
            decisions.iter().filter(|d| **d).count(),
            1,
            "`{name}`: served, refused, without effect = {decisions:?}"
        );
    }
    let refused = UNSUPPORTED.iter().map(|o| &o.field);
    for name in refused.chain(WITHOUT_EFFECT.iter().map(|(field, _)| field)) {
        assert!(
            names.contains(name) || OUTSIDE_THE_SCHEMA.contains(name),
            "`{name}` is decided here and not in llama.cpp's schema"
        );
    }
}

/// A new pin needs the list written again, so that what it adds shows.
#[test]
fn the_schema_list_is_from_the_pin() {
    // Read, not included: the file is outside the published crate.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/llama_cpp_pin");
    let pin = std::fs::read_to_string(path).expect("tools/llama_cpp_pin");
    assert!(
        SCHEMA.contains(&format!("at {}\n", pin.trim())),
        "llama_cpp_native_fields.txt is from another commit than tools/llama_cpp_pin: run \
         scripts/llama_cpp_native_fields.py"
    );
}

/// The first name in the schema's order wins, and `null` is absent.
///
/// Sabotage: swap two names in `budget`, or prefer `repetition_penalty`;
/// red.
#[test]
fn the_names_are_tried_in_llama_cpps_order() {
    let order: Vec<Vec<&str>> = rows().filter(|row| row.len() > 1).collect();
    assert!(order.contains(&vec!["n_predict", "max_completion_tokens", "max_tokens"]));
    assert!(order.contains(&vec!["repeat_penalty", "repetition_penalty"]));
    assert!(order.contains(&vec!["n_probs", "logprobs"]));

    for (body, tokens) in [
        (json!({"max_tokens": 3}), 3),
        (json!({"max_tokens": 3, "max_completion_tokens": 4}), 4),
        (
            json!({"max_tokens": 3, "max_completion_tokens": 4, "n_predict": 5}),
            5,
        ),
        (json!({"n_predict": null, "max_tokens": 3}), 3),
    ] {
        let budget = request(body.clone()).budget().unwrap();
        assert!(
            matches!(budget, super::Budget::Fixed(n) if n == tokens),
            "{body}: {budget:?}"
        );
    }
    let (status, message) = request(json!({"max_tokens": -2})).budget().unwrap_err();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(message.0.to_string().contains("max_tokens"), "{message:?}");

    for (body, penalty) in [
        (json!({"repetition_penalty": 1.5}), 1.5),
        (
            json!({"repetition_penalty": 1.5, "repeat_penalty": 1.25}),
            1.25,
        ),
    ] {
        let knobs = request(body.clone()).sampling_knobs().unwrap();
        assert_eq!(knobs.repetition_penalty, Some(penalty), "{body}");
    }

    let mut body = json!({"prompt": "hi", "logprobs": 5, "n_probs": 0});
    assert!(request(body.clone())
        .validate(crate::off_worker::OffWorker::TEST, false)
        .is_ok());
    body["n_probs"] = Value::Null;
    assert!(request(body)
        .validate(crate::off_worker::OffWorker::TEST, false)
        .is_err());
}

/// What asks for nothing upstream is served: every refused field at
/// `null`, and a time limit at llama.cpp's own default of -1.
#[test]
fn a_field_that_asks_for_nothing_is_served() {
    for option in UNSUPPORTED {
        let mut body = json!({"prompt": "hi"});
        body[option.field] = Value::Null;
        assert!(
            request(body)
                .validate(crate::off_worker::OffWorker::TEST, false)
                .is_ok(),
            "{}",
            option.field
        );
    }
    let body = json!({"prompt": "hi", "t_max_predict_ms": -1, "reasoning_budget_tokens": -1,
        "preserved_tokens": [], "grammar_triggers": [], "grammar_lazy": false});
    assert!(request(body)
        .validate(crate::off_worker::OffWorker::TEST, false)
        .is_ok());
}
