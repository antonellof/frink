//! The request defaults on the wire: each one reaches the answer on every
//! generation route, and a request's own field still wins.
//!
//! The fixture is the byte-vocabulary model, decoding greedily
//! (`temperature: 0` in every body), so a forced or banned byte is read
//! straight off the text.

use std::sync::Arc;

use axum::http::StatusCode;
use frink_models::tokenizer::StopTokens;
use serde_json::{json, Value};

use crate::sampling_defaults::{SamplingDefaults, ServedDefaults};
use crate::tests::{get_json_uri, post_json_uri, streaming_test_app_with};

use super::RequestDefaults;

/// What `FRINK_SAMPLING_DEFAULTS` = `flags` would serve a model with.
fn served(flags: Value) -> ServedDefaults {
    let d: SamplingDefaults = serde_json::from_value(flags).expect("valid defaults");
    ServedDefaults {
        knobs: d.knobs().expect("valid knobs"),
        request: Arc::new(RequestDefaults::from_defaults(&d).expect("valid request defaults")),
    }
}

const ROUTES: [&str; 3] = [
    frink_api::routes::COMPLETION,
    frink_api::routes::V1_COMPLETIONS,
    frink_api::routes::V1_CHAT_COMPLETIONS,
];

/// Eight greedy tokens on `route`, with `extra` laid over the body.
async fn text(app: &axum::Router, route: &str, extra: Value) -> String {
    let mut body = if route == frink_api::routes::V1_CHAT_COMPLETIONS {
        json!({"model": "x", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    } else if route == frink_api::routes::COMPLETION {
        json!({"model": "x", "prompt": "hi", "n_predict": 8})
    } else {
        json!({"model": "x", "prompt": "hi", "max_tokens": 8})
    };
    body["temperature"] = json!(0);
    for (k, v) in extra.as_object().expect("an object") {
        body[k] = v.clone();
    }
    let (status, out) = post_json_uri(app, route, body).await;
    assert_eq!(status, StatusCode::OK, "{route}: {out}");
    out["content"]
        .as_str()
        .or_else(|| out["choices"][0]["text"].as_str())
        .or_else(|| out["choices"][0]["message"]["content"].as_str())
        .unwrap_or_else(|| panic!("{route}: no text in {out}"))
        .to_string()
}

fn all(text: &str, c: char) -> bool {
    !text.is_empty() && text.chars().all(|t| t == c)
}

/// **`-l` biases a silent request on every route, and a request's own
/// `logit_bias`, `null` and `{}` included, replaces the list.**
///
/// Sabotage: serve `LogitBias::parse` alone in `RequestDefaults::
/// logit_bias` (no `-l`); the first assertion goes red.
#[tokio::test]
async fn the_default_logit_bias_is_replaced_by_the_requests() {
    let app = streaming_test_app_with(
        served(json!({"logit_bias": ["65+100"]})),
        StopTokens::default(),
    );
    for route in ROUTES {
        let forced = text(&app, route, json!({})).await;
        assert!(all(&forced, 'A'), "{route} ignored -l: {forced:?}");
        for own in [json!({"66": 100.0}), json!(null)] {
            let replaced = text(&app, route, json!({"logit_bias": own})).await;
            assert!(
                !replaced.contains('A'),
                "{route}: a request's logit_bias {own} kept -l: {replaced:?}"
            );
        }
    }
}

/// **`--grammar` constrains a silent request on every route; a
/// request's own constraint replaces it, and so do tools in use on the
/// chat route.**
///
/// Sabotage: return `None` from `completion_grammar`; the
/// `/completion` arm goes red.
#[tokio::test]
async fn the_default_grammar_constrains_until_a_request_states_its_own() {
    let app = streaming_test_app_with(
        served(json!({"grammar": "root ::= \"B\"*"})),
        StopTokens::default(),
    );
    for route in ROUTES {
        let constrained = text(&app, route, json!({})).await;
        assert!(all(&constrained, 'B'), "{route}: {constrained:?}");
        let own = text(&app, route, json!({"grammar": "root ::= \"C\"*"})).await;
        assert!(all(&own, 'C'), "{route}: {own:?}");
    }
    let schema = text(
        &app,
        frink_api::routes::COMPLETION,
        json!({"json_schema": {"type": "boolean"}}),
    )
    .await;
    assert!(
        "true".starts_with(&schema) || "false".starts_with(&schema),
        "the request's json_schema did not replace --grammar: {schema:?}"
    );
    let tools = json!({
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    });
    let unconstrained = text(&app, frink_api::routes::V1_CHAT_COMPLETIONS, tools).await;
    assert!(
        !all(&unconstrained, 'B'),
        "tools in use replace the default grammar upstream: {unconstrained:?}"
    );
}

/// **`--ignore-eos` bans the end-of-generation tokens of a silent
/// request and runs past them; a request's own `logit_bias` clears the
/// bans, as upstream's handler clears the list they were added to, and
/// its own `ignore_eos: true` adds them again.**
///
/// `-l 65+100` forces `A`, this model's only end-of-generation token, so
/// only a ban keeps it out.
///
/// Sabotage: drop either `ban_end_of_generation()` call in
/// `RequestDefaults::logit_bias`, or resolve the bans against no tokens
/// at the `run_generation_emit` seam; this goes red.
#[tokio::test]
async fn ignore_eos_bans_the_end_of_generation_tokens() {
    let eog = StopTokens::from_eos(Some(65));
    let app = streaming_test_app_with(
        served(json!({"ignore_eos": true, "logit_bias": ["65+100"]})),
        eog,
    );
    for route in ROUTES {
        let silent = text(&app, route, json!({})).await;
        assert!(
            !silent.is_empty() && !silent.contains('A'),
            "{route}: --ignore-eos did not ban the end-of-generation token: {silent:?}"
        );
        let banned = text(
            &app,
            route,
            json!({"logit_bias": {"65": 100.0}, "ignore_eos": true}),
        )
        .await;
        assert!(
            !banned.is_empty() && !banned.contains('A'),
            "{route}: ignore_eos: true did not ban the end-of-generation token: {banned:?}"
        );
        let own = text(&app, route, json!({"logit_bias": {"65": 100.0}})).await;
        // Forced by the request's own bias, which replaced the bans, and
        // not stopped on: the default `ignore_eos` still runs past it.
        assert_eq!(own.chars().count(), 8, "{route}: {own:?}");
        assert!(all(&own, 'A'), "{route}: {own:?}");
    }
    let (_, out) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        json!({"prompt": "hi", "n_predict": 4, "temperature": 0, "logit_bias": {"66": 100.0}}),
    )
    .await;
    assert_eq!(out["generation_settings"]["ignore_eos"], true, "{out}");
    let no_bans = text(
        &app,
        frink_api::routes::COMPLETION,
        json!({"logit_bias": {"65": 100.0}, "ignore_eos": false}),
    )
    .await;
    assert_eq!(
        no_bans, "",
        "ignore_eos: false stops on the forced EOG: {no_bans:?}"
    );
}

/// **`-s` seeds a silent request on every route**: sampled at a high
/// temperature, it draws exactly what the same request naming that seed
/// draws, and a different seed draws something else.
///
/// Sabotage: `/v1/completions` back to `req.seed.unwrap_or(0)`; its arm
/// goes red.
#[tokio::test]
async fn the_default_seed_seeds_a_silent_request() {
    let app = streaming_test_app_with(served(json!({"seed": 1234})), StopTokens::default());
    for route in ROUTES {
        let sampled = |extra: Value, salt: &str| {
            let mut extra = extra;
            extra["temperature"] = json!(1.5);
            // A seeded chat request is cacheable, keyed on the seed it
            // ran under; a salt per call makes each one decode.
            if route == frink_api::routes::V1_CHAT_COMPLETIONS {
                extra["cache_salt"] = json!(salt);
            }
            text(&app, route, extra)
        };
        let silent = sampled(json!({}), "silent").await;
        let named = sampled(json!({"seed": 1234}), "named").await;
        let other = sampled(json!({"seed": 99}), "other").await;
        assert_eq!(silent, named, "{route}: -s did not seed a silent request");
        assert_ne!(named, other, "{route}: the seed changes nothing here");
    }
}

/// **`-s` is what `/completion` echoes and `/props` reports.**
#[tokio::test]
async fn the_default_seed_is_served_and_reported() {
    let app = streaming_test_app_with(served(json!({"seed": 1234})), StopTokens::default());
    let (_, out) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        json!({"prompt": "hi", "n_predict": 2}),
    )
    .await;
    assert_eq!(out["generation_settings"]["seed"], 1234, "{out}");
    let (_, out) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        json!({"prompt": "hi", "n_predict": 2, "seed": 5}),
    )
    .await;
    assert_eq!(out["generation_settings"]["seed"], 5, "{out}");
    let (_, props) = get_json_uri(&app, frink_api::routes::PROPS).await;
    assert_eq!(
        props["default_generation_settings"]["params"]["seed"], 1234,
        "{props}"
    );
}

/// **A model's own knobs reach a silent request**: what a GGUF's
/// `general.sampling.*` lays under the flags travels with the model and
/// is what `/completion` resolves against and `/props` reports.
#[tokio::test]
async fn a_models_knobs_reach_a_silent_request() {
    let app = streaming_test_app_with(
        served(json!({"temperature": 0.6, "top_k": 20})),
        StopTokens::default(),
    );
    let (_, out) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        json!({"prompt": "hi", "n_predict": 2, "seed": 1}),
    )
    .await;
    let settings = &out["generation_settings"];
    assert_eq!(settings["top_k"], 20, "{out}");
    assert!((settings["temperature"].as_f64().expect("a number") - 0.6).abs() < 1e-6);
    let (_, props) = get_json_uri(&app, frink_api::routes::PROPS).await;
    assert_eq!(props["default_generation_settings"]["params"]["top_k"], 20);
}
