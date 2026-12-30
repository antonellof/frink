//! A checkpoint that suppresses tokens (`tokenizer.ggml.suppress_tokens`,
//! #958) through the real loader, on both loops, held to libllama's decode.
//!
//! The golden is `tools/oracle/suppress_decode.cpp`'s; `frink run`'s half is
//! `frink-cli/tests/suppress_tokens.rs`.

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::response_cache::ResponseCache;
use crate::serving::batch::{BatcherConfig, ContinuousBatcher};
use crate::tests::{test_app_with_state, test_state};
use crate::{GgufModel, Model};

const TESTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../frink-models/tests");

fn app(batched: bool) -> axum::Router {
    let path = format!("{TESTS}/fixtures/llama_suppress_tiny.gguf");
    let checkpoint = crate::model::load_from_path(&path).expect("the fixture loads");
    let crate::model::LoadedModel::Gguf(g) = checkpoint.model else {
        panic!("a generic decoder");
    };
    let (decoder, tokenizer) = (Arc::new(g.decoder), Arc::new(g.tokenizer));
    let batcher = batched.then(|| {
        let tokenizer = Arc::clone(&tokenizer);
        ContinuousBatcher::spawn_with_config(
            Arc::clone(&decoder),
            Arc::new(move |ids: &[usize]| tokenizer.decode_bytes(ids)),
            BatcherConfig::default(),
        )
    });
    let model = Model::Gguf(GgufModel {
        decoder,
        tokenizer,
        stop_tokens: g.stop_tokens,
        bos_id: g.bos_id,
        facts: g.facts,
        is_synthetic: false,
        chat_template: g.chat_template,
        draft: None,
        mmproj: None,
    });
    let mut state = test_state(model, ResponseCache::new(4, Duration::from_secs(60)));
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    Arc::get_mut(active).expect("the only handle").batcher = batcher;
    test_app_with_state(Arc::new(state))
}

async fn content(app: &axum::Router, body: Value) -> String {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let request = axum::http::Request::post("/completion")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let answer: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(status, StatusCode::OK, "{answer}");
    answer["content"].as_str().unwrap().to_string()
}

/// Sabotage: drop the bans at the `logit_bias` seam of
/// `run_generation_emit`; red on both loops.
#[tokio::test]
async fn both_loops_never_sample_a_suppressed_token() {
    let read = |name: &str| -> Value {
        let text = std::fs::read_to_string(format!("{TESTS}/llama_suppress/{name}.json"));
        serde_json::from_str(&text.unwrap()).unwrap()
    };
    let (spec, golden) = (read("cases"), read("golden"));
    let cases = spec["cases"].as_array().unwrap();
    let golden = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), golden.len());
    for batched in [false, true] {
        let app = app(batched);
        for (case, want) in cases.iter().zip(golden) {
            assert_eq!(case["name"], want["name"]);
            // `19+50`, the CLI's spelling.
            let bias: Vec<Value> = case["bias"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| {
                    let (id, bias) = entry.as_str().unwrap().split_once('+').unwrap();
                    json!([id.parse::<i64>().unwrap(), bias.parse::<f64>().unwrap()])
                })
                .collect();
            let repeat = case["repeat"].as_f64().unwrap_or(1.0);
            let body = json!({
                "prompt": spec["prompt"], "n_predict": spec["n_predict"],
                "temperature": 0, "repeat_penalty": repeat, "logit_bias": bias,
                // As the golden is written.
                "skip_special_tokens": false,
            });
            let text = content(&app, body).await;
            assert_eq!(text, want["text"], "{}, batched {batched}", case["name"]);
        }
    }
}
