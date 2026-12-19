//! Requests in flight together on one Metal model, through the routes.
//!
//! `cargo test -p frink-server --features metal concurrent_metal_tests -- --ignored`

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use axum::Router;
use frink_models::config::test_dense_fixture;
use frink_models::Decoder;

use crate::response_cache::ResponseCache;
use crate::tests::{post_json_uri, test_app_with_state, test_state};
use crate::{chat_template, model, GgufModel, Model, ServerTokenizer, StopTokens};

/// A decoder the fused Metal stacks serve, over a byte vocabulary.
fn decoder() -> Arc<Decoder> {
    for k in ["FRINK_METAL", "FRINK_METAL_ATTN"] {
        std::env::set_var(k, "1");
    }
    assert!(
        frink_core::metal_dense_enabled(),
        "Metal is off in this process; this run would test the CPU"
    );
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Arc::new(Decoder::new_random_small(cfg, 2, 256))
}

/// The routes over `decoder` with nothing remembered from another app,
/// so a repeated request is decoded again. `gated` is the private decode
/// gate a Metal server starts with.
fn app(decoder: &Arc<Decoder>, gated: bool) -> Router {
    let model = Model::Gguf(GgufModel {
        decoder: Arc::clone(decoder),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: false,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    });
    let mut state = test_state(model, ResponseCache::new(16, Duration::from_secs(60)));
    state.metal_private_decode_gate = gated.then(|| Arc::new(Mutex::new(())));
    test_app_with_state(Arc::new(state))
}

async fn complete(app: &Router, prompt: &str) -> String {
    let (status, body) = post_json_uri(
        app,
        "/v1/completions",
        serde_json::json!({
            "model": "m", "prompt": prompt, "max_tokens": 64, "temperature": 0
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body["choices"][0]["text"]
        .as_str()
        .expect("text")
        .to_string()
}

/// A completion decoding while `/v1/embeddings` runs answers what it
/// answers alone.
///
/// The server as it ships: one generation at a time, by the private
/// decode gate. An embeddings request runs the same decoder and never
/// took that gate, so before #875's fix it rebuilt the decoder's one
/// Metal KV arena between two tokens of the completion, which went on
/// over keys that were all zero. Run through these routes it hung: the
/// arena's mutex was held across a wait on the CPU pool, and the worker
/// waited for could be blocked on that mutex.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs an Apple Metal GPU"]
async fn a_completion_is_not_changed_by_embeddings_requests_beside_it() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let decoder = decoder();
    let prompt = "the quick brown fox";
    let alone = complete(&app(&decoder, true), prompt).await;
    for round in 0..8 {
        let app = app(&decoder, true);
        let done = Arc::new(AtomicBool::new(false));
        let embedded = Arc::new(AtomicUsize::new(0));
        let beside = {
            let (app, done, embedded) = (app.clone(), Arc::clone(&done), Arc::clone(&embedded));
            tokio::spawn(async move {
                while !done.load(Ordering::Relaxed) {
                    let (status, body) = post_json_uri(
                        &app,
                        "/v1/embeddings",
                        serde_json::json!({ "input": "jumps over the lazy dog" }),
                    )
                    .await;
                    assert_eq!(status, StatusCode::OK, "{body}");
                    embedded.fetch_add(1, Ordering::Relaxed);
                }
            })
        };
        // Not before the two really overlap.
        while embedded.load(Ordering::Relaxed) == 0 {
            tokio::task::yield_now().await;
        }
        let got = complete(&app, prompt).await;
        done.store(true, Ordering::Relaxed);
        beside.await.expect("embeddings");
        assert_eq!(
            got, alone,
            "round {round}: the embeddings changed the answer"
        );
    }
}

/// Completions decoding at once, with no gate between them, each answer
/// what they answer alone: the gate rations the device, and no answer
/// rests on it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs an Apple Metal GPU"]
async fn completions_decoding_at_once_answer_as_alone_without_the_gate() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let decoder = decoder();
    let prompts = [
        "the quick",
        "a lazy dog slept",
        "x",
        "one two three four five",
    ];
    let mut alone = Vec::new();
    for p in prompts {
        alone.push(complete(&app(&decoder, false), p).await);
    }
    for round in 0..8 {
        let app = app(&decoder, false);
        let running: Vec<_> = prompts
            .iter()
            .map(|&p| {
                let app = app.clone();
                tokio::spawn(async move { complete(&app, p).await })
            })
            .collect();
        for (i, r) in running.into_iter().enumerate() {
            assert_eq!(r.await.unwrap(), alone[i], "round {round}, request {i}");
        }
    }
}

/// Every choice of an `n > 1` request starts from the prompt.
///
/// The prompt is prefilled once and the other choices are forked from its
/// caches. A fused Metal prefill leaves the prompt's rows on the device
/// and placeholders on the host, and a fork copies the host, so choices
/// 1.. decoded over keys that were all zero (found while closing #875).
/// Greedy, so each choice must be the single answer.
#[tokio::test]
#[ignore = "needs an Apple Metal GPU"]
async fn every_choice_of_one_request_continues_the_prompt() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let decoder = decoder();
    let prompt = "the quick brown fox";
    let alone = complete(&app(&decoder, true), prompt).await;
    let (status, body) = post_json_uri(
        &app(&decoder, true),
        "/v1/completions",
        serde_json::json!({
            "model": "m", "prompt": prompt, "max_tokens": 64, "temperature": 0, "n": 3
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let choices = body["choices"].as_array().expect("choices");
    assert_eq!(choices.len(), 3);
    for (i, c) in choices.iter().enumerate() {
        assert_eq!(c["text"], alone.as_str(), "choice {i}");
    }
}
