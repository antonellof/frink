//! Images on the KV block pool (`FRINK_KV_POOL_BLOCKS`): every row of an
//! image is reserved before the first forward, and a prompt no pool of
//! that size could hold is refused before its images are encoded.

use super::*;
use crate::generate::KvPoolConfig;
use frink_core::cache::{KvBlockPool, KvCache};
use std::sync::Mutex;

const BLOCK: usize = 4;

type Pool = Arc<Mutex<KvBlockPool>>;

/// The case's server on a pool `short` blocks smaller than its golden's
/// prompt and 32 tokens need.
fn pooled(case: Case, short: usize) -> (axum::Router, String, Pool, Arc<crate::AppState>) {
    let (mut state, want) = state_with(case, CONTENT, None);
    let (_, _, rows) = golden(case);
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let decoder = active.generative().unwrap().gguf_decoder().unwrap();
    let per_layer = decoder
        .kv_window
        .pooled_kv_rows(&decoder.config, rows, rows + 32);
    let need: usize = per_layer.iter().map(|r| r.div_ceil(BLOCK)).sum();
    let pool = Arc::new(Mutex::new(KvBlockPool::new(BLOCK, need - short)));
    state.kv_pool = Some(KvPoolConfig {
        pool: Arc::clone(&pool),
        queue_wait: Duration::ZERO,
        byte_budget: None,
    });
    let state = Arc::new(state);
    (test_app_with_state(Arc::clone(&state)), want, pool, state)
}

async fn every_golden_on_a_pool_of_its_size() {
    for case in [
        ONE, TWO, GEMMA3, PIXTRAL, LLAVA, LLAVA16, IDEFICS3, INTERNVL, MINICPMV, QWEN3VLMOE,
    ] {
        let (app, want, pool, _) = pooled(case, 0);
        every_route_of((app, want), case).await;
        let pool = pool.lock().unwrap();
        assert_eq!(pool.free_blocks(), pool.total_blocks(), "{}", case.golden);
    }
}

#[tokio::test]
async fn every_golden_is_answered_on_a_pool_of_exactly_its_size() {
    every_golden_on_a_pool_of_its_size().await;
}

#[cfg(feature = "metal")]
#[tokio::test]
#[ignore = "needs an Apple Metal GPU"]
async fn on_metal_every_golden_is_answered_on_a_pool_of_exactly_its_size() {
    if !metal_on() {
        return;
    }
    let before = frink_metal::metal_encode_stats().dispatches;
    every_golden_on_a_pool_of_its_size().await;
    assert!(
        frink_metal::metal_encode_stats().dispatches > before,
        "no Metal dispatch was encoded, so this run proves nothing about Metal"
    );
}

async fn ask(app: &axum::Router, case: Case) -> (StatusCode, serde_json::Value) {
    let content: Vec<_> = parts(case)
        .iter()
        .map(|p| match p {
            Part::Text(t) => json!({"type": "text", "text": t}),
            Part::Image(name) => {
                json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}})
            }
        })
        .collect();
    let body = json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
        "messages": [{"role": "user", "content": content}]});
    post_json_uri(app, "/v1/chat/completions", body).await
}

/// One block short, and the encoder held by another: a refusal that
/// waited for it would not come.
///
/// Sabotage: hand `fitted_max_tokens` no pool in `run_generation_emit`;
/// red.
#[tokio::test]
async fn a_prompt_no_pool_could_hold_is_refused_before_its_images_are_encoded() {
    let (app, _, _, state) = pooled(TWO, 1);
    let active = state.require_active().unwrap();
    let Model::Gguf(m) = active.generative().unwrap().as_ref() else {
        unreachable!("state_with builds a GGUF model");
    };
    let turn = m.mmproj.as_ref().unwrap().turns.wait(None).unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(20), ask(&app, TWO)).await;
    // Before the panic: a request stuck behind it would hang the runtime.
    drop(turn);
    let (status, body) = answer.expect("the refusal waited for the encoder");
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("KV pool blocks"), "{body}");
}

/// Blocks another request holds: a 503 to retry, and the same request
/// answered once they are back.
///
/// Sabotage: reserve `tokens.len()` rows in `generate`'s `contiguous`;
/// the decode runs out of blocks in the middle of the image.
#[tokio::test]
async fn an_image_prompt_waits_for_blocks_as_text_does() {
    let (app, want, pool, _) = pooled(TWO, 0);
    let other = KvCache::with_pool(1, 1, pool, 1).ok().unwrap();
    let (status, body) = ask(&app, TWO).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    drop(other);
    let (status, body) = ask(&app, TWO).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], want);
}
