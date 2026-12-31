use std::sync::{Arc, Mutex};
use std::time::Duration;

use frink_core::cache::KvBlockPool;
use frink_models::config::test_dense_fixture;
use frink_models::decoder::KvWindowPolicy;
use frink_models::tokenizer::StopTokens;
use frink_models::Decoder;

use super::*;
use crate::generate::tests::{greedy_params, pool_config};
use crate::generate::{generate, FinishReason};
use crate::model::ServerTokenizer;
use crate::token_probs::PerTokenProbs;

const WINDOW: usize = 16;
const N_LAYERS: usize = 4;
const BLOCK: usize = 4;

/// Four layers, the even ones sliding over a 16-position window and
/// the odd ones attending over everything: the alternating shape
/// (Gemma-2/3, gpt-oss) whose dense half must keep every row.
fn alternating(policy: KvWindowPolicy) -> Decoder {
    let mut cfg = test_dense_fixture();
    cfg.sliding_window = Some(WINDOW);
    cfg.swa_layers = frink_models::swa_layers::SwaLayers::period(2, false);
    let mut decoder = Decoder::new_random_small(cfg, N_LAYERS, 256);
    decoder.kv_window = policy;
    decoder
}

/// The rows one cache reserved from the pool: its buffer's capacity,
/// which `KvCache::with_pool` sizes from the reservation and never
/// shrinks.
fn reserved_rows(cache: &KvCache) -> usize {
    cache.capacity_elems().0 / cache.k_width()
}

/// The text the run emitted, and the distributions its logprobs
/// recorded, so two runs compare bit for bit rather than only by
/// argmax. Asserts the run decoded all `max_tokens`.
fn run(
    decoder: &Decoder,
    prompt: &str,
    max_tokens: usize,
    pool: Option<&KvPoolConfig>,
) -> (String, PerTokenProbs) {
    let mut params = greedy_params(max_tokens);
    params.reports = crate::token_probs::Reports::AfterSamplers;
    let mut text = String::new();
    let (mut finish, _rows, _ids, usage) = generate(
        decoder,
        &ServerTokenizer::Byte,
        &StopTokens::default(),
        None,
        prompt,
        &params,
        pool,
        None,
        None,
        None,
        None,
        |_, s| text.push_str(s),
    )
    .expect("the pool was sized for this request");
    let (reason, probs) = finish.remove(0);
    assert_eq!(reason, FinishReason::Length);
    assert_eq!(usage.completion_tokens, max_tokens);
    assert!(!probs.is_empty(), "logprobs were asked for");
    (text, probs)
}

/// **Tokens do not change.** A windowed model decoded past many
/// windows on a pool that reserved only the window for its sliding
/// layers answers bit for bit what the same weights answer keeping
/// every row, pooled or not.
///
/// The pool is sized to EXACTLY the windowed reservation, with no
/// spare block: a sliding layer that ever held one row more than it
/// reserved would ask the pool for a block it does not have, and the
/// decoder's push would panic. So this is also the test that
/// `KvWindow::peak_rows` bounds every forward the server's path runs.
/// Sabotaged by reserving `max_rows` alone (no decode block), the
/// pooled run panics on the first drain.
#[test]
fn a_pooled_windowed_model_decodes_past_many_windows_token_identical() {
    let prompt = "a windowed prompt";
    let max_tokens = 10 * WINDOW;
    let max_seq_len = prompt.len() + max_tokens;

    let evicting = alternating(KvWindowPolicy::on());
    let keeping = alternating(KvWindowPolicy::off());

    let rows = pooled_rows(&evicting, prompt.len(), max_seq_len);
    let exact = blocks_for(&rows, BLOCK);
    let pool = Arc::new(Mutex::new(KvBlockPool::new(BLOCK, exact)));
    let config = pool_config(Arc::clone(&pool), Duration::ZERO);
    let pooled = run(&evicting, prompt, max_tokens, Some(&config));
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        exact,
        "every block came back"
    );

    let full_rows = pooled_rows(&keeping, prompt.len(), max_seq_len);
    let full_pool = Arc::new(Mutex::new(KvBlockPool::new(
        BLOCK,
        blocks_for(&full_rows, BLOCK),
    )));
    let full_config = pool_config(full_pool, Duration::ZERO);
    let keeping_pooled = run(&keeping, prompt, max_tokens, Some(&full_config));

    assert!(!pooled.0.is_empty());
    assert_eq!(pooled, keeping_pooled, "the windowed pool changed a token");
    assert_eq!(pooled, run(&keeping, prompt, max_tokens, None));
    assert_eq!(pooled, run(&evicting, prompt, max_tokens, None));
    assert!(
        exact < blocks_for(&full_rows, BLOCK),
        "the window saved no block"
    );
}

/// **The reservation is bounded by the window, not the answer.** A
/// sliding layer's cache reserves the same rows at 64 positions as at
/// 64k, while a dense layer's grows with the sequence. Sabotaged by
/// reserving `max_seq_len` for every layer, the sliding layers grow
/// with the answer and this goes red.
#[test]
fn a_sliding_layers_pool_reservation_stops_growing_with_the_answer() {
    let decoder = alternating(KvWindowPolicy::on());
    let pool = Arc::new(Mutex::new(KvBlockPool::new(BLOCK, 1 << 20)));
    let config = pool_config(Arc::clone(&pool), Duration::ZERO);
    let prompt = 8;
    let mut sliding_rows = Vec::new();
    for max_seq_len in [64usize, 1024, 65_536] {
        let caches = acquire_pooled_caches(&decoder, &config, prompt, max_seq_len)
            .expect("the pool is large");
        for (il, cache) in caches.iter().enumerate() {
            let rows = reserved_rows(cache);
            if decoder.kv_window_for_layer(il).is_some() {
                sliding_rows.push(rows);
            } else {
                assert!(rows >= max_seq_len, "dense layer {il} holds every position");
            }
        }
    }
    let w = decoder.kv_window_for_layer(0).expect("layer 0 slides");
    let peak = (w.max_rows() + w.max_rollback()).next_multiple_of(BLOCK);
    assert_eq!(
        sliding_rows,
        vec![peak; 6],
        "two sliding layers, three lengths"
    );
    assert_eq!(
        pool.lock().unwrap().free_blocks(),
        1 << 20,
        "dropped caches return blocks"
    );
}

/// A refusal names the reservation the pool would really have made:
/// fewer bytes for a windowed model than for the same shape keeping
/// every row, and a limit that is the longest sequence the pool could
/// reserve for. Sabotaged by pricing `kv_bytes_for_tokens` again, the
/// first assertion goes red.
#[test]
fn the_pool_refusal_prices_the_windowed_reservation() {
    let evicting = alternating(KvWindowPolicy::on());
    let keeping = alternating(KvWindowPolicy::off());
    let total = 40;
    let config = pool_config(
        Arc::new(Mutex::new(KvBlockPool::new(BLOCK, total))),
        Duration::ZERO,
    );
    let (prompt, max_seq_len) = (8, 4096);
    let refusal =
        |decoder: &Decoder| match pool_immovable_refusal(decoder, &config, prompt, max_seq_len) {
            Some(DecodeError::KvBudgetExceeded {
                estimated_bytes,
                positions_limit,
                ..
            }) => (estimated_bytes, positions_limit),
            other => panic!("expected an immovable refusal, got {other:?}"),
        };
    let (windowed_bytes, windowed_limit) = refusal(&evicting);
    let (full_bytes, full_limit) = refusal(&keeping);
    let shape = KvShape::host(&evicting.config);
    assert_eq!(
        windowed_bytes,
        reserved_bytes(
            &shape,
            &pooled_rows(&evicting, prompt, max_seq_len),
            max_seq_len
        )
    );
    assert!(
        windowed_bytes < full_bytes,
        "{windowed_bytes} vs {full_bytes}"
    );
    assert_eq!(full_bytes, shape.kv_bytes_for_tokens(max_seq_len));
    assert_eq!(
        full_limit,
        total / N_LAYERS * BLOCK,
        "the unwindowed division"
    );

    // The limit is the edge: it fits, one more position does not.
    let blocks_at = |len: usize| blocks_for(&pooled_rows(&evicting, prompt.min(len), len), BLOCK);
    assert!(blocks_at(windowed_limit) <= total);
    assert!(blocks_at(windowed_limit + 1) > total);
    assert!(
        windowed_limit > full_limit,
        "the window lets a longer sequence fit"
    );
}
