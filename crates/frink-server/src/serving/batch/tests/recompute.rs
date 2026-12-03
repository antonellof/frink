//! A preempted row recomputed by ONE batched prefill continues with the
//! tokens an unpreempted run produces (#691), on the CPU and on Metal.
//!
//! The preemption tests next door prefill one token per chunk
//! (`budget_config` sets `prefill_chunk: 1`), so a recompute there runs
//! exactly the per-token path the evicted row's KV was written by, and
//! bit-identity is by construction. A server does not run like that: a
//! recompute prefills `prompt ++ generated` as one chunk, which on a GPU
//! is the batched prefill kernels (`forward_batch_last_host_kv`,
//! `forward_batch_last_paged`) where the evicted row's generated
//! positions were written one at a time by the decode step
//! (`forward_multi_seq_kv`). Two kernel paths writing the same KV rows
//! is exactly where a backend can disagree with itself.
//!
//! So these runs use the default chunk, which takes each prompt and each
//! recompute in one call, and every one of them is checked to have done
//! so: `prefill_chunks` is one per admission, which no run that split a
//! recompute could reach. The reference is the same two requests on the
//! same backend, budget and backing with preemption off. Not the private
//! sequential decode: that prefills token by token, and the question
//! here is whether eviction changes an answer, not whether batched
//! prefill does.
//!
//! The Metal half is `#[ignore]`d and runs on any Apple Silicon Mac:
//!
//! `cargo test -p frink-server --features metal -- --ignored recompute`

use super::super::counters::BatcherStats;
use super::preempt::{assert_preempted, run_overlapping, Gate, Seen};
use super::*;

/// Positions per KV block.
const BLOCK: usize = 4;
/// Long enough that the batched Metal prefill stack takes the prompt
/// (it needs at least four tokens) and every recompute.
const PROMPT_LEN: usize = 12;
const MAX_TOKENS: usize = 20;

/// Where the rows keep their KV. Each is a different recompute: the
/// contiguous prefill, the paged prefill's gather and scatter over the
/// whole run, and a paged prefill that first adopts the pages the
/// evicted row published.
#[derive(Clone, Copy, Debug)]
enum Backing {
    Contiguous,
    Paged,
    PagedWithRadix,
}

const BACKINGS: [Backing; 3] = [Backing::Contiguous, Backing::Paged, Backing::PagedWithRadix];

/// Two distinct prompts inside the vocabulary.
fn prompts(vocab: usize) -> [Vec<usize>; 2] {
    [
        (0..PROMPT_LEN).map(|i| (3 * i + 1) % vocab).collect(),
        (0..PROMPT_LEN).map(|i| (5 * i + 2) % vocab).collect(),
    ]
}

/// A budget that holds exactly one of the two requests, every prompt
/// and recompute prefilled in one chunk, and no speculation: a drafted
/// block would write the decoded positions through the lanes path
/// instead of the decode step this compares the recompute against.
fn config(preempt_after_ticks: Option<u32>) -> BatcherConfig {
    BatcherConfig {
        prefill_chunk: super::super::config::DEFAULT_PREFILL_CHUNK,
        speculate: false,
        preempt_after_ticks,
        ..budget_config(BLOCK, (PROMPT_LEN + MAX_TOKENS).div_ceil(BLOCK))
    }
}

/// A fresh store per run, so no run adopts what another published.
fn paged(decoder: &Decoder, backing: Backing) -> Option<PagedKvConfig> {
    let radix = match backing {
        Backing::Contiguous => return None,
        Backing::Paged => None,
        Backing::PagedWithRadix => Some(Arc::new(Mutex::new(
            crate::policy::radix::SaltedRadix::new(BLOCK),
        ))),
    };
    Some(PagedKvConfig {
        store: Arc::new(frink_core::cache::SharedPagedKv::new(
            decoder.layers.len(),
            BLOCK,
            /* blocks_per_layer = */ 64,
            decoder.config.n_kv_heads,
            decoder.config.head_dim,
        )),
        queue_wait: std::time::Duration::ZERO,
        radix,
        anchor_token: None,
        slide_interval: crate::policy::pool_budget::DEFAULT_SWA_EVICTION_INTERVAL,
    })
}

fn run(
    decoder: &Arc<Decoder>,
    backing: Backing,
    preempt_after_ticks: Option<u32>,
) -> ([Seen; 2], BatcherStats) {
    let gate = Gate::default();
    let batcher = ContinuousBatcher::spawn_with_config_paged(
        Arc::clone(decoder),
        gate.decode(),
        config(preempt_after_ticks),
        paged(decoder, backing),
    );
    let [a, b] = prompts(decoder.config.vocab_size);
    let seen = run_overlapping(
        &batcher,
        &gate,
        (a, greedy_params(MAX_TOKENS, 11)),
        (b, greedy_params(MAX_TOKENS, 12)),
    );
    (seen, batcher.stats())
}

/// Runs both requests with preemption off and with it on, on every
/// backing, and holds the second to the first token for token.
fn assert_recompute_matches_unpreempted(decoder: &Arc<Decoder>, backend: &str) {
    for backing in BACKINGS {
        let (want, plain) = run(decoder, backing, None);
        assert_eq!(
            plain.preempted, 0,
            "{backend} {backing:?}: preemption is off"
        );
        let (got, stats) = run(decoder, backing, Some(0));
        assert_preempted(&stats);
        // One chunk per admission: the two first ones and one per
        // recompute. A recompute split into several chunks would make
        // this larger, and would not be the batched path in question.
        assert_eq!(
            stats.prefill_chunks,
            2 + stats.preempted,
            "{backend} {backing:?}: a prompt or a recompute did not prefill in one chunk"
        );
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                got.ids, want.ids,
                "{backend} {backing:?}: row {i} continued differently after its recompute"
            );
            assert_eq!(got.ids.len(), MAX_TOKENS, "{backend} {backing:?}: row {i}");
            assert_eq!(got.text, want.text, "{backend} {backing:?}: row {i} text");
            assert_eq!(
                got.deltas.concat(),
                got.text,
                "{backend} {backing:?}: row {i} streamed deltas"
            );
            assert_eq!(got.finish, FinishReason::Length);
        }
    }
}

/// **A row recomputed by one batched prefill continues with the tokens
/// it would have produced unpreempted.**
///
/// Confirmed to FAIL when `accept` re-prefills the prompt without the
/// generated tokens.
#[test]
fn a_row_recomputed_by_one_batched_prefill_continues_as_unpreempted() {
    assert_recompute_matches_unpreempted(&tiny_decoder(), "cpu");
}

/// A decoder the fused Metal stacks serve: f32 weights (every Metal
/// path has an f32 launch), head dimension 64, SwiGLU, no window.
#[cfg(feature = "metal")]
fn metal_decoder() -> Arc<Decoder> {
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Arc::new(Decoder::new_random_small(cfg, 2, 256))
}

/// **On Metal, a row recomputed by one batched prefill continues with
/// the tokens an unpreempted run produces, bit for bit.**
///
/// The recompute writes the evicted row's generated positions with the
/// batched prefill kernels, where the unpreempted run wrote them with
/// single-token decode steps. This holds the two to the same tokens at
/// temperature 0, on every backing, with the fused attention switched
/// on as `-ngl` switches it on, and checks the GPU did the work.
#[cfg(feature = "metal")]
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn on_metal_a_row_recomputed_by_one_batched_prefill_continues_as_unpreempted() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    // What `-ngl` sets on Metal, honouring a value already set so the
    // unfused path can be asked for with `FRINK_METAL_ATTN=0`.
    for (k, v) in [("FRINK_METAL", "1"), ("FRINK_METAL_ATTN", "1")] {
        if std::env::var(k).is_err() {
            std::env::set_var(k, v);
        }
    }
    assert!(
        frink_core::metal_dense_enabled(),
        "Metal is off in this process; this run would test the CPU"
    );
    let decoder = metal_decoder();
    let before = frink_metal::metal_encode_stats().dispatches;
    assert_recompute_matches_unpreempted(&decoder, "metal");
    assert!(
        frink_metal::metal_encode_stats().dispatches > before,
        "no Metal dispatch was encoded, so this run proves nothing about Metal"
    );
}
