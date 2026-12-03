//! The decoder's Metal KV arena serves the sequence in hand, not the
//! last one that happened to have as many rows.
//!
//! The arena (`Decoder::metal_attn_kv`) is ONE set of device buffers
//! for every sequence a model serves. Before a forward trusts it for
//! the caches it was handed, it has to hold THOSE caches' rows, and the
//! check used to be a length. Continuous batching makes equal lengths
//! routine: two prompts whose chunked prefills interleave are at the
//! same length after every round, and the second chunk of one attended
//! over the other's keys. #691's preemption test found it through a
//! paged prefix exactly as long as the previous prompt.
//!
//! Each check runs a sequence alone, then again with another sequence
//! of the same length run in between, and holds the two to the same
//! logits bit for bit: the forward is the same kernels on the same
//! rows, so anything else is another sequence's keys.
//!
//! `cargo test -p frink-models --features metal --test metal_arena_sequences -- --ignored`

#![cfg(feature = "metal")]

mod common;

use frink_models::config::test_dense_fixture;
use frink_models::Decoder;

/// A decoder the fused Metal stacks serve: f32 weights, head dimension
/// 64, SwiGLU, no window.
fn decoder() -> Decoder {
    common::pin_backend(common::Backend::Metal);
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Decoder::new_random_small(cfg, 2, 256)
}

fn tokens(stride: usize, offset: usize) -> Vec<usize> {
    (0..16).map(|i| (stride * i + offset) % 256).collect()
}

/// A prompt's second prefill chunk, with another prompt's first chunk
/// of the same length run between its two: the interleave the batcher's
/// round-robin prefill makes.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_prefill_chunk_attends_over_its_own_prompt_after_another_of_equal_length() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let d = decoder();
    let (a, b) = (tokens(3, 1), tokens(5, 2));

    let mut alone = d.config.new_kv_caches();
    d.forward_batch_last_host_kv(&a[..8], 0, &mut alone);
    let want = d.forward_batch_last_host_kv(&a[8..], 8, &mut alone);
    assert!(
        d.metal_attn_kv_allocated(),
        "the fused Metal prefill never ran, so this proves nothing about its arena"
    );

    let mut ka = d.config.new_kv_caches();
    let mut kb = d.config.new_kv_caches();
    d.forward_batch_last_host_kv(&a[..8], 0, &mut ka);
    d.forward_batch_last_host_kv(&b[..8], 0, &mut kb);
    let got = d.forward_batch_last_host_kv(&a[8..], 8, &mut ka);
    assert_eq!(
        got, want,
        "the chunk attended over the other prompt's keys left in the arena"
    );
}

/// A decode step on one sequence after another sequence of the same
/// length was prefilled: a server moving between two conversations.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_decode_step_attends_over_its_own_sequence_after_another_of_equal_length() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let d = decoder();
    let (a, b) = (tokens(3, 1), tokens(5, 2));

    let mut alone = d.config.new_kv_caches();
    d.forward_batch_last_host_kv(&a, 0, &mut alone);
    let want = d.forward_token(7, a.len(), &mut alone);

    let mut ka = d.config.new_kv_caches();
    let mut kb = d.config.new_kv_caches();
    d.forward_batch_last_host_kv(&a, 0, &mut ka);
    d.forward_batch_last_host_kv(&b, 0, &mut kb);
    let got = d.forward_token(7, a.len(), &mut ka);
    assert_eq!(
        got, want,
        "the step attended over the other sequence's keys left in the arena"
    );
}
