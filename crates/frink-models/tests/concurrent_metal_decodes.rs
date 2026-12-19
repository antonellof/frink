//! Several sequences decoding at once on Metal answer what each answers
//! alone.
//!
//! A decode step is one job on the CPU worker pool
//! (`frink_core::par::on_workers`). A worker that waits inside one
//! step's parallel region may run another sequence's WHOLE step before it
//! comes back, on the same thread. So what a step leaves for its own next
//! launch may not live on the thread or on the `Decoder`: both are shared
//! with whatever that worker runs next. Two things did (#875):
//!
//! - the MoE step's residual, in a thread-local, which a step run between
//!   a layer's router and its experts overwrote;
//! - the KV arena, on the `Decoder`, which any other sequence rebuilt for
//!   itself, dropping rows only the device held; and its mutex, held for
//!   the whole step, which a stolen step of the same model then waited
//!   for on the thread that held it, for ever.
//!
//! Eight workers for four sequences, whatever the machine has: a step only
//! waits, and so only runs another, when an idle worker took a part of
//! its region. With two workers the gate-ahead test passed before the fix.
//! Each comparison is bit for bit, because alone and beside others the
//! same kernels read the same rows. The exception is sequences sharing
//! one model's bounded expert store, which compete for its slots: a layer
//! whose experts do not all get one takes other kernels, so those are
//! held to the tokens.
//!
//! `cargo test -p frink-models --features metal --test concurrent_metal_decodes -- --ignored`

#![cfg(feature = "metal")]

mod common;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;

use std::path::Path;
use std::sync::Once;

use frink_models::config::test_dense_fixture;
use frink_models::Decoder;
use streamed_moe::{config, write_fixture, N_VOCAB};

const SEQUENCES: usize = 4;
const STEPS: usize = 24;
const ROUNDS: usize = 8;

/// Whether there is a GPU, having pointed this process at it and given
/// it the pool the header describes.
fn metal() -> bool {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return false;
    }
    static POOL: Once = Once::new();
    common::pin_backend(common::Backend::Metal);
    POOL.call_once(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build_global()
            .expect("nothing in this binary started the pool first");
    });
    true
}

/// A model every fused dense stack serves.
fn dense() -> Decoder {
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Decoder::new_random_small(cfg, 2, N_VOCAB)
}

fn resident(path: &Path) -> Decoder {
    let path = path.to_path_buf();
    Decoder::from_gguf(&path, config(&path)).expect("resident load")
}

/// `path` with a quarter of its experts' bytes cached and gate-ahead on,
/// which is what puts a parallel region between a layer's two launches.
fn streamed(path: &Path) -> Decoder {
    let r = resident(path);
    let total: usize = r
        .layers
        .iter()
        .flat_map(|l| (0..l.moe.n_experts()).map(|e| l.moe.expert_bytes(e)))
        .sum();
    let path = path.to_path_buf();
    let d = Decoder::from_gguf_with_expert_cache(&path, config(&path), Some(total as u64 / 4))
        .expect("streamed load");
    d.expert_store().expect("streamed").set_gate_ahead(true);
    d
}

#[derive(Clone, PartialEq)]
struct Answer {
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

/// Greedy from a prompt of `seq`'s own length: prefilled as the private
/// loop prefills, which leaves the rows on the device alone, or fed token
/// by token.
fn greedy(d: &Decoder, seq: usize, batched_prefill: bool) -> Answer {
    let prompt: Vec<usize> = (0..5 + seq)
        .map(|i| (i * 29 + 7 * seq + 3) % N_VOCAB)
        .collect();
    let mut kv = d.config.new_kv_caches();
    let mut row = if batched_prefill {
        d.forward_batch_last(&prompt, 0, &mut kv)
    } else {
        let mut last = Vec::new();
        for (pos, &t) in prompt.iter().enumerate() {
            last = d.forward_token(t, pos, &mut kv);
        }
        last
    };
    let mut answer = Answer {
        tokens: Vec::new(),
        logits: Vec::new(),
    };
    for step in 0..STEPS {
        let next = (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .expect("a vocabulary");
        answer.tokens.push(next);
        answer.logits.push(row);
        row = d.forward_token(next, prompt.len() + step, &mut kv);
    }
    assert!(
        Decoder::metal_attn_kv_allocated(&kv),
        "no fused launch served this, so it proves nothing about Metal"
    );
    answer
}

/// Sequence `s` runs on `models[s % models.len()]`, alone and then with
/// the other three, and must answer the same.
fn assert_sequences_do_not_meet(name: &str, models: &[Decoder], bit_for_bit: bool) {
    let model = |s: usize| &models[s % models.len()];
    for batched_prefill in [true, false] {
        let alone: Vec<Answer> = (0..SEQUENCES)
            .map(|s| greedy(model(s), s, batched_prefill))
            .collect();
        for round in 0..ROUNDS {
            let together: Vec<Answer> = std::thread::scope(|scope| {
                let running: Vec<_> = (0..SEQUENCES)
                    .map(|s| scope.spawn(move || greedy(model(s), s, batched_prefill)))
                    .collect();
                running.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (s, (got, want)) in together.iter().zip(&alone).enumerate() {
                let at = format!("{name}, round {round}, sequence {s}, batched {batched_prefill}");
                assert_eq!(got.tokens, want.tokens, "{at}: other tokens than alone");
                assert!(
                    !bit_for_bit || got.logits == want.logits,
                    "{at}: the logits moved"
                );
            }
        }
    }
}

/// What a server does with two requests. Before #875's fix: other tokens
/// in every round.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn sequences_on_one_dense_model_answer_as_alone() {
    if metal() {
        assert_sequences_do_not_meet("one dense model", &[dense()], true);
    }
}

/// Before #875's fix: other tokens, or a hang, a step of one model
/// waiting for the KV mutex that the step under it on the same worker held.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn sequences_on_a_dense_and_a_moe_model_answer_as_alone() {
    if metal() {
        let path = write_fixture("concurrent-mixed", 256);
        assert_sequences_do_not_meet("dense and MoE", &[dense(), resident(&path)], true);
        std::fs::remove_file(&path).ok();
    }
}

/// #875 itself: each sequence with its own model and expert store, so
/// nothing but the engine's own state is shared.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn sequences_on_streamed_models_that_guess_ahead_answer_as_alone() {
    if metal() {
        let path = write_fixture("concurrent-streamed", 256);
        let models: Vec<Decoder> = (0..SEQUENCES).map(|_| streamed(&path)).collect();
        assert_sequences_do_not_meet("streamed, guessing", &models, true);
        std::fs::remove_file(&path).ok();
    }
}

/// One streamed model serving every sequence: the tokens, since the
/// sequences compete for the store's slots (this file's header).
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn sequences_sharing_one_expert_store_choose_the_tokens_they_choose_alone() {
    if metal() {
        let path = write_fixture("concurrent-shared-store", 256);
        assert_sequences_do_not_meet("one streamed model", &[streamed(&path)], false);
        std::fs::remove_file(&path).ok();
    }
}
