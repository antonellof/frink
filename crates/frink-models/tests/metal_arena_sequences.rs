//! The decoder's Metal KV arena serves the sequence in hand, not the
//! last one that happened to have as many rows.
//!
//! The arena is the device half of a sequence's KV, held by its own
//! caches (`KvCache::metal_arena`). It was once ONE set of buffers on the
//! `Decoder` for every sequence the model serves, and this suite is what
//! that cost. Trusted by its length alone, it handed the second chunk of
//! one prompt the keys of another whose prefill had reached the same
//! length (#691's preemption test found it through a paged prefix exactly
//! as long as the previous prompt). Matched by identity instead, it was
//! rebuilt for whoever came next, and the rows only the device held went
//! with it (#875).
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
        Decoder::metal_attn_kv_allocated(&alone),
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

/// Two sequences decoding in turn on one model, each prefilled the way
/// the private loop prefills: the device holds the real rows and the
/// host placeholders (`Decoder::forward_batch_last`). No thread is
/// involved; a server reaches it with a chat and an `/v1/embeddings`
/// call in flight together, which share no lock.
///
/// With one arena per DECODER the second sequence took the buffers and
/// the first came back to rows uploaded from its own placeholders: it
/// decoded over keys that were all zero (#875).
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn two_sequences_decoding_in_turn_each_keep_the_rows_only_the_device_holds() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let d = decoder();
    // Different lengths, so a swap of the two could not pass either.
    let prompts = [tokens(3, 1), tokens(5, 2)[..11].to_vec()];
    let next = |i: usize, step: usize| (7 + 31 * i + 13 * step) % 256;
    const STEPS: usize = 6;

    let alone: Vec<Vec<Vec<f32>>> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let mut kv = d.config.new_kv_caches();
            let mut out = vec![d.forward_batch_last(p, 0, &mut kv)];
            for s in 0..STEPS {
                out.push(d.forward_token(next(i, s), p.len() + s, &mut kv));
            }
            out
        })
        .collect();

    let mut kvs = [d.config.new_kv_caches(), d.config.new_kv_caches()];
    for (i, p) in prompts.iter().enumerate() {
        assert_eq!(d.forward_batch_last(p, 0, &mut kvs[i]), alone[i][0]);
    }
    for s in 0..STEPS {
        for (i, p) in prompts.iter().enumerate() {
            let got = d.forward_token(next(i, s), p.len() + s, &mut kvs[i]);
            assert_eq!(
                got,
                alone[i][s + 1],
                "sequence {i}, decode step {s}: it lost its rows to the other sequence"
            );
        }
    }
}

/// A prompt prefilled in chunks past the arena's first capacity, then
/// decoded past the next, answers as one prefilled whole.
///
/// Growing the arena builds new buffers from the host rows, which a fused
/// prefill leaves as placeholders. The decode body saved the device's
/// rows first; the batch body did not, so the chunk that outgrew 512 rows
/// attended over zeros for everything before it. Reached by
/// `FRINK_CHUNKED_PREFILL` on a long prompt.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn growing_the_arena_keeps_the_rows_only_the_device_holds() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let d = decoder();
    let prompt: Vec<usize> = (0..640).map(|i| (i * 37 + i / 7) % 256).collect();
    let run = |chunk: usize, host_kv: bool| {
        let mut kv = d.config.new_kv_caches();
        let mut pos = 0;
        let mut out = Vec::new();
        for part in prompt.chunks(chunk) {
            let last = if host_kv {
                d.forward_batch_last_host_kv(part, pos, &mut kv)
            } else {
                d.forward_batch_last(part, pos, &mut kv)
            };
            pos += part.len();
            out.push(last);
        }
        for s in 0..4 {
            out.push(d.forward_token((s * 11 + 5) % 256, pos + s, &mut kv));
        }
        out
    };
    // The host's rows real after every chunk, so no rebuild can lose one.
    assert_eq!(run(160, false), run(160, true));
}

/// The batched step of a model with a layer that no stack serves attends on
/// the host, so a sequence prefilled onto the device brings its rows with it
/// and stops holding the device copy.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_batched_step_reads_the_rows_a_fused_prefill_left_on_the_device() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    let mut d = decoder();
    d.layers[0].moe.dense_bias = Some(frink_moe::DenseBias {
        gate: None,
        up: None,
        down: Some(vec![0.1; 256]),
    });
    let prompt = tokens(3, 1);
    let step = |host_kv: bool| {
        let mut kv = vec![d.config.new_kv_caches()];
        if host_kv {
            d.forward_batch_last_host_kv(&prompt, 0, &mut kv[0]);
        } else {
            d.forward_batch_last(&prompt, 0, &mut kv[0]);
        }
        assert!(Decoder::metal_attn_kv_allocated(&kv[0]));
        let rows = d.forward_multi_seq(&[7], &[prompt.len()], &mut kv);
        assert!(!Decoder::metal_attn_kv_allocated(&kv[0]));
        rows
    };
    assert_eq!(step(false), step(true));
}
