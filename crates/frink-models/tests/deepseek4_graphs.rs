//! DeepSeek-V4 (`src/models/deepseek4.cpp`, `src/llama-kv-cache-dsv4.cpp`)
//! at the pin, checked against llama.cpp itself, on frink's own engine
//! (`frink_models::models::deepseek4`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/deepseek4{,_long}.txt` are libllama's greedy
//! 32-step decode, the prompt as one batch and every later token as its
//! own one-token `llama_decode` (`scripts/gptoss_reference_logits.cpp`,
//! CPU, F32 KV, flash attention off); `tools/oracle/goldens.tsv` holds
//! the commands. The fixtures are `scripts/make_deepseek4_fixture.py`'s.
//!
//! `deepseek4` starts at six tokens. `deepseek4_long` starts at 230:
//! both compressed kinds attend to blocks, the window (8) is long past,
//! the indexer's top-k (3) leaves out 54 of 57 blocks, and the decode
//! crosses position 256, where the second 128-token block completes one
//! token at a time.
//!
//! The quantized fixtures (`_q8`, `_mxfp4`) match libllama on the int-dot
//! path `frink` ships, which this binary, on the library's f32 default,
//! does not take: `deepseek4_int_dot.rs` holds MXFP4 to its golden, and
//! the oracle's `frink parity` rows hold both.

mod common;
use common::deepseek4::{
    assert_matches_llama, greedy, load, long_prompt, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};

/// f32 accumulation order only.
const TOL: f32 = 2e-4;

#[test]
fn deepseek4_matches_llama_cpp_prefill_and_greedy_decode() {
    assert_matches_llama("deepseek4", "deepseek4", &GRAPH_PROMPT, None, TOL);
}

#[test]
fn deepseek4_matches_llama_cpp_past_both_compressed_blocks() {
    assert_matches_llama("deepseek4_long", "deepseek4", &long_prompt(), None, TOL);
}

/// Wherever the batches end (inside a 4-token block, inside the
/// 128-token one, on their edges, or after every token) the answer is
/// the one batch's, and so libllama's.
#[test]
fn a_batch_boundary_inside_a_block_changes_nothing() {
    let engine = load("deepseek4", None);
    let prompt = long_prompt();
    let golden = read_golden("deepseek4_long");
    for batches in [
        vec![1; 230],
        vec![3, 227],
        vec![126, 5, 99],
        vec![128, 102],
        vec![127, 1, 1, 101],
    ] {
        let rows = greedy(&engine, &prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        assert!(
            worst < tolerance(TOL),
            "{} batches starting {:?}: {worst:e}",
            batches.len(),
            &batches[..batches.len().min(4)]
        );
    }
}

/// A file with its MTP head runs the trunk alone, as upstream's text
/// graph does: the same answer to the bit as the file without one.
#[test]
fn an_mtp_block_is_skipped() {
    let plain = greedy(&load("deepseek4", None), &GRAPH_PROMPT, &[6], 4);
    let mtp = load("deepseek4_mtp", None);
    assert_eq!(mtp.hp.n_layer, 6);
    assert_eq!(greedy(&mtp, &GRAPH_PROMPT, &[6], 4), plain);
}

/// Streaming decides where an expert's bytes come from and nothing
/// else. The budget is below one layer's experts, so the store must
/// evict, and the logits are the resident ones to the bit.
#[test]
fn a_small_expert_store_answers_bit_for_bit() {
    for name in ["deepseek4_q8", "deepseek4_mxfp4"] {
        let resident = load(name, None);
        assert!(resident.expert_store().is_none());
        let prompt = long_prompt();
        let want = greedy(&resident, &prompt, &[230], 12);
        let total: usize = resident
            .weights
            .layers
            .iter()
            .map(|l| (0..4).map(|e| l.moe.routed.expert_bytes(e)).sum::<usize>())
            .sum();
        let streamed = load(name, Some(total as u64 / 8));
        assert_eq!(greedy(&streamed, &prompt, &[230], 12), want, "{name}");
        let stats = streamed
            .expert_store()
            .unwrap_or_else(|| panic!("{name}: no store"))
            .stats();
        assert!(
            stats.evictions > 0,
            "{name}: nothing was evicted: {stats:?}"
        );
        assert!(stats.hits + stats.misses > 0);
    }
}
