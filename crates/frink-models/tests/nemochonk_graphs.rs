//! Mistral 5 (`src/models/nemochonk.cpp`) at the pin, checked against
//! llama.cpp itself, on frink's own engine
//! (`frink_models::models::nemochonk`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/nemochonk*.txt` are libllama's greedy 32-step
//! decode, the prompt as one batch and every later token as its own
//! one-token `llama_decode` (`scripts/gptoss_reference_logits.cpp`, CPU,
//! F32 KV, flash attention off); `tools/oracle/goldens.tsv` holds the
//! commands. The fixtures are `scripts/make_nemochonk_fixture.py`'s: all
//! layer kinds, expert counts and widths that differ by layer, a decay
//! clamp that binds, and (`_logit`) the router bias on the logits.
//!
//! The indexer keeps 12 positions. `nemochonk` starts at six tokens and
//! crosses that while it decodes; `_long` starts at 230, where each token
//! leaves out most of what came before and the attention runs ggml's
//! tiled kernel's row count. `_mxfp4` is held on the int-dot path in
//! `nemochonk_int_dot.rs`.

mod common;
use common::engine_golden::{
    assert_engine_matches_golden, greedy, long_prompt, read_golden, worst_rows, STEPS,
};
use common::nemochonk::load;
use common::{tolerance, worst_vs, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_models::Engine;

/// f32 accumulation order only.
const TOL: f32 = 2e-4;

#[test]
fn both_bias_spaces_match_llama_cpp_prefill_and_greedy_decode() {
    for name in ["nemochonk", "nemochonk_logit"] {
        assert_engine_matches_golden(&load(name, None), name, &GRAPH_PROMPT, &[6], TOL);
    }
}

#[test]
fn both_bias_spaces_match_llama_cpp_far_past_the_indexers_top_k() {
    for name in ["nemochonk", "nemochonk_logit"] {
        let golden = format!("{name}_long");
        assert_engine_matches_golden(&load(name, None), &golden, &long_prompt(), &[230], TOL);
    }
}

/// Wherever the batches end (before the indexer starts to choose, on the
/// edge, or after every token) the answer is the one batch's, and so
/// libllama's: the convolution, the delta state and the indexer's keys
/// all carry over.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("nemochonk", None);
    let prompt = long_prompt();
    let golden = read_golden("nemochonk_long");
    for batches in [
        vec![1; 230],
        vec![2, 228],
        vec![12, 1, 217],
        vec![11, 100, 119],
    ] {
        let rows = greedy(&engine, &prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        assert!(
            worst < tolerance(TOL),
            "{} batches starting {:?}: {worst:e}",
            batches.len(),
            &batches[..batches.len().min(3)]
        );
    }
}

/// A prompt longer than one ubatch is cut by [`Engine::prefill`] itself.
#[test]
fn a_prompt_past_one_ubatch_is_the_same_prompt() {
    let engine = load("nemochonk", None);
    let prompt: Vec<usize> = long_prompt().into_iter().cycle().take(600).collect();
    let whole = engine.prefill(&prompt, 0, &mut engine.new_state());
    let mut state = engine.new_state();
    engine.prefill(&prompt[..300], 0, &mut state);
    let halves = engine.prefill(&prompt[300..], 300, &mut state);
    let worst = worst_vs(&whole, &halves);
    assert!(worst < tolerance(TOL), "{worst:e}");
}

/// The default f16 cache runs ggml's flash kernels, the tiled one from 64
/// query rows and the one-row one under it. The mask must leave the same
/// positions out of both.
#[test]
fn the_f16_cache_masks_the_same_positions_on_both_kernels() {
    let mut engine = load("nemochonk", None);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    let prompt = long_prompt();
    let golden = read_golden("nemochonk_long");
    for batches in [vec![230], vec![1; 230]] {
        let rows = greedy(&engine, &prompt, &batches, 4);
        let worst = worst_rows(&rows, &golden.logits[..4]);
        // Rounding K and V to f16, not a mask: a wrong position moves
        // these logits by far more.
        assert!(worst < 2e-2, "{} batches: {worst:e}", batches.len());
    }
}

/// A file with its MTP head runs the trunk alone, as upstream's text
/// graph does: the same answer to the bit as the file without one.
#[test]
fn the_mtp_block_is_skipped() {
    let plain = greedy(&load("nemochonk", None), &GRAPH_PROMPT, &[6], 4);
    let mtp = load("nemochonk_mtp", None);
    assert_eq!(mtp.hp.n_layer, 5);
    assert_eq!(greedy(&mtp, &GRAPH_PROMPT, &[6], 4), plain);
}

/// Streaming decides where an expert's bytes come from and nothing else.
/// The budget is below one layer's experts, so the store must evict, and
/// the logits are the resident ones to the bit.
#[test]
fn a_small_expert_store_answers_bit_for_bit() {
    let resident = load("nemochonk_mxfp4", None);
    assert!(resident.expert_store().is_none());
    let prompt = long_prompt();
    let want = greedy(&resident, &prompt, &[230], 12);
    let total = resident.routed_expert_bytes();
    let streamed = load("nemochonk_mxfp4", Some(total as u64 / 6));
    assert_eq!(greedy(&streamed, &prompt, &[230], 12), want);
    let stats = streamed.expert_store().expect("a store").stats();
    assert!(stats.evictions > 0, "nothing was evicted: {stats:?}");
    assert!(stats.hits + stats.misses > 0);
}
