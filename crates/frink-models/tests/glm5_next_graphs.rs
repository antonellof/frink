//! GLM-5.3-Flash (`src/models/glm5-next.cpp`) at the pin, checked against
//! llama.cpp itself, on frink's own engine
//! (`frink_models::models::glm5_next`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/glm5_next*.txt` are libllama's greedy 32-step
//! decode, the prompt as one batch and every later token as its own
//! one-token `llama_decode` (`scripts/gptoss_reference_logits.cpp`, CPU,
//! F32 KV, flash attention off); `tools/oracle/goldens.tsv` holds the
//! commands. The fixtures are `scripts/make_glm5_next_fixture.py`'s.
//!
//! The indexer keeps two blocks of four positions (three in `_open`).
//! `glm5_next` starts at six tokens and crosses that while it decodes;
//! `_long` starts at 230. `_q8` is held on the int-dot path in
//! `glm5_next_int_dot.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, on_the_oracles_host, read_golden,
    worst_rows, STEPS,
};
use common::glm5_next::load;
use common::{tolerance, worst_vs, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_models::Engine;

/// How far a golden is allowed to be on this host. The goldens are the
/// oracle's, on x86 with AVX2 and glibc 2.39, and frink is libllama there to
/// the bit, which `scripts/oracle.sh` runs this file for. An ARM host sums an
/// F32 product in another order, and the softplus of `_open` is another
/// C library's (`qwen4exp_graphs.rs`).
fn tol() -> f32 {
    if on_the_oracles_host() {
        // The comparison is strict.
        return f32::MIN_POSITIVE;
    }
    TOL
}

/// Off the oracle's host, and for another cut of the prompt than the
/// golden's. libllama parts from itself by up to 3e-5 when only the cut
/// changes, frink on an i8mm Mac by up to 9e-5 from the goldens.
const TOL: f32 = 2e-4;

/// The bounded decay with shared indexers, dense layers and clamps; the
/// free one without; and no experts.
const LAYOUTS: [&str; 3] = ["glm5_next", "glm5_next_open", "glm5_next_dense"];

#[test]
fn every_layout_matches_llama_cpp_prefill_and_greedy_decode() {
    for name in LAYOUTS {
        assert_engine_matches_golden(&load(name, None), name, &GRAPH_PROMPT, &[6], tol());
    }
}

#[test]
fn every_layout_matches_llama_cpp_far_past_the_indexers_budget() {
    for name in LAYOUTS {
        let golden = format!("{name}_long");
        let engine = load(name, None);
        assert_engine_matches_golden(&engine, &golden, &aperiodic_prompt(), &[230], tol());
    }
}

/// Wherever the batches end (inside a block, on its edge, or after every
/// token) the answer is the one batch's, and so libllama's: the delta
/// state, the convolutions' inputs and the unfinished block's keys all
/// carry over. libllama's own cut decode is `glm5_next_long_cut`.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("glm5_next", None);
    let prompt = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "glm5_next_long_cut", &prompt, &[227, 3], tol());
    let golden = read_golden("glm5_next_long");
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
    let engine = load("glm5_next", None);
    let prompt: Vec<usize> = aperiodic_prompt().into_iter().cycle().take(600).collect();
    let whole = engine.prefill(&prompt, 0, &mut engine.new_state());
    let mut state = engine.new_state();
    engine.prefill(&prompt[..301], 0, &mut state);
    let halves = engine.prefill(&prompt[301..], 301, &mut state);
    let worst = worst_vs(&whole, &halves);
    assert!(worst < tolerance(TOL), "{worst:e}");
}

/// The default f16 cache runs ggml's flash kernels, and the choice must
/// leave the same positions out.
#[test]
fn the_f16_cache_reads_the_same_positions() {
    let mut engine = load("glm5_next", None);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    let golden = read_golden("glm5_next_long");
    for batches in [vec![230], vec![1; 230]] {
        let rows = greedy(&engine, &aperiodic_prompt(), &batches, 4);
        let worst = worst_rows(&rows, &golden.logits[..4]);
        eprintln!("f16, {} batches: {worst:e}", batches.len());
        // Rounding the latents and block keys to f16, not a choice: a
        // wrong block moves these logits by far more.
        assert!(worst < 2e-2, "{} batches: {worst:e}", batches.len());
    }
}

/// A file with its MTP head runs the trunk alone, as upstream's text
/// graph does: the same answer to the bit as the file without one.
#[test]
fn the_mtp_block_is_skipped() {
    let plain = greedy(&load("glm5_next", None), &GRAPH_PROMPT, &[6], 4);
    let mtp = load("glm5_next_mtp", None);
    assert_eq!(mtp.hp.n_layer, 7);
    assert_eq!(greedy(&mtp, &GRAPH_PROMPT, &[6], 4), plain);
}

/// Streaming decides where an expert's bytes come from and nothing else.
/// The budget is below one layer's experts, so the store must evict, and
/// the logits are the resident ones to the bit.
#[test]
fn a_small_expert_store_answers_bit_for_bit() {
    let resident = load("glm5_next_q8", None);
    assert!(resident.expert_store().is_none());
    let prompt = aperiodic_prompt();
    let want = greedy(&resident, &prompt, &[230], 12);
    let total = resident.routed_expert_bytes();
    let streamed = load("glm5_next_q8", Some(total as u64 / 12));
    assert_eq!(greedy(&streamed, &prompt, &[230], 12), want);
    let stats = streamed.expert_store().expect("a store").stats();
    assert!(stats.evictions > 0, "nothing was evicted: {stats:?}");
    assert!(stats.hits + stats.misses > 0);
}
