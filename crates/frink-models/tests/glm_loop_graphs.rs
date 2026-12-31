//! GLM-5.4 (`glm-loop`) on the engine of latent attention with an indexer
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys its converter writes (`scripts/make_glm_loop_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `glm_loop` | six layers of which 2 and 3 run twice: layer 2 reads an earlier layer's choice of positions, layer 3 has an indexer, and one layer on each side of them does; 4 positions kept, a window of 5 |
//! | `glm_loop_tied` | what the graph lets a file leave out: the output matrix and `exp_probs_b` |
//!
//! `fixtures/decode_steps/glm_loop*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`).

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT, GRAPH_TOL};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::MlaDsaEngine;

/// `-ctk f32 -ctv f32 -fa off`.
fn load(name: &str) -> MlaDsaEngine {
    common::backend();
    let mut engine = common::mla_dsa::load(name).expect("loads");
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = FlashAttn::Off;
    engine
}

#[test]
fn a_greedy_decode_is_llama_cpps() {
    let engine = load("glm_loop");
    assert_engine_matches_golden(&engine, "glm_loop", &GRAPH_PROMPT, &[6], GRAPH_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "glm_loop_long", &long, &[230], GRAPH_TOL);
    let tied = load("glm_loop_tied");
    assert_engine_matches_golden(&tied, "glm_loop_tied", &GRAPH_PROMPT, &[6], GRAPH_TOL);
}

/// As a run without a flag on both sides. `glm_dsa_graphs.rs` says where
/// the tolerance comes from.
#[test]
fn the_default_cache_is_llama_cpps() {
    const F16_TOL: f32 = 5e-4;
    common::backend();
    let engine = common::mla_dsa::load("glm_loop").expect("loads");
    assert_engine_matches_golden(&engine, "glm_loop_f16", &GRAPH_PROMPT, &[6], F16_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "glm_loop_f16_long", &long, &[230], F16_TOL);
}

/// The second pass finds what the first stored and its own window wherever
/// a batch starts.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("glm_loop");
    let golden = read_golden("glm_loop_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(GRAPH_TOL), "{worst:e}");
    }
}

/// Each part of the loop shows in the golden: the answer without it is
/// another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let forms: [(&str, Edit); 5] = [
        ("the second pass", |e| e.weights.looped = None),
        ("a layer of the range", |e| {
            e.weights.looped.as_mut().unwrap().range.layers = 2..3
        }),
        ("one position of the window", |e| {
            e.weights.looped.as_mut().unwrap().range.window = 4
        }),
        ("which gate is which", |e| {
            e.weights.looped.as_mut().unwrap().gates.swap(0, 1)
        }),
        ("a gate's bias", |e| {
            e.weights.looped.as_mut().unwrap().gates[1].bias = 0.0
        }),
    ];
    let golden = read_golden("glm_loop_long");
    for (what, edit) in forms {
        let mut engine = load("glm_loop");
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 1e-2, "{what} does not show: {worst:e}");
    }
}
