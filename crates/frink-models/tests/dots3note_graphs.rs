//! dots3-note (`dots3note`) on the engine of latent attention with an
//! indexer (`frink_models::mla_dsa`), against llama.cpp at the pin over
//! files with the keys its converter writes
//! (`scripts/make_dots3note_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `dots3note` | layers that read a window of 5 beside layers whose indexer keeps 4, each kind with heads, widths and a rope base of its own; the norm of the rotated part of a key; the gate a head |
//! | `dots3note_tied` | the head tied to the embedding |
//! | `dots3note_mtp` | the first with an MTP block past the trunk, which must change nothing |
//!
//! `fixtures/decode_steps/dots3note*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`).
//! Metal is `mla_dsa_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT, GRAPH_TOL};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::attn::LatentAttn;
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
    let engine = load("dots3note");
    assert_engine_matches_golden(&engine, "dots3note", &GRAPH_PROMPT, &[6], GRAPH_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "dots3note_long", &long, &[230], GRAPH_TOL);
    let tied = load("dots3note_tied");
    assert_engine_matches_golden(&tied, "dots3note_tied", &GRAPH_PROMPT, &[6], GRAPH_TOL);
}

/// As a run without a flag on both sides. `glm_dsa_graphs.rs` says where
/// the tolerance comes from.
#[test]
fn the_default_cache_is_llama_cpps() {
    const F16_TOL: f32 = 5e-4;
    common::backend();
    let engine = common::mla_dsa::load("dots3note").expect("loads");
    assert_engine_matches_golden(&engine, "dots3note_f16", &GRAPH_PROMPT, &[6], F16_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "dots3note_f16_long", &long, &[230], F16_TOL);
}

/// The window is a token's, wherever its batch starts.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("dots3note");
    let golden = read_golden("dots3note_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(GRAPH_TOL), "{worst:e}");
    }
}

/// The block past the trunk is not one more layer.
#[test]
fn an_mtp_block_changes_nothing() {
    let (plain, mtp) = (load("dots3note"), load("dots3note_mtp"));
    assert_eq!(plain.hp.n_layer, mtp.hp.n_layer);
    let run = |e: &MlaDsaEngine| greedy(e, &GRAPH_PROMPT, &[6], STEPS);
    assert_eq!(run(&plain), run(&mtp));
}

/// Each thing this graph has and DeepSeek-V3.2's has not shows in the
/// golden: the answer without it is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut LatentAttn);
    let forms: [(&str, Edit); 6] = [
        ("the window", |a| {
            a.shape.window = a.shape.window.map(|_| 999)
        }),
        ("the window's edge", |a| {
            a.shape.window = a.shape.window.map(|w| w + 1)
        }),
        ("the window's rope base", |a| {
            a.shape.rope.as_mut().unwrap().cfg.theta = 10_000.0
        }),
        ("the window's head width in the scale", |a| {
            a.shape.kq_scale = 0.25
        }),
        ("the key's norm", |a| {
            a.rows.as_mut().unwrap().rope_norm = None
        }),
        ("the gate", |a| a.gate = None),
    ];
    let golden = read_golden("dots3note_long");
    for (what, edit) in forms {
        let mut engine = load("dots3note");
        engine
            .weights
            .layers
            .iter_mut()
            .for_each(|l| edit(l.mixer.latent_mut().unwrap()));
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 1e-2, "{what} does not show: {worst:e}");
    }
}
