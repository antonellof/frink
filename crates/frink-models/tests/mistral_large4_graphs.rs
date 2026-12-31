//! Mistral Large 4 (`mistral-large4`) on the engine of latent attention with
//! an indexer (`frink_models::mla_dsa`), against llama.cpp at the pin over
//! files with the keys its converter writes
//! (`scripts/make_mistral_large4_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `mistral_large4` | six layers: some rotate nothing, some read an earlier one's choice of positions, some an earlier one's rows; the gain a head; learned rotation divisors under YaRN; the cap on the logits |
//! | `mistral_large4_plain` | what the keys leave out: every layer rotates and has an indexer and rows of its own, no YaRN and no cap |
//!
//! `fixtures/decode_steps/mistral_large4*.txt` are 32 greedy steps of
//! libllama: over F32 K/V without flash attention, and the `_f16` ones over
//! its defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`).
//! Metal is `mla_dsa_metal.rs`.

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
    let engine = load("mistral_large4");
    assert_engine_matches_golden(&engine, "mistral_large4", &GRAPH_PROMPT, &[6], GRAPH_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "mistral_large4_long", &long, &[230], GRAPH_TOL);
    let plain = load("mistral_large4_plain");
    let golden = "mistral_large4_plain";
    assert_engine_matches_golden(&plain, golden, &GRAPH_PROMPT, &[6], GRAPH_TOL);
}

/// As a run without a flag on both sides. `glm_dsa_graphs.rs` says where
/// the tolerance comes from.
#[test]
fn the_default_cache_is_llama_cpps() {
    const F16_TOL: f32 = 5e-4;
    common::backend();
    let engine = common::mla_dsa::load("mistral_large4").expect("loads");
    assert_engine_matches_golden(&engine, "mistral_large4_f16", &GRAPH_PROMPT, &[6], F16_TOL);
    let (golden, long) = ("mistral_large4_f16_long", aperiodic_prompt());
    assert_engine_matches_golden(&engine, golden, &long, &[230], F16_TOL);
}

/// At widths real files have, on which `mla_dsa_metal.rs` holds Metal. On an
/// f32 cache: rounding the rows to f16 alone gives other choices here, in
/// libllama too.
#[test]
fn wide_heads_are_llama_cpps() {
    // Measured at 2.1e-4; libllama's own batches of 1 and 230 are 2e-5 apart.
    const WIDE_TOL: f32 = 5e-4;
    let engine = load("mistral_large4_wide");
    let (golden, long) = ("mistral_large4_wide_long", aperiodic_prompt());
    assert_engine_matches_golden(&engine, golden, &long, &[230], WIDE_TOL);
}

/// A token's gain is its position's, and a layer reads another's rows up to
/// its own position, wherever its batch starts.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("mistral_large4");
    let golden = read_golden("mistral_large4_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(GRAPH_TOL), "{worst:e}");
    }
}

/// Each thing this graph has and DeepSeek-V3.2's has not shows in the
/// golden: the answer without it is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    fn factors(e: &mut MlaDsaEngine, edit: fn(&mut Vec<f32>)) {
        for l in &mut e.weights.layers {
            if let Some(rope) = &mut l.mixer.latent_mut().unwrap().shape.rope {
                let mut scaling = (**rope.scaling.as_ref().unwrap()).clone();
                edit(&mut scaling.freq_factors);
                rope.scaling = Some(scaling.into());
            }
        }
    }
    let forms: [(&str, Edit); 8] = [
        ("a head's gain", |e| {
            e.weights
                .layers
                .iter_mut()
                .for_each(|l| l.mixer.latent_mut().unwrap().gain = None)
        }),
        ("the indexer's gain", |e| {
            let layers = e.weights.layers.iter_mut();
            let indexers = layers.filter_map(|l| l.mixer.latent_mut()?.indexer.as_mut());
            indexers.for_each(|ix| ix.gain = None)
        }),
        ("the indexer's norm of its input", |e| {
            let layers = e.weights.layers.iter_mut();
            let indexers = layers.filter_map(|l| l.mixer.latent_mut()?.indexer.as_mut());
            indexers.for_each(|ix| ix.q_norm = None)
        }),
        ("the norms' epsilon", |e| {
            let layers = e.weights.layers.iter_mut();
            let indexers = layers.filter_map(|l| l.mixer.latent_mut()?.indexer.as_mut());
            indexers.for_each(|ix| ix.k_norm_eps = 1e-6)
        }),
        ("the learned divisors", |e| {
            factors(e, |f| {
                let learned = [2.5, 0.5, 1.75, 0.8];
                f.iter_mut().zip(learned).for_each(|(f, l)| *f /= l)
            })
        }),
        ("the layer whose rows are read", |e| {
            // Layer 5's shape is layer 1's, and so are layer 3's rows.
            e.weights.layers[3]
                .mixer
                .latent_mut()
                .unwrap()
                .shape
                .rows_from = Some(0)
        }),
        ("a rotation on the indexer", |e| {
            let ix = e.weights.layers[3]
                .mixer
                .latent_mut()
                .unwrap()
                .indexer
                .as_mut();
            ix.unwrap().rope = None
        }),
        ("the cap", |e| e.hp.logit_cap = None),
    ];
    let golden = read_golden("mistral_large4_long");
    for (what, edit) in forms {
        let mut engine = load("mistral_large4");
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 1e-2, "{what} does not show: {worst:e}");
    }
}
