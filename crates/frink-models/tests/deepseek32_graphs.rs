//! DeepSeek-V3.2 (`deepseek32`) on the engine of latent attention with an
//! indexer (`frink_models::mla_dsa`), against llama.cpp at the pin over
//! files with the keys its converter writes
//! (`scripts/make_glm_dsa_fixture.py --deepseek32`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `deepseek32` | an indexer on every layer that keeps 4 positions; its heads paired in split halves beside attention heads paired in neighbours; YaRN whose two magnitudes are both other than 1; index keys small enough that the LayerNorm's 1e-6 moves the choice |
//! | `deepseek32_plain` | no YaRN, no `exp_probs_b`, the head tied to the embedding |
//! | `deepseek32_mtp` | the first with an MTP block past the trunk, which must change nothing |
//!
//! `fixtures/decode_steps/deepseek32*.txt` are 32 greedy steps of libllama:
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
use frink_models::mla_dsa::Pairing;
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
    for name in ["deepseek32", "deepseek32_plain"] {
        let engine = load(name);
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[6], GRAPH_TOL);
        let long = aperiodic_prompt();
        let golden = format!("{name}_long");
        assert_engine_matches_golden(&engine, &golden, &long, &[230], GRAPH_TOL);
    }
}

/// As a run without a flag on both sides. `glm_dsa_graphs.rs` says where
/// the tolerance comes from.
#[test]
fn the_default_cache_is_llama_cpps() {
    const F16_TOL: f32 = 5e-4;
    common::backend();
    let engine = common::mla_dsa::load("deepseek32").expect("loads");
    assert_engine_matches_golden(&engine, "deepseek32_f16", &GRAPH_PROMPT, &[6], F16_TOL);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "deepseek32_f16_long", &long, &[230], F16_TOL);
}

#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("deepseek32");
    let golden = read_golden("deepseek32_long");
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
    let (plain, mtp) = (load("deepseek32"), load("deepseek32_mtp"));
    assert_eq!(plain.hp.n_layer, mtp.hp.n_layer);
    let run = |e: &MlaDsaEngine| greedy(e, &GRAPH_PROMPT, &[6], STEPS);
    assert_eq!(run(&plain), run(&mtp));
}

/// Each thing this graph has and GLM-5.2's has not shows in the golden: the
/// answer without it is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let forms: [(&str, Edit); 5] = [
        ("the indexer's pairs", |e| {
            for ix in indexers(e) {
                ix.rope = ix.rope.as_ref().map(|r| r.paired(Pairing::Norm));
            }
        }),
        ("the attention's pairs", |e| {
            for l in &mut e.weights.layers {
                let rope = &mut l.mixer.latent_mut().unwrap().shape.rope;
                *rope = rope.as_ref().map(|r| r.paired(Pairing::Neox));
            }
        }),
        ("the epsilon", |e| {
            indexers(e).for_each(|ix| ix.k_norm_eps = 0.0)
        }),
        ("YaRN on the indexer", |e| {
            for ix in indexers(e) {
                ix.rope.as_mut().unwrap().scaling = None;
            }
        }),
        ("YaRN in the attention's scale", |e| {
            for l in &mut e.weights.layers {
                l.mixer.latent_mut().unwrap().shape.kq_scale = 1.0 / 16f32.sqrt();
            }
        }),
    ];
    let golden = read_golden("deepseek32_long");
    for (what, edit) in forms {
        let mut engine = load("deepseek32");
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 1e-2, "{what} does not show: {worst:e}");
    }
}

fn indexers(
    e: &mut MlaDsaEngine,
) -> impl Iterator<Item = &mut frink_models::mla_dsa::index::Indexer> {
    let layers = e.weights.layers.iter_mut();
    layers.filter_map(|l| l.mixer.latent_mut()?.indexer.as_mut())
}
