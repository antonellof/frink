//! Kimi Linear (`kimi-linear`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_kimi_linear_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `kimi_linear` | delta attention on three layers of five, latent attention with rows that end in channels nothing rotates on the others; a dense layer, then routed ones with scaled weights |
//! | `kimi_linear_open` | a latent layer first, no dense one, a softmax router, no weights scale |
//! | `kimi_linear_dense` | no experts |
//!
//! `fixtures/decode_steps/kimi_linear*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The
//! quantized file is `kimi_linear_int_dot.rs`, Metal `kimi_linear_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::delta_attn::Kda;
use frink_models::mla_dsa::attn::LatentAttn;
use frink_models::mla_dsa::{HeadRope, Pairing};
use frink_models::MlaDsaEngine;

/// libllama's own answers move by up to 1.6e-4 when the last bit of every
/// weight does (8 seeds, both prompts).
const F32_TOL: f32 = 2e-4;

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
    for name in ["kimi_linear", "kimi_linear_open", "kimi_linear_dense"] {
        let engine = load(name);
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[6], F32_TOL);
        let long = aperiodic_prompt();
        let golden = format!("{name}_long");
        assert_engine_matches_golden(&engine, &golden, &long, &[230], F32_TOL);
    }
}

/// As a run without a flag on both sides. There the last bits move libllama
/// by up to 8.1e-4 on the first file and 8.7e-3 on the second.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for (name, tol) in [("kimi_linear", 1e-3), ("kimi_linear_open", 1e-2)] {
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// The delta attention's state and the convolutions' history cross it as
/// the rows do.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("kimi_linear");
    let golden = read_golden("kimi_linear_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(F32_TOL), "{worst:e}");
    }
}

/// Each thing this graph has and its siblings have not shows in the golden:
/// the answer without it is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let forms: [(&str, Edit); 5] = [
        ("the epsilon of the unit norm", |e| {
            deltas(e).for_each(|k| k.hp.l2_eps = 1e-6)
        }),
        ("a decay without a floor", |e| {
            deltas(e).for_each(|k| k.hp.gate_lower_bound = Some(-5.0))
        }),
        ("the epsilon of the output's norm", |e| {
            deltas(e).for_each(|k| k.hp.rms_eps = 1e-6)
        }),
        ("the channels nothing rotates", |e| {
            for a in latents(e) {
                let turned = std::mem::take(&mut a.shape.unturned);
                a.shape.rope = Some(HeadRope::new(turned, 1e4, Pairing::Norm, None));
            }
        }),
        ("a mask over every position", |e| {
            latents(e).for_each(|a| a.shape.window = Some(8))
        }),
    ];
    let golden = read_golden("kimi_linear_long");
    for (what, edit) in forms {
        let mut engine = load("kimi_linear");
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 0.1, "{what} does not show: {worst:e}");
    }
}

fn deltas(e: &mut MlaDsaEngine) -> impl Iterator<Item = &mut Kda> {
    let layers = e.weights.layers.iter_mut();
    layers.filter_map(|l| l.mixer.delta_mut())
}

fn latents(e: &mut MlaDsaEngine) -> impl Iterator<Item = &mut LatentAttn> {
    let layers = e.weights.layers.iter_mut();
    layers.filter_map(|l| l.mixer.latent_mut())
}
