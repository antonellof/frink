//! Kimi K3.1 (`kimi-k31`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_kimi_k3_fixture.py --k31`). What it has of Kimi K3 is held
//! by `kimi_k3_graphs.rs`; here is its index.
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `kimi_k31` | an index of its own on each latent layer, that keeps 3 positions, unrotated and 128 wide, the epsilon of its keys' norm from the file |
//! | `kimi_k31_shared` | a latent layer that reads what the one before it kept, with a delta layer between them; the default epsilon |
//!
//! `fixtures/decode_steps/kimi_k31*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The
//! file with the converter's types is `kimi_k31_int_dot.rs`, Metal
//! `kimi_k31_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::index::Indexer;
use frink_models::MlaDsaEngine;

/// The files, and how far an answer over F32 K/V may be. libllama's own
/// move by up to 6.0e-4 and 8.5e-4 when the last bit of every weight does
/// (16 seeds, both prompts).
const FILES: [(&str, f32); 2] = [("kimi_k31", 1e-3), ("kimi_k31_shared", 1e-3)];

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
    for (name, tol) in FILES {
        let engine = load(name);
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[6], tol);
        let long = aperiodic_prompt();
        let golden = format!("{name}_long");
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// As a run without a flag on both sides. There the last bits move libllama
/// by up to 7.6e-3 on the first file, and on the second by 1.4e-2 on the
/// short prompt and 6.9e-2 on the long one.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for (name, tol, far) in [("kimi_k31", 1e-2, 1e-2), ("kimi_k31_shared", 2e-2, 1e-1)] {
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], far);
    }
}

/// The index keys and what a layer kept go from one batch to the next.
#[test]
fn a_batch_boundary_changes_nothing() {
    for (name, tol) in FILES {
        let engine = load(name);
        let golden = read_golden(&format!("{name}_long"));
        for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
            let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
            let worst = worst_rows(&rows, &golden.logits);
            eprintln!("{name}, {} batches: {worst:e}", batches.len());
            assert!(worst < tolerance(tol), "{name}: {worst:e}");
        }
    }
}

/// Each part of the index shows in the golden: the answer with another form
/// of it is another one, far outside the tolerance.
#[test]
fn every_form_of_the_index_is_visible() {
    type Edit = fn(&mut Indexer);
    let forms: [(&str, Edit); 4] = [
        ("the number of positions kept", |ix| ix.kept = 4),
        ("an index at all", |ix| ix.kept = 4096),
        ("the epsilon of the keys' norm", |ix| {
            ix.k_norm_eps = if ix.k_norm_eps == 1e-5 { 1e-3 } else { 1e-5 }
        }),
        ("the bias of the keys' norm", |ix| {
            ix.k_norm_bias = Some(vec![0.0; ix.k_norm.len()].into())
        }),
    ];
    for (name, _) in FILES {
        let golden = read_golden(&format!("{name}_long"));
        for (what, edit) in forms {
            let mut engine = load(name);
            let layers = engine.weights.layers.iter_mut();
            let latent = layers.filter_map(|l| l.mixer.latent_mut());
            latent.filter_map(|a| a.indexer.as_mut()).for_each(edit);
            let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
            let worst = worst_rows(&rows, &golden.logits);
            eprintln!("{name} without {what}: {worst:e}");
            assert!(worst > 0.1, "{name}: {what} does not show: {worst:e}");
        }
    }
}
