//! Hy4 (`hy_v4`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_hy_v4_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `hy_v4` | three residual streams that never mix; attention sinks; an indexer on two layers of five, its keys rotated at the end; routed experts clamped layer by layer beside a `swiglu_clamp_shexp` that no graph reads; a sigmoid router with a bias |
//! | `hy_v4_full` | no indexer, five streams, a softmax router without a bias whose weights are normalised, no dense layer |
//!
//! `fixtures/decode_steps/hy_v4*.txt` are 32 greedy steps of libllama: over
//! F32 K/V without flash attention, and the `_f16` ones over its defaults,
//! F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The Q8_0 file is
//! `hy_v4_int_dot.rs`, Metal `hy_v4_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::attn::LatentAttn;
use frink_models::mla_dsa::streams::{Apart, Streams};
use frink_models::mla_dsa::Ffn;
use frink_models::MlaDsaEngine;
use frink_moe::{GluAct, WeightNorm};

/// With the limits over an f32 cache and an f16 one: at most twice what the
/// last bit of every F32 weight moves libllama's own logits, over 64 copies
/// (1.2e-4 and 8.8e-3 on the first file, 1.9e-4 and 8.3e-3 on the second).
const FILES: [(&str, f32, f32); 2] = [("hy_v4", 2.4e-4, 1.7e-2), ("hy_v4_full", 3.8e-4, 1.6e-2)];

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
    for (name, tol, _) in FILES {
        let engine = load(name);
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// As a run without a flag on both sides. The long prompt goes through
/// ggml's tiled kernel, where the sinks come after the last tile.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for (name, _, tol) in FILES {
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

#[test]
fn a_batch_boundary_changes_nothing() {
    for (name, tol, _) in FILES {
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

fn streams(e: &mut MlaDsaEngine) -> &mut Apart {
    match e.weights.streams.as_mut() {
        Some(Streams::Apart(s)) => s,
        _ => panic!("streams that never mix"),
    }
}

fn attns(e: &mut MlaDsaEngine, edit: impl Fn(&mut LatentAttn)) {
    let layers = e.weights.layers.iter_mut();
    layers.for_each(|l| edit(l.mixer.latent_mut().expect("latent attention")));
}

/// What the graph has of its own shows in the goldens: the answer without
/// one of them is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let both: [(&str, Edit); 7] = [
        ("the epsilon", |e| streams(e).dims.eps = 1e-6),
        ("the magnitude", |e| streams(e).dims.magnitude = 2.0),
        ("the scale of a post gate", |e| {
            let sites = streams(e).sites.iter_mut().flatten();
            sites.for_each(|s| s.scale[1] = s.scale[0]);
        }),
        // As a mean, up to a factor that the output's norm takes out.
        ("the weights of the last sum", |e| {
            let head = &mut streams(e).head;
            head.scale = 0.0;
            head.base = vec![0.0; head.base.len()].into();
        }),
        ("the sinks", |e| attns(e, |a| a.sinks = None)),
        ("the gate of a channel", |e| attns(e, |a| a.gate = None)),
        ("the norm of the experts' weights", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(m) = &mut l.ffn {
                    let off = m.routing.weight_norm == WeightNorm::Off;
                    m.routing.weight_norm = off.into();
                }
            }
        }),
    ];
    let first: [(&str, Edit); 3] = [
        ("a rotation at a key's end", |e| {
            attns(e, |a| {
                a.indexer.iter_mut().for_each(|ix| ix.rope_from = 0);
            });
        }),
        ("the indexer", |e| {
            attns(e, |a| {
                a.indexer.iter_mut().for_each(|ix| ix.kept = 1000);
            });
        }),
        ("the clamp of the routed experts", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(m) = &mut l.ffn {
                    m.expert_act = GluAct::Swiglu;
                }
            }
        }),
    ];
    let of = |name: &'static str| both.map(|(what, edit)| (name, what, edit));
    let own = first.map(|(what, edit)| ("hy_v4", what, edit));
    for (name, what, edit) in of("hy_v4").into_iter().chain(of("hy_v4_full")).chain(own) {
        let golden = read_golden(&format!("{name}_long"));
        let mut engine = load(name);
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{name} without {what}: {worst:e}");
        assert!(worst > 0.1, "{name}: {what} does not show: {worst:e}");
    }
}
