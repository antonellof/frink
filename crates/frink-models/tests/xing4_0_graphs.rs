//! Xing 4.0 (`xing4_0`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_xing4_0_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `xing4_0` | four residual streams under Sinkhorn steps, with logits of the mix past the 30 that llama.cpp's other graph clamps at; YaRN; a sigmoid router with a bias |
//! | `xing4_0_tied` | the embedding for an output, a softmax router no key names, no bias, no YaRN, and a draft block after the layers |
//!
//! `fixtures/decode_steps/xing4_0*.txt` are 32 greedy steps of libllama: over
//! F32 K/V without flash attention, and the `_f16` ones over its defaults,
//! F16 K/V and flash attention (`tools/oracle/goldens.tsv`). Its log says
//! `fused DeepSeek V4 HC comb enabled` for each. The Q8_0 file is
//! `xing4_0_int_dot.rs`, Metal `xing4_0_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::streams::{HcForm, HcSite, Sinkhorn, Streams};
use frink_models::mla_dsa::Ffn;
use frink_models::MlaDsaEngine;
use frink_moe::GatingFunction;

/// With the limits over an f32 cache and an f16 one: at most twice what the
/// last bit of every F32 weight moves libllama's own logits, over 64 copies
/// (2.8e-4 and 6.3e-3 on the first file, 4.0e-4 and 2.1e-2 on the second).
const FILES: [(&str, f32, f32); 2] = [("xing4_0", 5e-4, 1e-2), ("xing4_0_tied", 5e-4, 2e-2)];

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

/// As a run without a flag on both sides.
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
    let engine = load("xing4_0");
    let golden = read_golden("xing4_0_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(FILES[0].1), "{worst:e}");
    }
}

fn streams(e: &mut MlaDsaEngine) -> &mut Sinkhorn {
    match e.weights.streams.as_mut() {
        Some(Streams::Sinkhorn(s)) => s,
        _ => panic!("streams mixed by Sinkhorn steps"),
    }
}

fn sites(e: &mut MlaDsaEngine, edit: impl Fn(&mut HcSite)) {
    streams(e).sites.iter_mut().flatten().for_each(edit);
}

/// What the graph has of its own shows in the golden: the answer without one
/// of them is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let both: [(&str, Edit); 5] = [
        ("Xing's form of the gates", |e| {
            streams(e).params.form = HcForm::DeepSeek;
        }),
        ("a Sinkhorn step", |e| streams(e).params.sinkhorn_iters -= 1),
        ("the epsilon", |e| streams(e).params.eps = 1e-6),
        ("the scale of the mix", |e| sites(e, |s| s.scale[2] = 0.0)),
        ("the router's function", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(m) = &mut l.ffn {
                    m.routing.gating = match m.routing.gating {
                        GatingFunction::Softmax => GatingFunction::Sigmoid,
                        _ => GatingFunction::Softmax,
                    };
                }
            }
        }),
    ];
    let first: [(&str, Edit); 2] = [
        // As a clamp makes of them, but for the products' own part.
        ("logits of the mix past 30", |e| {
            sites(e, |s| {
                s.base = s.base.iter().map(|b| b.min(30.0)).collect();
            });
        }),
        ("YaRN in the softmax", |e| {
            for l in &mut e.weights.layers {
                let latent = l.mixer.latent_mut().expect("latent attention");
                latent.shape.kq_scale = 1.0 / 48f32.sqrt();
            }
        }),
    ];
    let of = |name: &'static str| both.map(|(what, edit)| (name, what, edit));
    let own = first.map(|(what, edit)| ("xing4_0", what, edit));
    for (name, what, edit) in of("xing4_0")
        .into_iter()
        .chain(of("xing4_0_tied"))
        .chain(own)
    {
        let golden = read_golden(&format!("{name}_long"));
        let mut engine = load(name);
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{name} without {what}: {worst:e}");
        assert!(worst > 0.1, "{name}: {what} does not show: {worst:e}");
    }
}
