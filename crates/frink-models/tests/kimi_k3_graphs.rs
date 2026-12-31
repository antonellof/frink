//! Kimi K3 (`kimi-k3`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_kimi_k3_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `kimi_k3` | attention over the residual with up to three stored states, experts in a latent whose sum is normed, SiTU bounded on both branches, a gate on every channel the latent attention answers, a bound on the decay |
//! | `kimi_k3_open` | none of what a file may leave out; a stored state at every layer, a softmax router with weights as they are |
//! | `kimi_k3_flat` | no attention over the residual, experts in the model's width |
//!
//! `fixtures/decode_steps/kimi_k3*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The
//! file with the converter's types is `kimi_k3_int_dot.rs`, Metal
//! `kimi_k3_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::{Ffn, Moe};
use frink_models::MlaDsaEngine;
use frink_moe::GluAct;

/// The files, and how far an answer over F32 K/V may be. libllama's own
/// move by up to 6.1e-4, 2.2e-3 and 2.4e-4 when the last bit of every
/// weight does (8 seeds, both prompts).
const FILES: [(&str, f32); 3] = [
    ("kimi_k3", 1e-3),
    ("kimi_k3_open", 4e-3),
    ("kimi_k3_flat", 4e-4),
];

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
/// by up to 1.4e-2 on the first file and 1.1e-2 on the second.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for name in ["kimi_k3", "kimi_k3_open"] {
        let tol = 2e-2;
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], tol);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], tol);
    }
}

/// The stored states are of one batch, and nothing of them stays.
#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("kimi_k3");
    let golden = read_golden("kimi_k3_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(FILES[0].1), "{worst:e}");
    }
}

/// Each thing this graph has and Kimi Linear's has not shows in the golden:
/// the answer without it is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let forms: [(&str, Edit); 8] = [
        ("the residual's stored states", |e| {
            e.weights.residual.as_mut().unwrap().block = 64
        }),
        ("the last mix", |e| {
            let r = e.weights.residual.as_mut().unwrap();
            r.output = vec![0.0; r.output.len()].into();
        }),
        ("a mix of its own before the feed-forward", |e| {
            let r = e.weights.residual.as_mut().unwrap();
            r.scores.iter_mut().for_each(|s| s[1] = s[0].clone());
        }),
        ("a gate on every channel", |e| {
            for l in &mut e.weights.layers {
                l.mixer.latent_mut().into_iter().for_each(|a| a.gate = None);
            }
        }),
        ("the bound on the decay", |e| {
            for l in &mut e.weights.layers {
                let delta = l.mixer.delta_mut().into_iter();
                delta.for_each(|k| k.hp.gate_lower_bound = Some(-5.0));
            }
        }),
        ("the norm of the experts' sum", |e| {
            moes(e).for_each(|m| m.latent.as_mut().unwrap().norm = None)
        }),
        ("the experts' SiTU", |e| {
            moes(e).for_each(|m| m.expert_act = GluAct::Swiglu)
        }),
        ("the shared expert's linear beta", |e| {
            moes(e).for_each(|m| {
                m.shared_act = GluAct::Situ {
                    beta: 1.5,
                    linear_beta: 25.0,
                }
            })
        }),
    ];
    // The norm of the experts' sum takes the scale of their weights away.
    let flat: (&str, Edit) = ("the normed expert weights", |e| {
        moes(e).for_each(|m| m.routing.weight_norm = false.into())
    });
    let files = forms.map(|f| ("kimi_k3", f));
    for (name, (what, edit)) in files.into_iter().chain([("kimi_k3_flat", flat)]) {
        let golden = read_golden(&format!("{name}_long"));
        let mut engine = load(name);
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 0.1, "{what} does not show: {worst:e}");
    }
}

fn moes(e: &mut MlaDsaEngine) -> impl Iterator<Item = &mut Moe> {
    e.weights
        .layers
        .iter_mut()
        .filter_map(|l| match &mut l.ffn {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => Some(&mut **m),
        })
}
