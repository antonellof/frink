//! Ling 3.0 (`bailingmoe3`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_bailingmoe3_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `bailingmoe3` | delta attention with whole gates and a positive `ssm_a`, latent attention that rotates and has a gate a head, SwiGLU limits of each layer's own, a shared expert's width from its key |
//! | `bailingmoe3_open` | none of what a file may leave out, the output matrix too; a softmax router; an MTP block after the trunk |
//!
//! `fixtures/decode_steps/bailingmoe3*.txt` are 32 greedy steps of libllama:
//! over F32 K/V without flash attention, and the `_f16` ones over its
//! defaults, F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The
//! Q8_0 file is `bailingmoe3_int_dot.rs`, Metal `bailingmoe3_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::Ffn;
use frink_models::MlaDsaEngine;
use frink_moe::{ClampForm, GluAct};

/// The files, and how far an answer over F32 K/V may be. libllama's own
/// move by up to 5.1e-4 and 2.6e-4 when the last bit of every weight does
/// (16 seeds, both prompts).
const FILES: [(&str, f32); 2] = [("bailingmoe3", 1e-3), ("bailingmoe3_open", 5e-4)];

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
/// by up to 5.3e-3 on the first file and 3.7e-3 on the second.
#[test]
fn the_default_cache_is_llama_cpps() {
    common::backend();
    for (name, _) in FILES {
        let engine = common::mla_dsa::load(name).expect("loads");
        let golden = format!("{name}_f16");
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], 1e-2);
        let (golden, long) = (format!("{name}_f16_long"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &long, &[230], 1e-2);
    }
}

#[test]
fn a_batch_boundary_changes_nothing() {
    let engine = load("bailingmoe3");
    let golden = read_golden("bailingmoe3_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(FILES[0].1), "{worst:e}");
    }
}

/// Each layer's limits, `[routed, shared or dense]`.
fn acts(e: &mut MlaDsaEngine) -> Vec<[Option<&mut GluAct>; 2]> {
    let layers = e.weights.layers.iter_mut();
    layers
        .map(|l| match &mut l.ffn {
            Ffn::Dense(_, act) => [None, Some(act)],
            Ffn::Routed(m) => {
                let m = &mut **m;
                [Some(&mut m.expert_act), Some(&mut m.shared_act)]
            }
        })
        .collect()
}

/// Every limit on its own, the side of the SiLU it is on, and what the
/// attention has of its own show in the golden: the answer without one is
/// another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    let golden = read_golden("bailingmoe3_long");
    let differs = |what: &str, engine: &MlaDsaEngine| {
        let rows = greedy(engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("without {what}: {worst:e}");
        assert!(worst > 0.1, "{what} does not show: {worst:e}");
    };
    let mut limited = Vec::new();
    for il in 0..5 {
        for of in 0..2 {
            let mut engine = load("bailingmoe3");
            let mut layers = acts(&mut engine);
            let Some(act @ GluAct::SwigluClamped { .. }) = &mut layers[il][of] else {
                continue;
            };
            **act = GluAct::Swiglu;
            limited.push((il, of));
            differs(&format!("layer {il}'s limit {of}"), &engine);
        }
    }
    let there = [(0, 1), (1, 0), (1, 1), (2, 1), (3, 0), (4, 0), (4, 1)];
    assert_eq!(limited, there);

    let mut engine = load("bailingmoe3");
    for act in acts(&mut engine).into_iter().flatten().flatten() {
        if let GluAct::SwigluClamped { form, .. } = act {
            *form = ClampForm::BeforeSilu;
        }
    }
    differs("the bound behind the SiLU", &engine);

    let mut engine = load("bailingmoe3");
    for l in &mut engine.weights.layers {
        l.mixer.latent_mut().into_iter().for_each(|a| a.gate = None);
    }
    differs("a gate a head", &engine);

    let mut engine = load("bailingmoe3");
    for k in engine
        .weights
        .layers
        .iter_mut()
        .filter_map(|l| l.mixer.delta_mut())
    {
        k.a = k.a.iter().map(|a| -a).collect();
    }
    differs("the sign of `ssm_a`", &engine);
}
