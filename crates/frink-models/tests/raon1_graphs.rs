//! Raon-1 mini (`raon1`) on the shared engine of latent attention
//! (`frink_models::mla_dsa`), against llama.cpp at the pin over files with
//! the keys and tensors its converter writes
//! (`scripts/make_raon1_fixture.py`).
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `raon1` | four residual streams; delta attention that writes by another gate than it erases by; latent attention with an epsilon of its own; SiTU; experts' weights over their sum |
//! | `raon1_open` | three streams, a decay without a bound, no shared expert, no dense layer, a softmax router |
//!
//! `fixtures/decode_steps/raon1*.txt` are 32 greedy steps of libllama: over
//! F32 K/V without flash attention, and the `_f16` ones over its defaults,
//! F16 K/V and flash attention (`tools/oracle/goldens.tsv`). The Q8_0 file
//! is `raon1_int_dot.rs`, Metal `raon1_metal.rs`.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, greedy, read_golden, worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::mla_dsa::streams::{Chart, Streams};
use frink_models::mla_dsa::Ffn;
use frink_models::MlaDsaEngine;
use frink_moe::{GluAct, WeightNorm};

/// The files, and how far an answer over F32 K/V may be. libllama's own
/// move by up to 4.3e-4 and 9.6e-5 when the last bit of every weight does
/// (8 seeds, both prompts).
const FILES: [(&str, f32); 2] = [("raon1", 1e-3), ("raon1_open", 5e-4)];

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
/// by up to 3.7e-3 on the first file and 1.1e-2 on the second.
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
    let engine = load("raon1");
    let golden = read_golden("raon1_long");
    for batches in [vec![1; 230], vec![2, 228], vec![63, 100, 67]] {
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{} batches: {worst:e}", batches.len());
        assert!(worst < tolerance(FILES[0].1), "{worst:e}");
    }
}

fn streams(e: &mut MlaDsaEngine) -> &mut Chart {
    match e.weights.streams.as_mut() {
        Some(Streams::Chart(chart)) => chart,
        _ => panic!("streams mixed by a chart"),
    }
}

fn scales(e: &mut MlaDsaEngine, at: usize, to: f32) {
    let sites = streams(e).sites.iter_mut().flatten();
    sites.for_each(|s| s.scale[at] = to);
}

fn deltas(e: &mut MlaDsaEngine, edit: impl Fn(&mut frink_models::delta_attn::Kda)) {
    let layers = e.weights.layers.iter_mut();
    layers.filter_map(|l| l.mixer.delta_mut()).for_each(edit);
}

fn acts(e: &mut MlaDsaEngine, edit: impl Fn(&mut f32, &mut f32)) {
    for l in &mut e.weights.layers {
        let of = match &mut l.ffn {
            Ffn::Dense(_, act) => vec![act],
            Ffn::Routed(m) => {
                let m = &mut **m;
                vec![&mut m.expert_act, &mut m.shared_act]
            }
        };
        for act in of {
            if let GluAct::Situ { beta, linear_beta } = act {
                edit(beta, linear_beta);
            }
        }
    }
}

/// What the graph has of its own shows in the golden: the answer without one
/// of them is another one, far outside the tolerance.
#[test]
fn every_form_of_its_own_is_visible() {
    type Edit = fn(&mut MlaDsaEngine);
    let both: [(&str, Edit); 9] = [
        ("the answers' magnitude", |e| {
            streams(e).dims.magnitude = 1.0;
        }),
        ("the scale of the pre gates", |e| scales(e, 0, 0.0)),
        ("the scale of the post gates", |e| scales(e, 1, 0.0)),
        ("the scale of the mix", |e| scales(e, 2, 0.0)),
        ("the share of the mix", |e| scales(e, 3, 0.0)),
        ("the write gate", |e| deltas(e, |k| k.write = None)),
        ("the gate on what latent attention answers", |e| {
            let layers = e.weights.layers.iter_mut();
            let latent = layers.filter_map(|l| l.mixer.latent_mut());
            latent.for_each(|a| a.gate = None);
        }),
        ("SiTU's beta", |e| acts(e, |beta, _| *beta = 1.0)),
        ("SiTU's bound", |e| acts(e, |_, linear| *linear = 25.0)),
    ];
    let first: [(&str, Edit); 2] = [
        ("the epsilon of the latents' norms", |e| {
            let layers = e.weights.layers.iter_mut();
            let latent = layers.filter_map(|l| l.mixer.latent_mut());
            latent.for_each(|a| a.shape.rms_eps = 1e-3);
        }),
        ("the sum the experts' weights are divided by", |e| {
            for l in &mut e.weights.layers {
                if let Ffn::Routed(m) = &mut l.ffn {
                    m.routing.weight_norm = WeightNorm::Off;
                }
            }
        }),
    ];
    let open: [(&str, Edit); 1] = [("the rate inside the softplus", |e| {
        deltas(e, |k| k.hp.rate_inside = false);
    })];
    let edits = |own: &'static str, of: &[(&'static str, Edit)]| {
        let all = both.iter().chain(of).copied();
        all.map(|(what, edit)| (own, what, edit))
            .collect::<Vec<_>>()
    };
    let all = [edits("raon1", &first), edits("raon1_open", &open)].concat();
    for (name, what, edit) in all {
        let golden = read_golden(&format!("{name}_long"));
        let mut engine = load(name);
        edit(&mut engine);
        let rows = greedy(&engine, &golden.prompt, &[230], STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        eprintln!("{name} without {what}: {worst:e}");
        assert!(worst > 0.1, "{name}: {what} does not show: {worst:e}");
    }
}
