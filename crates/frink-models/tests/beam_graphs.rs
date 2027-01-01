//! Beam, checked against llama.cpp itself (`src/models/beam.cpp` at
//! `ee467158`, `crate::models::beam` for the facts).
//!
//! Three pieces no other graph had, each a parameter of a shared seam,
//! and the rows around them, each drawn so it moves the logits and so
//! the forms it could be confused with answer differently
//! (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - the residual (`:109-113,197-198,231`): `h / sqrt(i) + r *
//!   sqrt((i - 1) / i)`, `frink_models::residual_form::ResidualForm::
//!   DepthScaled`, against the plain sum. The depth-scaled stream is the
//!   plain sum times `1 / sqrt(n)` and only RMS norms read it, so the form
//!   shows only through the norm epsilon: the fixture runs at 0.25, where
//!   at 1e-5 the sum was 6e-5 from the golden;
//! - the power-form temperature on the NoPE full layers (`:38-51,165`,
//!   `llama-graph.cpp:320-326`) at scale 0.8 over a length of 3, against
//!   none, the floored-log form at the same constants, and every layer;
//! - the per-head bias on the per-element attention gate (`:82-83,
//!   174-182`), drawn in [-2, 2];
//! - the window ARRAY `[1, 0, 1, 0]` with RoPE on the sliding layers only
//!   (`:20-33`), the sliding base read from `rope.freq_base_swa` (20,
//!   against a model base of 50) and the model's linear scaling of 2
//!   kept on them (`:34-36`);
//! - sandwich norms, one leading dense layer, sigmoid routing with
//!   `exp_probs_b`, `expert_weights_norm` and `expert_weights_scale` 2.5,
//!   and a final logit softcap of 3 (`:7-11,74-100,247-251`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/beam.txt`, run by
//! `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `beam` | every key above |
//! | `beam_defaults` | no gating key (sigmoid), `expert_weights_norm = false`, no temperature keys (0.1 over 2048), no `rope.freq_base_swa`, no softcap |
//! | `beam_nogatebias` | no `attn_gate.bias` (`:83`, REQUIRED): libllama refuses it, so does frink |
//! | `beam_zerotempscale` | `attention.temperature_scale = 0` (`:43-45` throw): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_beam_fixture.py \
//!     crates/frink-models/tests/fixtures/beam_tiny.gguf \
//!     [--defaults | --no-gate-bias | --zero-temp-scale]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/beam_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::attn_temperature::{TemperatureForm, BEAM as BEAM_TEMPERATURE};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::{RopeFreqs, RopeLayout};
use frink_models::residual_form::{ResidualForm, ScaleSteps};
use frink_models::rope_layers::RopeLayers;
use frink_models::{Decoder, LoadError};
use frink_moe::GatingFunction;

const BEAM: &str = "beam";
const BEAM_DEFAULTS: &str = "beam_defaults";
const BEAM_NO_GATE_BIAS: &str = "beam_nogatebias";
const BEAM_ZERO_TEMP_SCALE: &str = "beam_zerotempscale";

const BEAM_GOLDEN: [f32; 48] = [
    -1.8190897,
    -2.9749036,
    2.6915827,
    2.9841287,
    -1.047089,
    -2.7479439,
    2.3720655,
    -2.8578796,
    -2.9022393,
    -1.0212001,
    -2.9486794,
    -1.5636351,
    2.9514766,
    1.1538274,
    -2.8198676,
    0.80488706,
    -1.9644587,
    -2.4108033,
    1.7186205,
    2.947744,
    -1.893255,
    0.012172215,
    -0.16340351,
    0.8726872,
    -2.7973714,
    0.04004211,
    -0.076382875,
    0.023595532,
    -2.3350153,
    1.7754457,
    -2.863326,
    2.3596082,
    -2.4152796,
    -2.7677138,
    2.4114568,
    0.41079986,
    -1.9087346,
    1.9694114,
    -2.8779266,
    -0.5832307,
    -2.6216373,
    0.35703874,
    1.407635,
    1.199526,
    -2.8905535,
    0.904879,
    -2.3276496,
    -0.2084105,
];

const BEAM_DEFAULTS_GOLDEN: [f32; 48] = [
    -2.1368723,
    -7.9217625,
    3.7788353,
    9.594743,
    -1.2424233,
    -4.3150706,
    3.6709948,
    -5.196201,
    -6.4711576,
    0.1534388,
    -6.667982,
    -1.839294,
    7.3453307,
    1.1151422,
    -5.1930466,
    0.7900469,
    -2.660496,
    -3.4749818,
    1.4942253,
    6.9133196,
    -2.957132,
    0.024271816,
    -0.08430171,
    1.0771891,
    -4.653249,
    -0.08270025,
    0.7287823,
    -0.66741323,
    -3.6280687,
    2.7159462,
    -5.5305567,
    3.5131252,
    -3.7123995,
    -4.975745,
    2.4679224,
    0.06337428,
    -3.2616057,
    3.0262523,
    -5.374356,
    -0.3208263,
    -3.3316312,
    -0.12724257,
    1.9705477,
    1.3645688,
    -6.07512,
    1.6210445,
    -4.290513,
    -0.38971588,
];

/// The fixture's window array (`scripts/make_beam_fixture.py`).
const IS_SWA: [bool; 4] = [true, false, true, false];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn beam_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(BEAM, &BEAM_GOLDEN);
}

/// The other side of every optional read (`beam.cpp:7,9-15,34-42`).
#[test]
fn the_defaults_match_llama_cpp() {
    assert_all_three_paths_match(BEAM_DEFAULTS, &BEAM_DEFAULTS_GOLDEN);
    let d = load_graph_fixture(BEAM_DEFAULTS);
    let c = &d.config;
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid, "beam.cpp:13-15");
    assert!(!c.moe.norm_topk_prob);
    assert_eq!(c.attn_temperature, Some(BEAM_TEMPERATURE.defaults));
    assert_eq!(c.rope_theta_swa, Some(c.rope_theta), "beam.cpp:34");
    assert_eq!(c.final_logit_softcap, None, "beam.cpp:10");
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [(BEAM, &BEAM_GOLDEN), (BEAM_DEFAULTS, &BEAM_DEFAULTS_GOLDEN)] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built from the file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture(BEAM),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(BEAM);
    let c = &d.config;
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead);
    assert_eq!(c.n_layers, 4);
    assert_eq!(
        c.residual_form,
        ResidualForm::DepthScaled(ScaleSteps::Double)
    );
    assert_eq!(c.rope_layers, RopeLayers::SlidingOnly);
    for (il, slides) in IS_SWA.into_iter().enumerate() {
        assert_eq!(c.layer_sliding_window(il), slides.then_some(3), "blk.{il}");
        assert_eq!(c.layer_rotates(il), slides, "blk.{il}: beam.cpp:33");
    }
    assert_eq!(c.rope_theta, 50.0);
    assert_eq!(c.rope_theta_swa, Some(20.0), "beam.cpp:36");
    let freqs = c.rope_freqs.as_ref().expect("a linear scaling");
    assert!(!freqs.varies_by_layer(), "beam.cpp:35");
    let temp = c.attn_temperature.expect("beam.cpp:38-51");
    assert_eq!((temp.scale, temp.floor_scale.get()), (0.8, 3));
    assert_eq!(temp.offset, 1.0);
    assert_eq!(temp.form, TemperatureForm::Power);
    assert!(temp.unrotated_layers_only);
    assert_eq!(
        c.final_logit_softcap,
        Some(frink_models::logit_cap::LogitCap::Tanh(3.0))
    );
    assert_eq!(c.n_dense_leading_layers, 1);
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid);
    assert!(c.moe.norm_topk_prob);
    assert_eq!(c.moe.expert_weights_scale, 2.5, "beam.cpp:8");
    for (il, layer) in d.layers.iter().enumerate() {
        let gate = layer.attn.output_gate.as_ref().expect("beam.cpp:82");
        assert_eq!(gate.bias.as_ref().map(Vec::len), Some(4), "blk.{il}");
        assert!(layer.attn.post_attn_norm.is_some(), "blk.{il}");
        assert!(layer.attn.post_ffn_norm.is_some(), "blk.{il}");
        assert_eq!(layer.moe.exp_probs_bias.is_some(), il >= 1, "blk.{il}");
    }
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(BEAM);
    assert_decoder_matches_on_all_three_paths(&base, &BEAM_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &BEAM_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The residual, summed.
    let mut d = load_graph_fixture(BEAM);
    d.config.residual_form = ResidualForm::Sum;
    diverges(&d, "the plain residual sum");

    // The temperature: absent, in the other formula, on every layer.
    let mut d = load_graph_fixture(BEAM);
    d.config.attn_temperature = None;
    diverges(&d, "no attention temperature");
    let mut d = load_graph_fixture(BEAM);
    let t = d.config.attn_temperature.as_mut().expect("tempered");
    t.form = TemperatureForm::FlooredLog;
    diverges(&d, "the floored-log temperature");
    let mut d = load_graph_fixture(BEAM);
    let t = d.config.attn_temperature.as_mut().expect("tempered");
    t.unrotated_layers_only = false;
    diverges(&d, "the temperature on the rotating layers too");

    // The gate's bias.
    let mut d = load_graph_fixture(BEAM);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate.as_mut().expect("gated").bias = None;
    }
    diverges(&d, "attn_gate.bias");

    // RoPE: every layer, the dead-if-ignored sliding base, the sliding
    // layers unscaled.
    let mut d = load_graph_fixture(BEAM);
    d.config.rope_layers = RopeLayers::All;
    diverges(&d, "RoPE on the NoPE full layers");
    let mut d = load_graph_fixture(BEAM);
    d.config.rope_theta_swa = Some(d.config.rope_theta);
    diverges(&d, "rope.freq_base_swa ignored");
    let mut d = load_graph_fixture(BEAM);
    let full = d.config.rope_freqs.as_ref().expect("scaled").full.clone();
    d.config.rope_freqs = Some(RopeFreqs {
        full: full.clone(),
        swa: Some(vec![1.0; full.len()].into()),
    });
    diverges(&d, "the sliding layers unscaled");

    // The softcap and the sandwich norms.
    let mut d = load_graph_fixture(BEAM);
    d.config.final_logit_softcap = None;
    diverges(&d, "final_logit_softcapping");
    let mut d = load_graph_fixture(BEAM);
    for layer in d.layers.iter_mut() {
        layer.attn.post_attn_norm = None;
    }
    diverges(&d, "post_attention_norm");
    let mut d = load_graph_fixture(BEAM);
    for layer in d.layers.iter_mut() {
        layer.attn.post_ffn_norm = None;
    }
    diverges(&d, "post_ffw_norm");

    // The routing keys.
    let mut d = load_graph_fixture(BEAM);
    d.config.moe.expert_weights_scale = 1.0;
    diverges(&d, "expert_weights_scale");
    let mut d = load_graph_fixture(BEAM);
    d.config.moe.norm_topk_prob = false;
    diverges(&d, "expert_weights_norm");
    let mut d = load_graph_fixture(BEAM);
    for layer in d.layers.iter_mut() {
        layer.moe.exp_probs_bias = None;
    }
    diverges(&d, "exp_probs_b");
}

/// `beam.cpp:83` creates `attn_gate.bias` with flag 0, so libllama
/// refuses a file without it; `crate::attn_gate::BEAM` refuses it here.
#[test]
fn a_file_without_the_gate_bias_is_refused_by_name() {
    let path = graph_fixture_path(BEAM_NO_GATE_BIAS);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let config = common::golden_config(&file).expect("the hparams load; the tensor is missing");
    let err = Decoder::from_gguf(&path, config).err().expect("refused");
    assert!(matches!(err, LoadError::UnsupportedFeature(..)), "{err}");
    let msg = format!("{err}");
    assert!(msg.contains("blk.0.attn_gate.bias"), "{msg}");
    assert!(msg.contains("beam.cpp:82-83"), "{msg}");
}

/// `beam.cpp:43-45` throws on a zero `attention.temperature_scale`,
/// where every other reader takes zero as "off".
#[test]
fn a_zero_temperature_scale_is_refused_by_name() {
    let path = graph_fixture_path(BEAM_ZERO_TEMP_SCALE);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let err = common::golden_config(&file).expect_err("refused");
    let msg = format!("{err}");
    assert!(
        msg.contains("beam.attention.temperature_scale` is 0"),
        "{msg}"
    );
    assert!(msg.contains("beam.cpp:38-51"), "{msg}");
}
