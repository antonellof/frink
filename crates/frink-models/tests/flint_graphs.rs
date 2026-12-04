//! Flint, checked against llama.cpp itself (`src/models/flint.cpp` at
//! `ee467158`, `crate::models::flint` for the facts).
//!
//! No new op: five rows on seams frink already serves, each drawn so it
//! moves the logits and so the forms it could be confused with answer
//! differently (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - `attention.rope_pattern` (`:14`) is the FILE's per-layer RoPE mask,
//!   `[1, 1, 0, 1]` over a window array of `[1, 0, 1, 1]`: the full
//!   layer 1 rotates and the sliding layer 2 does not, so neither "every
//!   layer" nor "the sliding layers only" reads the same;
//! - attention sinks on every layer (`:41`), drawn in [-1, 3];
//! - the sliding layers rope with the model's base AND scale (`:73-80`):
//!   a linear scaling of 2, and a dead `rope.freq_base_swa` of 7 against
//!   a model base of 50;
//! - one leading dense layer (`:5,45-49,143-149`), then routed experts
//!   with an `exp_probs_b` bias, sigmoid gating, `expert_weights_norm`
//!   and `expert_weights_scale` 2.5 from the file (`:7-10,151-161`), and
//!   a shared SiLU FFN summed with them (`:164-175`) whose
//!   `expert_shared_count` (2) multiplies nothing.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/flint.txt`, run by
//! `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `flint` | sigmoid gating, `expert_weights_norm = true`, `exp_probs_b` |
//! | `flint_softmax` | softmax gating, `expert_weights_norm = false`, no `exp_probs_b` (optional, `:51`) |
//! | `flint_nosinks` | no `attn_sinks` (`:41`, REQUIRED): libllama refuses it, so does frink |
//! | `flint_noropepattern` | no `attention.rope_pattern` (`:14`, REQUIRED): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_flint_fixture.py \
//!     crates/frink-models/tests/fixtures/flint_tiny.gguf \
//!     [--softmax | --no-sinks | --no-rope-pattern]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/flint_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::{RopeFreqs, RopeLayout};
use frink_models::rope_layers::RopeLayers;
use frink_models::{Decoder, LoadError, ModelConfig};
use frink_moe::GatingFunction;

const FLINT: &str = "flint";
const FLINT_SOFTMAX: &str = "flint_softmax";
const FLINT_NO_SINKS: &str = "flint_nosinks";
const FLINT_NO_ROPE_PATTERN: &str = "flint_noropepattern";

const FLINT_GOLDEN: [f32; 48] = [
    -2.0370848,
    -1.6076881,
    -1.1319511,
    2.4650106,
    1.0885308,
    -1.6698133,
    0.3261721,
    -0.18647158,
    -0.36948657,
    0.40466845,
    -0.70749897,
    1.9457786,
    0.6902101,
    0.54195523,
    -1.5227416,
    1.2105024,
    -0.87131155,
    -2.0126903,
    0.023139447,
    -3.9604626,
    1.7947335,
    2.9194596,
    -1.2032217,
    2.0145545,
    -1.1738942,
    -0.28551197,
    0.3244779,
    0.27885556,
    0.93153846,
    -3.6493807,
    -1.6579555,
    -2.7048526,
    3.8895936,
    0.027458787,
    -1.3306041,
    -0.74461865,
    1.9681149,
    1.2092003,
    -0.852572,
    -1.7167786,
    0.60599726,
    -0.20495528,
    0.89951646,
    -2.9964614,
    1.2732986,
    0.004768446,
    3.111587,
    -0.90481514,
];

const FLINT_SOFTMAX_GOLDEN: [f32; 48] = [
    -2.1307511,
    -1.313881,
    -1.3888743,
    2.3734093,
    0.46195868,
    -1.3314719,
    0.054241538,
    -0.083005875,
    -0.45142,
    0.39322835,
    -0.13028803,
    1.6160387,
    0.6427047,
    0.17070049,
    -1.7176666,
    1.1884184,
    -0.6666372,
    -2.513497,
    0.5152155,
    -3.5634367,
    1.4205923,
    3.168664,
    -1.2864254,
    1.9611541,
    -1.0753511,
    0.4143045,
    0.8061058,
    0.37274265,
    1.9214568,
    -2.5773249,
    -1.9012021,
    -2.4264784,
    3.7827947,
    -0.2783178,
    -1.0611279,
    -0.8200048,
    1.3058983,
    1.5645716,
    -0.4655029,
    -1.1670018,
    -0.025692701,
    0.22967571,
    0.06625962,
    -2.8521934,
    0.72982055,
    -0.43699047,
    3.7080252,
    -0.8284298,
];

/// The fixture's window array and RoPE mask (`scripts/make_flint_fixture.py`).
const IS_SWA: [bool; 4] = [true, false, true, true];
const ROPE: [bool; 4] = [true, true, false, true];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn flint_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(FLINT, &FLINT_GOLDEN);
}

/// The other branch of both routing keys (`flint.cpp:9-10`), and no
/// `exp_probs_b` (`:51`, `TENSOR_NOT_REQUIRED`).
#[test]
fn softmax_gating_without_renormalising_matches_llama_cpp() {
    assert_all_three_paths_match(FLINT_SOFTMAX, &FLINT_SOFTMAX_GOLDEN);
    let d = load_graph_fixture(FLINT_SOFTMAX);
    assert_eq!(d.config.moe.gating, GatingFunction::Softmax);
    assert!(!d.config.moe.norm_topk_prob);
    assert!(d.layers.iter().all(|l| l.moe.exp_probs_bias.is_none()));
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (FLINT, &FLINT_GOLDEN),
        (FLINT_SOFTMAX, &FLINT_SOFTMAX_GOLDEN),
    ] {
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
        resolve_architecture(FLINT),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(FLINT);
    let c = &d.config;
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead);
    assert_eq!(c.n_layers, 4);
    assert_eq!(c.rope_layers, RopeLayers::FileMask(ROPE.into()));
    for (il, slides) in IS_SWA.into_iter().enumerate() {
        let want = slides.then_some(3);
        assert_eq!(c.layer_sliding_window(il), want, "blk.{il}");
    }
    assert_eq!(c.rope_theta, 50.0);
    assert_eq!(c.rope_theta_swa, Some(50.0), "flint.cpp:77");
    let freqs = c.rope_freqs.as_ref().expect("a linear scaling");
    assert!(!freqs.varies_by_layer(), "flint.cpp:78");
    assert_eq!(c.n_dense_leading_layers, 1);
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid);
    assert!(c.moe.norm_topk_prob);
    assert_eq!(c.moe.expert_weights_scale, 2.5, "flint.cpp:8");
    for (il, layer) in d.layers.iter().enumerate() {
        assert!(layer.attn.sinks.is_some(), "blk.{il}");
        let moe = il >= 1;
        assert_eq!(layer.moe.exp_probs_bias.is_some(), moe, "blk.{il}");
        // One shared FFN on a routed layer, whatever the count says.
        let shared = if moe { 1 } else { 0 };
        assert_eq!(layer.moe.shared_experts.len(), shared, "blk.{il}");
    }
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(FLINT);
    assert_decoder_matches_on_all_three_paths(&base, &FLINT_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &FLINT_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The two RoPE rules the mask is not.
    for rule in [RopeLayers::All, RopeLayers::SlidingOnly] {
        let mut d = load_graph_fixture(FLINT);
        d.config.rope_layers = rule.clone();
        diverges(&d, &format!("{rule:?} in place of the file's mask"));
    }

    // The dead sliding base, honoured.
    let mut d = load_graph_fixture(FLINT);
    d.config.rope_theta_swa = Some(7.0);
    diverges(&d, "rope.freq_base_swa");

    // The sliding layers' scale switched off.
    let mut d = load_graph_fixture(FLINT);
    let full = d.config.rope_freqs.as_ref().expect("scaled").full.clone();
    d.config.rope_freqs = Some(RopeFreqs {
        full: full.clone(),
        swa: Some(vec![1.0; full.len()].into()),
    });
    diverges(&d, "the sliding layers unscaled");

    // The sinks.
    let mut d = load_graph_fixture(FLINT);
    for layer in d.layers.iter_mut() {
        layer.attn.sinks = None;
    }
    diverges(&d, "attn_sinks");

    // The routing keys.
    let mut d = load_graph_fixture(FLINT);
    d.config.moe.expert_weights_scale = 1.0;
    diverges(&d, "expert_weights_scale");
    let mut d = load_graph_fixture(FLINT);
    d.config.moe.norm_topk_prob = false;
    diverges(&d, "expert_weights_norm");
    let mut d = load_graph_fixture(FLINT);
    for layer in d.layers.iter_mut() {
        layer.moe.exp_probs_bias = None;
    }
    diverges(&d, "exp_probs_b");

    // The shared expert.
    let mut d = load_graph_fixture(FLINT);
    for layer in d.layers.iter_mut() {
        layer.moe.shared_experts.clear();
    }
    diverges(&d, "the shared expert");
}

/// `flint.cpp:41` creates `attn_sinks` with flag 0, so libllama refuses
/// a file without it; the generic loader reads it by presence, and
/// `crate::models::flint`'s load checks are what refuse it here.
#[test]
fn a_file_without_the_sinks_is_refused_by_name() {
    let path = graph_fixture_path(FLINT_NO_SINKS);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let err = ModelConfig::from_gguf(&file).expect_err("refused");
    assert!(matches!(err, LoadError::UnsupportedFeature(..)), "{err}");
    let msg = format!("{err}");
    assert!(msg.contains("blk.0.attn_sinks.weight"), "{msg}");
    assert!(msg.contains("flint.cpp"), "{msg}");
}

/// `flint.cpp:14` reads the mask with `get_arr` and no `false`.
#[test]
fn a_file_without_the_rope_mask_is_refused_by_name() {
    let path = graph_fixture_path(FLINT_NO_ROPE_PATTERN);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let err = ModelConfig::from_gguf(&file).expect_err("refused");
    let msg = format!("{err}");
    assert!(msg.contains("attention.rope_pattern"), "{msg}");
    assert!(msg.contains("flint.cpp:14"), "{msg}");
}
