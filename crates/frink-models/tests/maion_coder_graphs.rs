//! Maion-Coder, checked against llama.cpp itself
//! (`src/models/maion-coder.cpp` at `ee467158`,
//! `crate::models::maion_coder` for the facts).
//!
//! One piece no other graph had, a parameter of the shared MoE bodies,
//! and the rows around it, each drawn so it moves the logits and so the
//! forms it could be confused with answer differently
//! (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - the latent MoE (`:7,54-58,118-130`): the router reads the normed
//!   input at the model's width of 32, the experts read
//!   `ffn_latent_down` of it at 16 and their weighted sum goes back
//!   through `ffn_latent_up` (`frink_models::moe_latent`);
//! - `interleave_moe_layer_step` 2 (`:6,38`): layers 1 and 3 route,
//!   0 and 2 run the dense FFN;
//! - softmax routing with `norm_w = true` and no scale (`:118-129`),
//!   with `expert_gating_func` sigmoid, `expert_weights_norm` false,
//!   `expert_weights_scale` 2.5 and `leading_dense_block_count` 2 in
//!   the file, none of which the graph reads. The MoE branch is
//!   post-normed before the stream (`:133`), so a uniform scale on the
//!   experts' weights shows only through the norm epsilon: the fixture
//!   runs at 0.25 with a small `ffn_latent_up`, where at 1e-5 honouring
//!   `expert_weights_norm` moved the logits by 4e-6;
//! - the window ARRAY `[1, 0, 1, 0]` with RoPE on the sliding layers
//!   only (`:13-20,96-98`) at the model's base and linear scaling of 2
//!   (`:22-23`), with a `rope.freq_base_swa` of 20 the graph never reads;
//! - per-head QK norms and sandwich norms (`:44-49,93-94,107,133`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/maion_coder.txt`, run
//! by `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `maion_coder` | every key above |
//! | `maion_coder_step1` | `interleave_moe_layer_step` 1: every layer routed |
//! | `maion_coder_nolatentsize` | no `moe_latent_size` (`:7`, REQUIRED): libllama refuses it, so does frink |
//! | `maion_coder_shortpattern` | a window array one entry short (`:15-18` throw): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_maion_coder_fixture.py \
//!     crates/frink-models/tests/fixtures/maion_coder_tiny.gguf \
//!     [--step1 | --no-latent-size | --short-pattern]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/maion_coder_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::{RopeFreqs, RopeLayout};
use frink_models::rope_layers::RopeLayers;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const MAION: &str = "maion_coder";
const MAION_STEP1: &str = "maion_coder_step1";
const MAION_NO_LATENT_SIZE: &str = "maion_coder_nolatentsize";
const MAION_SHORT_PATTERN: &str = "maion_coder_shortpattern";

const MAION_GOLDEN: [f32; 48] = [
    -6.350196,
    -0.63680327,
    -5.8522916,
    2.6426919,
    0.4552822,
    1.2854463,
    -5.9558363,
    0.21298075,
    1.0842795,
    1.9163269,
    2.0660038,
    2.5605202,
    4.74307,
    6.671504,
    7.4519954,
    1.2755704,
    -0.4397508,
    3.4985888,
    2.4200668,
    -2.3511224,
    9.250753,
    -1.8949662,
    3.758707,
    1.3878514,
    -3.973846,
    1.6401994,
    0.5008388,
    1.6176898,
    -4.2339754,
    -0.085455894,
    3.2187207,
    -0.19191945,
    -4.170081,
    0.54265916,
    -0.6535895,
    -4.5472245,
    -3.238851,
    -2.6048834,
    1.9235196,
    -3.9924026,
    -1.7976509,
    6.8465595,
    -4.9459176,
    -3.2459075,
    -3.4829094,
    -2.9377656,
    4.939349,
    -1.31131,
];

const MAION_STEP1_GOLDEN: [f32; 48] = [
    0.3619591,
    2.3591237,
    0.91391397,
    3.9949322,
    1.3201619,
    -4.0148287,
    11.8293705,
    1.4157693,
    -4.6707115,
    -0.8116051,
    -2.2304032,
    -4.9756336,
    -3.8026292,
    3.617629,
    3.5831423,
    -1.0261589,
    -4.3281574,
    -2.6589706,
    0.43006784,
    1.7063652,
    -1.9277735,
    -9.914354,
    -5.050494,
    -2.287693,
    -4.4612627,
    6.419239,
    1.5991364,
    -0.947129,
    -6.252776,
    6.1031027,
    0.086043596,
    4.631903,
    2.5372486,
    5.6968327,
    -2.366192,
    0.73143214,
    6.0868897,
    1.8420732,
    3.8728762,
    3.8208475,
    -0.17333269,
    -0.8840947,
    2.5153017,
    -3.8901327,
    -2.5903165,
    1.7031893,
    5.475643,
    -1.941363,
];

/// The fixture's window array (`scripts/make_maion_coder_fixture.py`).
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
fn maion_coder_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(MAION, &MAION_GOLDEN);
}

/// Every layer routed (`maion-coder.cpp:38` at a step of 1).
#[test]
fn a_step_of_one_matches_llama_cpp() {
    assert_all_three_paths_match(MAION_STEP1, &MAION_STEP1_GOLDEN);
    let d = load_graph_fixture(MAION_STEP1);
    assert!(d.layers.iter().all(|l| l.moe.latent.is_some()));
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [(MAION, &MAION_GOLDEN), (MAION_STEP1, &MAION_STEP1_GOLDEN)] {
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
        resolve_architecture("maion-coder"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(MAION);
    let c = &d.config;
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead);
    assert_eq!(c.n_layers, 4);
    assert_eq!(c.rope_layers, RopeLayers::SlidingOnly);
    for (il, slides) in IS_SWA.into_iter().enumerate() {
        assert_eq!(c.layer_sliding_window(il), slides.then_some(3), "blk.{il}");
        assert_eq!(c.layer_rotates(il), slides, "blk.{il}: maion-coder.cpp:20");
    }
    assert_eq!(c.rope_theta, 50.0);
    assert_eq!(c.rope_theta_swa, Some(50.0), "maion-coder.cpp:22");
    let freqs = c.rope_freqs.as_ref().expect("a linear scaling");
    assert!(!freqs.varies_by_layer(), "maion-coder.cpp:23");
    // The routing keys the graph never reads.
    assert_eq!(c.moe.gating, GatingFunction::Softmax, "maion-coder.cpp:128");
    assert!(c.moe.norm_topk_prob, "maion-coder.cpp:127");
    assert_eq!(c.moe.expert_weights_scale, 1.0);
    assert_eq!(c.n_dense_leading_layers, 0);
    assert_eq!(c.moe_interleave_step, Some(2), "maion-coder.cpp:6");
    assert_eq!(c.moe_latent, Some(16), "maion-coder.cpp:7");
    for (il, layer) in d.layers.iter().enumerate() {
        let routed = il % 2 == 1;
        assert_eq!(
            c.layer_is_dense(il),
            !routed,
            "blk.{il}: maion-coder.cpp:38"
        );
        let latent = layer.moe.latent.as_ref();
        assert_eq!(latent.map(|l| l.width()), routed.then_some(16), "blk.{il}");
        assert_eq!(
            layer.moe.n_experts(),
            if routed { 8 } else { 1 },
            "blk.{il}"
        );
        assert!(layer.moe.exp_probs_bias.is_none(), "blk.{il}");
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        assert!(layer.attn.post_attn_norm.is_some(), "blk.{il}");
        assert!(layer.attn.post_ffn_norm.is_some(), "blk.{il}");
    }
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(MAION);
    assert_decoder_matches_on_all_three_paths(&base, &MAION_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &MAION_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The latent projections are each layer's own: the two routed
    // layers' pairs swapped.
    let mut d = load_graph_fixture(MAION);
    let (head, tail) = d.layers.split_at_mut(3);
    std::mem::swap(&mut head[1].moe.latent, &mut tail[0].moe.latent);
    diverges(&d, "the latent projections of layers 1 and 3 swapped");

    // The routing keys the graph does not read, honoured.
    let mut d = load_graph_fixture(MAION);
    d.config.moe.gating = GatingFunction::Sigmoid;
    diverges(&d, "expert_gating_func honoured (sigmoid)");
    let mut d = load_graph_fixture(MAION);
    d.config.moe.norm_topk_prob = false;
    diverges(&d, "expert_weights_norm honoured (false)");
    let mut d = load_graph_fixture(MAION);
    d.config.moe.expert_weights_scale = 2.5;
    diverges(&d, "expert_weights_scale honoured");

    // The window and RoPE: no window, every layer rotating, the dead
    // sliding base, the sliding layers unscaled.
    let mut d = load_graph_fixture(MAION);
    d.config.sliding_window = None;
    diverges(&d, "no sliding window");
    let mut d = load_graph_fixture(MAION);
    d.config.rope_layers = RopeLayers::All;
    diverges(&d, "RoPE on the NoPE full layers");
    let mut d = load_graph_fixture(MAION);
    d.config.rope_theta_swa = Some(20.0);
    diverges(&d, "rope.freq_base_swa honoured");
    let mut d = load_graph_fixture(MAION);
    let full = d.config.rope_freqs.as_ref().expect("scaled").full.clone();
    d.config.rope_freqs = Some(RopeFreqs {
        full: full.clone(),
        swa: Some(vec![1.0; full.len()].into()),
    });
    diverges(&d, "the sliding layers unscaled");

    // The QK and sandwich norms.
    let mut d = load_graph_fixture(MAION);
    for layer in d.layers.iter_mut() {
        layer.attn.q_norm = None;
        layer.attn.k_norm = None;
    }
    diverges(&d, "attn_q_norm / attn_k_norm");
    let mut d = load_graph_fixture(MAION);
    for layer in d.layers.iter_mut() {
        layer.attn.post_attn_norm = None;
    }
    diverges(&d, "post_attention_norm");
    let mut d = load_graph_fixture(MAION);
    for layer in d.layers.iter_mut() {
        layer.attn.post_ffn_norm = None;
    }
    diverges(&d, "post_ffw_norm");
}

/// `maion-coder.cpp:7` reads `moe_latent_size` with `get_key`, so
/// libllama refuses a file without it; so does frink, by name.
#[test]
fn a_file_without_the_latent_size_is_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(MAION_NO_LATENT_SIZE))
        .expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(
        msg.contains("`maion-coder.moe_latent_size` is absent"),
        "{msg}"
    );
    assert!(msg.contains("maion-coder.cpp:7"), "{msg}");
}

/// `maion-coder.cpp:15-18` throws unless the window array has one entry
/// per layer.
#[test]
fn a_short_window_array_is_refused_by_name() {
    let file =
        frink_gguf::GgufFile::open(graph_fixture_path(MAION_SHORT_PATTERN)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("has 3 entries for 4 layers"), "{msg}");
    assert!(msg.contains("maion-coder.cpp:16-18"), "{msg}");
}
