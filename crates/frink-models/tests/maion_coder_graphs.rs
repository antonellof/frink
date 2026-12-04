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
    -6.350197,
    -0.63680387,
    -5.852295,
    2.642693,
    0.4552815,
    1.2854471,
    -5.9558372,
    0.21298087,
    1.084279,
    1.9163281,
    2.0660043,
    2.5605206,
    4.7430725,
    6.6715055,
    7.4519997,
    1.27557,
    -0.43974888,
    3.498592,
    2.4200673,
    -2.3511224,
    9.250754,
    -1.8949673,
    3.758707,
    1.3878518,
    -3.9738464,
    1.6401985,
    0.5008403,
    1.6176896,
    -4.2339773,
    -0.08545613,
    3.2187214,
    -0.19191986,
    -4.170079,
    0.54265827,
    -0.65358955,
    -4.5472245,
    -3.2388506,
    -2.604885,
    1.92352,
    -3.992402,
    -1.7976513,
    6.846561,
    -4.945918,
    -3.245909,
    -3.4829102,
    -2.937767,
    4.93935,
    -1.3113096,
];

const MAION_STEP1_GOLDEN: [f32; 48] = [
    0.36195827,
    2.3591228,
    0.9139129,
    3.9949262,
    1.3201602,
    -4.0148273,
    11.829367,
    1.4157698,
    -4.670716,
    -0.81160414,
    -2.230404,
    -4.975632,
    -3.8026295,
    3.61763,
    3.5831437,
    -1.0261574,
    -4.3281593,
    -2.6589713,
    0.43006498,
    1.7063673,
    -1.9277747,
    -9.914352,
    -5.050496,
    -2.287695,
    -4.4612594,
    6.419241,
    1.5991359,
    -0.9471327,
    -6.252778,
    6.1031017,
    0.08604467,
    4.631903,
    2.537249,
    5.696831,
    -2.3661923,
    0.73143196,
    6.086891,
    1.8420744,
    3.8728743,
    3.8208494,
    -0.17333072,
    -0.8840952,
    2.5153046,
    -3.890131,
    -2.5903144,
    1.7031898,
    5.475642,
    -1.9413633,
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
