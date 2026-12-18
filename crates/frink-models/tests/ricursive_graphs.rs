//! Ricursive (Ripple), checked against llama.cpp itself
//! (`src/models/ricursive.cpp` at `752103e9`,
//! `crate::models::ricursive` for the facts).
//!
//! One piece no other graph had, the VALUE RESIDUAL
//! (`:87,103-105,121-122,148-155`, `frink_models::value_residual`):
//! every layer's V is projected from `x0 + (attn_norm(h) - x0) *
//! sigmoid(lambda)`, `x0` the scaled token embeddings. The rows around
//! it are drawn so each binds and so the forms it could be confused
//! with answer differently (`each_piece_is_visible_in_the_logits`):
//!
//! - a lambda per layer, `[-1.3, 0.6, 2.1, -0.4, 1.1]`: neither input
//!   alone, so dropping the mix, flipping its sign or fixing it at one
//!   half each move the logits;
//! - `embedding_scale` 2.5 (`:5`), which `x0` carries too;
//! - `swiglu_clamp` `[0, 0.6, 1.5, 0, 0.8]` (`:7-12,207-209`), the gate
//!   clamped before the SiLU where above zero;
//! - a window of 3 with the pattern array `[T, F, T, T, F]` (not the
//!   default `i % 5 == 4`) and the matching `rope_pattern`, RoPE on the
//!   sliding layers only at their own base, 500 (`:19-52`);
//! - a per-element sigmoid gate (`:86,99-102,184-190`), per-head QK
//!   norms and sandwich norms.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/ricursive.txt`, run by
//! `tests/decode_step_graphs.rs` on every host body.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `ricursive` | every piece above |
//! | `ricursive_plain` | no gate, no lambda, no clamp, no pattern arrays (the default period 5), no SWA base, no embedding scale, no `output.weight` |
//! | `ricursive_mixedvres` | a lambda on layer 0 only (`:103-105` throw): refused by both |
//! | `ricursive_ropemismatch` | a `rope_pattern` rotating a full layer (`:42-47` throw): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_ricursive_fixture.py \
//!     crates/frink-models/tests/fixtures/ricursive_tiny.gguf \
//!     [--plain | --mixed-vres | --rope-mismatch]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/ricursive_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::attn_gate::{GateAct, GateWidth};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::{FfnActivation, RopeLayout};
use frink_models::{Decoder, ModelConfig};
use frink_moe::GluAct;

const RICURSIVE: &str = "ricursive";
const RICURSIVE_PLAIN: &str = "ricursive_plain";
const RICURSIVE_MIXED_VRES: &str = "ricursive_mixedvres";
const RICURSIVE_ROPE_MISMATCH: &str = "ricursive_ropemismatch";

/// The fixture's rows (`scripts/make_ricursive_fixture.py`).
const IS_SWA: [bool; 5] = [true, false, true, true, false];
const LAMBDAS: [f32; 5] = [-1.3, 0.6, 2.1, -0.4, 1.1];
const CLAMPS: [f32; 5] = [0.0, 0.6, 1.5, 0.0, 0.8];

const RICURSIVE_GOLDEN: [f32; 48] = [
    -1.6336128,
    -2.4463263,
    -1.8680722,
    2.2901666,
    2.2476964,
    1.8745587,
    0.656662,
    -0.610023,
    -1.7429367,
    -0.38967213,
    1.7418051,
    -0.6986265,
    -0.011674523,
    -1.77613,
    -0.8080348,
    -0.33628854,
    -2.1306176,
    -1.4474623,
    -0.38747203,
    1.515827,
    -3.5030138,
    -0.9728461,
    0.87119865,
    -1.9859619,
    -0.24093735,
    1.0113797,
    1.0348186,
    0.06129451,
    -0.3626021,
    -0.84890944,
    -1.2643707,
    -0.70589125,
    2.3206322,
    -2.1463587,
    -2.6148598,
    -0.2937379,
    -0.6501429,
    0.2722245,
    -3.6369624,
    1.717943,
    -2.5085294,
    -2.0447612,
    -0.0831936,
    0.042233646,
    1.7131118,
    -1.2147664,
    0.6663997,
    -0.91313195,
];

const RICURSIVE_PLAIN_GOLDEN: [f32; 48] = [
    -5.022349,
    -3.3664217,
    -0.6138859,
    -4.194116,
    0.29050553,
    2.8054621,
    -3.1136692,
    -0.8966713,
    -0.3267802,
    -0.24732918,
    -1.1658173,
    -2.1338491,
    -0.509634,
    -4.0006347,
    -1.539858,
    2.5050085,
    4.2387156,
    -2.2676523,
    1.0518289,
    5.5357914,
    -3.644102,
    -0.41229677,
    -1.082178,
    -3.2016952,
    -0.48052442,
    0.6459245,
    -1.5247681,
    0.05375886,
    -2.1536012,
    -0.63865066,
    1.6352013,
    -2.5912127,
    -1.7115571,
    2.0894768,
    -1.9192572,
    5.1677094,
    0.09241691,
    -3.4703293,
    -0.30621696,
    2.7016888,
    3.7652903,
    -1.9974843,
    -1.5630604,
    -1.2905531,
    0.55874777,
    0.8821049,
    1.5196235,
    0.04980409,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn ricursive_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(RICURSIVE, &RICURSIVE_GOLDEN);
}

/// None of the optional pieces: the default period, no mix, no gate, no
/// clamp, the embedding standing in for the absent `output.weight`.
#[test]
fn the_plain_file_matches_llama_cpp() {
    assert_all_three_paths_match(RICURSIVE_PLAIN, &RICURSIVE_PLAIN_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (RICURSIVE, &RICURSIVE_GOLDEN),
        (RICURSIVE_PLAIN, &RICURSIVE_PLAIN_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built from each file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("ricursive"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(RICURSIVE);
    let c = &d.config;
    assert_eq!(c.n_layers, 5);
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead, "ricursive.cpp:83-84");
    assert_eq!(c.sliding_window, Some(3), "ricursive.cpp:19");
    assert_eq!(c.embedding_scale, Some(2.5), "ricursive.cpp:5");
    for (il, layer) in d.layers.iter().enumerate() {
        assert_eq!(c.layer_sliding_window(il).is_some(), IS_SWA[il], "blk.{il}");
        assert_eq!(
            c.layer_rotates(il),
            IS_SWA[il],
            "blk.{il}: ricursive.cpp:40-47"
        );
        if IS_SWA[il] {
            assert_eq!(
                c.layer_rope_theta(il),
                Some(500.0),
                "blk.{il}: ricursive.cpp:52"
            );
        }
        assert_eq!(layer.attn.value_residual, Some(LAMBDAS[il]), "blk.{il}");
        let gate = layer.attn.output_gate.as_ref().expect("every layer gated");
        assert_eq!(
            (gate.act, gate.width),
            (GateAct::Sigmoid, GateWidth::PerElement)
        );
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        assert!(layer.attn.post_attn_norm.is_some() && layer.attn.post_ffn_norm.is_some());
        let want = if CLAMPS[il] > 0.0 {
            GluAct::SwigluClamped {
                limit: CLAMPS[il],
                form: frink_moe::ClampForm::BeforeSilu,
            }
        } else {
            GluAct::Swiglu
        };
        assert_eq!(
            c.layer_ffn_acts(il).dense,
            want,
            "blk.{il}: ricursive.cpp:207-209"
        );
    }

    let d = load_graph_fixture(RICURSIVE_PLAIN);
    let c = &d.config;
    assert_eq!(c.embedding_scale, None);
    assert_eq!(c.ffn_activation, FfnActivation::Swiglu);
    for (il, layer) in d.layers.iter().enumerate() {
        // `:31-33`: full iff `il % 5 == 4`.
        assert_eq!(c.layer_sliding_window(il).is_some(), il != 4, "blk.{il}");
        assert_eq!(c.layer_rotates(il), il != 4, "blk.{il}");
        assert!(layer.attn.value_residual.is_none() && layer.attn.output_gate.is_none());
    }
}

/// Each piece moves the logits on its own, so a loader or a body that
/// dropped any of them is caught by the golden rather than agreeing with
/// it by accident.
#[test]
fn each_piece_is_visible_in_the_logits() {
    let base = load_graph_fixture(RICURSIVE);
    assert_decoder_matches_on_all_three_paths(&base, &RICURSIVE_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &RICURSIVE_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    let with_lambdas = |f: &dyn Fn(f32) -> Option<f32>| {
        let mut d = load_graph_fixture(RICURSIVE);
        for layer in d.layers.iter_mut() {
            layer.attn.value_residual = layer.attn.value_residual.and_then(f);
        }
        d
    };

    // The value residual: dropped, sign-flipped, fixed at one half, and
    // all the way to the embedding.
    diverges(&with_lambdas(&|_| None), "no value residual");
    diverges(&with_lambdas(&|l| Some(-l)), "sigmoid(-lambda)");
    diverges(&with_lambdas(&|_| Some(0.0)), "the mix fixed at one half");
    diverges(
        &with_lambdas(&|_| Some(-40.0)),
        "V from the embedding alone",
    );

    // The embedding scale, which reaches V through `x0` as well.
    let mut d = load_graph_fixture(RICURSIVE);
    d.config.embedding_scale = None;
    diverges(&d, "embedding_scale unread");

    // The clamp, the gate, and RoPE on every layer.
    let mut d = load_graph_fixture(RICURSIVE);
    d.config.ffn_activation = FfnActivation::Swiglu;
    diverges(&d, "swiglu_clamp unread");
    let mut d = load_graph_fixture(RICURSIVE);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate = None;
    }
    diverges(&d, "no attention gate");
    let mut d = load_graph_fixture(RICURSIVE);
    d.config.rope_layers = frink_models::rope_layers::RopeLayers::All;
    diverges(&d, "RoPE on the full layers too");
}

/// `ricursive.cpp:103-105` throws unless the lambda is in every layer or
/// in none.
#[test]
fn a_lambda_on_some_layers_only_is_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(RICURSIVE_MIXED_VRES))
        .expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(
        msg.contains("`attn_vres_lambda.weight` is in layer 0 and not in layer 1"),
        "{msg}"
    );
}

/// `ricursive.cpp:42-47` throws unless `rope_pattern` rotates exactly the
/// sliding layers.
#[test]
fn a_rope_pattern_that_rotates_a_full_layer_is_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(RICURSIVE_ROPE_MISMATCH))
        .expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(
        msg.contains("rotates layer 1, which does not slide"),
        "{msg}"
    );
}
