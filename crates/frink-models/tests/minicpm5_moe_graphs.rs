//! MiniCPM5 MoE, checked against llama.cpp itself
//! (`src/models/minicpm5-moe.cpp` at `752103e9`,
//! `crate::models::minicpm5_moe` for the facts).
//!
//! Triaged ONE MATCH ARM: every piece is a row on a served seam, and
//! the fixture draws each so it moves the logits
//! (`each_row_is_visible_in_the_logits` measures it):
//!
//! - the per-element sigmoid gate on the attention output from its own
//!   `attn_gate` tensor (`:50,119,133-140`, `frink_models::attn_gate`),
//!   drawn wide so the sigmoid leaves its 0.5 plateau;
//! - a leading dense layer (`:9,55,72-77`), then routed layers with
//!   `exp_probs_b` (`:58`) and one shared expert (`:65-71,174-186`);
//! - sigmoid routing from NO `expert_gating_func` key (`:14-18`, as the
//!   converter writes none), `expert_weights_scale` 2.5 and
//!   `expert_weights_norm` true, both REQUIRED (`:12-13`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/minicpm5_moe.txt`, run
//! by `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `minicpm5_moe` | every row above |
//! | `minicpm5_moe_softmax` | softmax gating, `expert_weights_norm` false, scale 1, no `output.weight` |
//! | `minicpm5_moe_noprobsb` | no `blk.1.exp_probs_b.bias` (`:58`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_minicpm5_moe_fixture.py \
//!     crates/frink-models/tests/fixtures/minicpm5_moe_tiny.gguf \
//!     [--softmax | --no-probs-b]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/minicpm5_moe_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::attn_gate::{GateAct, GateWidth};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const MINICPM5: &str = "minicpm5_moe";
const MINICPM5_SOFTMAX: &str = "minicpm5_moe_softmax";
const MINICPM5_NO_PROBS_B: &str = "minicpm5_moe_noprobsb";

const MINICPM5_GOLDEN: [f32; 48] = [
    -0.25413367,
    1.7620064,
    1.500055,
    0.060816765,
    2.3897095,
    1.0689527,
    0.24106571,
    1.3214571,
    1.3976893,
    -0.070045635,
    0.36688727,
    1.6297764,
    -0.95423996,
    -1.5123328,
    -0.93420905,
    -0.43272835,
    0.21864647,
    -1.3935635,
    0.5293548,
    -1.9514177,
    -1.4675788,
    0.7525081,
    2.8386443,
    0.58005446,
    0.57893395,
    -1.031911,
    1.6071444,
    0.96586823,
    -2.3994904,
    0.38909507,
    -0.8333599,
    1.5210577,
    -0.8485557,
    -0.5250119,
    0.10469568,
    0.14055559,
    0.39906687,
    1.4142382,
    1.7054441,
    0.7896079,
    1.115536,
    -1.2483513,
    0.25829,
    -0.47727528,
    0.88069373,
    -1.3887417,
    2.3950133,
    0.17722702,
];

const MINICPM5_SOFTMAX_GOLDEN: [f32; 48] = [
    4.9201508,
    3.3346677,
    -3.869032,
    -2.4882326,
    -3.688383,
    6.9406066,
    0.5410936,
    4.2982063,
    2.429544,
    2.5519786,
    3.3446193,
    0.28090096,
    3.4407506,
    -0.6257181,
    2.4378273,
    -0.40694213,
    1.7123137,
    2.4265754,
    -9.071994,
    -6.6654882,
    -0.93063164,
    -6.2792325,
    -5.3822465,
    -0.3182037,
    -9.335211,
    -9.792875,
    -2.3396556,
    0.7309005,
    -1.5835973,
    -2.5379186,
    0.13890278,
    -1.255906,
    -9.148282,
    0.49656487,
    3.9591517,
    -5.638908,
    -1.466876,
    -1.3423761,
    -4.41135,
    -3.5697303,
    7.622771,
    4.5706625,
    -1.3110752,
    -4.1104174,
    6.125672,
    -6.2990236,
    0.87812066,
    7.4235725,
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
fn minicpm5_moe_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(MINICPM5, &MINICPM5_GOLDEN);
}

/// Softmax gating with the weights not renormalised and no scale, and
/// the embedding standing in for the absent `output.weight` (`:30-34`).
#[test]
fn softmax_routing_matches_llama_cpp() {
    assert_all_three_paths_match(MINICPM5_SOFTMAX, &MINICPM5_SOFTMAX_GOLDEN);
    let d = load_graph_fixture(MINICPM5_SOFTMAX);
    assert_eq!(d.config.moe.gating, GatingFunction::Softmax);
    assert!(!d.config.moe.norm_topk_prob);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (MINICPM5, &MINICPM5_GOLDEN),
        (MINICPM5_SOFTMAX, &MINICPM5_SOFTMAX_GOLDEN),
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
        resolve_architecture("minicpm5_moe"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(MINICPM5);
    let c = &d.config;
    assert_eq!(c.n_layers, 4);
    assert_eq!(c.n_dense_leading_layers, 1, "minicpm5-moe.cpp:9");
    assert_eq!(
        c.moe.gating,
        GatingFunction::Sigmoid,
        "minicpm5-moe.cpp:14-18"
    );
    assert!(c.moe.norm_topk_prob, "minicpm5-moe.cpp:13");
    assert_eq!(c.moe.expert_weights_scale, 2.5, "minicpm5-moe.cpp:12");
    for (il, layer) in d.layers.iter().enumerate() {
        let routed = il >= 1;
        assert_eq!(c.layer_is_dense(il), !routed, "blk.{il}");
        let gate = layer.attn.output_gate.as_ref().expect("every layer gated");
        assert_eq!(gate.act, GateAct::Sigmoid, "blk.{il}");
        assert_eq!(gate.width, GateWidth::PerElement, "blk.{il}");
        assert!(layer.attn.q_norm.is_none() && layer.attn.k_norm.is_none());
        if routed {
            assert_eq!(layer.moe.n_experts(), 6, "blk.{il}");
            assert!(layer.moe.exp_probs_bias.is_some(), "blk.{il}");
            assert_eq!(layer.moe.shared_experts.len(), 1, "blk.{il}");
        }
    }
}

/// Each row moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_row_is_visible_in_the_logits() {
    let base = load_graph_fixture(MINICPM5);
    assert_decoder_matches_on_all_three_paths(&base, &MINICPM5_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &MINICPM5_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The gate: dropped, and the other activation.
    let mut d = load_graph_fixture(MINICPM5);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate = None;
    }
    diverges(&d, "no attention gate");
    let mut d = load_graph_fixture(MINICPM5);
    for layer in d.layers.iter_mut() {
        if let Some(g) = layer.attn.output_gate.as_mut() {
            g.act = GateAct::Softplus;
        }
    }
    diverges(&d, "a softplus gate");

    // Routing: each key on its other side.
    let mut d = load_graph_fixture(MINICPM5);
    d.config.moe.gating = GatingFunction::Softmax;
    diverges(&d, "softmax gating");
    let mut d = load_graph_fixture(MINICPM5);
    d.config.moe.norm_topk_prob = false;
    diverges(&d, "expert_weights_norm false");
    let mut d = load_graph_fixture(MINICPM5);
    d.config.moe.expert_weights_scale = 1.0;
    diverges(&d, "expert_weights_scale unread");
    let mut d = load_graph_fixture(MINICPM5);
    for layer in d.layers.iter_mut() {
        layer.moe.exp_probs_bias = None;
    }
    diverges(&d, "exp_probs_b dropped");
    let mut d = load_graph_fixture(MINICPM5);
    for layer in d.layers.iter_mut() {
        layer.moe.shared_experts.clear();
    }
    diverges(&d, "the shared expert dropped");
}

/// `minicpm5-moe.cpp:58` creates `exp_probs_b` with flag 0 on a routed
/// layer; a file without it is refused by name before anything loads.
#[test]
fn a_routed_layer_without_exp_probs_b_is_refused_by_name() {
    let file =
        frink_gguf::GgufFile::open(graph_fixture_path(MINICPM5_NO_PROBS_B)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("`blk.1.exp_probs_b.bias` is absent"), "{msg}");
    assert!(msg.contains("minicpm5-moe.cpp:58"), "{msg}");
}
