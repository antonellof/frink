//! Clover MoE, checked against llama.cpp itself
//! (`src/models/clover-moe.cpp` at `752103e9`,
//! `frink_models::models::clover_moe` for the facts).
//!
//! `qwen35moe`'s hybrid with three differences, each drawn so the
//! loader has to get it right for the logits to match:
//!
//! - a PER-LAYER expert width (`:9,70,103-104`): the fixture's
//!   `expert_feed_forward_length` is `[16, 24, 8, 16]` and each layer's
//!   experts are created at its own entry (`frink_models::expert_widths`);
//! - the recurrent layers from `full_attention_interval`, REQUIRED when
//!   there is no array (`:22-31`), or from `attention.recurrent_layers`;
//! - plain NEOX RoPE over a partial width, with no M-RoPE sections, and
//!   the shared expert optional (`:11-14,106-111`).
//!
//! The l2 norm's literal epsilon (`:369-370`) is a floor that binds on
//! no head of any fixture, so the logits cannot see it; the unit test in
//! `frink_models::gdn_l2_eps` holds the rule.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/clover_moe.txt`, run
//! by `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `clover_moe` | the interval (full attention on layer 3), a shared expert |
//! | `clover_moe_array` | `attention.recurrent_layers`: full attention on layers 1 and 3 |
//! | `clover_moe_noshared` | `expert_shared_count` 0 and no shared tensors |
//! | `clover_moe_nointerval` | neither layout key (`:23`): refused by both |
//! | `clover_moe_badwidth` | layer 2's experts wider than its entry: refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_clover_moe_fixture.py \
//!     crates/frink-models/tests/fixtures/clover_moe_tiny.gguf \
//!     [--array | --no-shared | --no-interval | --bad-width]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/clover_moe_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, graph_caches, graph_fixture_path, kl_vs_golden,
    load_graph_fixture, worst_vs, GRAPH_PROMPT,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::gdn_l2_eps::L2Eps;
use frink_models::layer_shapes::AttnShape;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const CLOVER: &str = "clover_moe";
const CLOVER_ARRAY: &str = "clover_moe_array";
const CLOVER_NOSHARED: &str = "clover_moe_noshared";
const CLOVER_NOINTERVAL: &str = "clover_moe_nointerval";
const CLOVER_BADWIDTH: &str = "clover_moe_badwidth";

/// The fixture's `expert_feed_forward_length` array.
const WIDTHS: [usize; 4] = [16, 24, 8, 16];

const CLOVER_GOLDEN: [f32; 48] = [
    -0.7861958,
    -0.5448388,
    -2.6992047,
    1.0685744,
    -1.9444666,
    1.1015562,
    0.9704959,
    0.38895896,
    1.1064061,
    0.9279145,
    -2.158543,
    -1.980309,
    1.7574482,
    0.4664666,
    -2.4438434,
    -2.5280852,
    0.4930804,
    1.5660295,
    -1.9131728,
    0.57868373,
    -0.31970358,
    1.7299178,
    0.30805036,
    -1.1713603,
    0.49527177,
    -0.67968583,
    -2.1284199,
    -0.4612586,
    0.96546656,
    -0.40566766,
    -0.4115219,
    1.3341905,
    -0.0598775,
    1.4293163,
    1.5887728,
    -0.7508168,
    -0.5001593,
    -1.1791433,
    -0.6944949,
    1.2917334,
    0.020942628,
    4.4483604,
    1.1520672,
    1.9415778,
    -0.25492525,
    0.5593391,
    2.0671399,
    0.62623286,
];

const CLOVER_ARRAY_GOLDEN: [f32; 48] = [
    -2.0730705,
    1.4942441,
    1.2031173,
    -0.5831772,
    0.60538095,
    0.79486895,
    -1.1110594,
    1.1218364,
    -0.39871383,
    -1.1412569,
    -1.3979459,
    -0.42477217,
    0.17727417,
    2.9303303,
    -0.76955914,
    3.5081913,
    1.3087614,
    -1.3532324,
    -1.4054232,
    0.91437733,
    -1.5436932,
    0.10058278,
    2.3387308,
    0.9284865,
    1.8155434,
    2.4449482,
    -2.4224553,
    1.1716707,
    -0.26760098,
    0.3732379,
    -0.085095346,
    -1.0510733,
    -1.3741157,
    0.8833718,
    0.20844752,
    -0.6190443,
    -3.354195,
    -2.6595092,
    -1.0188868,
    -1.7908022,
    1.1634889,
    1.222904,
    -2.4346032,
    1.1735694,
    1.282659,
    0.04902464,
    -2.2205844,
    -0.73225605,
];

const CLOVER_NOSHARED_GOLDEN: [f32; 48] = [
    2.6054633,
    -2.640504,
    -1.7873647,
    -2.4725955,
    -3.0215054,
    0.045119047,
    -2.6619353,
    -0.8116084,
    -1.2619313,
    0.35290748,
    -0.30728662,
    -0.9609151,
    1.8113225,
    -1.4652834,
    -1.7826235,
    0.6406318,
    0.894899,
    -2.5947404,
    2.209007,
    -1.0382733,
    -2.4713862,
    -3.2391443,
    2.3019812,
    -0.14183378,
    -1.0142326,
    -3.161134,
    2.1472497,
    0.8049809,
    -0.14247012,
    -3.3641033,
    -2.5985966,
    -1.4555069,
    -1.3515769,
    -1.6749041,
    1.5294003,
    0.47599164,
    0.58680665,
    -0.053449452,
    0.75132036,
    1.4699035,
    -1.8311741,
    1.5661919,
    -0.7392754,
    1.3112558,
    1.0365074,
    0.9983793,
    0.3682503,
    -0.35562807,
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
fn clover_moe_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(CLOVER, &CLOVER_GOLDEN);
}

/// The layout from `attention.recurrent_layers` (`:22`), a different
/// one from the interval's.
#[test]
fn the_recurrent_layers_array_matches_llama_cpp() {
    assert_all_three_paths_match(CLOVER_ARRAY, &CLOVER_ARRAY_GOLDEN);
    let d = load_graph_fixture(CLOVER_ARRAY);
    let recurrent: Vec<bool> = (0..4)
        .map(|il| d.config.layer_shape(il).attention == AttnShape::Gdn)
        .collect();
    assert_eq!(recurrent, [true, false, true, false]);
}

/// `expert_shared_count` 0: no shared expert and no shared gate
/// (`:106`).
#[test]
fn no_shared_expert_matches_llama_cpp() {
    assert_all_three_paths_match(CLOVER_NOSHARED, &CLOVER_NOSHARED_GOLDEN);
    let d = load_graph_fixture(CLOVER_NOSHARED);
    assert_eq!(d.config.moe.n_shared_experts, 0);
    for layer in &d.layers {
        assert!(layer.moe.shared_experts.is_empty());
        assert!(layer.moe.shared_expert_gate.is_none());
    }
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (CLOVER, &CLOVER_GOLDEN),
        (CLOVER_ARRAY, &CLOVER_ARRAY_GOLDEN),
        (CLOVER_NOSHARED, &CLOVER_NOSHARED_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built from the file: each layer's experts at its own
/// width, the widest as the model's, the layout from the interval, the
/// literal l2 epsilon, `qwen35moe`'s routing.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture(CLOVER),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(CLOVER);
    let c = &d.config;
    assert_eq!(c.n_layers, 4);
    assert_eq!(c.expert_ffn_per_layer.as_deref(), Some(&WIDTHS[..]));
    assert_eq!(c.moe.expert_ffn_dim, 24, "the widest layer's");
    assert_eq!(c.moe.gating, GatingFunction::Softmax, "clover-moe.cpp:400");
    assert!(c.moe.norm_topk_prob, "clover-moe.cpp:398");
    assert_eq!(c.moe.n_shared_experts, 1);
    assert_eq!(c.rope_dim, Some(4));
    for (il, layer) in d.layers.iter().enumerate() {
        let frink_models::decoder::ExpertBacking::Resident(experts) = &layer.moe.experts else {
            panic!("blk.{il}: resident experts");
        };
        assert_eq!(experts.len(), c.moe.n_experts);
        for (e, w) in experts.iter().enumerate() {
            assert_eq!(
                (w.gate.rows(), w.up.rows(), w.down.cols()),
                (WIDTHS[il], WIDTHS[il], WIDTHS[il]),
                "blk.{il} expert {e}"
            );
        }
        assert!(layer.moe.shared_expert_gate.is_some(), "blk.{il}");
        let recurrent = il != 3;
        assert_eq!(
            c.layer_shape(il).attention == AttnShape::Gdn,
            recurrent,
            "blk.{il}"
        );
        if recurrent {
            let g = layer.attn.ssm.as_ref().unwrap().gdn().expect("delta net");
            assert_eq!(g.h.l2_eps, L2Eps::Fixed1e6, "clover-moe.cpp:369-370");
        } else {
            assert!(layer.attn.q_gate_interleaved);
        }
    }
}

/// `clover-moe.cpp:22-24`: with no `attention.recurrent_layers` the
/// interval is REQUIRED, where `qwen35moe` defaults it to 4.
#[test]
fn a_file_with_no_layout_key_is_refused_by_name() {
    let file =
        frink_gguf::GgufFile::open(graph_fixture_path(CLOVER_NOINTERVAL)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("full_attention_interval"), "{msg}");
    assert!(msg.contains("clover-moe.cpp:22-24"), "{msg}");
}

/// `create_tensor` holds each layer's experts to its own entry; a file
/// whose tensors carry another width is refused, not run at the tensors'
/// width.
#[test]
fn an_expert_tensor_at_another_width_is_refused_by_name() {
    let Err(err) = common::try_load_graph_fixture(CLOVER_BADWIDTH) else {
        panic!("a layer's experts at another width loaded");
    };
    assert!(err.contains("blk.2.ffn_gate_exps.weight"), "{err}");
    assert!(err.contains("entry is 8"), "{err}");
}
