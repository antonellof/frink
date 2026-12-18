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
    -0.7861926,
    -0.5448446,
    -2.6992018,
    1.0685754,
    -1.9444686,
    1.1015558,
    0.97049826,
    0.38894996,
    1.1064116,
    0.92791605,
    -2.1585455,
    -1.9803119,
    1.7574489,
    0.46646643,
    -2.4438474,
    -2.5280795,
    0.4930815,
    1.5660288,
    -1.9131753,
    0.57868636,
    -0.31970608,
    1.7299153,
    0.30805242,
    -1.1713555,
    0.4952762,
    -0.67968166,
    -2.1284235,
    -0.46125567,
    0.9654656,
    -0.4056611,
    -0.41151875,
    1.3341846,
    -0.059875846,
    1.4293141,
    1.5887748,
    -0.7508116,
    -0.5001615,
    -1.1791382,
    -0.694497,
    1.291735,
    0.020940542,
    4.4483643,
    1.1520637,
    1.9415762,
    -0.25492424,
    0.5593389,
    2.0671408,
    0.6262327,
];

const CLOVER_ARRAY_GOLDEN: [f32; 48] = [
    -2.0730708,
    1.4942464,
    1.2031195,
    -0.58317745,
    0.60537916,
    0.7948688,
    -1.1110592,
    1.1218352,
    -0.39871585,
    -1.1412553,
    -1.3979435,
    -0.42476735,
    0.17727114,
    2.9303293,
    -0.76955867,
    3.5081887,
    1.3087562,
    -1.3532321,
    -1.4054193,
    0.91437745,
    -1.5436928,
    0.10058311,
    2.338735,
    0.928484,
    1.8155434,
    2.4449482,
    -2.422456,
    1.1716726,
    -0.2676025,
    0.37323806,
    -0.085096374,
    -1.0510726,
    -1.374116,
    0.88337183,
    0.20844698,
    -0.6190398,
    -3.3541954,
    -2.6595116,
    -1.0188851,
    -1.7908014,
    1.163492,
    1.2229025,
    -2.4346025,
    1.17357,
    1.2826576,
    0.04902646,
    -2.2205825,
    -0.73226,
];

const CLOVER_NOSHARED_GOLDEN: [f32; 48] = [
    2.605469,
    -2.6405156,
    -1.7873595,
    -2.4725933,
    -3.0215137,
    0.04511714,
    -2.661939,
    -0.81161094,
    -1.2619319,
    0.35290426,
    -0.30727556,
    -0.9609115,
    1.8113378,
    -1.4652909,
    -1.7826197,
    0.6406359,
    0.894891,
    -2.5947423,
    2.2090218,
    -1.0382665,
    -2.4713876,
    -3.2391555,
    2.3019729,
    -0.1418395,
    -1.0142424,
    -3.161137,
    2.1472492,
    0.80498886,
    -0.14246362,
    -3.3640938,
    -2.5985966,
    -1.4555113,
    -1.3515807,
    -1.6749115,
    1.5294023,
    0.47598836,
    0.58681166,
    -0.05344215,
    0.7513268,
    1.4698946,
    -1.8311653,
    1.5661975,
    -0.7392773,
    1.3112494,
    1.0365098,
    0.99837756,
    0.36823934,
    -0.35562462,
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
