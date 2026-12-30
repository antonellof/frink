//! HY V3, checked against llama.cpp itself (`src/models/hy-v3.cpp` at
//! `447c7e64`, `crate::models::hy_v3` for the facts).
//!
//! Every piece is a row on a served seam, and the fixture draws each so
//! it moves the logits (`each_row_is_visible_in_the_logits` measures it):
//!
//! - which layers are dense is read off the FILE, a layer without
//!   `ffn_gate_inp` (`:63,157`). Layers 0 and 2 are, so no leading prefix
//!   gives the model;
//! - `blk.N.exp_probs_b` has no `.bias` suffix (`:59`);
//! - a shared expert of its own width (`:6,43`), sigmoid routing from no
//!   `expert_gating_func` key (`:12-14`), scale 2.5, weights renormalised;
//! - per-head Q and K norms before NEOX RoPE (`:52-53,133-137`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/hy_v3.txt`, run by
//! `tests/decode_step_graphs.rs` on the CPU and on Metal.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `hy_v3` | every row above |
//! | `hy_v3_mtp` | the same trunk and one NextN block, which the graph does not run: the same golden |
//! | `hy_v3_softmax` | softmax gating, weights not renormalised, scale 1, no `output.weight`, and a `leading_dense_block_count` of 3 nothing reads |
//! | `hy_v3_suffixed_bias` | `blk.1.exp_probs_b.bias`, which the graph never creates: refused by both |
//! | `hy_v3_noqnorm` | no `blk.1.attn_q_norm.weight` (`:52`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_hy_v3_fixture.py \
//!     crates/frink-models/tests/fixtures/hy_v3_tiny.gguf \
//!     [--mtp | --softmax | --suffixed-bias | --no-q-norm]
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    load_graph_fixture, try_load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::Decoder;
use frink_moe::GatingFunction;

const HY_V3: &str = "hy_v3";
const HY_V3_MTP: &str = "hy_v3_mtp";
const HY_V3_SOFTMAX: &str = "hy_v3_softmax";

const HY_V3_GOLDEN: [f32; 48] = [
    -0.9121441,
    0.41725576,
    1.392258,
    -1.5274117,
    -0.27762407,
    -1.8128185,
    1.5254993,
    -0.47117153,
    -1.2936937,
    0.8178794,
    -0.68183404,
    -1.7909861,
    -1.0429013,
    2.4428663,
    -0.41180626,
    -1.6890851,
    -1.4499909,
    1.6639471,
    1.6314183,
    -2.5720997,
    1.5781338,
    -2.1898773,
    0.1012404,
    -0.013432622,
    -0.5243704,
    1.4176514,
    0.27493256,
    -1.5061752,
    -0.81157964,
    -0.34207737,
    1.6533982,
    -1.4138184,
    -0.33720666,
    -1.8134632,
    -0.20328686,
    0.131621,
    -0.3186363,
    -0.788705,
    0.6242899,
    -2.0563092,
    1.0981375,
    0.45143294,
    1.7018431,
    2.8049555,
    0.0149315,
    1.2176163,
    1.2196753,
    -0.8453339,
];

const HY_V3_SOFTMAX_GOLDEN: [f32; 48] = [
    3.3690271,
    -6.3647614,
    -2.7360387,
    -0.3880763,
    -6.7957654,
    -0.22809029,
    4.403555,
    1.0273024,
    1.0437939,
    -0.6530962,
    -5.829872,
    0.5062175,
    -3.6578012,
    -4.000557,
    2.9394445,
    12.872978,
    3.471801,
    -4.914013,
    -2.544094,
    0.94167715,
    1.5120603,
    -6.8821993,
    -2.0409117,
    -4.6919155,
    0.4047532,
    -0.18996954,
    8.867539,
    -2.3177762,
    1.7715676,
    2.276477,
    1.7495533,
    -7.7014523,
    -9.439848,
    -0.025843143,
    -6.266318,
    -4.1498976,
    4.7694063,
    -1.0699651,
    -4.6004405,
    -2.353211,
    7.463613,
    0.22463942,
    -3.9127097,
    6.64398,
    1.6753659,
    5.7739706,
    -4.6392093,
    -2.4682667,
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
fn hy_v3_matches_llama_cpp_on_all_three_paths() {
    let worst = worst_vs(&decode(&load_graph_fixture(HY_V3)), &HY_V3_GOLDEN);
    println!("hy_v3: max |delta| {worst:.3e}");
    assert_all_three_paths_match(HY_V3, &HY_V3_GOLDEN);
}

/// Softmax gating with the weights not renormalised and no scale, the
/// embedding standing in for the absent `output.weight` (`:33-36`), and a
/// `leading_dense_block_count` that says three layers are dense where the
/// file's routers say two, 0 and 2.
#[test]
fn softmax_routing_matches_llama_cpp() {
    assert_all_three_paths_match(HY_V3_SOFTMAX, &HY_V3_SOFTMAX_GOLDEN);
    let d = load_graph_fixture(HY_V3_SOFTMAX);
    assert_eq!(d.config.moe.gating, GatingFunction::Softmax);
    assert!(!d.config.moe.norm_topk_prob);
}

/// The NextN block past the trunk is not run (`hy-v3.cpp` loops over
/// `n_layer`, the trunk), so the file answers what the plain one does.
/// libllama's own logits for it are `HY_V3_GOLDEN` bit for bit.
#[test]
fn a_file_with_a_nextn_block_runs_its_trunk() {
    assert_all_three_paths_match(HY_V3_MTP, &HY_V3_GOLDEN);
    assert_eq!(load_graph_fixture(HY_V3_MTP).layers.len(), 4);
}

/// What the loader built from the file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("hy_v3"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(HY_V3);
    let c = &d.config;
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid, "hy-v3.cpp:12-14");
    assert!(c.moe.norm_topk_prob, "hy-v3.cpp:9");
    assert_eq!(c.moe.expert_weights_scale, 2.5, "hy-v3.cpp:8");
    assert_eq!(d.layers.len(), 4);
    for (il, layer) in d.layers.iter().enumerate() {
        let dense = il == 0 || il == 2;
        assert_eq!(layer.moe.exp_probs_bias.is_none(), dense, "blk.{il}");
        assert_eq!(layer.moe.shared_experts.len(), usize::from(!dense));
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        if !dense {
            assert_eq!(layer.moe.n_experts(), 6, "blk.{il}");
        }
    }
}

/// Each row moves the logits on its own, so a loader that dropped any of
/// them is caught by the golden rather than agreeing with it by accident.
#[test]
fn each_row_is_visible_in_the_logits() {
    let base = load_graph_fixture(HY_V3);
    assert_decoder_matches_on_all_three_paths(&base, &HY_V3_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |what: &str, change: &dyn Fn(&mut Decoder)| {
        let mut d = load_graph_fixture(HY_V3);
        change(&mut d);
        let worst = worst_vs(&decode(&d), &HY_V3_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    diverges("softmax gating", &|d| {
        d.config.moe.gating = GatingFunction::Softmax
    });
    diverges("expert_weights_norm false", &|d| {
        d.config.moe.norm_topk_prob = false
    });
    diverges("expert_weights_scale unread", &|d| {
        d.config.moe.expert_weights_scale = 1.0
    });
    diverges("exp_probs_b dropped", &|d| {
        d.layers
            .iter_mut()
            .for_each(|l| l.moe.exp_probs_bias = None)
    });
    diverges("the shared expert dropped", &|d| {
        d.layers
            .iter_mut()
            .for_each(|l| l.moe.shared_experts.clear())
    });
    diverges("the Q norm dropped", &|d| {
        d.layers.iter_mut().for_each(|l| l.attn.q_norm = None)
    });
    diverges("the K norm dropped", &|d| {
        d.layers.iter_mut().for_each(|l| l.attn.k_norm = None)
    });
}

/// Both files are refused by libllama too: the suffixed name leaves a
/// tensor over ("wrong number of tensors; expected 57, got 56"), and the
/// Q norm is created with flag 0.
#[test]
fn what_libllama_refuses_is_refused_by_name() {
    for (name, needles) in [
        (
            "hy_v3_suffixed_bias",
            &["blk.1.exp_probs_b.bias", "never reads"][..],
        ),
        ("hy_v3_noqnorm", &["blk.1.attn_q_norm.weight"][..]),
    ] {
        let msg = try_load_graph_fixture(name).err().expect(name).to_string();
        for needle in needles {
            assert!(msg.contains(needle), "{name}: {msg}");
        }
    }
}
