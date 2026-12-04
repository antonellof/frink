//! K2 Horizon, checked against llama.cpp itself
//! (`src/models/k2-horizon.cpp` at `ee467158`,
//! `crate::models::k2_horizon` for the facts).
//!
//! Three pieces no other graph had, each a parameter of a shared seam,
//! and the rows around them, each drawn so it moves the logits and so
//! the forms it could be confused with answer differently
//! (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - the grouped RMS norm (`:5-8,121-134`, `frink_models::norm`): every
//!   site, the final one too, in 4 slices of the 32-wide row, the
//!   embedding drawn at a different magnitude per slice so the whole-row
//!   norm answers differently;
//! - the base-2 softplus gate (`:85,270-290`, `frink_models::attn_gate`):
//!   on layers 0, 1 and 3, absent on layer 2 (optional);
//! - the value experts (`:25-33,76-81,136-207`,
//!   `frink_models::value_experts`): 4 experts, 2 used, with a router
//!   bias, on the three routed layers; layer 0 is dense and projects V
//!   through `attn_v`;
//! - per-head distinct QK norms (`:73-74,255-260`), a leading dense
//!   layer, a shared expert and `exp_probs_b`;
//! - sigmoid routing from NO `expert_gating_func` key (`:19-21`),
//!   `expert_weights_norm` false and `expert_weights_scale` 2.5, read by
//!   the FFN and the value routers alike.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/k2_horizon.txt`, run
//! by `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `k2_horizon` | every key above |
//! | `k2_horizon_softmax` | softmax gating, `expert_weights_norm` true, no scale, no `output.weight` |
//! | `k2_horizon_groups3` | 3 norm groups over 32 channels (`:123` asserts they divide): refused by both |
//! | `k2_horizon_novexps` | no `blk.1.attn_v_exps` (`:79`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_k2_horizon_fixture.py \
//!     crates/frink-models/tests/fixtures/k2_horizon_tiny.gguf \
//!     [--softmax | --groups 3 | --no-v-exps]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/k2_horizon_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::attn_gate::GateAct;
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::RopeLayout;
use frink_models::norm::{NormFunction, NormOp};
use frink_models::value_experts::ValueExpertCounts;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const K2: &str = "k2_horizon";
const K2_SOFTMAX: &str = "k2_horizon_softmax";
const K2_GROUPS3: &str = "k2_horizon_groups3";
const K2_NO_V_EXPS: &str = "k2_horizon_novexps";

const K2_GOLDEN: [f32; 48] = [
    2.070852,
    -2.4391613,
    -0.38423046,
    -0.5468029,
    -5.567698,
    3.3246346,
    -0.45394218,
    -0.92489195,
    -0.44716078,
    -1.15591,
    1.9729722,
    1.6369929,
    0.0670743,
    -1.7990261,
    -3.7556632,
    -0.2834333,
    -0.22098255,
    2.0696273,
    2.9517422,
    0.22096533,
    -2.2557893,
    1.2027212,
    0.5911683,
    1.0530496,
    1.2154243,
    -1.1969752,
    -0.47629207,
    -1.0013422,
    0.57758355,
    -2.619231,
    0.81836414,
    0.44328755,
    -4.572136,
    1.0483482,
    -0.9270779,
    -0.96200794,
    -0.16035509,
    -1.9695941,
    -1.6787032,
    0.41298938,
    1.8359125,
    2.1707282,
    1.4064867,
    -1.7039157,
    0.57395744,
    2.0824862,
    -1.5339775,
    -2.265739,
];

const K2_SOFTMAX_GOLDEN: [f32; 48] = [
    -9.198009,
    14.417982,
    -1.4196374,
    -6.369255,
    -5.2014303,
    6.5254602,
    -2.727589,
    0.028949678,
    -7.8498783,
    -1.906934,
    2.2928452,
    5.152914,
    -11.074621,
    1.9766898,
    -7.0653944,
    1.0988935,
    3.3200765,
    9.761451,
    6.5052238,
    7.07247,
    13.7775135,
    2.2653275,
    14.460094,
    7.6232824,
    -8.242033,
    -2.8724663,
    -3.3997617,
    -1.5847106,
    6.4609513,
    -5.967401,
    -11.366308,
    14.696023,
    -13.977901,
    -1.7623696,
    1.4497013,
    3.366339,
    -14.311121,
    5.408838,
    -1.6686535,
    10.858767,
    9.232974,
    -1.0544616,
    1.204231,
    -4.3093634,
    -2.236456,
    -4.9802628,
    10.082928,
    0.10831773,
];

/// The fixture's gated layers (`scripts/make_k2_horizon_fixture.py`).
const GATED: [bool; 4] = [true, true, false, true];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

/// Every norm site of `d` as the whole-row RMSNorm with the same weight.
fn ungroup(d: &mut Decoder) {
    let plain = |n: &mut NormOp| {
        if let NormOp::RmsGrouped { weight, .. } = n {
            *n = NormOp::Rms(weight.clone());
        }
    };
    for layer in d.layers.iter_mut() {
        plain(&mut layer.attn.norm_weight);
        plain(&mut layer.moe.norm_weight);
    }
    plain(&mut d.final_norm);
}

#[test]
fn k2_horizon_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(K2, &K2_GOLDEN);
}

/// Softmax gating with the weights renormalised and no scale, and the
/// embedding standing in for the absent `output.weight` (`:56-59`).
#[test]
fn softmax_routing_matches_llama_cpp() {
    assert_all_three_paths_match(K2_SOFTMAX, &K2_SOFTMAX_GOLDEN);
    let d = load_graph_fixture(K2_SOFTMAX);
    assert_eq!(d.config.moe.gating, GatingFunction::Softmax);
    assert!(d.config.moe.norm_topk_prob);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [(K2, &K2_GOLDEN), (K2_SOFTMAX, &K2_SOFTMAX_GOLDEN)] {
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
        resolve_architecture("k2-horizon"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(K2);
    let c = &d.config;
    assert_eq!(c.n_layers, 4);
    assert_eq!(
        c.qk_norm_style,
        QkNormStyle::PerHeadDistinct,
        "k2-horizon.cpp:73-74"
    );
    assert_eq!(
        c.norm_function,
        NormFunction::RmsGrouped(4),
        "k2-horizon.cpp:5"
    );
    assert!(
        matches!(d.final_norm, NormOp::RmsGrouped { groups: 4, .. }),
        "k2-horizon.cpp:346"
    );
    assert_eq!(c.n_dense_leading_layers, 1, "k2-horizon.cpp:12");
    assert_eq!(
        c.moe.gating,
        GatingFunction::Sigmoid,
        "k2-horizon.cpp:19-21"
    );
    assert!(!c.moe.norm_topk_prob, "k2-horizon.cpp:17");
    assert_eq!(c.moe.expert_weights_scale, 2.5, "k2-horizon.cpp:16");
    assert_eq!(
        c.value_experts,
        Some(ValueExpertCounts { count: 4, used: 2 }),
        "k2-horizon.cpp:25-26"
    );
    for (il, layer) in d.layers.iter().enumerate() {
        let routed = il >= 1;
        assert_eq!(c.layer_is_dense(il), !routed, "blk.{il}");
        assert!(
            matches!(layer.attn.norm_weight, NormOp::RmsGrouped { groups: 4, .. }),
            "blk.{il}: k2-horizon.cpp:239"
        );
        assert!(
            matches!(layer.moe.norm_weight, NormOp::RmsGrouped { groups: 4, .. }),
            "blk.{il}: k2-horizon.cpp:300"
        );
        match &layer.attn.value_experts {
            Some(bank) => {
                assert!(routed, "blk.{il}: a bank on a dense layer");
                assert_eq!((bank.experts.len(), bank.used, bank.width()), (4, 2, 16));
                assert!(bank.router_bias.is_some(), "blk.{il}: k2-horizon.cpp:78");
                assert_eq!(layer.attn.v_proj.rows(), 0, "blk.{il}: no attn_v");
            }
            None => {
                assert!(!routed, "blk.{il}: a routed layer without its bank");
                assert_eq!(layer.attn.v_proj.rows(), 16, "blk.{il}");
            }
        }
        match &layer.attn.output_gate {
            Some(g) => {
                assert!(GATED[il], "blk.{il}");
                assert_eq!(g.act, GateAct::Softplus2, "blk.{il}");
            }
            None => assert!(!GATED[il], "blk.{il}"),
        }
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        if routed {
            assert_eq!(layer.moe.n_experts(), 8, "blk.{il}");
            assert!(layer.moe.exp_probs_bias.is_some(), "blk.{il}");
            assert_eq!(layer.moe.shared_experts.len(), 1, "blk.{il}");
        }
    }
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(K2);
    assert_decoder_matches_on_all_three_paths(&base, &K2_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &K2_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The grouped norm: the whole row, and the wrong count.
    let mut d = load_graph_fixture(K2);
    ungroup(&mut d);
    diverges(&d, "the norms over the whole row");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        for n in [&mut layer.attn.norm_weight, &mut layer.moe.norm_weight] {
            if let NormOp::RmsGrouped { groups, .. } = n {
                *groups = 2;
            }
        }
    }
    diverges(&d, "two groups at the layer sites");
    let mut d = load_graph_fixture(K2);
    if let NormOp::RmsGrouped { weight, .. } = &d.final_norm {
        d.final_norm = NormOp::Rms(weight.clone());
    }
    diverges(&d, "the final norm over the whole row");

    // The gate: dropped, and the natural softplus.
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate = None;
    }
    diverges(&d, "no attention gate");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        if let Some(g) = layer.attn.output_gate.as_mut() {
            g.act = GateAct::Softplus;
        }
    }
    diverges(&d, "the natural-base softplus");

    // The value experts: the selection bias, one expert per token, the
    // experts in another order (so each token reads other rows).
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        if let Some(bank) = layer.attn.value_experts.as_mut() {
            bank.router_bias = None;
        }
    }
    diverges(&d, "the value router's bias dropped");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        if let Some(bank) = layer.attn.value_experts.as_mut() {
            bank.used = 1;
        }
    }
    diverges(&d, "one value expert per token");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        if let Some(bank) = layer.attn.value_experts.as_mut() {
            bank.experts.slices.reverse();
        }
    }
    diverges(&d, "the value experts reordered");

    // Routing, read by both routers: each key on its other side.
    let mut d = load_graph_fixture(K2);
    d.config.moe.gating = GatingFunction::Softmax;
    diverges(&d, "softmax gating");
    let mut d = load_graph_fixture(K2);
    d.config.moe.norm_topk_prob = true;
    diverges(&d, "expert_weights_norm true");
    let mut d = load_graph_fixture(K2);
    d.config.moe.expert_weights_scale = 1.0;
    diverges(&d, "expert_weights_scale unread");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        layer.moe.exp_probs_bias = None;
    }
    diverges(&d, "exp_probs_b dropped");
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        layer.moe.shared_experts.clear();
    }
    diverges(&d, "the shared expert dropped");

    // The QK norms: dropped, and normed over the whole row.
    let mut d = load_graph_fixture(K2);
    for layer in d.layers.iter_mut() {
        layer.attn.q_norm = None;
        layer.attn.k_norm = None;
    }
    diverges(&d, "attn_q_norm / attn_k_norm");
    let mut d = load_graph_fixture(K2);
    d.config.qk_norm_style = QkNormStyle::WholeVector;
    diverges(&d, "the QK norms over the whole row");
}

/// `k2-horizon.cpp:123` asserts the group count divides the row; a file
/// whose does not is refused by name before anything is built.
#[test]
fn a_group_count_that_does_not_divide_the_row_is_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(K2_GROUPS3)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(
        msg.contains("group_norm_groups 3 does not divide n_embd 32"),
        "{msg}"
    );
    assert!(msg.contains("k2-horizon.cpp:5-8,121-134"), "{msg}");
}

/// `k2-horizon.cpp:79` creates `attn_v_exps` with flag 0 on a routed
/// layer.
#[test]
fn a_routed_layer_without_its_value_experts_is_refused() {
    let path = graph_fixture_path(K2_NO_V_EXPS);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let config = ModelConfig::from_gguf(&file).expect("the keys are all there");
    let msg = match Decoder::from_gguf(&path, config) {
        Ok(_) => panic!("loaded a file libllama refuses"),
        Err(e) => e.to_string(),
    };
    assert!(msg.contains("blk.1.attn_v_exps.weight"), "{msg}");
}
