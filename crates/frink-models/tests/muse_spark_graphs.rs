//! Muse-Spark, checked against llama.cpp itself
//! (`src/models/muse-spark.cpp` at `ee467158`,
//! `crate::models::muse_spark` for the facts).
//!
//! Three pieces no other graph had, each a parameter of a shared seam,
//! and the rows around them, each drawn so it moves the logits and so
//! the forms it could be confused with answer differently
//! (`each_seam_is_visible_in_the_logits` measures it):
//!
//! - the per-channel residual (`:54-60,153-155,195-197`): the stream and
//!   the branch each multiplied by a layer vector, alpha and beta drawn
//!   apart (`frink_models::residual_form`);
//! - the norms in two new orders and one new place (`:129-133,145,
//!   191-192`, `frink_models::post_norm`): each attention head normed
//!   before the sigmoid gate, the V heads at different magnitudes so a
//!   whole-row norm answers differently; a weightless post-attention
//!   norm; `post_ffw_norm` multiplied in BEFORE the RMS, non-uniform so
//!   `build_norm`'s order answers differently;
//! - the norms on either side of the latent experts (`:70-71,165,184`,
//!   `frink_models::moe_latent`): `ffn_pre_exp_norm` on the experts'
//!   operand, and each expert's output multiplied by `ffn_post_exp_norm`
//!   and normed before its router weight;
//! - `post_norm_epsilon` 0.5 against an RMS epsilon of 0.1 (`:4-5`),
//!   with a small `ffn_latent_up`: the FFN branch is normed before the
//!   stream, so a uniform scale on the experts' weights
//!   (`expert_weights_norm` false, `expert_weights_scale` 2.5, both read)
//!   shows only through that epsilon;
//! - sigmoid routing with `exp_probs_b` (`:12,65`), every layer routed;
//! - the window ARRAY `[1, 0, 1, 0]` with RoPE on the sliding layers only
//!   (`:16-18`) at `rope.freq_base_swa` 20 against a model base of 50
//!   (`:7`), unscaled under the file's linear factor of 2;
//! - a weightless embedding RMS (`:88`), the per-element sigmoid gate
//!   (`:51,109,135-138`), QK norms, `logit_scale` 0.7 and a final softcap
//!   of 3 that binds (`:211-217`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `ee467158` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/muse_spark.txt`, run
//! by `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `muse_spark` | every key above |
//! | `muse_spark_softmax` | softmax gating, `expert_weights_norm` true, a scale of 1 |
//! | `muse_spark_nopostnormeps` | no `post_norm_epsilon` (`:5`, REQUIRED): libllama refuses it, so does frink |
//! | `muse_spark_nopreexpnorm` | no `blk.0.ffn_pre_exp_norm` (`:70`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_muse_spark_fixture.py \
//!     crates/frink-models/tests/fixtures/muse_spark_tiny.gguf \
//!     [--softmax | --no-post-norm-eps | --no-pre-exp-norm]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/muse_spark_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::{RopeFreqs, RopeLayout};
use frink_models::norm::NormOp;
use frink_models::post_norm::{BlockNorms, PostNormForm};
use frink_models::residual_form::ResidualForm;
use frink_models::rope_layers::RopeLayers;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const SPARK: &str = "muse_spark";
const SPARK_SOFTMAX: &str = "muse_spark_softmax";
const SPARK_NO_POST_NORM_EPS: &str = "muse_spark_nopostnormeps";
const SPARK_NO_PRE_EXP_NORM: &str = "muse_spark_nopreexpnorm";

const SPARK_GOLDEN: [f32; 48] = [
    1.5682786,
    -1.1894994,
    1.6681383,
    0.305452,
    0.3608343,
    0.20311168,
    -1.5533435,
    0.72638667,
    -2.2625818,
    -0.38761383,
    -1.7504854,
    0.41133535,
    -2.67062,
    -0.007493481,
    -1.6898854,
    -2.4221253,
    -1.7991943,
    -2.6032667,
    0.6335536,
    -1.436123,
    2.286271,
    0.07758519,
    -1.6017555,
    -1.7599828,
    2.8125222,
    -2.6559675,
    -2.6549206,
    -1.672809,
    2.4773357,
    -1.420348,
    0.28637072,
    2.1436763,
    -1.3625433,
    -1.7924109,
    -1.3301061,
    0.5329399,
    2.2495234,
    1.9442236,
    1.5552882,
    1.7945886,
    -2.1356144,
    1.5226719,
    0.072313726,
    -2.0482833,
    -1.5813315,
    2.5007005,
    2.1872947,
    -1.0701365,
];

const SPARK_SOFTMAX_GOLDEN: [f32; 48] = [
    1.2450075,
    -0.58352315,
    1.6386502,
    0.31713623,
    -0.20639428,
    -0.12803717,
    -1.644869,
    0.98222816,
    -2.4869735,
    -0.2000795,
    -2.1400545,
    -0.03690753,
    -2.450682,
    -0.35834843,
    -0.7356165,
    -2.2809143,
    -1.4920346,
    -2.665091,
    0.020176226,
    -1.6590761,
    1.4148088,
    -0.117122605,
    -1.0527904,
    -0.96460044,
    2.4176877,
    -2.6372635,
    -2.5935006,
    -1.6595304,
    1.8734114,
    -1.699676,
    0.20491654,
    1.6771281,
    -0.7148367,
    -1.8537877,
    -1.4057988,
    0.51320016,
    2.6991684,
    2.1566653,
    1.6224122,
    1.3770912,
    -1.5983629,
    1.9621192,
    0.81376266,
    -2.0736501,
    -1.6287637,
    2.4477441,
    2.1419024,
    0.24556652,
];

/// The fixture's window array (`scripts/make_muse_spark_fixture.py`).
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
fn muse_spark_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(SPARK, &SPARK_GOLDEN);
}

/// Softmax gating with the weights renormalised and no scale
/// (`:11-13` read all three).
#[test]
fn softmax_routing_matches_llama_cpp() {
    assert_all_three_paths_match(SPARK_SOFTMAX, &SPARK_SOFTMAX_GOLDEN);
    let d = load_graph_fixture(SPARK_SOFTMAX);
    assert_eq!(d.config.moe.gating, GatingFunction::Softmax);
    assert!(d.config.moe.norm_topk_prob);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (SPARK, &SPARK_GOLDEN),
        (SPARK_SOFTMAX, &SPARK_SOFTMAX_GOLDEN),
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
        resolve_architecture("muse-spark"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Norm
        })
    ));
    let d = load_graph_fixture(SPARK);
    let c = &d.config;
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead);
    assert_eq!(c.n_layers, 4);
    assert_eq!(d.embedding_norm, NormOp::RmsNoParams, "muse-spark.cpp:88");
    assert_eq!(c.rms_norm_eps, 0.1, "muse-spark.cpp:4");
    assert_eq!(c.post_norm_eps(), 0.5, "muse-spark.cpp:5");
    assert_eq!(c.block_norms, BlockNorms::MUSE_SPARK);
    assert_eq!(c.residual_form, ResidualForm::PerChannel);
    assert_eq!(c.rope_layers, RopeLayers::SlidingOnly);
    for (il, slides) in IS_SWA.into_iter().enumerate() {
        assert_eq!(c.layer_sliding_window(il), slides.then_some(3), "blk.{il}");
        assert_eq!(c.layer_rotates(il), slides, "blk.{il}: muse-spark.cpp:18");
    }
    assert_eq!(c.rope_theta_swa, Some(20.0), "muse-spark.cpp:7");
    let freqs = c.rope_freqs.as_ref().expect("a linear scaling");
    assert!(freqs.varies_by_layer(), "the sliding layers are unscaled");
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid, "muse-spark.cpp:12");
    assert!(!c.moe.norm_topk_prob, "muse-spark.cpp:13");
    assert_eq!(c.moe.expert_weights_scale, 2.5, "muse-spark.cpp:11");
    assert_eq!(c.logit_multiplier, Some(0.7), "muse-spark.cpp:9");
    assert_eq!(
        c.final_logit_softcap,
        Some(frink_models::logit_cap::LogitCap::Tanh(3.0)),
        "muse-spark.cpp:8"
    );
    assert_eq!(c.moe_latent, Some(16), "muse-spark.cpp:10");
    for (il, layer) in d.layers.iter().enumerate() {
        assert!(!c.layer_is_dense(il), "blk.{il}: every layer routes");
        let latent = layer.moe.latent.as_ref().expect("a latent layer");
        assert_eq!(latent.width(), 16, "blk.{il}");
        let norms = latent.norms.as_ref().expect("muse-spark.cpp:70-71");
        assert_eq!((norms.operand_eps, norms.expert_out_eps), (0.1, 0.5));
        assert_eq!(layer.moe.n_experts(), 8, "blk.{il}");
        assert!(layer.moe.exp_probs_bias.is_some(), "blk.{il}");
        assert!(layer.attn.q_norm.is_some() && layer.attn.k_norm.is_some());
        assert!(layer.attn.output_gate.is_some(), "blk.{il}");
        assert!(layer.attn.post_attn_norm.is_none(), "blk.{il}");
        assert!(layer.attn.post_ffn_norm.is_some(), "blk.{il}");
        assert!(layer.residual_gates.is_some(), "blk.{il}");
    }
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(SPARK);
    assert_decoder_matches_on_all_three_paths(&base, &SPARK_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &SPARK_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The per-channel residual: a plain sum, each site's vectors taken
    // from the other site, and the two sides of one site swapped.
    let mut d = load_graph_fixture(SPARK);
    d.config.residual_form = ResidualForm::Sum;
    diverges(&d, "the residual a plain sum");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        let g = layer.residual_gates.as_mut().expect("gates");
        std::mem::swap(&mut g.attn_alpha, &mut g.ffn_alpha);
        std::mem::swap(&mut g.attn_beta, &mut g.ffn_beta);
    }
    diverges(&d, "the attention and FFN residual vectors swapped");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        let g = layer.residual_gates.as_mut().expect("gates");
        std::mem::swap(
            &mut g.attn_alpha,
            g.attn_beta.as_mut().expect("muse-spark carries beta"),
        );
    }
    diverges(&d, "alpha and beta swapped");

    // The norms around the branches.
    let mut d = load_graph_fixture(SPARK);
    d.config.block_norms.attn_out_heads = false;
    diverges(&d, "no head norm before the gate");
    let mut d = load_graph_fixture(SPARK);
    d.config.block_norms.post_attn = PostNormForm::NormThenWeight;
    diverges(&d, "no post-attention norm");
    let mut d = load_graph_fixture(SPARK);
    d.config.block_norms.post_ffn = PostNormForm::NormThenWeight;
    diverges(&d, "post_ffw_norm in build_norm's order");
    let mut d = load_graph_fixture(SPARK);
    d.config.post_norm_eps = d.config.rms_norm_eps;
    for layer in d.layers.iter_mut() {
        if let Some(n) = layer.moe.latent.as_mut().and_then(|l| l.norms.as_mut()) {
            n.expert_out_eps = n.operand_eps;
        }
    }
    diverges(&d, "post_norm_epsilon unread (the RMS epsilon)");

    // The latent norms: both dropped, then each weight alone.
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        layer.moe.latent.as_mut().expect("latent").norms = None;
    }
    diverges(&d, "ffn_pre_exp_norm and ffn_post_exp_norm dropped");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        let n = layer.moe.latent.as_mut().and_then(|l| l.norms.as_mut());
        let n = n.expect("norms");
        n.operand = vec![1.0; n.operand.len()];
    }
    diverges(&d, "ffn_pre_exp_norm's weight");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        let n = layer.moe.latent.as_mut().and_then(|l| l.norms.as_mut());
        let n = n.expect("norms");
        n.expert_out = vec![1.0; n.expert_out.len()];
    }
    diverges(&d, "ffn_post_exp_norm's weight");

    // Routing: the three keys the graph reads, each on its other side,
    // and the selection bias.
    let mut d = load_graph_fixture(SPARK);
    d.config.moe.gating = GatingFunction::Softmax;
    diverges(&d, "softmax gating");
    let mut d = load_graph_fixture(SPARK);
    d.config.moe.norm_topk_prob = true;
    diverges(&d, "expert_weights_norm true");
    let mut d = load_graph_fixture(SPARK);
    d.config.moe.expert_weights_scale = 1.0;
    diverges(&d, "expert_weights_scale unread");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        layer.moe.exp_probs_bias = None;
    }
    diverges(&d, "exp_probs_b dropped");

    // The window and RoPE: no window, every layer rotating, the model's
    // base on the sliding layers, the sliding layers scaled.
    let mut d = load_graph_fixture(SPARK);
    d.config.sliding_window = None;
    diverges(&d, "no sliding window");
    let mut d = load_graph_fixture(SPARK);
    d.config.rope_layers = RopeLayers::All;
    diverges(&d, "RoPE on the NoPE full layers");
    let mut d = load_graph_fixture(SPARK);
    d.config.rope_theta_swa = Some(50.0);
    diverges(&d, "the model's base on the sliding layers");
    let mut d = load_graph_fixture(SPARK);
    let full = d.config.rope_freqs.as_ref().expect("scaled").full.clone();
    d.config.rope_freqs = Some(RopeFreqs {
        full: full.clone(),
        swa: Some(full),
    });
    diverges(&d, "the sliding layers scaled");

    // The attention rows and the logits.
    let mut d = load_graph_fixture(SPARK);
    d.embedding_norm = NormOp::None;
    diverges(&d, "no embedding norm");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate = None;
    }
    diverges(&d, "no attention gate");
    let mut d = load_graph_fixture(SPARK);
    for layer in d.layers.iter_mut() {
        layer.attn.q_norm = None;
        layer.attn.k_norm = None;
    }
    diverges(&d, "attn_q_norm / attn_k_norm");
    let mut d = load_graph_fixture(SPARK);
    d.config.logit_multiplier = None;
    diverges(&d, "logit_scale unread");
    let mut d = load_graph_fixture(SPARK);
    d.config.final_logit_softcap = None;
    diverges(&d, "no final softcap");
}

/// `muse-spark.cpp:5` reads `post_norm_epsilon` with `get_key`, so
/// libllama refuses a file without it; so does frink, by name.
#[test]
fn a_file_without_the_post_norm_epsilon_is_refused_by_name() {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(SPARK_NO_POST_NORM_EPS))
        .expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(
        msg.contains("`muse-spark.post_norm_epsilon` is absent"),
        "{msg}"
    );
    assert!(msg.contains("muse-spark.cpp:5"), "{msg}");
}

/// `muse-spark.cpp:70` creates `ffn_pre_exp_norm` with flag 0.
#[test]
fn a_file_without_a_pre_expert_norm_is_refused_by_name() {
    let path = graph_fixture_path(SPARK_NO_PRE_EXP_NORM);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let config = ModelConfig::from_gguf(&file).expect("the keys are all there");
    let msg = match Decoder::from_gguf(&path, config) {
        Ok(_) => panic!("loaded a file libllama refuses"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("blk.0.ffn_pre_exp_norm.weight` is absent"),
        "{msg}"
    );
    assert!(msg.contains("muse-spark.cpp:70-71"), "{msg}");
}
