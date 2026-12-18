//! Ergo, checked against llama.cpp itself (`src/models/ergo.cpp` at
//! `752103e9`, `frink_models::models::ergo` for the facts).
//!
//! A sandwich-normed iSWA decoder, NoPE on its full layers, a leading
//! dense layer and then routed ones, with three things no other graph
//! here has, each drawn so the loader has to get it right for the logits
//! to match:
//!
//! - the residual STREAM scaled per channel, `branch + x * scale`
//!   (`:45,55,133,180`, `ResidualForm::StreamScaled`);
//! - each routed expert's output normed, then multiplied by its own row of
//!   `ffn_post_exp_norm` (`:68,161`), and the shared expert's by
//!   `ffn_post_shexp_norm` (`:72,170`; `frink_models::expert_norms`);
//! - a per-layer expert width (`:6,61`): `[16, 16, 24, 8, 16]`, the
//!   dense layer's entry unread.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/ergo.txt`, run by
//! `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `ergo` | the window ARRAY `(il + 1) % 4 != 0`, as the converter writes it |
//! | `ergo_period` | the scalar pattern 2 instead (`load_swa_pattern`) |
//! | `ergo_sharedcount0` | `expert_shared_count` 0, a key the graph never reads: the default file to libllama |
//! | `ergo_denseoverflow` | `leading_dense_block_count` above the layer count (`:16-18`): refused by both |
//! | `ergo_noexpnorm` | layer 2 without `ffn_post_exp_norm` (`:68`, flag 0): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_ergo_fixture.py \
//!     crates/frink-models/tests/fixtures/ergo_tiny.gguf \
//!     [--period | --shared-count-0 | --dense-overflow | --no-exp-norm]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/ergo_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::decoder::ExpertBacking;
use frink_models::residual_form::ResidualForm;
use frink_models::{Decoder, ModelConfig};
use frink_moe::GatingFunction;

const ERGO: &str = "ergo";
const ERGO_PERIOD: &str = "ergo_period";
const ERGO_SHARED_COUNT_0: &str = "ergo_sharedcount0";
const ERGO_DENSE_OVERFLOW: &str = "ergo_denseoverflow";
const ERGO_NO_EXP_NORM: &str = "ergo_noexpnorm";

/// The fixture's `expert_feed_forward_length` array.
const WIDTHS: [usize; 5] = [16, 16, 24, 8, 16];

const ERGO_GOLDEN: [f32; 48] = [
    6.4274044,
    5.91361,
    -3.5263705,
    5.8380823,
    1.3946981,
    -2.3089333,
    6.957244,
    -2.4484546,
    2.504179,
    1.8328266,
    -4.5149736,
    -4.2256627,
    2.5878153,
    -10.101627,
    3.447237,
    4.067137,
    -5.0343823,
    -0.62610006,
    -1.3131361,
    2.0560722,
    4.4876833,
    1.1443291,
    -5.076755,
    5.002327,
    -3.0812523,
    1.7069341,
    -3.3410268,
    1.6172488,
    -2.7847962,
    -2.631209,
    5.4615927,
    -3.1115003,
    -4.261061,
    0.6584405,
    -0.20376754,
    -7.8520226,
    -1.2146989,
    1.429657,
    -6.264193,
    -0.46854043,
    -2.321703,
    -2.4053013,
    0.7644875,
    4.034952,
    0.7696142,
    0.49314523,
    4.996787,
    3.886438,
];

const ERGO_PERIOD_GOLDEN: [f32; 48] = [
    5.3399725,
    9.437294,
    -1.9379685,
    3.9213698,
    -0.91651165,
    -4.861461,
    4.2635803,
    0.43902862,
    0.41273355,
    -0.34000134,
    -1.6412526,
    -2.9884987,
    -1.19263,
    -13.330832,
    3.2986188,
    3.4171095,
    -0.65375763,
    -3.3037748,
    -4.4762583,
    -1.3442898,
    6.197075,
    3.259164,
    -7.032753,
    6.459055,
    -2.7097902,
    -0.8991944,
    -2.8630893,
    -0.28143382,
    -0.9983773,
    -2.3971558,
    3.5662541,
    -3.9569354,
    -4.6725883,
    1.9949605,
    -0.2890141,
    -11.601539,
    -3.5263748,
    1.9767518,
    -5.0698276,
    0.871439,
    -3.019505,
    -2.423752,
    4.799056,
    1.6626514,
    2.6483762,
    0.6669539,
    5.3920784,
    3.1152487,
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
fn ergo_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(ERGO, &ERGO_GOLDEN);
}

/// The sliding layers from the scalar period (`llama-model.cpp:4367-4374`)
/// rather than the array.
#[test]
fn the_scalar_period_matches_llama_cpp() {
    assert_all_three_paths_match(ERGO_PERIOD, &ERGO_PERIOD_GOLDEN);
}

/// `expert_shared_count` is dead (`:70-72` create one shared expert on
/// every routed layer whatever it says), so a file that says 0 is the
/// default one, answer for answer.
#[test]
fn the_shared_count_key_is_dead() {
    assert_all_three_paths_match(ERGO_SHARED_COUNT_0, &ERGO_GOLDEN);
    assert_eq!(
        load_graph_fixture(ERGO_SHARED_COUNT_0)
            .config
            .moe
            .n_shared_experts,
        1
    );
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [(ERGO, &ERGO_GOLDEN), (ERGO_PERIOD, &ERGO_PERIOD_GOLDEN)] {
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
        resolve_architecture(ERGO),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Norm
        })
    ));
    let d = load_graph_fixture(ERGO);
    let c = &d.config;
    assert_eq!(
        c.residual_form,
        ResidualForm::StreamScaled(frink_models::residual_form::ScaleWidth::Channel)
    );
    assert_eq!(c.n_dense_leading_layers, 1, "ergo.cpp:5");
    assert_eq!(c.expert_ffn_per_layer.as_deref(), Some(&WIDTHS[..]));
    assert_eq!(c.moe.gating, GatingFunction::Sigmoid, "ergo.cpp:8,12-14");
    assert!(c.moe.norm_topk_prob, "ergo.cpp:10");
    assert_eq!(c.moe.expert_weights_scale, 2.5, "ergo.cpp:9");
    assert_eq!(c.moe.n_shared_experts, 1);
    for (il, layer) in d.layers.iter().enumerate() {
        let g = layer
            .residual_gates
            .as_ref()
            .expect("every layer scales its stream");
        assert!(g.attn_beta.is_none() && g.ffn_beta.is_none(), "blk.{il}");
        assert!(layer.attn.post_attn_norm.is_some() && layer.attn.post_ffn_norm.is_some());
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            panic!("blk.{il}: resident experts");
        };
        if il == 0 {
            assert!(layer.moe.expert_norms.is_none());
            assert_eq!(
                experts[0].up.rows(),
                20,
                "the dense layer's feed_forward_length"
            );
            continue;
        }
        let n = layer
            .moe
            .expert_norms
            .as_ref()
            .expect("a routed layer's norms");
        assert_eq!(n.per_expert.len(), 4 * 32, "blk.{il}");
        assert_eq!(n.eps, 1e-5, "f_norm_rms_eps, ergo.cpp:161");
        assert!(layer.moe.exp_probs_bias.is_some(), "blk.{il}");
        for (e, w) in experts.iter().enumerate() {
            assert_eq!(
                (w.up.rows(), w.down.cols()),
                (WIDTHS[il], WIDTHS[il]),
                "blk.{il} expert {e}"
            );
        }
        // Ungated: the gate is the up matrix again.
        assert_eq!(layer.moe.shared_experts.len(), 1);
    }
}

/// Each seam moves the logits on its own, so a loader or body that
/// dropped any of them is caught by the golden rather than agreeing with
/// it by accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(ERGO);
    assert_decoder_matches_on_all_three_paths(&base, &ERGO_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &ERGO_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    let mut d = load_graph_fixture(ERGO);
    d.config.residual_form = ResidualForm::Sum;
    diverges(&d, "the plain residual sum");

    let mut d = load_graph_fixture(ERGO);
    for layer in d.layers.iter_mut() {
        if let Some(n) = layer.moe.expert_norms.as_mut() {
            let row0 = n.per_expert[..n.hidden_dim].to_vec();
            for row in n.per_expert.chunks_mut(row0.len()) {
                row.copy_from_slice(&row0);
            }
        }
    }
    diverges(&d, "one expert's norm row for every expert");

    let mut d = load_graph_fixture(ERGO);
    for layer in d.layers.iter_mut() {
        if let Some(n) = layer.moe.expert_norms.as_mut() {
            n.shared.iter_mut().for_each(|w| *w = 1.0);
        }
    }
    diverges(&d, "a unit shared-expert norm weight");

    let mut d = load_graph_fixture(ERGO);
    for layer in d.layers.iter_mut() {
        layer.moe.expert_norms = None;
    }
    diverges(&d, "no expert norms");

    let mut d = load_graph_fixture(ERGO);
    for layer in d.layers.iter_mut() {
        layer.moe.shared_experts.clear();
    }
    diverges(&d, "the shared expert dropped");
}

/// `ergo.cpp:16-18` throws; so does frink, by name.
#[test]
fn a_dense_lead_past_the_last_layer_is_refused_by_name() {
    let file =
        frink_gguf::GgufFile::open(graph_fixture_path(ERGO_DENSE_OVERFLOW)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("ergo.cpp:16-18"), "{msg}");
}

/// `ergo.cpp:68` creates `ffn_post_exp_norm` with flag 0.
#[test]
fn a_routed_layer_without_its_expert_norm_is_refused_by_name() {
    let Err(err) = common::try_load_graph_fixture(ERGO_NO_EXP_NORM) else {
        panic!("a routed layer without ffn_post_exp_norm loaded");
    };
    assert!(
        err.contains("blk.2.ffn_post_exp_norm.weight` is absent"),
        "{err}"
    );
}
