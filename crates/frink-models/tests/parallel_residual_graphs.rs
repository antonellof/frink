//! The PARALLEL residual, `x + attn(norm(x)) + ffn(norm(x))`, checked
//! against llama.cpp itself on both of its spellings
//! (`frink_models::parallel_residual`):
//!
//! - **Two norms** (`gptneox.cpp:143-166`, under `use_parallel_residual`):
//!   the FFN reads `ffn_norm(x)`, its OWN LayerNorm of the layer input.
//!   Pythia, GPT-NeoX-20B, Dolly-v2. The same file with the key `false`
//!   is the sequential graph (`:167-195`), and libllama's logits for the
//!   two differ by 3.73, so the key is live and both values are matched.
//! - **One shared norm** (`plamo.cpp:64,97-98,111-112`, always): the
//!   FFN reads `attn_norm(x)`, the vector attention read; there is no
//!   `ffn_norm` tensor. PLaMo-13B. The `stablelm` layer without an
//!   `ffn_norm` is the same arm over a biased LayerNorm, and the fixture
//!   that evidenced its refusal for one PR matches now
//!   (`tests/stablelm_graphs.rs`).
//!
//! What the seam is: the sequential bodies compute `h = x + attn` and
//! then `h + ffn(normed2)`, which IS the three-term sum, so the
//! difference is what `normed2` is (and the order of the adds,
//! `tests/parallel_sum_order.rs`) -- and on a parallel layer it is a
//! function of the LAYER INPUT, which attention has already been added
//! on top of by the time the FFN body runs. So it is captured before
//! attention, beside the router's operand, as one `BranchInputs` value
//! built by one constructor; `MoeWeights::parallel` is the per-layer
//! fact, `ModelConfig::parallel_residual` the model-level one the fused
//! Metal launches refuse on.
//!
//! `gptneox` also needed three things that were already seams: the
//! biased LayerNorm (`capability::uses_biased_layer_norm`), the fused
//! `attn_qkv` with its bias (`qkv_fused`), and the REQUIRED
//! `attn_output.bias` / `ffn_up.bias` / `ffn_down.bias`
//! (`frink_models::proj_bias`) with the ungated GELU FFN.
//!
//! | fixture | what it isolates |
//! |---|---|
//! | `gptneox` | `use_parallel_residual = true`: two norms, the key's live value |
//! | `gptneox_sequential` | the same weights with the key `false`: the ordinary layer; libllama differs by 3.73 |
//! | `plamo` | the shared norm on every layer, RMSNorm, GQA 4:1, no `rope.dimension_count` |
//!
//! # Where the numbers come from
//!
//! Each `GOLDEN` array was produced by running llama.cpp's own graph
//! over the fixture through `scripts/gptoss_reference_logits.cpp`
//! linked against a real `libllama` built from `.scratch/llama.cpp`.
//!
//! | fixture | KL(llama.cpp \|\| frink) | max abs logit delta |
//! |---|---|---|
//! | `gptneox` | 3.60e-14 | 7.15e-07 |
//! | `gptneox_sequential` | 8.18e-14 | 9.54e-07 |
//! | `plamo` | 1.64e-13 | 2.03e-06 |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_gptneox_fixture.py \
//!     crates/frink-models/tests/fixtures/gptneox_tiny.gguf
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_gptneox_fixture.py \
//!     crates/frink-models/tests/fixtures/gptneox_sequential_tiny.gguf --sequential
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_plamo_fixture.py \
//!     crates/frink-models/tests/fixtures/plamo_tiny.gguf
//! /tmp/ref_logits crates/frink-models/tests/fixtures/<name>_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_all_three_paths_match_within,
    assert_decoder_matches_on_all_three_paths, graph_caches, kl_vs_golden, load_graph_fixture,
    worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::norm::NormOp;
use frink_models::parallel_residual::{
    parallel_residual_rows, ParallelLayer, ParallelNorm, SumOrder,
};
use frink_models::{Decoder, FfnActivation};

const GPTNEOX: &str = "gptneox";
const GPTNEOX_SEQUENTIAL: &str = "gptneox_sequential";
const PLAMO: &str = "plamo";

const GPTNEOX_GOLDEN: [f32; 48] = [
    -1.25525534,
    -1.90113032,
    1.62457633,
    -0.595471859,
    3.80635619,
    -0.456342518,
    1.4813906,
    -0.747104168,
    -0.175546765,
    2.22659993,
    -2.19314861,
    -2.16462278,
    1.63951325,
    -0.850277185,
    1.82630205,
    -1.20085931,
    -0.248127133,
    -1.4837203,
    1.1657114,
    -1.35801983,
    0.162072659,
    1.14928985,
    0.122324407,
    1.6431495,
    -0.332908094,
    -1.10790646,
    3.16734195,
    0.683365405,
    1.44711971,
    0.285033941,
    -1.70763314,
    -2.3416326,
    1.20964205,
    1.55652499,
    3.49862981,
    -0.837607861,
    3.13499761,
    1.06849027,
    -0.652112126,
    4.14780092,
    2.2735548,
    2.75617456,
    -1.69957399,
    1.96591806,
    0.148103237,
    1.01131654,
    -5.38327456,
    -0.680887043,
];

const GPTNEOX_SEQUENTIAL_GOLDEN: [f32; 48] = [
    -0.408028364,
    1.09204865,
    -2.09917831,
    0.673543215,
    1.70339715,
    1.5462625,
    2.50182295,
    -0.594925523,
    0.209244847,
    1.67393649,
    0.297948837,
    -0.599967241,
    -0.120538592,
    0.813154757,
    1.13031948,
    -1.45374799,
    1.28754807,
    -3.1372633,
    1.44440222,
    -1.68146193,
    1.6873517,
    -0.99055326,
    1.23227561,
    0.183750585,
    0.00316226482,
    0.020142585,
    0.672013342,
    -1.30071974,
    2.14031816,
    -1.35151362,
    -0.870698571,
    -0.732063532,
    2.47058535,
    -1.33630264,
    1.97595346,
    -1.43503928,
    2.04849958,
    0.663412809,
    0.688240409,
    2.34589434,
    -0.547379494,
    1.12230802,
    -1.58827221,
    -1.48813915,
    2.81022835,
    0.987753808,
    -5.18736076,
    -3.44373918,
];

const PLAMO_GOLDEN: [f32; 48] = [
    -1.0749183,
    -0.33061773,
    -0.14498457,
    1.1303196,
    0.21189189,
    1.1881695,
    -0.3930282,
    -0.8383394,
    -0.15709972,
    -0.68993443,
    -1.1800187,
    1.5050642,
    -1.5283421,
    -0.42264193,
    0.55689865,
    2.8455243,
    0.7183703,
    1.8230822,
    1.1520581,
    0.6484574,
    -1.1084138,
    1.5664897,
    -0.16960575,
    -0.9853859,
    -1.1229429,
    1.4508116,
    -0.37287265,
    1.9889243,
    1.7143767,
    -0.4890281,
    -0.28409266,
    -0.2671595,
    -0.7156272,
    -0.39051664,
    0.5521982,
    1.4728514,
    0.052200437,
    0.8882669,
    -1.0759233,
    1.7858328,
    -1.7430079,
    1.6180019,
    -2.4213986,
    -0.3482054,
    -2.6941166,
    1.1135948,
    4.579192,
    0.6856148,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

/// The GELU rows and the SwiGLU row, all at the suite's line.
#[test]
fn gptneox_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match_within(GPTNEOX, &GPTNEOX_GOLDEN, GRAPH_TOL);
}

#[test]
fn gptneox_sequential_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match_within(GPTNEOX_SEQUENTIAL, &GPTNEOX_SEQUENTIAL_GOLDEN, GRAPH_TOL);
}

#[test]
fn plamo_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(PLAMO, &PLAMO_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (GPTNEOX, &GPTNEOX_GOLDEN),
        (GPTNEOX_SEQUENTIAL, &GPTNEOX_SEQUENTIAL_GOLDEN),
        (PLAMO, &PLAMO_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built. `gptneox`: every layer `TwoNorms` with both
/// norms the biased LayerNorm, the fused QKV bias split, the three
/// projection biases, the ungated GELU, a quarter-width rotary, the
/// model-level flag set; with the key `false`, no layer is parallel and
/// the flag is clear. `plamo`: every layer `SharedNorm` with NO pre-FFN
/// norm, SwiGLU, the whole head rotating.
#[test]
fn the_loaded_layers_are_the_graphs() {
    for name in [GPTNEOX, PLAMO] {
        assert!(matches!(
            resolve_architecture(name),
            Some(ArchPath::GenericGqa {
                rope: RopeLayout::Neox
            })
        ));
    }
    assert!(frink_models::capability::uses_biased_layer_norm(GPTNEOX));

    let d = load_graph_fixture(GPTNEOX);
    assert!(d.config.parallel_residual);
    assert_eq!(d.config.rope_dim, Some(2), "rotary_pct 0.25 of 8");
    assert_eq!(
        d.config.n_kv_heads, d.config.n_heads,
        "no head_count_kv key"
    );
    assert_eq!(d.config.ffn_activation, FfnActivation::GeluErfUngated);
    for layer in &d.layers {
        assert_eq!(
            layer.moe.parallel.map(|p| p.norm),
            Some(ParallelNorm::TwoNorms)
        );
        assert!(matches!(
            layer.attn.norm_weight,
            NormOp::LayerNormBias { .. }
        ));
        assert!(matches!(
            layer.moe.norm_weight,
            NormOp::LayerNormBias { .. }
        ));
        assert!(layer.attn.q_bias.is_some() && layer.attn.k_bias.is_some());
        assert!(layer.attn.v_bias.is_some());
        assert!(layer.attn.o_bias.is_some());
        let bias = layer.moe.dense_bias.as_ref().expect("REQUIRED");
        assert!(bias.up.is_some() && bias.down.is_some() && bias.gate.is_none());
    }

    let seq = load_graph_fixture(GPTNEOX_SEQUENTIAL);
    assert!(!seq.config.parallel_residual);
    for layer in &seq.layers {
        assert_eq!(layer.moe.parallel, None);
        assert!(matches!(
            layer.moe.norm_weight,
            NormOp::LayerNormBias { .. }
        ));
    }

    let p = load_graph_fixture(PLAMO);
    assert!(p.config.parallel_residual);
    assert_eq!(p.config.rope_dim, None, "plamo.cpp:41: the whole head");
    assert_eq!(p.config.ffn_activation, FfnActivation::Swiglu);
    assert_eq!((p.config.n_heads, p.config.n_kv_heads), (4, 1));
    for layer in &p.layers {
        assert_eq!(
            layer.moe.parallel.map(|p| p.norm),
            Some(ParallelNorm::SharedNorm)
        );
        assert!(matches!(layer.attn.norm_weight, NormOp::Rms(_)));
        assert!(
            matches!(layer.moe.norm_weight, NormOp::None),
            "no ffn_norm tensor and no pre-FFN norm: the FFN reads attention's input"
        );
    }
}

/// The key is live for `gptneox`: the two goldens differ by 3.73, and
/// running the parallel weights as the sequential graph (or the other
/// way round) misses by that much. This is the sabotage that matters,
/// because a seam that ignored `MoeWeights::parallel` would still load
/// every tensor and answer fluently.
#[test]
fn the_residual_topology_is_visible_in_the_logits() {
    assert!(worst_vs(&GPTNEOX_GOLDEN, &GPTNEOX_SEQUENTIAL_GOLDEN) > 1.0);

    let mut d = load_graph_fixture(GPTNEOX);
    assert_decoder_matches_on_all_three_paths(&d, &GPTNEOX_GOLDEN, GRAPH_TOL, "baseline");
    for l in d.layers.iter_mut() {
        l.moe.parallel = None;
    }
    let worst = worst_vs(&decode(&d), &GPTNEOX_GOLDEN);
    assert!(worst > 1.0, "the parallel residual not seen: {worst}");
    // ... and the same weights ARE the sequential golden then: the two
    // files share every tensor, so this is the sequential graph run on
    // the parallel file's weights.
    let worst = worst_vs(&decode(&d), &GPTNEOX_SEQUENTIAL_GOLDEN);
    assert!(
        worst < GRAPH_TOL,
        "sequential on the same weights should be the sequential golden: {worst}"
    );
    for l in d.layers.iter_mut() {
        l.moe.parallel = Some(ParallelLayer {
            norm: ParallelNorm::TwoNorms,
            order: SumOrder::FfnThenAttn,
        });
    }
    assert_decoder_matches_on_all_three_paths(&d, &GPTNEOX_GOLDEN, GRAPH_TOL, "restored");

    // plamo: the shared norm swapped for the sequential reading of the
    // post-attention residual (with no ffn_norm to apply, the raw one).
    let mut p = load_graph_fixture(PLAMO);
    assert_decoder_matches_on_all_three_paths(&p, &PLAMO_GOLDEN, GRAPH_TOL, "baseline");
    for l in p.layers.iter_mut() {
        l.moe.parallel = None;
    }
    let worst = worst_vs(&decode(&p), &PLAMO_GOLDEN);
    assert!(worst > 1e-2, "plamo's shared norm not seen: {worst}");
    // The plausible wrong arm: two norms, with the pre-FFN slot empty,
    // norms the layer input with NOTHING.
    for l in p.layers.iter_mut() {
        l.moe.parallel = Some(ParallelLayer {
            norm: ParallelNorm::TwoNorms,
            order: SumOrder::BranchesThenInput,
        });
    }
    let worst = worst_vs(&decode(&p), &PLAMO_GOLDEN);
    assert!(worst > 1e-2, "the wrong arm not seen: {worst}");
    for l in p.layers.iter_mut() {
        l.moe.parallel = Some(ParallelLayer {
            norm: ParallelNorm::SharedNorm,
            order: SumOrder::BranchesThenInput,
        });
    }
    assert_decoder_matches_on_all_three_paths(&p, &PLAMO_GOLDEN, GRAPH_TOL, "restored");
}

/// The table's generic-path rows are exactly the ones with a golden
/// here or in their own graph test (`stablelm`, `command_r`, `falcon`,
/// `phi2`, `cohere2`, `cohere2moe`).
#[test]
fn every_generic_path_row_of_the_table_has_a_golden() {
    let with_golden = [
        "gptneox",
        "plamo",
        "stablelm",
        "command-r",
        "falcon",
        "phi2",
        "cohere2",
        "cohere2moe",
    ];
    for row in parallel_residual_rows() {
        let generic = matches!(
            resolve_architecture(row.arch),
            Some(ArchPath::GenericGqa { .. })
        );
        assert_eq!(
            generic,
            with_golden.contains(&row.arch),
            "`{}`: on the generic path without a golden, or with one while refused",
            row.arch
        );
    }
}
