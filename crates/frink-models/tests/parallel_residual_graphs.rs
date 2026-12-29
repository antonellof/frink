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
    -1.2552553,
    -1.9011303,
    1.6245763,
    -0.59547186,
    3.8063562,
    -0.45634252,
    1.4813906,
    -0.74710417,
    -0.17554677,
    2.2266,
    -2.1931486,
    -2.1646228,
    1.6395133,
    -0.8502772,
    1.826302,
    -1.2008593,
    -0.24812713,
    -1.4837203,
    1.1657114,
    -1.3580198,
    0.16207266,
    1.1492898,
    0.12232441,
    1.6431495,
    -0.3329081,
    -1.1079065,
    3.167342,
    0.6833654,
    1.4471197,
    0.28503394,
    -1.7076331,
    -2.3416326,
    1.209642,
    1.556525,
    3.4986298,
    -0.83760786,
    3.1349976,
    1.0684903,
    -0.6521121,
    4.147801,
    2.2735548,
    2.7561746,
    -1.699574,
    1.9659181,
    0.14810324,
    1.0113165,
    -5.3832746,
    -0.68088704,
];

const GPTNEOX_SEQUENTIAL_GOLDEN: [f32; 48] = [
    -0.40802836,
    1.0920486,
    -2.0991783,
    0.6735432,
    1.7033972,
    1.5462625,
    2.501823,
    -0.5949255,
    0.20924485,
    1.6739365,
    0.29794884,
    -0.59996724,
    -0.12053859,
    0.81315476,
    1.1303195,
    -1.453748,
    1.2875481,
    -3.1372633,
    1.4444022,
    -1.6814619,
    1.6873517,
    -0.99055326,
    1.2322756,
    0.18375058,
    0.0031622648,
    0.020142585,
    0.67201334,
    -1.3007197,
    2.1403182,
    -1.3515136,
    -0.8706986,
    -0.73206353,
    2.4705853,
    -1.3363026,
    1.9759535,
    -1.4350393,
    2.0484996,
    0.6634128,
    0.6882404,
    2.3458943,
    -0.5473795,
    1.122308,
    -1.5882722,
    -1.4881392,
    2.8102283,
    0.9877538,
    -5.187361,
    -3.4437392,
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
