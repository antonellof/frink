//! Falcon-H1 (`falcon-h1`), checked against llama.cpp itself: attention
//! AND the Mamba-2 block on every layer, in parallel
//! (`crate::mamba2::parallel_with_attention`, `ModelConfig::parallel_ssm`).
//!
//! `falcon-h1.cpp:137-161`: `attn_norm(x)` feeds both the rotated GQA
//! (`:141-154`) and `build_mamba2_layer` (`:158`), the two outputs are
//! summed (`:160`) and added to the residual once; then `ffn_norm` and
//! SwiGLU (`:167-174`). `:12` marks every layer recurrent, so the
//! layer's cache holds the attention rows AND the block's state.
//! `ssm_norm` is optional (`:70`); `attn_output.bias` is created and
//! never read (`:76`, `:154` passes NULL); `ffn_norm` is looked up as
//! `blk.N.ffn_norm` with no `.weight` (`:80`, the two-argument `LLM_TN`
//! overload) and libllama refuses the `.weight` spelling (measured:
//! `check_tensor_dims: tensor 'blk.0.ffn_norm' not found`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays were produced by running llama.cpp's own graph
//! over each fixture through `scripts/gptoss_reference_logits.cpp`
//! linked against a real `libllama` built from `.scratch/llama.cpp`.
//!
//! | fixture | KL(llama.cpp \|\| frink) | max abs logit delta |
//! |---|---|---|
//! | `falcon_h1` | see `report_kl_against_llama_cpp` | |
//! | `falcon_h1_nossmnorm` | (no `ssm_norm`) | |
//! | `falcon_h1_output` | (a separate `output.weight`) | |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_falcon_h1_fixture.py \
//!     crates/frink-models/tests/fixtures/falcon_h1_tiny.gguf [--no-ssm-norm | --output]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/falcon_h1_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::layer_shapes::AttnShape;
use frink_models::Decoder;

const FH1: &str = "falcon_h1";
const FH1_NOSSMNORM: &str = "falcon_h1_nossmnorm";
const FH1_OUTPUT: &str = "falcon_h1_output";
const FH1_ROPE: &str = "falcon_h1_rope";

const FH1_GOLDEN: [f32; 48] = [
    -0.69614553,
    1.3732891,
    0.06228143,
    1.3522947,
    -2.68138,
    1.1528887,
    -0.6240907,
    2.1664429,
    -0.7519655,
    -0.9272249,
    -1.0419059,
    -0.5210321,
    -0.6982523,
    -2.1818683,
    0.529214,
    -0.13669062,
    1.0152582,
    -1.2236291,
    -0.19279599,
    -1.8496704,
    -0.3504552,
    -0.52137125,
    -0.056952447,
    0.82109654,
    -0.19536972,
    1.220473,
    2.7426078,
    0.6898997,
    1.9693434,
    -1.1470782,
    -1.7101539,
    -2.3020499,
    -0.15773827,
    -0.5011675,
    0.15089634,
    -0.4203207,
    -0.49059898,
    -1.9236609,
    -0.65335643,
    -0.26453736,
    -1.5037378,
    0.5134224,
    0.5425806,
    -0.89494634,
    0.6149515,
    -0.30624422,
    1.7502663,
    0.21057782,
];

/// libllama's answer for the default file plus a nonzero `rope_freqs.weight`.
/// Its own row in `tools/oracle/goldens.tsv`, regenerated independently of
/// [`FH1_GOLDEN`].
const FH1_ROPE_GOLDEN: [f32; 48] = [
    -0.69614553,
    1.3732891,
    0.06228143,
    1.3522947,
    -2.68138,
    1.1528887,
    -0.6240907,
    2.1664429,
    -0.7519655,
    -0.9272249,
    -1.0419059,
    -0.5210321,
    -0.6982523,
    -2.1818683,
    0.529214,
    -0.13669062,
    1.0152582,
    -1.2236291,
    -0.19279599,
    -1.8496704,
    -0.3504552,
    -0.52137125,
    -0.056952447,
    0.82109654,
    -0.19536972,
    1.220473,
    2.7426078,
    0.6898997,
    1.9693434,
    -1.1470782,
    -1.7101539,
    -2.3020499,
    -0.15773827,
    -0.5011675,
    0.15089634,
    -0.4203207,
    -0.49059898,
    -1.9236609,
    -0.65335643,
    -0.26453736,
    -1.5037378,
    0.5134224,
    0.5425806,
    -0.89494634,
    0.6149515,
    -0.30624422,
    1.7502663,
    0.21057782,
];

const FH1_NOSSMNORM_GOLDEN: [f32; 48] = [
    -0.029400885,
    -1.0776794,
    -0.9209957,
    0.5705744,
    -0.90420496,
    -3.1367679,
    -0.94462025,
    -0.21992198,
    0.7948678,
    -0.3833546,
    1.2466096,
    -0.76363736,
    -0.6734562,
    -1.0492152,
    0.13165063,
    -0.036705837,
    -0.62297034,
    -0.15333119,
    0.5725062,
    -1.2870284,
    -1.3356755,
    -0.7822225,
    -0.38964638,
    -1.3800931,
    -0.034176186,
    -1.4869628,
    1.6559966,
    -2.2824945,
    0.74753743,
    2.041632,
    -0.87142533,
    0.6389051,
    -1.1869912,
    -1.1611768,
    -0.4079123,
    -0.83129084,
    1.9874183,
    -0.1284315,
    1.3079523,
    -0.7054998,
    -0.5166384,
    -0.19621998,
    0.10233645,
    -0.75574243,
    2.9510076,
    2.6155496,
    1.5750726,
    -1.2750314,
];

const FH1_OUTPUT_GOLDEN: [f32; 48] = [
    0.12301414,
    2.1793225,
    -1.1627055,
    0.28780746,
    2.4085553,
    0.09844673,
    0.93379736,
    3.6491432,
    -1.5697715,
    -2.0033083,
    0.018006325,
    1.767208,
    0.96936226,
    -0.8601109,
    0.7768126,
    -1.1097372,
    1.3985937,
    0.6592878,
    0.14593865,
    -0.4933353,
    0.78800714,
    -0.016236871,
    -2.3994904,
    0.4242836,
    0.25034463,
    -2.7805324,
    -0.8546536,
    -1.376977,
    -0.63509023,
    -0.5908421,
    -0.18158132,
    -1.5296496,
    0.1113497,
    -0.098543465,
    -1.233719,
    0.57606256,
    -0.006535411,
    0.44019663,
    -2.5737543,
    -0.7398846,
    -0.57101196,
    -1.6633396,
    0.4195705,
    -2.3385606,
    1.3690765,
    -0.40200305,
    -1.1429001,
    -0.61459345,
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
fn falcon_h1_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(FH1, &FH1_GOLDEN);
}

/// On Metal every Falcon-H1 layer runs whole in the dense stack, the
/// attention and the Mamba-2 block side by side
/// (`TokenMixer::Parallel`, `decoder::metal_hybrid`), and the answer is
/// still llama.cpp's, with and without `ssm_norm`. The allocation check
/// is what says the stack ran: the host bodies would match too.
///
/// `cargo test -p frink-models --features metal --test falcon_h1_graphs -- --ignored`
#[cfg(feature = "metal")]
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_decode_runs_both_branches_in_the_dense_stack() {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return;
    }
    common::pin_backend(common::Backend::Metal);
    frink_models::set_metal_greedy_argmax(false);
    for (name, golden) in [(FH1, &FH1_GOLDEN), (FH1_NOSSMNORM, &FH1_NOSSMNORM_GOLDEN)] {
        let d = load_graph_fixture(name);
        let got = common::decode_with_resident_planes(&d, name);
        assert!(
            d.metal_hybrid_allocated(),
            "{name}: the hybrid stack never ran"
        );
        let worst = worst_vs(&got, golden);
        assert!(
            worst < common::METAL_GOLDEN_TOL,
            "{name}: worst |metal - llama.cpp| {worst:.3e}"
        );
    }
}

#[test]
fn without_ssm_norm_matches_llama_cpp() {
    assert_all_three_paths_match(FH1_NOSSMNORM, &FH1_NOSSMNORM_GOLDEN);
    let d = load_graph_fixture(FH1_NOSSMNORM);
    assert!(d.layers[0]
        .attn
        .ssm
        .as_ref()
        .unwrap()
        .mamba2()
        .unwrap()
        .norm
        .is_none());
}

#[test]
fn a_separate_output_weight_matches_llama_cpp() {
    assert_all_three_paths_match(FH1_OUTPUT, &FH1_OUTPUT_GOLDEN);
}

/// `falcon-h1.cpp:97` creates `rope_freqs.weight` and `:142-145` pass
/// `nullptr` as `ggml_rope_ext`'s factors: libllama's logits for a file
/// carrying nonzero factors are the default file's. frink rotated by
/// them (#667); it leaves them unread now (`frink_models::rope_factors`).
#[test]
fn rope_factors_the_graph_never_passes_leave_the_logits_where_llama_cpp_does() {
    assert_eq!(
        FH1_ROPE_GOLDEN, FH1_GOLDEN,
        "libllama's logits moved with the rope factors: falcon-h1.cpp now applies them"
    );
    assert_all_three_paths_match(FH1_ROPE, &FH1_ROPE_GOLDEN);
    let d = load_graph_fixture(FH1_ROPE);
    assert!(
        d.config.rope_freqs.is_none(),
        "the factors were read into the config"
    );
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (FH1, &FH1_GOLDEN),
        (FH1_NOSSMNORM, &FH1_NOSSMNORM_GOLDEN),
        (FH1_OUTPUT, &FH1_OUTPUT_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// Every layer is a GQA layer WITH the block: uniform shapes, the
/// block's weights beside the projections, the state beside the rows.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("falcon-h1"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(FH1);
    assert!(d.config.parallel_ssm && d.config.has_recurrent_layers());
    assert!(d.config.layer_shapes.is_uniform());
    for (il, layer) in d.layers.iter().enumerate() {
        assert!(matches!(
            d.config.layer_shape(il).attention,
            AttnShape::Gqa {
                n_heads: 4,
                n_kv_heads: 2
            }
        ));
        assert!(layer.attn.ssm.is_some(), "blk.{il} has the block");
        assert_eq!(layer.attn.q_proj.rows(), 24, "blk.{il} has attention");
    }
    let mut kv = graph_caches(&d);
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        d.forward_token(tok, pos, &mut kv);
    }
    for (il, c) in kv.iter().enumerate() {
        assert_eq!(c.rows(), GRAPH_PROMPT.len(), "blk.{il} attention rows");
        assert_eq!(c.positions(), GRAPH_PROMPT.len(), "blk.{il} counted once");
        assert!(c.recurrent.is_some(), "blk.{il} state");
    }
}

/// The paged backing agrees with the contiguous one, rows and state.
#[test]
fn paged_decode_matches_contiguous() {
    let d = load_graph_fixture(FH1);
    let store = std::sync::Arc::new(d.config.new_paged_kv(4, 8));
    let mut paged: Vec<frink_core::cache::PagedKvCache> = (0..d.config.n_layers)
        .map(|_| frink_core::cache::PagedKvCache::new())
        .collect();
    let mut contiguous = graph_caches(&d);
    let mut want = Vec::new();
    let mut got = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        want = d.forward_token(tok, pos, &mut contiguous);
        got = d
            .forward_token_paged(tok, pos, &mut paged, &store)
            .expect("8 blocks of 4 hold 6 positions");
    }
    common::assert_paged_matches_contiguous(&got, &want, "falcon_h1 logits");
    common::assert_close(&got, &FH1_GOLDEN, GRAPH_TOL, "falcon_h1 paged decode");
    let (p, c) = (
        paged[0].recurrent.as_ref().unwrap(),
        contiguous[0].recurrent.as_ref().unwrap(),
    );
    common::assert_paged_matches_contiguous(&p.conv, &c.conv, "falcon_h1 conv state");
    common::assert_paged_matches_contiguous(&p.ssm, &c.ssm, "falcon_h1 ssm state");
}

/// Both branches are visible: zeroing `ssm_out` or `wo` each moves the
/// logits, and the sum is a sum (neither branch is dropped).
#[test]
fn both_parallel_branches_reach_the_residual() {
    let mut d = load_graph_fixture(FH1);
    assert_decoder_matches_on_all_three_paths(&d, &FH1_GOLDEN, GRAPH_TOL, "baseline");
    let zero = |rows: usize, cols: usize| {
        frink_core::weight_matrix::WeightMatrix::F32(frink_core::Tensor::new(
            vec![0.0; rows * cols],
            vec![rows, cols],
        ))
    };
    let m = d.layers[1].attn.ssm.as_mut().unwrap().mamba2_mut().unwrap();
    let (rows, cols) = (m.out_proj.rows(), m.out_proj.cols());
    let saved = std::mem::replace(&mut m.out_proj, zero(rows, cols));
    let worst = worst_vs(&decode(&d), &FH1_GOLDEN);
    assert!(worst > 1e-2, "the Mamba-2 branch not seen: {worst}");
    d.layers[1]
        .attn
        .ssm
        .as_mut()
        .unwrap()
        .mamba2_mut()
        .unwrap()
        .out_proj = saved;
    assert_decoder_matches_on_all_three_paths(&d, &FH1_GOLDEN, GRAPH_TOL, "restored");
    let (rows, cols) = (
        d.layers[1].attn.o_proj.rows(),
        d.layers[1].attn.o_proj.cols(),
    );
    let saved = std::mem::replace(&mut d.layers[1].attn.o_proj, zero(rows, cols));
    let worst = worst_vs(&decode(&d), &FH1_GOLDEN);
    assert!(worst > 1e-2, "the attention branch not seen: {worst}");
    d.layers[1].attn.o_proj = saved;
}
