//! `modern-bert`, `neo-bert` and `nomic-bert-moe` with Q8_0 matrices, on the int-dot kernels
//! `frink` ships, against libllama's CPU: the fused QKV, the experts and
//! the FFNs quantize their activations as ggml's do.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL};
use frink_models::EmbeddingModel;

const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m";

const MODERN_GOLDEN: [f32; 64] = [
    0.319692,
    0.6393603,
    -0.06569458,
    -0.7112504,
    -0.009011795,
    0.82773536,
    0.47873273,
    -0.29709584,
    -0.24923266,
    -0.122027464,
    -0.023241686,
    -0.017180296,
    0.2216893,
    -0.10730148,
    0.060712542,
    0.37827647,
    -0.3128834,
    -0.17331578,
    -0.46914217,
    -0.64635986,
    -0.153292,
    0.0643297,
    0.29313213,
    -0.26793504,
    -0.21787088,
    -0.41836044,
    0.8062419,
    0.29883093,
    -0.29039553,
    -0.5935676,
    0.19029345,
    0.33106557,
    -0.75027335,
    0.0067432704,
    -0.78430974,
    -0.2116409,
    0.6284723,
    0.27584007,
    0.2976862,
    -0.619264,
    0.34019345,
    -0.11286615,
    0.18046837,
    -0.28967565,
    0.2474749,
    -0.15155236,
    0.2575747,
    0.45014173,
    -0.39748374,
    1.0037543,
    -0.09905298,
    -0.6728469,
    0.30525964,
    -0.4928624,
    0.25849327,
    0.31014824,
    -0.539422,
    0.12574917,
    0.62491024,
    -0.0715221,
    -0.02428512,
    0.23380728,
    -0.74689704,
    0.5052561,
];

const NEO_GOLDEN: [f32; 32] = [
    0.026914908,
    -0.20435593,
    0.041534863,
    -1.3491472,
    -1.1869943,
    -1.0897763,
    -0.072199695,
    0.01000953,
    -1.4105364,
    -0.31258047,
    -0.82851076,
    0.6011569,
    -0.34894803,
    0.44873375,
    0.18732792,
    1.0294235,
    0.5466771,
    0.44103712,
    -1.9266217,
    0.74525636,
    -0.080055475,
    0.8480532,
    0.78619,
    0.61758107,
    1.0229118,
    -0.27766556,
    -0.94236743,
    0.6498288,
    -0.58709913,
    0.19498457,
    -0.2141328,
    -0.50479364,
];

const MOE_GOLDEN: [f32; 64] = [
    -1.3345742,
    0.61350524,
    -0.85932434,
    0.66763055,
    0.4171283,
    0.7254579,
    1.169447,
    -0.4844557,
    0.49192724,
    0.9812564,
    1.4180038,
    0.67214113,
    -0.7561983,
    -0.93123806,
    0.6405946,
    -0.4326919,
    0.25244927,
    0.004287659,
    -1.0256982,
    -1.3724697,
    -1.3599154,
    -0.08950843,
    1.8831062,
    0.7543639,
    -0.625682,
    1.6589469,
    0.7953156,
    0.30415875,
    -0.20459686,
    1.6624627,
    0.11384413,
    -0.94135594,
    -0.7066072,
    -0.59276325,
    -1.8228276,
    1.4136791,
    -1.8599049,
    -0.7213129,
    -0.087380245,
    0.2703211,
    -3.4981163,
    2.359881,
    -0.674253,
    -0.2378643,
    -1.0906483,
    -0.032229077,
    -0.011211129,
    -0.14069915,
    0.5478127,
    0.9783518,
    0.47681662,
    -0.28943026,
    -1.6532147,
    0.45909426,
    2.7730172,
    -0.040077195,
    0.18572974,
    0.6916474,
    0.0119382,
    -0.67801434,
    -1.5605129,
    1.3942238,
    -0.900439,
    -0.14322254,
];

/// Without the kernels, or with one product's activations left in f32, the
/// answer is 1e-2 or more away.
#[test]
fn quantized_encoders_match_llama_cpp() {
    // A Metal build would send the products to the GPU.
    pin_backend(Backend::Cpu);
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for (name, text, golden) in [
        ("modern_bert_q8", LONG, &MODERN_GOLDEN[..]),
        ("neo_bert_q8", "hello hello [PAD]", &NEO_GOLDEN),
        ("nomic_bert_moe_q8", LONG, &MOE_GOLDEN),
    ] {
        let m = EmbeddingModel::from_gguf_path(graph_fixture_path(name)).expect("loads");
        let worst = worst_vs(&m.embed(text, false).expect("embeds"), golden);
        println!("{name}: max |delta| {worst:.3e}");
        assert!(worst < GELU_STEP_TOL, "{name}: {worst}");
    }
}
