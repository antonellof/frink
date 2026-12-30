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
    0.31959426,
    0.6390211,
    -0.065717995,
    -0.71129644,
    -0.00903406,
    0.82764125,
    0.478864,
    -0.29711133,
    -0.2493164,
    -0.122061566,
    -0.02321377,
    -0.017219082,
    0.2218944,
    -0.10740048,
    0.060517997,
    0.37836596,
    -0.31280217,
    -0.17344365,
    -0.4690911,
    -0.6462965,
    -0.153335,
    0.06434968,
    0.2931482,
    -0.26789558,
    -0.21773432,
    -0.41831404,
    0.8062526,
    0.2988245,
    -0.29042503,
    -0.59344125,
    0.19042763,
    0.3308887,
    -0.75018287,
    0.0067687705,
    -0.7840627,
    -0.21170557,
    0.62828493,
    0.27593184,
    0.29764938,
    -0.6192303,
    0.34021068,
    -0.11290515,
    0.18046534,
    -0.28962398,
    0.24764182,
    -0.1516018,
    0.25765684,
    0.45036787,
    -0.39745846,
    1.0035611,
    -0.09905477,
    -0.6728808,
    0.305272,
    -0.49269295,
    0.2584216,
    0.31009483,
    -0.5393847,
    0.12551095,
    0.6249263,
    -0.07156293,
    -0.024433594,
    0.23383096,
    -0.7467935,
    0.50520384,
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
