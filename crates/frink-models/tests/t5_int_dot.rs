//! `t5` and `t5encoder` with Q8_0 matrices on the int-dot kernels `frink`
//! ships, against libllama's CPU.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::t5::try_load;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_models::EmbeddingModel;

const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m";

const ENCODER_GOLDEN: [f32; 64] = [
    -0.97056794,
    0.17383645,
    -0.9158247,
    0.5072726,
    -0.18968925,
    0.07060589,
    0.08476356,
    -0.4650942,
    -0.056395326,
    -0.097604215,
    -0.009205993,
    -0.8337126,
    0.53694546,
    -0.053708836,
    0.64377433,
    0.040909,
    -0.81179595,
    1.2500241,
    1.0398529,
    -0.16681667,
    -0.41337034,
    -1.5386565,
    -0.030010024,
    0.34426814,
    -0.49768642,
    -0.42470664,
    -0.35541213,
    0.41897592,
    0.0576102,
    0.028051242,
    -0.05975976,
    -0.748066,
    -0.22187972,
    -0.45223257,
    0.42243016,
    -0.4196296,
    -0.16424683,
    -0.8564574,
    0.28494713,
    0.10797783,
    0.45068333,
    0.2563604,
    -0.014199911,
    0.25337267,
    0.32681096,
    -0.64603055,
    0.556659,
    -0.9799762,
    0.149495,
    -0.62100583,
    -0.6113079,
    0.0014329359,
    -1.4076343,
    -0.022257391,
    1.9209908,
    -0.99728703,
    0.29037666,
    -0.37219542,
    -0.33088717,
    0.97977453,
    -0.1645882,
    -0.35506132,
    0.29003078,
    0.05783073,
];

#[test]
fn quantized_t5_matches_llama_cpp() {
    // A Metal build would send the products to the GPU.
    pin_backend(Backend::Cpu);
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let engine = try_load("t5_q8").expect("loads");
    assert_engine_matches_golden(&engine, "t5_q8", &GRAPH_PROMPT, &[], 2e-4);
    let path = graph_fixture_path("t5encoder_q8");
    let encoder = EmbeddingModel::from_gguf_path(path).expect("loads");
    let worst = worst_vs(&encoder.embed(LONG, false).unwrap(), &ENCODER_GOLDEN);
    println!("t5encoder_q8: max |delta| {worst:.3e}");
    // libllama's own answer moves by 8.6e-4 on two of eight draws of the last
    // bits of the norms: an activation crosses into the next int8 step.
    assert!(worst < 1e-3, "{worst}");
}
