//! `t5` and `t5encoder` with Q8_0 matrices on the int-dot kernels `frink`
//! ships, against libllama's CPU.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::engine_golden::{greedy, read_golden, STEPS};
use common::t5::try_load;
use common::{argmax, graph_fixture_path, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_models::EmbeddingModel;

const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m";

const ENCODER_GOLDEN: [f32; 64] = [
    -0.9709311,
    0.17411491,
    -0.9157973,
    0.50730073,
    -0.1895776,
    0.070509434,
    0.084437355,
    -0.46525577,
    -0.056715697,
    -0.09743211,
    -0.009162057,
    -0.83363473,
    0.5370565,
    -0.0538126,
    0.6435933,
    0.040702075,
    -0.8115437,
    1.250053,
    1.0406075,
    -0.16671021,
    -0.41340947,
    -1.5388736,
    -0.030014496,
    0.34357664,
    -0.49750364,
    -0.42469698,
    -0.35501873,
    0.41908854,
    0.057434984,
    0.02742928,
    -0.059826456,
    -0.7480575,
    -0.22194439,
    -0.45243624,
    0.423015,
    -0.41965,
    -0.1641236,
    -0.8568877,
    0.28495848,
    0.108015105,
    0.45051473,
    0.25619042,
    -0.014617416,
    0.25346446,
    0.3263518,
    -0.6459991,
    0.55671144,
    -0.980559,
    0.14961796,
    -0.62133986,
    -0.61133945,
    0.0010396056,
    -1.407035,
    -0.02256194,
    1.9214962,
    -0.9971921,
    0.29028636,
    -0.37177175,
    -0.33086705,
    0.98021436,
    -0.16461457,
    -0.35498324,
    0.29033086,
    0.057887875,
];

/// The one step (of 32) with an activation on the edge between two int8 steps,
/// which libllama itself rounds one way on x86 and the other on an arm64 Mac:
/// its two rows are 4.3e-2 apart there and at most 5e-7 at every other step.
/// With the file's f32 tensors changed by 3e-6 of their size the Mac's
/// libllama gives x86's row to 5e-7.
const ON_THE_EDGE: usize = 31;
const EDGE_TOL: f32 = 5e-2;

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
    let golden = read_golden("t5_q8");
    assert_eq!(golden.prompt, GRAPH_PROMPT);
    let rows = greedy(&engine, &GRAPH_PROMPT, &[], STEPS);
    assert_eq!(rows.len(), golden.logits.len());
    for (step, (row, want)) in rows.iter().zip(&golden.logits).enumerate() {
        let worst = worst_vs(row, want);
        let tol = if step == ON_THE_EDGE { EDGE_TOL } else { 2e-4 };
        assert!(worst < tol, "step {step}: {worst:e}");
        assert_eq!(argmax(row), golden.tokens[step], "step {step}");
    }
    let path = graph_fixture_path("t5encoder_q8");
    let encoder = EmbeddingModel::from_gguf_path(path).expect("loads");
    let worst = worst_vs(&encoder.embed(LONG, false).unwrap(), &ENCODER_GOLDEN);
    println!("t5encoder_q8: max |delta| {worst:.3e}");
    // libllama's own answer moves by 8.6e-4 on two of eight draws of the last
    // bits of the norms: an activation crosses into the next int8 step.
    assert!(worst < 1e-3, "{worst}");
}
