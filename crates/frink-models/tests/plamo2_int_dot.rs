//! PLaMo-2 with a Q8_0 `ssm_out`, checked against llama.cpp.
//!
//! A quantized product rounds its activations to int8 with a scale kept in
//! a half. PLaMo-2's SSM output can pass that range, so `plamo2.cpp:412-425`
//! divides each token by its mean magnitude first and multiplies the result
//! back. The fixture's activations are past the range.
//!
//! The int8 kernels are a process-wide switch read once, so this file holds
//! exactly ONE test.

mod common;
use common::assert_all_three_paths_match;

/// libllama over `plamo2_q8_out_tiny`.
const P2_Q8_OUT_GOLDEN: [f32; 48] = [
    -2.60292864,
    -1.1947329,
    0.572225809,
    -1.76148069,
    -0.303655744,
    1.83117402,
    0.332205713,
    -1.06291473,
    1.56166458,
    0.55549258,
    0.279429048,
    1.10183287,
    0.09821105,
    1.73867476,
    0.288745642,
    1.18842316,
    -0.746880949,
    0.883016884,
    0.895491123,
    -0.353530645,
    1.88789833,
    0.485586166,
    -0.120288134,
    2.5934236,
    0.0440039039,
    0.583927631,
    1.22820175,
    0.36548835,
    0.218599349,
    0.533697963,
    -0.461603582,
    -1.2357527,
    -0.105626583,
    1.5662626,
    -1.01358366,
    -1.37374914,
    1.55483758,
    0.392527074,
    -1.15273452,
    0.518394351,
    -0.509069204,
    -0.466910779,
    -1.67837,
    0.750430346,
    0.510988951,
    1.37677729,
    -0.239924729,
    -1.92031491,
];

/// Sabotage: skip the division, and the activation scale overflows its
/// half.
#[test]
fn a_quantized_ssm_out_keeps_its_input_in_range() {
    frink_core::weight_matrix::default_cpu_int_dot_on();
    assert!(frink_core::weight_matrix::cpu_int_dot_enabled());
    assert_all_three_paths_match("plamo2_q8_out", &P2_Q8_OUT_GOLDEN);
}
