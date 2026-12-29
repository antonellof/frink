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
    -2.6029286,
    -1.1947329,
    0.5722258,
    -1.7614807,
    -0.30365574,
    1.831174,
    0.3322057,
    -1.0629147,
    1.5616646,
    0.5554926,
    0.27942905,
    1.1018329,
    0.09821105,
    1.7386748,
    0.28874564,
    1.1884232,
    -0.74688095,
    0.8830169,
    0.8954911,
    -0.35353065,
    1.8878983,
    0.48558617,
    -0.12028813,
    2.5934236,
    0.044003904,
    0.58392763,
    1.2282017,
    0.36548835,
    0.21859935,
    0.53369796,
    -0.46160358,
    -1.2357527,
    -0.10562658,
    1.5662626,
    -1.0135837,
    -1.3737491,
    1.5548376,
    0.39252707,
    -1.1527345,
    0.51839435,
    -0.5090692,
    -0.46691078,
    -1.67837,
    0.75043035,
    0.51098895,
    1.3767773,
    -0.23992473,
    -1.9203149,
];

/// Sabotage: skip the division, and the activation scale overflows its
/// half.
#[test]
fn a_quantized_ssm_out_keeps_its_input_in_range() {
    frink_core::weight_matrix::default_cpu_int_dot_on();
    assert!(frink_core::weight_matrix::cpu_int_dot_enabled());
    assert_all_three_paths_match("plamo2_q8_out", &P2_Q8_OUT_GOLDEN);
}
