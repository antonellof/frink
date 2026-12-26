//! A safe kernel never reads past the activations it is given.
//!
//! The dot products load through raw pointers, sized by the weight row.
//! Given activations one block short, cut from a longer buffer, each may
//! panic or stop early, and may not answer from what lies past the end:
//! its answer must not move when only that does. Run it in release,
//! where a `debug_assert` is no check.

use frink_quant::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Whether the answer of `dot` follows a value past the end of its input.
fn reads_past(dot: impl Fn(f32) -> f32) -> bool {
    let with = |past| catch_unwind(AssertUnwindSafe(|| dot(past))).ok();
    match (with(1.0), with(-1.0)) {
        (Some(a), Some(b)) => a.to_bits() != b.to_bits(),
        _ => false,
    }
}

/// Two blocks of plain weights: small bytes, scales that are finite.
fn row(block: usize) -> Vec<u8> {
    (0..2 * block).map(|i| [0x11, 0x3c][i % 2]).collect()
}

/// `n` elements in use and `n` more of `past` behind them.
fn floats(n: usize, past: f32) -> Vec<f32> {
    let mut x = vec![0.5; n];
    x.resize(2 * n, past);
    x
}

type F32Dot = fn(&[u8], &[f32]) -> f32;

#[test]
fn f32_dots_stay_inside_x() {
    let dots: &[(&str, F32Dot, usize, usize)] = &[
        ("q4_0", dot_q4_0_f32, 18, 32),
        ("q4_1", dot_q4_1_f32, 20, 32),
        ("q5_0", dot_q5_0_f32, 22, 32),
        ("q5_1", dot_q5_1_f32, 24, 32),
        ("q8_0", dot_q8_0_f32, 34, 32),
        ("q8_1", dot_q8_1_f32, 36, 32),
        ("q2_k", dot_q2_k_f32, 84, 256),
        ("q3_k", dot_q3_k_f32, 110, 256),
        ("q4_k", dot_q4_k_f32, 144, 256),
        ("q5_k", dot_q5_k_f32, 176, 256),
        ("q6_k", dot_q6_k_f32, 210, 256),
        ("iq4_nl", dot_iq4_nl_f32, 18, 32),
        ("iq4_xs", dot_iq4_xs_f32, 136, 256),
        ("iq1_s", dot_iq1_s_f32, 50, 256),
        ("iq2_xxs", dot_iq2_xxs_f32, 66, 256),
        ("iq3_xxs", dot_iq3_xxs_f32, 98, 256),
        ("iq2_xs", dot_iq2_xs_f32, 74, 256),
        ("iq2_s", dot_iq2_s_f32, 82, 256),
        ("iq3_s", dot_iq3_s_f32, 110, 256),
        ("iq1_m", dot_iq1_m_f32, 56, 256),
        ("mxfp4", dot_mxfp4_gguf_f32, 17, 32),
        (
            "mxfp4 rows",
            |r, x| dot_mxfp4_row_f32(&r[..32], &[127; 2], x),
            16,
            32,
        ),
    ];
    let past: Vec<_> = dots
        .iter()
        .filter(|(_, dot, bytes, n)| reads_past(|v| dot(&row(*bytes), &floats(*n, v)[..*n])))
        .map(|d| d.0)
        .collect();
    assert!(past.is_empty(), "read past the end of x: {past:?}");
}

type Q8Dot = fn(&[u8], &Q8Activations) -> f32;

/// Two blocks quantized, then cut to one. The second stays in the
/// allocation, so reading it is seen and does no harm.
fn q8(past: f32) -> Q8Activations {
    let mut act = quantize_activations_q8(&floats(32, past));
    act.q.truncate(32);
    act.d.truncate(1);
    act.s.truncate(1);
    act
}

#[test]
fn q8_dots_stay_inside_the_activations() {
    let dots: &[(&str, Q8Dot, usize)] = &[
        ("q4_0", dot_q4_0_q8, 18),
        ("q4_0 2row", |r, a| dot_q4_0_q8_2row(r, r, a).0, 18),
        ("q4_1", dot_q4_1_q8, 20),
        ("q5_0", dot_q5_0_q8, 22),
        ("q5_1", dot_q5_1_q8, 24),
        ("q8_0", dot_q8_0_q8, 34),
        ("iq4_nl", dot_iq4_nl_q8, 18),
        ("mxfp4", dot_mxfp4_q8, 17),
    ];
    let past: Vec<_> = dots
        .iter()
        .filter(|(_, dot, bytes)| reads_past(|v| dot(&row(*bytes), &q8(v))))
        .map(|d| d.0)
        .collect();
    assert!(past.is_empty(), "read past the activations: {past:?}");
}

type Q8KDot = fn(&[u8], &Q8KActivations) -> f32;

fn q8_k(past: f32) -> Q8KActivations {
    let mut act = quantize_activations_q8_k(&floats(256, past));
    act.q.truncate(256);
    act.d.truncate(1);
    act.bsums.truncate(16);
    act
}

#[test]
fn q8_k_dots_stay_inside_the_activations() {
    let dots: &[(&str, Q8KDot, usize)] = &[
        ("q2_k", dot_q2_k_q8_k, 84),
        ("q3_k", dot_q3_k_q8_k, 110),
        ("q4_k", dot_q4_k_q8, 144),
        ("q5_k", dot_q5_k_q8, 176),
        ("q6_k", dot_q6_k_q8, 210),
        ("iq4_xs", dot_iq4_xs_q8_k, 136),
        ("iq2_xxs", dot_iq2_xxs_q8_k, 66),
        ("iq2_xs", dot_iq2_xs_q8_k, 74),
        ("iq2_s", dot_iq2_s_q8_k, 82),
        ("iq3_xxs", dot_iq3_xxs_q8_k, 98),
        ("iq3_s", dot_iq3_s_q8_k, 110),
        ("iq1_s", dot_iq1_s_q8_k, 50),
        ("iq1_m", dot_iq1_m_q8_k, 56),
    ];
    let past: Vec<_> = dots
        .iter()
        .filter(|(_, dot, bytes)| reads_past(|v| dot(&row(*bytes), &q8_k(v))))
        .map(|d| d.0)
        .collect();
    assert!(past.is_empty(), "read past the activations: {past:?}");
}
