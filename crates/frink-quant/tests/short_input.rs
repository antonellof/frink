//! A safe kernel never reads past the activations it is given.
//!
//! The dot products load through raw pointers, sized by the weight row.
//! Given activations one block short, cut from a longer buffer, each may
//! panic or stop early, and may not answer from what lies past the end:
//! its answer must not move when only that does. Run it in release,
//! where a `debug_assert` is no check.

use frink_quant::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Whether the answer of `kernel` follows a value past the end of its input.
fn reads_past<T: PartialEq>(kernel: impl Fn(f32) -> T) -> bool {
    let with = |past| catch_unwind(AssertUnwindSafe(|| kernel(past))).ok();
    match (with(1.0), with(-3.0)) {
        (Some(a), Some(b)) => a != b,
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

/// Which part of the activations is a block short.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Short {
    Quants,
    Scales,
    Sums,
}

const PARTS: [Short; 3] = [Short::Quants, Short::Scales, Short::Sums];

/// `v` cut to half, which leaves the other half in its allocation: a
/// kernel that reads it is seen and does no harm.
fn cut<T>(mut v: Vec<T>) -> Vec<T> {
    v.truncate(v.len() / 2);
    v
}

/// `$make(0.5)` with one field from `$make(past)`, cut. Only what lies
/// past the end of that field follows `past`.
macro_rules! one_short {
    ($name:ident, $ty:ty, $make:expr, $quants:ident, $sums:ident) => {
        fn $name(short: Short, past: f32) -> $ty {
            let make: fn(f32) -> $ty = $make;
            let (mut base, other) = (make(0.5), make(past));
            match short {
                Short::Quants => base.$quants = cut(other.$quants),
                Short::Scales => base.d = cut(other.d),
                Short::Sums => base.$sums = cut(other.$sums),
            }
            base
        }
    };
}

fn whole_q8(past: f32) -> Q8Activations {
    quantize_activations_q8(&floats(32, past))
}

fn whole_q8_k(past: f32) -> Q8KActivations {
    quantize_activations_q8_k(&floats(256, past))
}

one_short!(q8, Q8Activations, whole_q8, q, s);
one_short!(q8_k, Q8KActivations, whole_q8_k, q, bsums);
one_short!(
    q8_tile,
    Q8ActsX4,
    |v| prepare_q8_acts_x4(&vec![whole_q8(v); 4], 64),
    qs,
    d
);
one_short!(
    q8_k_tile,
    Q8KActsX4,
    |v| prepare_q8_k_acts_x4(&vec![whole_q8_k(v); 4], 512),
    qs,
    bsums
);

/// The kernels of `$list` that read past `$act` with one part cut.
macro_rules! short_acts {
    ($act:ident, [$(($name:expr, $kernel:expr)),+ $(,)?]) => {{
        let mut past = Vec::new();
        for part in PARTS {
            $(if reads_past(|v| $kernel(&$act(part, v))) {
                past.push(format!("{} ({part:?})", $name));
            })+
        }
        past
    }};
}

#[test]
fn integer_dots_stay_inside_the_activations() {
    let mut past = short_acts!(
        q8,
        [
            ("q4_0", |a: &_| dot_q4_0_q8(&row(18), a)),
            ("q4_0 2row", |a: &_| dot_q4_0_q8_2row(&row(18), &row(18), a)
                .0),
            ("q4_1", |a: &_| dot_q4_1_q8(&row(20), a)),
            ("q5_0", |a: &_| dot_q5_0_q8(&row(22), a)),
            ("q5_1", |a: &_| dot_q5_1_q8(&row(24), a)),
            ("q8_0", |a: &_| dot_q8_0_q8(&row(34), a)),
            ("iq4_nl", |a: &_| dot_iq4_nl_q8(&row(18), a)),
            ("iq4_nl repacked", |a: &_| dot_iq4_nl_q8_repacked(
                &row(18),
                a
            )),
            ("mxfp4", |a: &_| dot_mxfp4_q8(&row(17), a)),
            ("mxfp4 repacked", |a: &_| dot_mxfp4_q8_repacked(&row(17), a)),
        ]
    );
    past.extend(short_acts!(
        q8_k,
        [
            ("q2_k", |a: &_| dot_q2_k_q8_k(&row(84), a)),
            ("q3_k", |a: &_| dot_q3_k_q8_k(&row(110), a)),
            ("q4_k", |a: &_| dot_q4_k_q8(&row(144), a)),
            ("q5_k", |a: &_| dot_q5_k_q8(&row(176), a)),
            ("q6_k", |a: &_| dot_q6_k_q8(&row(210), a)),
            ("iq4_xs", |a: &_| dot_iq4_xs_q8_k(&row(136), a)),
            ("iq2_xxs", |a: &_| dot_iq2_xxs_q8_k(&row(66), a)),
            ("iq2_xs", |a: &_| dot_iq2_xs_q8_k(&row(74), a)),
            ("iq2_s", |a: &_| dot_iq2_s_q8_k(&row(82), a)),
            ("iq3_xxs", |a: &_| dot_iq3_xxs_q8_k(&row(98), a)),
            ("iq3_s", |a: &_| dot_iq3_s_q8_k(&row(110), a)),
            ("iq1_s", |a: &_| dot_iq1_s_q8_k(&row(50), a)),
            ("iq1_m", |a: &_| dot_iq1_m_q8_k(&row(56), a)),
            ("tq1_0", |a: &_| dot_tq1_0_q8_k(&row(54), a)),
            ("q5_k row", |a: &Q8KActivations| {
                let mut out = [0.0; 2];
                gemm_q5_k_q8_row(&row(176), &[a.clone(), a.clone()], &mut out);
                out
            }),
            ("q6_k row", |a: &Q8KActivations| {
                let mut out = [0.0; 2];
                gemm_q6_k_q8_row(
                    &row(210),
                    &[a.clone(), a.clone()],
                    Q6KClose::Fused,
                    &mut out,
                );
                out
            }),
        ]
    ));
    assert!(past.is_empty(), "read past the activations: {past:#?}");
}

/// Every entry of one interleaved format, against short activations, a
/// short quad and short weights.
macro_rules! packed_format {
    ($past:ident, $name:literal, $act:ident, $whole:ident, $tile:ident, $cols:expr, $block:expr, $rows:expr,
     $gemv:ident, $gemv_group:ident, $gemm_group:ident, $gemm_x4:ident $(, $gemv_x4:ident)?) => {
        for interleave in [4, 8] {
            $past.extend(short_acts!($act, [
                (format!("{} gemv/{interleave}", $name), |a: &_| {
                    let mut out = vec![0.0f32; $rows];
                    $gemv(&row($block), a, $cols, 1, interleave, &mut out);
                    out
                }),
                (format!("{} gemv group/{interleave}", $name), |a: &_| {
                    let mut out = vec![0.0f32; $rows];
                    $gemv_group(&row($block), 0, a, $cols, interleave, &mut out);
                    out
                }),
            ]));
            for part in PARTS {
                if reads_past(|v| {
                    let mut out = vec![0.0f32; $rows * 2];
                    let acts = [$act(part, v), $act(part, v)];
                    $gemm_group(&row($block), 0, &acts, $cols, interleave, &mut out);
                    out
                }) {
                    $past.push(format!("{} gemm group/{interleave} ({part:?})", $name));
                }
            }
            // Two row groups asked for, one there.
            if reads_past(|v| {
                let mut packed = row($block);
                let end = packed.len();
                packed.extend(row($block).iter().map(|b| if v > 0.0 { *b } else { b ^ 2 }));
                let mut out = vec![0.0f32; $rows * 2];
                $gemv(&packed[..end], &$whole(0.5), $cols, 2, interleave, &mut out);
                out
            }) {
                $past.push(format!("{} gemv/{interleave} (weights)", $name));
            }
        }
        $past.extend(short_acts!($tile, [
            (format!("{} gemm x4", $name), |t: &_| {
                let mut out = vec![0.0f32; $rows * 4];
                $gemm_x4(&row($block), 0, t, $cols, 8, AccelX4::detect(), &mut out);
                out
            }),
            $((format!("{} gemv x4", $name), |t: &_| {
                let mut out = vec![0.0f32; $rows * 4];
                $gemv_x4(&row($block), 0, t, $cols, AccelX4::detect(), &mut out);
                out
            }),)?
        ]));
    };
}

/// The crate keeps this format's many-group entry to itself.
fn gemv_q4_0x4(
    packed: &[u8],
    act: &Q8Activations,
    cols: usize,
    groups: usize,
    interleave: usize,
    out: &mut [f32],
) {
    for group in 0..groups {
        let out = &mut out[4 * group..][..4];
        gemv_q4_0x4_group(packed, group, act, cols, interleave, out);
    }
}

#[test]
fn interleaved_kernels_stay_inside_their_inputs() {
    let mut past: Vec<String> = Vec::new();
    packed_format!(
        past,
        "q4_0x4",
        q8,
        whole_q8,
        q8_tile,
        64,
        Q4_0X4_BLOCK_BYTES,
        4,
        gemv_q4_0x4,
        gemv_q4_0x4_group,
        gemm_q4_0x4_group,
        gemm_q4_0x4_group_x4_on
    );
    packed_format!(
        past,
        "q8_0x4",
        q8,
        whole_q8,
        q8_tile,
        64,
        Q8_0X4_BLOCK_BYTES,
        4,
        gemv_q8_0x4_q8_0,
        gemv_q8_0x4_group,
        gemm_q8_0x4_group,
        gemm_q8_0x4_group_x4_on
    );
    packed_format!(
        past,
        "q4_kx8",
        q8_k,
        whole_q8_k,
        q8_k_tile,
        512,
        Q4_KX8_BLOCK_BYTES,
        8,
        gemv_q4_kx8_q8_k,
        gemv_q4_kx8_group,
        gemm_q4_kx8_group,
        gemm_q4_kx8_group_x4_on,
        gemv_q4_kx8_group_x4_on
    );
    packed_format!(
        past,
        "q5_kx8",
        q8_k,
        whole_q8_k,
        q8_k_tile,
        512,
        Q5_KX8_BLOCK_BYTES,
        8,
        gemv_q5_kx8_q8_k,
        gemv_q5_kx8_group,
        gemm_q5_kx8_group,
        gemm_q5_kx8_group_x4_on,
        gemv_q5_kx8_group_x4_on
    );
    packed_format!(
        past,
        "q6_kx8",
        q8_k,
        whole_q8_k,
        q8_k_tile,
        512,
        Q6_KX8_BLOCK_BYTES,
        8,
        gemv_q6_kx8_q8_k,
        gemv_q6_kx8_group,
        gemm_q6_kx8_group,
        gemm_q6_kx8_group_x4_on,
        gemv_q6_kx8_group_x4_on
    );
    assert!(past.is_empty(), "read past their inputs: {past:#?}");
}

/// The kernel choice is a public enum, so safe code can name one this
/// host does not have.
#[test]
fn a_kernel_the_host_lacks_is_refused() {
    let tile = prepare_q8_acts_x4(&vec![whole_q8(0.5); 4], 64);
    for accel in [AccelX4::NeonI8mm, AccelX4::Avx2] {
        if accel == AccelX4::detect() {
            continue;
        }
        let run = || {
            let mut out = [0.0; 16];
            gemm_q4_0x4_group_x4_on(&row(Q4_0X4_BLOCK_BYTES), 0, &tile, 64, 8, accel, &mut out);
        };
        assert!(catch_unwind(AssertUnwindSafe(run)).is_err(), "{accel:?}");
    }
}
