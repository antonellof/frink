//! The stream kernels held to the bit to ggml-metal's steps, each of which is
//! a kernel of its own there: a product, a sum and a difference are taken
//! here in `f32`, and what the device rounds its own way (a root, a quotient,
//! the sum over a simdgroup) is asked of it with upstream's line. Hardware
//! tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored steps_tests`.

use super::*;
use crate::bind::testing::{buf, launch, noise, read, run};
use crate::error_bound::{self as bound, close_and_upstreams, mul, sum, v, V};

const UPSTREAM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// The quotient (binbcast.metal) and its root (unary.metal).
kernel void altup_tests_div(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = a[i] / b[i];
}

kernel void altup_tests_sqrt(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = sqrt(a[i]);
}

// `kernel_sum_rows_f32_f32_4` (reduce.metal) of a row no wider than a
// simdgroup's fours.
kernel void altup_tests_sum(
    device const float4* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& fours [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    float4 sumf = simd_sum(lane < fours ? x[r * fours + lane] : float4(0.0f));
    sumf = simd_sum(lane == 0 ? sumf : float4(0.0f));
    if (lane == 0) out[r] = sumf[0] + sumf[1] + sumf[2] + sumf[3];
}
"#;

const ROWS: usize = 24;

fn div(a: &[f32], b: &[f32]) -> Vec<f32> {
    let (of, n) = ((UPSTREAM_SRC, "altup_tests_div"), a.len());
    launch(of, n.div_ceil(32), &[a, b], n, &[u(n)])
}

fn sqrt(a: &[f32]) -> Vec<f32> {
    let (of, n) = ((UPSTREAM_SRC, "altup_tests_sqrt"), a.len());
    launch(of, n.div_ceil(32), &[a], n, &[u(n)])
}

fn sums(x: &[f32], d: usize) -> Vec<f32> {
    let of = (UPSTREAM_SRC, "altup_tests_sum");
    launch(of, x.len() / d, &[x], x.len() / d, &[u(d / 4)])
}

/// [`sums`] in whatever order.
fn sums_of(x: &[V], d: usize) -> Vec<V> {
    x.chunks_exact(d).map(sum).collect()
}

/// `bufs` after the kernel `name`, by element or by row.
fn after(
    name: &'static str,
    bufs: &[&[f32]],
    consts: &[[u8; 4]],
    row: Option<usize>,
) -> Vec<Vec<f32>> {
    let mut got = Vec::new();
    run(|enc, dev| {
        let held: Vec<_> = bufs.iter().map(|v| buf(dev, v)).collect();
        let at: Vec<At<'_>> = held.iter().map(|b| At::of(b)).collect();
        match row {
            Some(d) => each_row(enc, dev, name, &at, consts, d, ROWS).unwrap(),
            None => {
                let n = bufs.iter().map(|b| b.len()).max().unwrap();
                each(enc, dev, name, &at, consts, n).unwrap();
            }
        }
        got = held;
    });
    got.iter()
        .zip(bufs)
        .map(|(b, v)| read(b, v.len()))
        .collect()
}

#[test]
#[ignore = "needs Metal"]
fn a_correction_and_a_join_round_every_step() {
    let d = 40;
    let plane = ROWS * d;
    let (predicted, active) = (noise(4 * plane, 1, 2.0), noise(plane, 2, 2.0));
    let coefs = noise(4 * ROWS, 3, 0.7);
    let of = |step: fn(f32, f32, f32) -> f32| -> Vec<f32> {
        let at = |i: usize| {
            let (s, at) = (i / plane, i % plane);
            let changed = active[at] - predicted[at];
            step(changed, coefs[at / d * 4 + s] + 1.0, predicted[i])
        };
        (0..4 * plane).map(at).collect()
    };
    let want = of(|a, b, c| a * b + c);
    assert_ne!(want, of(f32::mul_add));
    let out = vec![9.0; 4 * plane];
    let bufs = [&predicted[..], &active, &coefs, &out];
    let got = after("altup_correct", &bufs, &[u(d), u(plane)], None);
    assert_eq!(got[3], want, "altup_correct");

    let [h, attended, laurel] = [4, 5, 6].map(|seed| noise(plane, seed, 2.0));
    let by = 1.0 / 2f32.sqrt();
    let of = |step: fn(f32, f32, f32) -> f32| -> Vec<f32> {
        (0..plane)
            .map(|i| step(h[i], attended[i], laurel[i]) * by)
            .collect()
    };
    let want = of(|a, b, c| a + b + c);
    assert_ne!(want, of(|a, b, c| a + (b + c)));
    let got = after(
        "altup_join",
        &[&h, &attended, &laurel],
        &[f(by), u(plane)],
        None,
    );
    assert_eq!(got[0], want, "altup_join");
}

/// `calc_magnitude`, and a row made as long as another: SQR, SUM_ROWS, SQRT,
/// MUL, DIV.
#[test]
#[ignore = "needs Metal"]
fn a_length_is_a_sum_of_rounded_squares() {
    for d in [12, 40, 128] {
        let x = noise(ROWS * d, 7, 2.0);
        let squares: Vec<f32> = x.iter().map(|x| x * x).collect();
        let lengths = sqrt(&sums(&squares, d));
        let out = vec![9.0; ROWS];
        let got = after("altup_length", &[&x, &out], &[u(d)], Some(d));
        let exact: Vec<V> = squares.iter().copied().map(v).collect();
        let near: Vec<V> = sums_of(&exact, d).into_iter().map(bound::sqrt).collect();
        close_and_upstreams(&got[1], &near, &lengths, &format!("{d}: altup_length"));

        let want = noise(ROWS, 8, 3.0);
        let made: Vec<f32> = x.iter().enumerate().map(|(i, x)| x * want[i / d]).collect();
        let by: Vec<f32> = (0..x.len()).map(|i| lengths[i / d]).collect();
        let got = after("altup_to_length", &[&x, &want], &[u(d)], Some(d));
        let near: Vec<V> = (made.iter().enumerate())
            .map(|(i, x)| bound::div(v(*x), near[i / d]))
            .collect();
        let what = format!("{d}: altup_to_length");
        close_and_upstreams(&got[0], &near, &div(&made, &by), &what);
    }
}

/// `gaussian_topk`: MEAN, SUB, SQR, SUM_ROWS, SCALE, SQRT, SCALE, ADD, SUB,
/// RELU.
#[test]
#[ignore = "needs Metal"]
fn a_cutoff_is_made_of_rounded_steps() {
    let deviations = 0.37f32;
    for d in [12, 40, 128] {
        let x = noise(ROWS * d, 9, 2.0);
        let share = 1.0 / (d - 1) as f32;
        let mean = div(&sums(&x, d), &[d as f32; ROWS]);
        let each = |f: &dyn Fn(f32, usize) -> f32| -> Vec<f32> {
            x.iter().enumerate().map(|(i, x)| f(*x, i / d)).collect()
        };
        let squares = each(&|x, r| (x - mean[r]) * (x - mean[r]));
        let scaled: Vec<f32> = sums(&squares, d).iter().map(|s| s * share).collect();
        let deviation = sqrt(&scaled);
        let want = each(&|x, r| (x - (mean[r] + deviation[r] * deviations)).max(0.0));
        let fused = each(&|x, r| (x - deviation[r].mul_add(deviations, mean[r])).max(0.0));
        assert_ne!(want, fused, "{d}: tells nothing");
        let consts = [u(d), f(deviations), f(share)];
        let got = after("altup_sparsify", &[&x], &consts, Some(d));
        let exact: Vec<V> = x.iter().copied().map(v).collect();
        let by = bound::div(v(1.0), v(d as f32));
        let means: Vec<V> = sums_of(&exact, d).iter().map(|s| mul(*s, by)).collect();
        let less = |a: V, b: V| sum(&[a, V(-b.0, b.1)]);
        let squares: Vec<V> = (exact.iter().enumerate())
            .map(|(i, x)| less(*x, means[i / d]))
            .map(|off| mul(off, off))
            .collect();
        let cutoffs: Vec<V> = (sums_of(&squares, d).iter().zip(&means))
            .map(|(s, mean)| {
                let deviation = bound::sqrt(mul(*s, v(share)));
                sum(&[*mean, mul(deviation, v(deviations))])
            })
            .collect();
        let near: Vec<V> = (exact.iter().enumerate())
            .map(|(i, x)| less(*x, cutoffs[i / d]))
            .map(|over| V(over.0.max(0.0), over.1))
            .collect();
        close_and_upstreams(&got[0], &near, &want, &format!("{d}"));
    }
}
