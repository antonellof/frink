//! What of a Mamba-2 block is an operation of its own upstream is rounded by
//! itself, to the bit, on inputs that tell one rounding from two. Hardware
//! tests, `#[ignore]`d: `cargo test -p frink-metal --features metal --
//! --ignored ssm_decode`.

use super::*;
use crate::bind::testing::{buf, launch, noise, read, run, Buf};
use crate::bind::{f, u};
use crate::ssm_scan::{encode_scan, ScanOperands, ScanShape};

/// `got` is `two`, and `one` is what the same inputs give where the compiler
/// is free.
fn rounded_twice(got: &[f32], want: impl Iterator<Item = (f32, f32)>, what: &str) {
    let (two, one): (Vec<f32>, Vec<f32>) = want.unzip();
    assert_ne!(two, one, "{what}: cannot tell one rounding from two");
    assert_eq!(got, two, "{what}");
}

/// The bias of the convolution is an ADD after it, in a token's kernel and in
/// a batch's. One tap is not zero, and the sums are so large that the SiLU
/// leaves them as they are.
#[test]
#[ignore = "needs Metal"]
fn the_convolutions_bias_is_added_to_a_rounded_sum() {
    const D_CONV: usize = 4;
    let width = 50usize;
    let bias: Vec<f32> = noise(width, 2, 1.0).iter().map(|b| b + 40.0).collect();
    let mut taps = vec![0.0f32; width * D_CONV];
    let last: Vec<f32> = noise(width, 3, 0.4).iter().map(|t| t + 1.0).collect();
    for (c, t) in last.iter().enumerate() {
        taps[c * D_CONV + D_CONV - 1] = *t;
    }
    for rows in [1usize, 40] {
        let x: Vec<f32> = noise(rows * width, 1, 1.0)
            .iter()
            .map(|x| x + 3.0)
            .collect();
        let mut got: Option<Buf> = None;
        run(|enc, dev| {
            let state = buf(dev, &vec![0.0; (D_CONV - 1) * width]);
            let [taps, bias, x] = [&taps, &bias, &x].map(|x| buf(dev, x));
            let out = buf(dev, &vec![9.0; rows * width]);
            let x = (&*x, 0);
            encode_conv_bias_silu(
                enc, dev, &state, &taps, &bias, D_CONV, x, width, &out, width, rows,
            )
            .unwrap();
            got = Some(out);
        });
        let want = x.iter().enumerate().map(|(i, x)| {
            let (t, b) = (last[i % width], bias[i % width]);
            (x * t + b, x.mul_add(t, b))
        });
        rounded_twice(&read(&got.unwrap(), x.len()), want, &format!("{rows} rows"));
    }
}

/// `x * D` is a MUL and its sum with `y` an ADD. `silu(64)` is 64.
#[test]
#[ignore = "needs Metal"]
fn the_skip_is_rounded_before_its_sum() {
    let (rows, n, head_dim) = (3usize, 48usize, 12usize);
    let (y, x) = (noise(rows * n, 1, 2.0), noise(rows * n, 2, 2.0));
    let d = noise(n / head_dim, 3, 1.0);
    let mut got: Option<Buf> = None;
    run(|enc, dev| {
        let out = buf(dev, &y);
        let [x, z, d] = [&x, &vec![64.0; rows * n], &d].map(|x| buf(dev, x));
        encode_skip_gate(
            enc,
            dev,
            &out,
            (&x, 0, n),
            (&z, 0, n),
            &d,
            n,
            head_dim,
            rows,
        )
        .unwrap();
        got = Some(out);
    });
    let want = (0..rows * n).map(|i| {
        let d = d[i % n / head_dim];
        ((y[i] + x[i] * d) * 64.0, x[i].mul_add(d, y[i]) * 64.0)
    });
    rounded_twice(&read(&got.unwrap(), rows * n), want, "the skip");
}

const SCAN: (usize, usize) = (2, 32);

/// One row through the scan: every state `state`, `b` and 1 for one `B` and
/// its `C` and 0 for the others, so that the answer is that one state.
fn scan_one(state: f32, x: &[f32], b: f32, dt: [f32; 2], d_state: usize) -> Vec<f32> {
    let (n_head, head_dim) = SCAN;
    let n = n_head * head_dim;
    let mut got: Option<Buf> = None;
    run(|enc, dev| {
        let mut bc = vec![0.0f32; 2 * d_state];
        (bc[3], bc[d_state + 3]) = (b, 1.0);
        let held = [x, &bc, &dt, &[-0.37; 2]].map(|x| buf(dev, x));
        let [x, bc, dt, a] = held.each_ref();
        let state = buf(dev, &vec![state; n * d_state]);
        let y = buf(dev, &vec![9.0; n]);
        let shape = ScanShape {
            n_head,
            head_dim,
            d_state,
            n_group: 1,
        };
        let of = ScanOperands {
            state: &state,
            x: (x, 0),
            bc: (bc, 0),
            x_stride: n,
            bc_stride: 2 * d_state,
            dt: (dt, 0),
            dt_stride: n_head,
            dt_bias: None,
            a,
            per_state: false,
            y: &y,
            rows: 1,
        };
        encode_scan(enc, dev, shape, of).unwrap();
        got = Some(y);
    });
    read(&got.unwrap(), n)
}

/// The scan's `x * dt` is rounded before it meets `B`, in the arm of one
/// simdgroup and in the one of several. Above 20 the softplus is its input.
#[test]
#[ignore = "needs Metal"]
fn the_scans_input_is_rounded_before_b() {
    let (x, b, dt) = (noise(SCAN.0 * SCAN.1, 1, 2.0), 1.3f32, [21.7f32, 33.1]);
    for d_state in [8usize, 64] {
        let want = x.iter().enumerate().map(|(i, x)| {
            let dt = dt[i / SCAN.1];
            (b * (x * dt), b * x * dt)
        });
        let got = scan_one(0.0, &x, b, dt, d_state);
        rounded_twice(&got, want, &format!("{d_state} states"));
    }
}

/// Of a step's two products the decay's is the fused one, as in
/// kernel_ssm_scan_f32, and the input's is rounded.
#[test]
#[ignore = "needs Metal"]
fn a_step_of_the_scan_fuses_the_decay() {
    let (x, b, dt) = (noise(SCAN.0 * SCAN.1, 1, 2.0), 1.3f32, [0.4f32, 1.1]);
    for d_state in [8usize, 64] {
        // The decay, and the input's product, as the kernel has them.
        let decay = scan_one(1.0, &x, 0.0, dt, d_state);
        let taken = scan_one(0.0, &x, 1.0, dt, d_state);
        let state = 0.77f32;
        let want = decay.iter().zip(&taken).map(|(d, x)| {
            let other = b.mul_add(*x, state * d);
            (state.mul_add(*d, b * x), other)
        });
        let got = scan_one(state, &x, b, dt, d_state);
        rounded_twice(&got, want, &format!("{d_state} states"));
    }
}

/// ggml-metal's own sums, one simdgroup: `kernel_ssm_conv_f32_f32(_4)` with
/// the SiLU after it (ssm.metal), and `kernel_rms_norm_mul_f32(_4)`
/// (norm.metal). `wide` is 4 or 1.
const UPSTREAM: &str = r#"
#include <metal_stdlib>
using namespace metal;

static inline float4 four(device const float* x, uint step) {
    return float4(x[0], x[step], x[2u * step], x[3u * step]);
}

// `x` is `[d_conv - 1 + rows][width]`, `taps` `[width][d_conv]`.
kernel void ssm_tests_conv(
    device const float* x [[buffer(0)]],
    device const float* taps [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& d_conv [[buffer(4)]],
    constant uint& wide [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    device const float* s = x + i;
    device const float* c = taps + (i % width) * d_conv;
    float sumf = 0.0f;
    if (wide == 4u) {
        for (uint j = 0u; j < d_conv; j += 4u) {
            sumf += dot(four(s + j * width, width), four(c + j, 1u));
        }
    } else {
        for (uint j = 0u; j < d_conv; ++j) sumf += s[j * width] * c[j];
    }
    out[i] = sumf / (1.0f + exp(-sumf));
}

// A group of `gw` floats to a threadgroup.
kernel void ssm_tests_norm(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& gw [[buffer(3)]],
    constant uint& wide [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const float* row = x + tg * gw;
    float sumf = 0.0f;
    if (wide == 4u) {
        for (uint i = lane; i < gw / 4u; i += 32u) {
            sumf += dot(four(row + 4u * i, 1u), four(row + 4u * i, 1u));
        }
    } else {
        for (uint i = lane; i < gw; i += 32u) sumf += row[i] * row[i];
    }
    const float mean = simd_sum(sumf) / float(gw);
    const float scale = 1.0f / sqrt(mean + eps);
    for (uint i = lane; i < gw; i += 32u) {
        out[tg * gw + i] = (row[i] * scale) * weight[tg * gw + i];
    }
}
"#;

/// The taps go in by fours where they can, in a token's kernel and in a
/// batch's, as in `kernel_ssm_conv_f32_f32_4`, or else one by one.
#[test]
#[ignore = "needs Metal"]
fn a_window_is_summed_in_upstreams_order() {
    let width = 50usize;
    for d_conv in [3usize, 4, 8] {
        let taps = noise(width * d_conv, 1, 1.0);
        for rows in [1usize, 40] {
            let n = rows * width;
            let x = noise(n, 2, 2.0);
            let held = noise((d_conv - 1) * width, 3, 2.0);
            let all = [&held[..], &x].concat();
            let mut got: Option<Buf> = None;
            run(|enc, dev| {
                let [state, taps, bias, x] =
                    [&held, &taps, &vec![0.0; width], &x].map(|x| buf(dev, x));
                let out = buf(dev, &vec![9.0; n]);
                let x = (&*x, 0);
                encode_conv_bias_silu(
                    enc, dev, &state, &taps, &bias, d_conv, x, width, &out, width, rows,
                )
                .unwrap();
                got = Some(out);
            });
            let by = |wide: usize| {
                let consts = [width, d_conv, wide, n].map(u);
                let of = (UPSTREAM, "ssm_tests_conv");
                launch(of, n.div_ceil(32), &[&all, &taps], n, &consts)
            };
            let got = read(&got.unwrap(), n);
            if d_conv % 4 != 0 {
                assert_eq!(got, by(1), "{d_conv} taps, {rows} rows");
                continue;
            }
            // `dot` is the same chain as four steps: only eight taps tell.
            assert!(d_conv == 4 || by(4) != by(1), "{d_conv} taps tell nothing");
            assert_eq!(got, by(4), "{d_conv} taps, {rows} rows");
        }
    }
}

/// The squares of a group by fours where its width allows it, as in
/// `kernel_rms_norm_mul_f32_4`, or else one by one, and none left out.
#[test]
#[ignore = "needs Metal"]
fn a_groups_squares_are_summed_in_upstreams_order() {
    let (rows, groups, eps) = (3usize, 4usize, 1e-5f32);
    for gw in [10usize, 16, 32] {
        let n = rows * groups * gw;
        let (x, one) = (noise(n, 1, 2.0), noise(groups * gw, 2, 1.0));
        let weight = one.repeat(rows);
        let mut got: Option<Buf> = None;
        run(|enc, dev| {
            let (x, weight) = (buf(dev, &x), buf(dev, &one));
            let stride = groups * gw;
            encode_group_rms_norm(
                enc,
                dev,
                (&x, 0),
                Some(&weight),
                gw,
                groups,
                stride,
                rows,
                eps,
            )
            .unwrap();
            got = Some(x);
        });
        let by = |wide: usize| {
            let of = (UPSTREAM, "ssm_tests_norm");
            launch(
                of,
                rows * groups,
                &[&x, &weight],
                n,
                &[u(gw), u(wide), f(eps)],
            )
        };
        let got = read(&got.unwrap(), n);
        if gw % 4 != 0 {
            assert_eq!(got, by(1), "groups of {gw}");
            continue;
        }
        assert!(gw != 16 || by(4) != by(1), "groups of {gw} tell nothing");
        assert_eq!(got, by(4), "groups of {gw}");
    }
}
