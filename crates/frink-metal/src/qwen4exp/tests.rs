//! Each Qwen4 kernel, and each form of a shared kernel only this run
//! takes, against its scalar twin: the engine's host body
//! (`frink_models::models::qwen4exp`), restated here. Hardware tests,
//! `#[ignore]`d: `cargo test -p frink-metal --features metal -- --ignored
//! qwen4exp`.

use frink_quant::tie_order::{Columns, TieOrder};
use std::sync::Arc;

use super::kernels::{self, Blocks, Shape};
use crate::attn::{AttnLane, AttnMask, KeptBlocks, MetalKvBuffers, MetalKvDtype};
use crate::bind::testing::{buf, close, launch, noise, read, run};
use crate::bind::{u, At};
use crate::block_index::Own;
use crate::error_bound::{self as bound, close_and_upstreams, mul, sum, v, V};
use crate::streams::Steps;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v * scale * g).collect()
}

const SHAPE: Shape = Shape {
    n: 3,
    streams: 4,
    d: 40,
};

#[test]
#[ignore = "needs Metal"]
fn the_low_rank_is_gated_and_the_write_weights_are_not() {
    let (n, rank, rest) = (3, 10, 4);
    let low = noise(n * (rank + rest), 1, 6.0);
    let (mut mid, mut inject) = (Vec::new(), Vec::new());
    for row in low.chunks_exact(rank + rest) {
        mid.extend(row[..rank].iter().map(|v| v * 0.25 * sigmoid(v * 0.25)));
        inject.extend(row[rank..].iter().map(|v| v * 0.25));
    }
    let mut got = (Vec::new(), Vec::new());
    run(|enc, dev| {
        let (l, m, i) = (
            buf(dev, &low),
            buf(dev, &vec![9.0; n * rank]),
            buf(dev, &vec![9.0; n * rest]),
        );
        let (l, at_m, at_i) = (At::of(&l), At::of(&m), At::of(&i));
        kernels::encode_low(enc, dev, l, at_m, at_i, n, (rank, rest), 0.25).unwrap();
        got = (vec![m], vec![i]);
    });
    close(&read(&got.0[0], n * rank), &mid, 1e-6, "low rank");
    close(&read(&got.1[0], n * rest), &inject, 1e-6, "write weights");
}

/// The reduction, and the write that follows it.
#[test]
#[ignore = "needs Metal"]
fn streams_are_reduced_and_written_as_the_host_does() {
    let s = SHAPE;
    let x = noise(s.len(), 2, 2.0);
    let gate = noise(s.len(), 3, 4.0);
    let inject = noise(s.n * s.streams, 4, 3.0);
    let mut cur = vec![0f32; s.n * s.d];
    let mut after = x.clone();
    for (i, v) in x.iter().enumerate() {
        let (row, e) = (i / s.d, i % s.d);
        cur[row / s.streams * s.d + e] += v * sigmoid(gate[i]) * 0.25;
    }
    for (i, v) in after.iter_mut().enumerate() {
        let row = i / s.d;
        *v += cur[row / s.streams * s.d + i % s.d] * 2.0 * sigmoid(inject[row]);
    }
    let mut got = Vec::new();
    run(|enc, dev| {
        let (xb, g, i) = (buf(dev, &x), buf(dev, &gate), buf(dev, &inject));
        let out = buf(dev, &vec![9.0; s.n * s.d]);
        kernels::encode_reduce(
            enc,
            dev,
            At::of(&xb),
            At::of(&g),
            At::of(&out),
            s,
            Steps::Fused,
        )
        .unwrap();
        kernels::encode_write(enc, dev, At::of(&xb), At::of(&out), At::of(&i), s).unwrap();
        got = vec![out, xb];
    });
    close(&read(&got[0], cur.len()), &cur, 2e-6, "reduced");
    close(&read(&got[1], after.len()), &after, 2e-6, "written");
}

/// Upstream's steps where they are a kernel each: what its lines give, to the
/// bit, of a row that has a simdgroup's fours and of a short one.
const UPSTREAM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// SILU and SIGMOID (unary.metal), and `kernel_dsv4_hc_pre_gated_f32`'s gate.
kernel void q4x_tests_silu(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    out[i] = x[i] / (1 + exp(-x[i]));
    out[n + i] = 1 / (1 + exp(-x[i]));
}

// SUM_ROWS (reduce.metal), SCALE, and ABS, CLAMP, SQRT: a gate's size.
kernel void q4x_tests_sum(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& d [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    device const float* row = x + r * d;
    float s = 0.0f;
    if (d <= 8) {
        for (uint i = 0; i < d; ++i) s += row[i];
    } else {
        float4 by4 = simd_sum(lane < d / 4 ? ((device const float4*)row)[lane] : float4(0.0f));
        by4 = simd_sum(lane == 0 ? by4 : float4(0.0f));
        s = by4[0] + by4[1] + by4[2] + by4[3];
    }
    if (lane == 0) out[r] = s;
}

kernel void q4x_tests_sqrt(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = sqrt(x[i]);
}
"#;

/// `silu` of `x`, and its sigmoid.
fn silu(x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (of, n) = ((UPSTREAM_SRC, "q4x_tests_silu"), x.len());
    let mut all = launch(of, n.div_ceil(32), &[x], 2 * n, &[u(n)]);
    let sigmoid = all.split_off(n);
    (all, sigmoid)
}

#[test]
#[ignore = "needs Metal"]
fn a_mixs_steps_are_upstreams() {
    // Three streams, so that the scale is rounded.
    let s = Shape {
        streams: 3,
        ..SHAPE
    };
    let (rank, rest) = (10, 4);
    let low = noise(s.n * (rank + rest), 21, 6.0);
    let scaled: Vec<f32> = low.iter().map(|v| v * s.mean()).collect();
    let (opened, _) = silu(&scaled);
    let of = |v: &[f32], at: std::ops::Range<usize>| -> Vec<f32> {
        let rows = v.chunks_exact(rank + rest);
        rows.flat_map(|r| r[at.clone()].to_vec()).collect()
    };
    let (x, gate) = (noise(s.len(), 22, 2.0), noise(s.len(), 23, 4.0));
    let (inject, out) = (noise(s.n * s.streams, 24, 3.0), noise(s.n * s.d, 25, 2.0));
    let (open, weight) = (silu(&gate).1, silu(&inject).1);
    type Step = fn(f32, f32, f32) -> f32;
    let reduced = |step: Step| -> Vec<f32> {
        let at = |i: usize, c: usize| (i / s.d * s.streams + c) * s.d + i % s.d;
        let sum = |i| (0..s.streams).fold(0.0, |sum, c| step(x[at(i, c)], open[at(i, c)], sum));
        (0..s.n * s.d).map(|i| sum(i) * s.mean()).collect()
    };
    let written: Vec<f32> = (0..s.len())
        .map(|i| {
            let row = i / s.d;
            out[row / s.streams * s.d + i % s.d].mul_add(weight[row] * 2.0, x[i])
        })
        .collect();
    let ways: [(Steps, Step); 2] = [
        (Steps::Apart, |a, b, sum| sum + a * b),
        (Steps::Fused, f32::mul_add),
    ];
    assert_ne!(reduced(ways[0].1), reduced(ways[1].1));
    for (steps, step) in ways {
        let mut got = Vec::new();
        run(|enc, dev| {
            let [l, xb, g, i, o] = [&low, &x, &gate, &inject, &out].map(|v| buf(dev, v));
            let [mid, left] = [rank, rest].map(|w| buf(dev, &vec![9.0; s.n * w]));
            let r = buf(dev, &vec![9.0; s.n * s.d]);
            let at = [&l, &mid, &left, &xb, &g, &r, &o, &i].map(|b| At::of(b));
            let [l, m, left_at, xa, g, ra, o, i] = at;
            kernels::encode_low(enc, dev, l, m, left_at, s.n, (rank, rest), s.mean()).unwrap();
            kernels::encode_reduce(enc, dev, xa, g, ra, s, steps).unwrap();
            kernels::encode_write(enc, dev, xa, o, i, s).unwrap();
            got = vec![mid, left, r, xb];
        });
        let got = |i: usize, n: usize| read(&got[i], n);
        let near = of(&scaled, 0..rank).into_iter().map(|x| {
            let x = v(x);
            mul(x, bound::sigmoid(x))
        });
        let near: Vec<V> = near.collect();
        let what = "the low rank";
        close_and_upstreams(&got(0, s.n * rank), &near, &of(&opened, 0..rank), what);
        let rows = of(&scaled, rank..rank + rest);
        assert_eq!(got(1, s.n * rest), rows, "the write weights");
        let near = (0..s.n * s.d).map(|i| {
            let at = |c: usize| (i / s.d * s.streams + c) * s.d + i % s.d;
            let of = |c| mul(v(x[at(c)]), bound::sigmoid(v(gate[at(c)])));
            mul(
                sum(&(0..s.streams).map(of).collect::<Vec<V>>()),
                v(s.mean()),
            )
        });
        let (near, what) = (near.collect::<Vec<V>>(), format!("{steps:?}: reduced"));
        close_and_upstreams(&got(2, s.n * s.d), &near, &reduced(step), &what);
        let near = (0..s.len()).map(|i| {
            let row = i / s.d;
            let by = mul(bound::sigmoid(v(inject[row])), v(2.0));
            sum(&[mul(v(out[row / s.streams * s.d + i % s.d]), by), v(x[i])])
        });
        let near: Vec<V> = near.collect();
        close_and_upstreams(&got(3, s.len()), &near, &written, "written");
    }
}

/// MUL, SUM_ROWS, SCALE, ABS, CLAMP, SQRT, SGN, MUL, SIGMOID, MUL.
#[test]
#[ignore = "needs Metal"]
fn a_match_is_a_sum_of_rounded_products() {
    for d in [7, 8, 12, 40, 128] {
        let s = Shape { d, n: 8, ..SHAPE };
        let (keys, queries) = (noise(s.len(), 26, 2.0), noise(s.len(), 27, 2.0));
        let (values, rows) = (noise(s.n * d, 28, 1.0), s.n * s.streams);
        let products: Vec<f32> = keys.iter().zip(&queries).map(|(k, q)| k * q).collect();
        let sums = launch(
            (UPSTREAM_SRC, "q4x_tests_sum"),
            rows,
            &[&products],
            rows,
            &[u(d)],
        );
        let scale = 1.0 / (d as f32).sqrt();
        let scaled: Vec<f32> = sums.iter().map(|s| s * scale).collect();
        let clamped: Vec<f32> = scaled.iter().map(|s| s.abs().max(1e-6)).collect();
        let of = (UPSTREAM_SRC, "q4x_tests_sqrt");
        let roots = launch(of, rows.div_ceil(32), &[&clamped], rows, &[u(rows)]);
        let signed: Vec<f32> = roots
            .iter()
            .zip(&scaled)
            .map(|(r, s)| r * s.signum())
            .collect();
        let gate = silu(&signed).1;
        let want: Vec<f32> = (0..s.len())
            .map(|i| values[i / d / s.streams * d + i % d] * gate[i / d])
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let [k, q, v] = [&keys, &queries, &values].map(|v| buf(dev, v));
            let out = buf(dev, &vec![9.0; s.len()]);
            let ins = [&k, &q, &v].map(|b| At::of(b));
            kernels::encode_match(enc, dev, ins, At::of(&out), s).unwrap();
            got = vec![out];
        });
        let exact: Vec<V> = products.iter().copied().map(v).collect();
        let gates: Vec<V> = (exact.chunks_exact(d))
            .map(|row| {
                let s = mul(sum(row), v(scale));
                let root = bound::sqrt(V(s.0.abs().max(1e-6), s.1));
                bound::sigmoid(V(root.0 * s.0.signum(), root.1))
            })
            .collect();
        let near: Vec<V> = (0..s.len())
            .map(|i| mul(v(values[i / d / s.streams * d + i % d]), gates[i / d]))
            .collect();
        close_and_upstreams(&read(&got[0], s.len()), &near, &want, &format!("{d}"));
    }
}

/// Every stream has a gamma of its own, taken again at the next token.
#[test]
#[ignore = "needs Metal"]
fn each_stream_is_normed_by_its_own_gamma() {
    let s = SHAPE;
    let x = noise(s.len(), 5, 3.0);
    let gamma = noise(s.streams * s.d, 6, 2.0);
    let want: Vec<f32> = x
        .chunks_exact(s.d)
        .zip(gamma.chunks_exact(s.d).cycle())
        .flat_map(|(x, g)| rms_norm(x, g, 1e-6))
        .collect();
    let mut got = Vec::new();
    run(|enc, dev| {
        let (xb, g) = (buf(dev, &x), buf(dev, &gamma));
        let out = buf(dev, &vec![9.0; s.len()]);
        let rows = s.n * s.streams;
        crate::norm::encode_rms_norm_streams(enc, dev, &xb, &g, s.streams, &out, s.d, rows, 1e-6)
            .unwrap();
        got = vec![out];
    });
    close(&read(&got[0], want.len()), &want, 2e-6, "normed");
}

/// The gate is the signed root of the match, a half at zero, for a width
/// past one simdgroup and one short of it.
#[test]
#[ignore = "needs Metal"]
fn a_value_is_gated_by_the_match_of_each_stream() {
    for d in [16usize, 100] {
        let s = Shape { d, ..SHAPE };
        let mut keys = noise(s.len(), 7, 2.0);
        keys[..d].fill(0.0);
        let queries = noise(s.len(), 8, 2.0);
        let values = noise(s.n * d, 9, 1.0);
        let mut want = Vec::new();
        for (row, (k, q)) in keys
            .chunks_exact(d)
            .zip(queries.chunks_exact(d))
            .enumerate()
        {
            let m = k.iter().zip(q).map(|(k, q)| k * q).sum::<f32>() / (d as f32).sqrt();
            let sign = f32::from(m > 0.0) - f32::from(m < 0.0);
            let g = sigmoid(sign * m.abs().max(1e-6).sqrt());
            want.extend(values[row / s.streams * d..][..d].iter().map(|v| v * g));
        }
        assert_eq!(want[0], values[0] * 0.5);
        let mut got = Vec::new();
        run(|enc, dev| {
            let b = [buf(dev, &keys), buf(dev, &queries), buf(dev, &values)];
            let out = buf(dev, &vec![9.0; s.len()]);
            let [k, q, v] = [&b[0], &b[1], &b[2]].map(|b| At::of(b));
            kernels::encode_match(enc, dev, [k, q, v], At::of(&out), s).unwrap();
            got = vec![out];
        });
        close(&read(&got[0], want.len()), &want, 2e-6, "gated");
    }
}

/// Taps two tokens apart, fed in batches shorter and longer than the
/// history they reach over.
#[test]
#[ignore = "needs Metal"]
fn a_dilated_convolution_carries_its_history_across_batches() {
    let (width, kernel, dilation, n) = (37usize, 3usize, 3usize, 17usize);
    let x = noise(n * width, 10, 2.0);
    let taps = noise(kernel * width, 11, 1.0);
    let reach = (kernel - 1) * dilation;
    let padded = [vec![0.0; reach * width], x.clone()].concat();
    let want: Vec<f32> = (0..n * width)
        .map(|i| {
            let (t, c) = (i / width, i % width);
            let sum: f32 = (0..kernel)
                .map(|k| taps[c * kernel + k] * padded[(t + k * dilation) * width + c])
                .sum();
            sum * sigmoid(sum)
        })
        .collect();
    let dev = &crate::gpu::shared_metal().unwrap().device;
    let state = buf(dev, &vec![0.0; reach * width]);
    let mut got = Vec::new();
    let mut at = 0;
    for rows in [1, 2, 9, 5] {
        let mut out = Vec::new();
        run(|enc, dev| {
            let (xb, w) = (buf(dev, &x[at * width..][..rows * width]), buf(dev, &taps));
            let o = buf(dev, &vec![9.0; rows * width]);
            let conv = crate::gdn_head::ConvRows {
                width,
                d_conv: kernel,
                dilation,
                state: &state,
                taps: &w,
                bias: None,
                x: (&xb, 0),
                x_stride: width,
                out: &o,
                rows,
            };
            crate::gdn_head::encode_conv_silu_strided(enc, dev, conv).unwrap();
            out = vec![o];
        });
        got.extend(read(&out[0], rows * width));
        at += rows;
    }
    assert_eq!(at, n);
    close(&got, &want, 3e-6, "convolved");
    close(
        &read(&state, reach * width),
        &x[(n - reach) * width..],
        0.0,
        "history",
    );
}

/// Qwen4's delta net gates its normed output by `sigmoid(z)`, Qwen3.5's by
/// `silu(z)`.
#[test]
#[ignore = "needs Metal"]
fn the_gated_norm_takes_either_gate() {
    use crate::gdn::GateAct;
    let (heads, hd) = (6usize, 40usize);
    let (o, z) = (noise(heads * hd, 12, 2.0), noise(heads * hd, 13, 3.0));
    let gamma = noise(hd, 14, 1.0);
    for act in [GateAct::Silu, GateAct::Sigmoid] {
        let want: Vec<f32> = o
            .chunks_exact(hd)
            .flat_map(|o| rms_norm(o, &gamma, 1e-6))
            .zip(&z)
            .map(|(y, &z)| match act {
                GateAct::Silu => y * z * sigmoid(z),
                GateAct::Sigmoid => y * sigmoid(z),
            })
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let (ob, zb, w) = (buf(dev, &o), buf(dev, &z), buf(dev, &gamma));
            let y = buf(dev, &vec![9.0; heads * hd]);
            crate::gdn::encode_gated_norm(enc, dev, heads, hd, 1e-6, act, &ob, &zb, &w, &y)
                .unwrap();
            got = vec![y];
        });
        close(&read(&got[0], want.len()), &want, 3e-6, "gated norm");
    }
}

/// The host's choice: every finished block scored, the best kept, a tie
/// to the lower, ascending.
/// `columns` are those ggml ranks, the finished blocks among them.
fn choose(q: &[f32], keys: &[f32], finished: usize, columns: usize, ix: Blocks) -> Vec<u32> {
    let weight = 1.0 / (ix.dim as f32).sqrt();
    let score = |b: usize| -> f32 {
        let k = &keys[b * ix.dim..][..ix.dim];
        q.chunks_exact(ix.dim)
            .map(|q| q.iter().zip(k).map(|(q, k)| q * k).sum::<f32>().max(0.0) * weight)
            .sum()
    };
    let scores: Vec<f32> = (0..finished).map(score).collect();
    let mut ids = TieOrder::of_metal_top_k(columns, 1024).top_k(&scores, ix.kept);
    ids.sort_unstable();
    ids.into_iter().map(|b| b as u32).collect()
}

/// Blocks chosen for a batch whose tokens finish different counts of
/// them, more than the kernel has threads, with ties: every fifth key is
/// repeated, a run of them scores zero, and keys are small integers so
/// that equal scores are equal bits. Up to 128 columns ggml-metal sorts
/// them, here of 64 and of 128; past that a tie keeps the lower.
///
/// Sabotage: `block_top` for every count; the kept blocks not put in
/// order; another token's scores; each red.
#[test]
#[ignore = "needs Metal"]
fn the_best_blocks_are_kept_in_order_and_a_tie_as_ggml_metal_keeps_it() {
    let ix = Blocks {
        block: 4,
        kept: 7,
        heads: 2,
        // A weight of 1/4, which rounds nothing.
        dim: 16,
        own: Own::Scored,
    };
    for (start, n) in [(29usize, 9usize), (260, 50), (1500, 40)] {
        let columns = Columns::Pools.count(start + n, ix.block);
        let total = (start + n) / ix.block;
        let whole = |v: Vec<f32>| v.into_iter().map(f32::round).collect::<Vec<_>>();
        let mut keys = whole(noise(total * ix.dim, 15, 3.0));
        for b in (5..total).step_by(5) {
            keys.copy_within((b - 5) * ix.dim..(b - 4) * ix.dim, b * ix.dim);
        }
        let mut q = whole(noise(n * ix.heads * ix.dim, 16, 3.0));
        // A query no key answers: every score is 0.
        let width = ix.heads * ix.dim;
        q[(n - 1) * width..].fill(0.0);
        let stride = total.next_power_of_two();
        let mut got = Vec::new();
        run(|enc, dev| {
            let qb = buf(dev, &q);
            let half: Vec<half::f16> = keys.iter().map(|&k| half::f16::from_f32(k)).collect();
            let kb = crate::attn::upload_f16(dev, &half).unwrap();
            let scores = buf(dev, &vec![f32::NAN; n * stride]);
            let ids = buf(dev, &vec![0.0; n * ix.kept]);
            let at = [&qb, &kb, &scores, &ids].map(|b| At::of(b));
            let [q, k, s, i] = at;
            kernels::encode_select(enc, dev, q, k, s, i, stride, n, start, ix).unwrap();
            got = vec![ids];
        });
        let got: Vec<u32> = crate::host_copy::read(&got[0], n * ix.kept);
        let mut chosen = 0;
        for (t, got) in got.chunks_exact(ix.kept).enumerate() {
            let finished = (start + t + 1) / ix.block;
            if finished > ix.kept {
                let want = choose(&q[t * width..][..width], &keys, finished, columns, ix);
                assert_eq!(got, want, "token {t} of {n} from {start}");
                chosen += 1;
            }
        }
        assert!(chosen > 0);
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_blocks_raw_keys_are_averaged() {
    let ix = Blocks {
        block: 4,
        kept: 1,
        heads: 1,
        dim: 10,
        own: Own::Scored,
    };
    let raw: Vec<half::f16> = noise(5 * 4 * 10, 17, 2.0)
        .into_iter()
        .map(half::f16::from_f32)
        .collect();
    let (first, blocks) = (2, 3);
    let want: Vec<f32> = (0..blocks * ix.dim)
        .map(|i| {
            let (b, e) = (first + i / ix.dim, i % ix.dim);
            let member = |m: usize| raw[(b * ix.block + m) * ix.dim + e].to_f32();
            (0..ix.block).map(member).sum::<f32>() / ix.block as f32
        })
        .collect();
    let mut got = Vec::new();
    run(|enc, dev| {
        let r = crate::attn::upload_f16(dev, &raw).unwrap();
        let out = buf(dev, &vec![9.0; want.len()]);
        kernels::encode_pool(enc, dev, At::of(&r), At::of(&out), blocks, first, ix).unwrap();
        got = vec![out];
    });
    close(&read(&got[0], want.len()), &want, 1e-6, "pooled");
}

/// The attention reads the kept blocks and the unfinished one, and a
/// token with no more finished blocks than it keeps reads everything. The
/// store has grown twice by then, so its rows survive a growth too.
#[test]
#[ignore = "needs Metal"]
fn attention_reads_the_kept_blocks_and_the_unfinished_one() {
    for own in [Own::Scored, Own::Read, Own::Begun] {
        for by_kv_head in [false, true] {
            attention_reads(own, by_kv_head);
        }
    }
}

/// With `Own::Read` the block a token finishes is unfinished to it, and with
/// `Own::Begun` the one it is in is one of those it may keep, of which it
/// reads what it sees. With `by_kv_head` the two K/V heads keep others.
fn attention_reads(own: Own, by_kv_head: bool) {
    let (n_heads, n_kv, hd) = (4usize, 2usize, 32usize);
    let (block, kept, prior, n) = (4usize, 2usize, 7usize, 8usize);
    let rows = prior + n;
    let half = |v: Vec<f32>| -> Vec<f32> {
        let narrow = |v: f32| half::f16::from_f32(v).to_f32();
        v.into_iter().map(narrow).collect()
    };
    let k = half(noise(rows * n_kv * hd, 18, 1.0));
    let v = half(noise(rows * n_kv * hd, 19, 1.0));
    // The kernel rounds the query as ggml-metal does.
    let q = half(noise(n * n_heads * hd, 20, 1.0));
    let scored = |seen: usize| (seen as i32 + own.beyond(block)) as usize / block;
    // Token `t` keeps blocks it scores, the last of them always, and the
    // second K/V head another one with it.
    let lists = if by_kv_head { n_kv } else { 1 };
    let ids: Vec<u32> = (0..n * lists)
        .flat_map(|i| {
            let last = scored(prior + i / lists + 1) as u32;
            let other = if i % lists == 0 { 3 } else { 2 };
            [last.saturating_sub(other), last.saturating_sub(1)]
        })
        .collect();
    let mut want = Vec::new();
    for (t, q) in q.chunks_exact(n_heads * hd).enumerate() {
        let seen = prior + t + 1;
        let finished = scored(seen);
        for (h, q) in q.chunks_exact(hd).enumerate() {
            let list = t * lists + h * lists / n_heads;
            let reads: Vec<usize> = if finished <= kept {
                (0..seen).collect()
            } else {
                let of = |b: &u32| {
                    let first = *b as usize * block;
                    first..seen.min(first + block)
                };
                let picked = ids[list * kept..][..kept].iter().flat_map(of);
                picked.chain(finished * block..seen).collect()
            };
            let row =
                |m: &[f32], p: usize| m[(p * n_kv + h * n_kv / n_heads) * hd..][..hd].to_vec();
            let score = |p: &usize| {
                let dot: f32 = row(&k, *p).iter().zip(q).map(|(a, b)| a * b).sum();
                (dot / (hd as f32).sqrt()).exp()
            };
            let p: Vec<f32> = reads.iter().map(score).collect();
            let total: f32 = p.iter().sum();
            let mut out = vec![0f32; hd];
            for (&at, p) in reads.iter().zip(&p) {
                let v = row(&v, at);
                out.iter_mut().zip(v).for_each(|(o, v)| *o += p / total * v);
            }
            want.extend(out);
        }
    }
    let mut kv = MetalKvBuffers::with_capacity_dtype(n_kv, hd, 2, MetalKvDtype::F16).unwrap();
    let width = n_kv * hd;
    kv.upload_from_host(&k[..2 * width], &v[..2 * width], 2)
        .unwrap();
    for upto in [3, rows] {
        let from = kv.seq_len;
        kv.reserve(upto - from).unwrap();
        assert!(kv.capacity() >= upto);
        run(|enc, dev| {
            let (kb, vb) = (
                buf(dev, &k[from * width..upto * width]),
                buf(dev, &v[from * width..upto * width]),
            );
            let count = ((upto - from) * width) as u32;
            let at = (from * width) as u32;
            crate::attn::encode_kv_store_append(enc, dev, &kb, &vb, &kv, at, count).unwrap();
        });
        kv.seq_len = upto;
    }
    kv.seq_len = prior;
    let mut got = Vec::new();
    run(|enc, dev| {
        let qb = buf(dev, &q);
        let idb = crate::host_copy::upload(dev, &ids).unwrap();
        let out = buf(dev, &vec![9.0; q.len()]);
        let mask = AttnMask {
            blocks: Some(KeptBlocks {
                ids: &idb,
                kept: kept as u32,
                block: block as u32,
                own,
                by_kv_head,
            }),
            ..Default::default()
        };
        crate::attn::encode_gqa_prefill_with_kv(
            enc,
            &mut crate::mem_ranges::MemRanges::new(),
            dev,
            &qb,
            &[AttnLane::whole(&kv, n)],
            &out,
            n_heads as u32,
            n_kv as u32,
            hd as u32,
            None::<f32>.into(),
            mask,
        )
        .unwrap();
        got = vec![out];
    });
    close(&read(&got[0], want.len()), &want, 2e-5, "attention");
}

#[test]
#[ignore = "needs Metal"]
fn a_row_is_taken_inside_a_buffer_and_out_of_it() {
    let x: Arc<[f32]> = noise(5 * 300, 21, 1.0).into();
    let mut got = Vec::new();
    run(|enc, dev| {
        let (b, c) = (buf(dev, &x), buf(dev, &[0.0; 300]));
        kernels::encode_take(enc, dev, At::row(&b, 2, 300), At::of(&c), 300).unwrap();
        kernels::encode_take(enc, dev, At::row(&b, 4, 300), At::of(&b), 300).unwrap();
        got = vec![b, c];
    });
    assert_eq!(read(&got[0], 300), x[4 * 300..]);
    assert_eq!(read(&got[1], 300), x[2 * 300..3 * 300]);
}
