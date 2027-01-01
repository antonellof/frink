//! The stream kernels held to the bit to ggml-metal's steps: a product or a
//! sum that is an operation of its own is taken here, in `f32`, and what
//! upstream has in one kernel is that kernel's own arithmetic. Hardware
//! tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored streams::tests`.

use super::*;
use crate::bind::testing::{buf, launch, noise, read, run};
use crate::error_bound::{close_and_upstreams, div, exp, mul, sigmoid as sigmoid_of, sum, v, V};

/// `OP_UNARY_NUM_SIGMOID` (unary.metal), the arithmetic of
/// `kernel_dsv4_hc_comb_f32` and the last line of
/// `kernel_dsv4_hc_post_nocomb_f32` (misc.metal).
const UPSTREAM_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void streams_tests_sigmoid(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = 1 / (1 + exp(-x[i]));
}

kernel void streams_tests_comb(
    device const float* mixes [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant float& scale_comb [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& n_iter [[buffer(5)]],
    uint it [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]]
) {
    float v = 0.0f;
    if (tiisg < 16) v = mixes[it * 16 + tiisg] * scale_comb + base[tiisg];

    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + eps;

    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + eps;

    for (uint i = 1; i < n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + eps;
    }
    if (tiisg < 16) out[it * 16 + tiisg] = v;
}

kernel void streams_tests_post(
    device const float* x [[buffer(0)]],
    device const float* post [[buffer(1)]],
    device const float* residual [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = x[i] * post[i] + residual[i];
}
"#;

fn sigmoid(x: &[f32]) -> Vec<f32> {
    let of = (UPSTREAM_SRC, "streams_tests_sigmoid");
    launch(of, x.len().div_ceil(32), &[x], x.len(), &[u(x.len())])
}

fn gates_of(mixes: &[f32], base: &[f32], n: usize, p: GateParams) -> Vec<f32> {
    let mut got = None;
    run(|enc, dev| {
        let out = buf(dev, &vec![9.0; mixes.len()]);
        let (m, b) = (buf(dev, mixes), buf(dev, base));
        let [m, b, o] = [&m, &b, &out].map(|b| At::of(b));
        encode_gates(enc, dev, m, b, o, n, base.len(), p).unwrap();
        got = Some(out);
    });
    read(&got.expect("ran"), mixes.len())
}

/// Products of the size they have, so that `1 + exp` keeps their last bits.
#[test]
#[ignore = "needs Metal"]
fn a_gates_scale_and_bias_are_steps_of_their_own() {
    let (n, scale, eps) = (64, [1.3f32, 0.8, 0.0], 0.05f32);
    let apart = |fused| HcForm::Apart {
        count: 3,
        magnitude: 1.7,
        fused,
    };
    let forms = [HcForm::DeepSeek, HcForm::Xing, apart(true), apart(false)];
    for form in forms {
        let (hc, stride) = (form.count(), form.selectors());
        let (mixes, base) = (noise(n * stride, 1, 3.0), noise(stride, 2, 1.0));
        let gate = |i: usize| (i % stride) / hc;
        let ways: [fn(f32, f32, f32) -> f32; 2] = [|m, s, b| m * s + b, |m, s, b| m.mul_add(s, b)];
        let [want, fused] = ways.map(|way| -> Vec<f32> {
            let x = |i: usize| match gate(i) {
                at @ 0..=1 => way(mixes[i], scale[at], base[i % stride]),
                _ => 0.0,
            };
            let open = sigmoid(&(0..mixes.len()).map(x).collect::<Vec<_>>());
            let of = |(i, o): (usize, &f32)| match (gate(i), form) {
                (0, HcForm::Xing) => *o,
                (0, _) => o + eps,
                (_, HcForm::Apart { magnitude, .. }) => way(*o, magnitude, eps),
                _ => o * 2.0,
            };
            open.iter().enumerate().map(of).collect()
        });
        let p = GateParams {
            form,
            iters: 2,
            eps,
            scale,
        };
        let got = gates_of(&mixes, &base, n, p);
        let mine = |v: &[f32]| -> Vec<f32> {
            let v = v.iter().enumerate();
            v.filter(|(i, _)| gate(*i) < 2).map(|(_, x)| *x).collect()
        };
        assert_ne!(mine(&want), mine(&fused), "{form:?}: tells nothing");
        let bound = |i: usize| {
            let x = mixes[i] * scale[gate(i)] + base[i % stride];
            let open = sigmoid_of(v(x));
            match (gate(i), form) {
                (0, HcForm::Xing) => open,
                (0, _) => sum(&[open, v(eps)]),
                (_, HcForm::Apart { magnitude, .. }) => sum(&[mul(open, v(magnitude)), v(eps)]),
                _ => mul(open, v(2.0)),
            }
        };
        let bound: Vec<V> = (0..mixes.len())
            .filter(|i| gate(*i) < 2)
            .map(bound)
            .collect();
        close_and_upstreams(&mine(&got), &bound, &mine(&want), &format!("{form:?}"));
    }
}

/// The mix of `x`, 16 weights a token, in whatever order its sums are taken.
fn mixed(x: &[V], iters: usize, eps: f32) -> Vec<V> {
    let shared = |m: &[V], of: fn(usize, usize) -> usize| -> Vec<V> {
        let total = |i: usize| -> Vec<V> { (0..4).map(|j| m[of(i, j)]).collect() };
        let by = |i| sum(&[sum(&total(i)), v(eps)]);
        (0..16).map(|i| div(m[i], by(i))).collect()
    };
    let row = |i: usize, j: usize| i / 4 * 4 + j;
    let column = |i: usize, j: usize| i % 4 + 4 * j;
    let weights = (0..16).map(|i| {
        let most = (0..4)
            .map(|j| x[row(i, j)])
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let most = most.expect("four of them");
        exp(sum(&[x[i], V(-most.0, most.1)]))
    });
    let weights: Vec<V> = weights.collect();
    let first = |i: usize| {
        let all: Vec<V> = (0..4).map(|j| weights[row(i, j)]).collect();
        sum(&[div(weights[i], sum(&all)), v(eps)])
    };
    let mut m = shared(&(0..16).map(first).collect::<Vec<V>>(), column);
    for _ in 1..iters {
        m = shared(&shared(&m, row), column);
    }
    m
}

/// One Sinkhorn step, which has the columns alone, and several.
#[test]
#[ignore = "needs Metal"]
fn a_mix_is_the_fused_kernels() {
    let n = 64;
    let (mixes, whole) = (noise(n * MIX, 3, 4.0), noise(MIX, 4, 2.0));
    let (scale, eps) = ([0.5, 1.5, 1.9], 1e-3);
    let comb = |v: &[f32]| -> Vec<f32> {
        let tokens = v.as_chunks::<MIX>().0.iter();
        tokens.flat_map(|t| t[2 * STREAMS..].to_vec()).collect()
    };
    for iters in [1, 2, 4] {
        let want = launch(
            (UPSTREAM_SRC, "streams_tests_comb"),
            n,
            &[&comb(&mixes), &comb(&whole)],
            n * 16,
            &[f(scale[2]), f(eps), u(iters)],
        );
        let (given, base) = (comb(&mixes), comb(&whole));
        let bound = given.as_chunks::<16>().0.iter().flat_map(|t| {
            let x = (0..16).map(|i| sum(&[mul(v(t[i]), v(scale[2])), v(base[i])]));
            mixed(&x.collect::<Vec<V>>(), iters, eps)
        });
        let bound: Vec<V> = bound.collect();
        for form in [HcForm::DeepSeek, HcForm::Xing] {
            let p = GateParams {
                form,
                iters,
                eps,
                scale,
            };
            let got = comb(&gates_of(&mixes, &whole, n, p));
            let turned = |i: usize| i / 16 * 16 + i % 4 * 4 + i % 16 / 4;
            let at = |i: usize| match form {
                HcForm::Xing => turned(i),
                _ => i,
            };
            let bits: Vec<f32> = (0..want.len()).map(|i| want[at(i)]).collect();
            let bound: Vec<V> = (0..want.len()).map(|i| bound[at(i)]).collect();
            close_and_upstreams(&got, &bound, &bits, &format!("{form:?}, {iters} steps"));
        }
    }
}

/// Both ways of [`Steps`], and a write with a mix, which has one.
#[test]
#[ignore = "needs Metal"]
fn streams_are_reduced_and_written_in_upstreams_steps() {
    let (n, d, hc) = (5, 20, STREAMS);
    let x = noise(n * hc * d, 5, 2.0);
    let (g, out) = (noise(n * MIX, 6, 1.0), noise(n * d, 7, 2.0));
    type Step = fn(f32, f32, f32) -> f32;
    let ways: [(Steps, Step); 2] = [
        (Steps::Apart, |s, a, b| s + a * b),
        (Steps::Fused, |s, a, b| a.mul_add(b, s)),
    ];
    let mut all = Vec::new();
    for (steps, step) in ways {
        let at = |t: usize, s: usize, e: usize| x[(t * hc + s) * d + e];
        let reduced: Vec<f32> = (0..n * d)
            .map(|i| {
                (0..hc).fold(0.0, |sum, s| {
                    step(sum, at(i / d, s, i % d), g[i / d * MIX + s])
                })
            })
            .collect();
        let of = |i: usize| (i / (hc * d), i / d % hc, i % d);
        let write = |i: usize| {
            let (t, s, e) = of(i);
            step(x[i], out[t * d + e], g[t * MIX + hc + s])
        };
        let kept: Vec<f32> = (0..x.len()).map(write).collect();
        let mix = |i: usize| {
            let ((t, dst, e), g) = (of(i), |j: usize| g[i / (hc * d) * MIX + j]);
            let own = out[t * d + e] * g(hc + dst);
            (0..hc).fold(own, |sum, src| {
                at(t, src, e).mul_add(g((2 + src) * hc + dst), sum)
            })
        };
        let mixed: Vec<f32> = (0..x.len()).map(mix).collect();
        // Without a mix a token has the first two gates of each stream.
        let bare: Vec<f32> = (g.as_chunks::<MIX>().0.iter())
            .flat_map(|t| t[..2 * hc].to_vec())
            .collect();
        let mut got = Vec::new();
        run(|enc, dev| {
            let [xb, with_mix, without] = [&x, &x, &x].map(|v| buf(dev, v));
            let [gb, bare, o] = [&g, &bare, &out].map(|v| buf(dev, v));
            let r = buf(dev, &vec![9.0; n * d]);
            let [xa, ga, oa, ra] = [&xb, &gb, &o, &r].map(|b| At::of(b));
            let (bare, shape) = (At::of(&bare), (hc, d));
            encode_reduce(enc, dev, xa, ga, ra, n, shape, MIX, steps).unwrap();
            encode_write(
                enc,
                dev,
                At::of(&without),
                oa,
                bare,
                n,
                shape,
                2 * hc,
                steps,
            )
            .unwrap();
            encode_write(enc, dev, At::of(&with_mix), oa, ga, n, shape, MIX, steps).unwrap();
            got = vec![r, without, with_mix];
        });
        let (read_out, written) = (read(&got[0], n * d), read(&got[1], x.len()));
        if let Steps::Apart = steps {
            assert_eq!(read_out, reduced, "{steps:?}: reduced");
            assert_eq!(written, kept, "{steps:?}: written");
        }
        let term = |a: f32, b: f32| mul(v(a), v(b));
        let bound = |i: usize| {
            let of = |s| term(at(i / d, s, i % d), g[i / d * MIX + s]);
            sum(&(0..hc).map(of).collect::<Vec<V>>())
        };
        let bound: Vec<V> = (0..n * d).map(bound).collect();
        close_and_upstreams(&read_out, &bound, &reduced, &format!("{steps:?}: reduced"));
        let bound = |i: usize| {
            let (t, s, e) = of(i);
            sum(&[v(x[i]), term(out[t * d + e], g[t * MIX + hc + s])])
        };
        let bound: Vec<V> = (0..x.len()).map(bound).collect();
        close_and_upstreams(&written, &bound, &kept, &format!("{steps:?}: written"));
        let bound = |i: usize| {
            let (t, dst, e) = of(i);
            let own = term(out[t * d + e], g[t * MIX + hc + dst]);
            let of = |src| term(at(t, src, e), g[t * MIX + (2 + src) * hc + dst]);
            sum(&(0..hc).map(of).chain([own]).collect::<Vec<V>>())
        };
        let bound: Vec<V> = (0..x.len()).map(bound).collect();
        let what = format!("{steps:?}: mixed");
        close_and_upstreams(&read(&got[2], x.len()), &bound, &mixed, &what);
        all.push((reduced, kept));
    }
    assert_ne!(all[0].0, all[1].0);
    assert_ne!(all[0].1, all[1].1);
    // That upstream's line is contracted is the compiler's doing, where it is
    // known.
    if !crate::ggml_multiplies_here() {
        return;
    }
    let of = |i: usize| (i / (hc * d), i / d % hc, i % d);
    let full = |f: &dyn Fn(usize, usize, usize) -> f32| -> Vec<f32> {
        let at = |i| {
            let (t, s, e) = of(i);
            f(t, s, e)
        };
        (0..x.len()).map(at).collect()
    };
    let line = launch(
        (UPSTREAM_SRC, "streams_tests_post"),
        x.len().div_ceil(32),
        &[
            &full(&|t, _, e| out[t * d + e]),
            &full(&|t, s, _| g[t * MIX + hc + s]),
            &x,
        ],
        x.len(),
        &[u(x.len())],
    );
    assert_eq!(line, all[1].1, "kernel_dsv4_hc_post_nocomb_f32");
}

/// Which of the two a model's sites have.
#[test]
fn four_streams_are_written_by_the_fused_kernel_where_the_graph_asks_for_it() {
    let apart = |count, fused| HcForm::Apart {
        count,
        magnitude: 1.0,
        fused,
    };
    let steps = |f: HcForm| (f.reduces(), f.writes());
    use Steps::{Apart, Fused};
    assert_eq!(steps(HcForm::DeepSeek), (Fused, Fused));
    assert_eq!(steps(HcForm::Xing), (Fused, Fused));
    assert_eq!(steps(apart(4, true)), (Fused, Fused));
    assert_eq!(steps(apart(3, true)), (Fused, Apart));
    assert_eq!(steps(apart(4, false)), (Apart, Apart));
}
