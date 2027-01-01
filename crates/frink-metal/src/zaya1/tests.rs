//! Each ZAYA1 kernel against its scalar twin: the engine's host body
//! (`frink_models::models::zaya1`), restated here in `f64` with the error
//! single precision may add ([`V`]). Hardware tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored zaya1`.

use std::sync::Arc;

use super::kernels::{self, Joined, Picked, Raw};
use super::*;
use crate::attn::{LayerRope, MetalRope, MetalRopeLayout};
use crate::bind::testing::{buf, noise, read, run, within, Buf, EPS};
use crate::bind::At;
use crate::gpu::{f32_mul_mm_sg_launch, shared_metal};
use crate::timing::FAIL_NEXT;

/// A value, and how far single precision may be off it.
#[derive(Clone, Copy, Debug)]
struct V(f64, f64);

fn v(x: f32) -> V {
    V(f64::from(x), 0.0)
}

/// A sum in whatever order: a rounding a term, of at most all of them.
fn sum(terms: &[V]) -> V {
    let most: f64 = terms.iter().map(|t| t.0.abs() + t.1).sum();
    let carried: f64 = terms.iter().map(|t| t.1).sum();
    let value = terms.iter().map(|t| t.0).sum();
    V(value, carried + 1.01 * EPS * terms.len() as f64 * most)
}

fn mul(a: V, b: V) -> V {
    let value = a.0 * b.0;
    let carried = a.0.abs() * b.1 + b.0.abs() * a.1 + a.1 * b.1;
    V(value, carried + 1.01 * EPS * (value.abs() + carried))
}

/// `f` at `x`, no steeper than `slope` near it, itself off by `ulps` units
/// in the last place (Metal's table of fast-math accuracies).
fn apply(x: V, f: impl Fn(f64) -> f64, slope: f64, ulps: f64) -> V {
    let value = f(x.0);
    let carried = slope * x.1;
    V(value, carried + 2.02 * EPS * ulps * (value.abs() + carried))
}

fn close(got: &[f32], want: &[V], what: &str) {
    assert!(got.iter().any(|g| *g != 0.0), "{what}: all zero");
    let want: Vec<(f64, f64)> = want.iter().map(|w| (w.0, w.1)).collect();
    within(got, &want, what);
}

const HD: usize = 40;
const HEADS: usize = 4;
const WIDE: usize = HEADS + N_KV;

/// History, queries and keys of `n` tokens, and all of them as the host's
/// `raw`, `[n + 2][WIDE * HD]`.
struct Rows {
    n: usize,
    history: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
}

impl Rows {
    fn new(n: usize) -> Self {
        Self {
            n,
            history: noise(2 * WIDE * HD, 1, 1.5),
            q: noise(n * HEADS * HD, 2, 1.5),
            k: noise(n * N_KV * HD, 3, 1.5),
        }
    }

    fn row(&self, r: usize) -> Vec<f32> {
        if r < 2 {
            return self.history[r * WIDE * HD..][..WIDE * HD].to_vec();
        }
        let (t, q, k) = (r - 2, HEADS * HD, N_KV * HD);
        [&self.q[t * q..][..q], &self.k[t * k..][..k]].concat()
    }

    /// `f` over the rows' three buffers.
    fn on(&self, dev: &Dev, f: impl FnOnce(Raw<'_>)) {
        let [history, q, k] = [&self.history, &self.q, &self.k].map(|x| buf(dev, x));
        f(Raw {
            history: At::of(&history),
            q: At::of(&q),
            k: At::of(&k),
            n: self.n,
            widths: (HEADS * HD, N_KV * HD),
        });
    }
}

/// Every channel reads its own two taps of the token before and the token,
/// across the edge to the history too, and the last two rows are kept.
#[test]
#[ignore = "needs Metal"]
fn the_depthwise_convolution_reads_the_row_before() {
    let width = WIDE * HD;
    let (taps, bias) = (noise(2 * width, 4, 1.0), noise(width, 5, 0.5));
    for n in [1usize, 2, 5] {
        let rows = Rows::new(n);
        let after = |t: usize| -> Vec<V> {
            let (a, b) = (rows.row(t), rows.row(t + 1));
            let channel = |c: usize| {
                sum(&[
                    mul(v(a[c]), v(taps[2 * c])),
                    mul(v(b[c]), v(taps[2 * c + 1])),
                    v(bias[c]),
                ])
            };
            (0..width).map(channel).collect()
        };
        let mut got: Vec<Buf> = Vec::new();
        run(|enc, dev| {
            let (taps, bias) = (buf(dev, &taps), buf(dev, &bias));
            got.extend((0..2).map(|_| buf(dev, &vec![9.0; n * width])));
            got.push(buf(dev, &vec![9.0; 2 * width]));
            rows.on(dev, |raw| {
                let (w, to) = ([At::of(&taps), At::of(&bias)], [&got[0], &got[1]]);
                kernels::encode_conv(enc, dev, raw, w, to.map(|b| At::of(b))).unwrap();
                kernels::encode_history(enc, dev, raw, At::of(&got[2])).unwrap();
            });
        });
        for (buf, from) in [(&got[0], 0), (&got[1], 1)] {
            let want: Vec<V> = (0..n).flat_map(|t| after(t + from)).collect();
            close(&read(buf, n * width), &want, "convolved");
        }
        let kept = [rows.row(n), rows.row(n + 1)].concat();
        assert_eq!(read(&got[2], 2 * width), kept, "{n} tokens");
    }
}

/// The second head's value is the token before's, the state's for the first.
#[test]
#[ignore = "needs Metal"]
fn the_second_value_is_the_token_befores() {
    let n = 3;
    let (raw, state) = (noise(n * N_KV * HD, 6, 1.0), noise(HD, 7, 1.0));
    let mut want = Vec::new();
    let mut before = &state[..];
    for v in raw.as_chunks::<{ N_KV * HD }>().0 {
        want.extend_from_slice(&v[..HD]);
        want.extend_from_slice(before);
        before = &v[HD..];
    }
    let mut got = None;
    run(|enc, dev| {
        let (raw, state) = (buf(dev, &raw), buf(dev, &state));
        let out = buf(dev, &vec![9.0; want.len()]);
        let bufs = [&raw, &state, &out].map(|b| At::of(b));
        kernels::encode_values(enc, dev, bufs, n, HD).unwrap();
        got = Some(out);
    });
    assert_eq!(read(&got.unwrap(), want.len()), want);
}

/// Each query's head adds half of itself and its group's key, each key's
/// the mean of its group's, and a head too short to be normalized is divided
/// by the epsilon.
#[test]
#[ignore = "needs Metal"]
fn queries_and_keys_are_normalized_heads() {
    let n = 2;
    let width = WIDE * HD;
    let mut rows = Rows::new(n);
    let (mut p0, mut p1) = (noise(n * width, 8, 1.0), noise(n * width, 9, 1.0));
    let mut bias = noise(width, 10, 0.5);
    // Head 1 of token 0: its group's key and itself cancel, and the rest is
    // shorter than 1e-6.
    bias[HD..2 * HD].fill(0.0);
    for c in 0..HD {
        rows.q[HD + c] = -rows.k[c];
        p0[HD + c] = 1e-8;
        p1[HD + c] = 0.0;
    }
    let temperature = [0.75f32, 1.5];
    let n_rep = HEADS / N_KV;
    let (mut want_q, mut want_k) = (Vec::new(), Vec::new());
    for t in 0..n {
        let residual = |head: usize, c: usize| {
            let k = rows.k[(t * N_KV + head / n_rep) * HD + c];
            mul(sum(&[v(rows.q[(t * HEADS + head) * HD + c]), v(k)]), v(0.5))
        };
        for head in 0..WIDE {
            let key = head.checked_sub(HEADS);
            let x: Vec<V> = (0..HD)
                .map(|c| {
                    let at = (t * WIDE + head) * HD + c;
                    let res = match key {
                        None => residual(head, c),
                        Some(g) => {
                            let of: Vec<V> =
                                (0..n_rep).map(|r| residual(g * n_rep + r, c)).collect();
                            mul(sum(&of), v(1.0 / n_rep as f32))
                        }
                    };
                    sum(&[v(p0[at]), v(p1[at]), v(bias[head * HD + c]), res])
                })
                .collect();
            let squares: Vec<V> = x.iter().map(|x| mul(*x, *x)).collect();
            let square = sum(&squares);
            let length = apply(square, f64::sqrt, 0.5 / square.0.sqrt(), 1.0);
            let length = if length.0 < 1e-6 { v(1e-6) } else { length };
            let scale = apply(length, |l| 1.0 / l, 1.0 / (length.0 * length.0), 2.5);
            let scale = mul(scale, v((HD as f32).sqrt()));
            let out = x.iter().map(|x| mul(*x, scale));
            match key {
                None => want_q.extend(out),
                Some(g) => want_k.extend(out.map(|x| mul(x, v(temperature[g])))),
            }
        }
    }
    let mut got = Vec::new();
    run(|enc, dev| {
        let [p0, p1, bias] = [&p0, &p1, &bias].map(|x| buf(dev, x));
        let temperature = buf(dev, &temperature);
        got.extend([want_q.len(), want_k.len()].map(|n| buf(dev, &vec![9.0; n])));
        let joined = Joined {
            taps: [At::of(&p0), At::of(&p1)],
            bias: At::of(&bias),
            temperature: At::of(&temperature),
        };
        rows.on(dev, |raw| {
            let to = [At::of(&got[0]), At::of(&got[1])];
            kernels::encode_qk(enc, dev, joined, raw, to).unwrap();
        });
    });
    close(&read(&got[0], want_q.len()), &want_q, "queries");
    close(&read(&got[1], want_k.len()), &want_k, "keys");
}

/// `erf_approx` is within 1.5e-7 of erf. Its polynomial has five terms of at
/// most 1.5 and some twenty roundings, none of more than their sum.
fn gelu(x: V) -> V {
    let erf = |x: f64| {
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let p = 1.061405429 * t - 1.453152027;
        let p = (((p * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        x.signum() * (1.0 - p * (-x * x).exp())
    };
    let y = 0.5 * x.0 * (1.0 + erf(x.0 * std::f64::consts::FRAC_1_SQRT_2));
    V(y, 1.2 * x.1 + 0.5 * x.0.abs() * 20.0 * 7.5 * EPS)
}

/// The router's state adds the layer before's by its weight, or nothing on
/// the first layer; its network adds a bias before each `gelu_erf`; and a
/// residual is joined by three vectors.
#[test]
#[ignore = "needs Metal"]
fn the_elementwise_steps_are_the_hosts() {
    let (n, d) = (3usize, 40usize);
    let x = noise(n * d, 11, 3.0);
    let other = noise(n * d, 12, 3.0);
    let [a, b, c] = [13, 14, 15].map(|seed| noise(d, seed, 1.0));
    let each =
        |f: &dyn Fn(usize, usize) -> V| -> Vec<V> { (0..n * d).map(|i| f(i, i % d)).collect() };
    let handed = each(&|i, j| sum(&[v(x[i]), v(a[j]), mul(v(other[i]), v(b[j]))]));
    let first = each(&|i, j| sum(&[v(x[i]), v(a[j])]));
    let bent = each(&|i, j| gelu(sum(&[v(x[i]), v(a[j])])));
    let joined = each(&|i, j| {
        let kept = mul(v(x[i]), v(b[j]));
        sum(&[mul(v(other[i]), v(a[j])), kept, v(c[j])])
    });
    let mut got: Vec<Buf> = Vec::new();
    run(|enc, dev| {
        got.extend((0..4).map(|_| buf(dev, &x)));
        let [other, a, b, c] = [&other, &a, &b, &c].map(|x| buf(dev, x));
        let [other, a, b, c] = [&other, &a, &b, &c].map(|b| At::of(b));
        let [g0, g1, g2, g3] = [0, 1, 2, 3].map(|i: usize| At::of(&got[i]));
        kernels::encode_shift(enc, dev, [g0, a], Some([other, b]), n * d, d).unwrap();
        kernels::encode_shift(enc, dev, [g1, a], None, n * d, d).unwrap();
        kernels::encode_gelu(enc, dev, [g2, a], n * d, d).unwrap();
        kernels::encode_join(enc, dev, [other, g3], [a, b, c], n * d, d).unwrap();
    });
    for (got, want, what) in [
        (&got[0], handed, "the state handed on"),
        (&got[1], first, "the first layer's state"),
        (&got[2], bent, "gelu_erf"),
        (&got[3], joined, "the residual"),
    ] {
        close(&read(got, n * d), &want, what);
    }
}

/// `got` is `two`, rounded after every operation, to the bit, and `one` is
/// what the same inputs give where the compiler contracts a product.
fn rounded_twice(got: &[f32], want: Vec<(f32, f32)>, what: &str) {
    let (two, one): (Vec<f32>, Vec<f32>) = want.into_iter().unzip();
    assert_ne!(two, one, "{what}: cannot tell one rounding from two");
    assert_eq!(got, two, "{what}");
}

/// A product that is an operation of its own upstream is rounded before the
/// sum it goes into, and the two products of the one convolution kernel are
/// not.
#[test]
#[ignore = "needs Metal"]
fn products_are_rounded_where_upstream_rounds_them() {
    let (n, d) = (3usize, 40usize);
    let (x, other) = (noise(n * d, 31, 3.0), noise(n * d, 32, 3.0));
    let [a, b, c] = [33, 34, 35].map(|seed| noise(d, seed, 1.0));
    let width = WIDE * HD;
    let (taps, bias) = (noise(2 * width, 36, 1.0), noise(width, 37, 0.5));
    let rows = Rows::new(1);
    let mut got: Vec<Buf> = Vec::new();
    run(|enc, dev| {
        got.extend([&x, &x].map(|x| buf(dev, x)));
        got.extend((0..2).map(|_| buf(dev, &vec![9.0; width])));
        let [other, a, b, c] = [&other, &a, &b, &c].map(|x| buf(dev, x));
        let [other, a, b, c] = [&other, &a, &b, &c].map(|b| At::of(b));
        let at = |i: usize| At::of(&got[i]);
        kernels::encode_shift(enc, dev, [at(0), a], Some([other, b]), n * d, d).unwrap();
        kernels::encode_join(enc, dev, [other, at(1)], [a, b, c], n * d, d).unwrap();
        let (taps, bias) = (buf(dev, &taps), buf(dev, &bias));
        let w = [At::of(&taps), At::of(&bias)];
        rows.on(dev, |raw| {
            kernels::encode_conv(enc, dev, raw, w, [at(2), at(3)]).unwrap();
        });
    });
    let each = |f: &dyn Fn(usize, usize) -> (f32, f32)| -> Vec<(f32, f32)> {
        (0..n * d).map(|i| f(i, i % d)).collect()
    };
    let shifted = each(&|i, j| {
        let r = x[i] + a[j];
        (r + other[i] * b[j], other[i].mul_add(b[j], r))
    });
    rounded_twice(&read(&got[0], n * d), shifted, "the state handed on");
    // Each of the two products by itself.
    let kept = |i: usize, j: usize| x[i] * b[j] + c[j];
    let joined = each(&|i, j| {
        let once = other[i].mul_add(a[j], kept(i, j));
        (other[i] * a[j] + kept(i, j), once)
    });
    let inner = each(&|i, j| {
        let once = other[i] * a[j] + x[i].mul_add(b[j], c[j]);
        (other[i] * a[j] + kept(i, j), once)
    });
    for want in [joined, inner] {
        rounded_twice(&read(&got[1], n * d), want, "the residual");
    }
    let (before, now) = (rows.row(1), rows.row(2));
    let convolved = (0..width).map(|c| {
        let (x, y) = (before[c] * taps[2 * c], now[c] * taps[2 * c + 1]);
        let once = now[c].mul_add(taps[2 * c + 1], x);
        (once + bias[c], x + y + bias[c])
    });
    rounded_twice(&read(&got[3], width), convolved.collect(), "convolved");
}

/// The same for a query and a key. Three queries' heads to a key, so that the
/// mean's third is no power of two, and heads of length 1 (a one and what is
/// too small to count), so that the norm itself rounds nothing.
#[test]
#[ignore = "needs Metal"]
fn a_normalized_head_is_rounded_after_each_step() {
    const REP: usize = 3;
    let heads = REP * N_KV;
    let all = (heads + N_KV) * HD;
    let small = |n: usize, seed: u32| {
        let mut x = noise(n, seed, 1e-5);
        x.iter_mut().step_by(HD).for_each(|x| *x = 0.0);
        x
    };
    let (q, k) = (small(heads * HD, 41), small(N_KV * HD, 42));
    let (mut p0, p1, bias) = (small(all, 43), small(all, 44), small(all, 45));
    p0.iter_mut().step_by(HD).for_each(|x| *x = 1.0);
    let temperature = [0.77f32, 1.53];
    let mut got = Vec::new();
    run(|enc, dev| {
        got.extend([q.len(), k.len()].map(|n| buf(dev, &vec![9.0; n])));
        let [p0, p1, bias, history] = [&p0, &p1, &bias, &vec![0.0; 2 * all]].map(|x| buf(dev, x));
        let [q, k, temperature] = [&q[..], &k, &temperature].map(|x| buf(dev, x));
        let joined = Joined {
            taps: [At::of(&p0), At::of(&p1)],
            bias: At::of(&bias),
            temperature: At::of(&temperature),
        };
        let raw = Raw {
            history: At::of(&history),
            q: At::of(&q),
            k: At::of(&k),
            n: 1,
            widths: (heads * HD, N_KV * HD),
        };
        let to = [At::of(&got[0]), At::of(&got[1])];
        kernels::encode_qk(enc, dev, joined, raw, to).unwrap();
    });
    let root = (HD as f32).sqrt();
    let half = |head: usize, c: usize| (q[head * HD + c] + k[head / REP * HD + c]) * 0.5;
    let rest = |at: usize| p0[at] + p1[at] + bias[at];
    let queries = (0..heads * HD).map(|i| (rest(i) + half(i / HD, i % HD)) * root);
    assert_eq!(read(&got[0], q.len()), queries.collect::<Vec<_>>());
    let share = 1.0 / REP as f32;
    let key = |i: usize, mean: bool| {
        let (g, c) = (i / HD, i % HD);
        let sum = (1..REP).fold(half(g * REP, c), |s, r| s + half(g * REP + r, c));
        let rest = rest(heads * HD + i);
        let (two, one) = (rest + sum * share, sum.mul_add(share, rest));
        let warm = |x: f32| x * root * temperature[g];
        match mean {
            true => (warm(two), warm(one)),
            false => (warm(two), two * (root * temperature[g])),
        }
    };
    for mean in [true, false] {
        let want = (0..k.len()).map(|i| key(i, mean)).collect();
        rounded_twice(&read(&got[1], k.len()), want, "keys");
    }
}

/// A class's score is its probability, rounded, and then the bias: with the
/// bias that takes the rounded probability away every class scores 0, and the
/// one after the expert is never above it. Contracted, what the product lost is
/// left, and about half of these tokens skip.
#[test]
#[ignore = "needs Metal"]
fn a_score_is_a_rounded_probability_and_a_bias() {
    for i in 0..24 {
        let x = -0.1 - 0.13 * i as f32;
        // The expert's own weight is its probability: the other class's, and
        // then the one of the logit 0, whose product is exact.
        let (_, other, _) = pick(&[x, 0.0], &[9.0, 0.0]);
        let (_, best, _) = pick(&[0.0, x], &[9.0, 0.0]);
        let (_, weights, ran) = pick(&[0.0, x], &[-best[0], -other[0]]);
        assert_eq!((&ran[..], &weights), (&[0][..], &best), "logit {x}");
    }
}

/// A batch through `zaya1_pick`: the best experts, the weights, and what ran.
fn pick(logits: &[f32], bias: &[f32]) -> (Vec<i32>, Vec<f32>, Vec<i32>) {
    let n = logits.len() / bias.len();
    let mut got = None;
    run(|enc, dev| {
        let (logits, bias_b) = (buf(dev, logits), buf(dev, bias));
        let to = [0; 3].map(|_| buf(dev, &vec![9.0; n]));
        let picked = Picked {
            ids: At::of(&to[0]),
            weights: At::of(&to[1]),
            ran: At::of(&to[2]),
        };
        let from = [At::of(&logits), At::of(&bias_b)];
        kernels::encode_pick(enc, dev, from, picked, n, bias.len() - 1).unwrap();
        got = Some(to);
    });
    let [ids, weights, ran] = got.unwrap();
    let ints = |b: &Buf| crate::host_copy::read::<i32>(b, n);
    (ints(&ids), read(&weights, n), ints(&ran))
}

/// The class after the experts skips them only where it is strictly above
/// the best: not at a tie, and not as a NaN or beside one, which has to show.
#[test]
#[ignore = "needs Metal"]
fn an_expert_is_skipped_only_by_a_strictly_better_class() {
    // Equal logits: a quarter each, and 2^-25 more is the next float.
    let step = 2.0f32.powi(-25);
    assert_eq!(0.25 + step, 0.25f32.next_up());
    let nan = f32::NAN;
    for (logits, bias, ran) in [
        ([0.0; 4], [-0.5, 0.0, -0.5, 0.0], 1),
        ([0.0; 4], [-0.5, 0.0, -0.5, step], 3),
        ([0.0; 4], [-0.5, step, -0.5, step], 1),
        ([0.0; 4], [-0.5, step, -0.5, 0.0], 1),
        // All scores below zero order too.
        ([0.0; 4], [-3.0, -2.0, -1.0, -1.5], 2),
        ([0.0; 4], [-3.0, -2.0, -1.0, -0.5], 3),
        ([0.0; 4], [0.0, 1.0, 0.0, nan], 1),
        ([0.0; 4], [0.0, 1.0, nan, 5.0], 2),
        ([0.0; 4], [0.0, 1.0, nan, nan], 2),
    ] {
        let (ids, weights, got) = pick(&logits, &bias);
        assert_eq!(got, [ran], "{bias:?}");
        match ran {
            // Skipped: the expert is the best of them all the same.
            3 => assert_eq!(weights, [0.0], "{bias:?}"),
            _ => assert_eq!((&ids, &weights[..]), (&vec![ran], &[0.25][..]), "{bias:?}"),
        }
    }
    let (_, weights, ran) = pick(&[0.0, nan, 0.0, 9.0], &[0.0; 4]);
    assert!(ran[0] < 3 && weights[0].is_nan(), "{ran:?} {weights:?}");
}

/// Over more classes than a simdgroup has lanes: the weight is the expert's
/// share of all classes without the bias it was chosen by, and equal scores
/// go as ggml-metal's argsort leaves them.
#[test]
#[ignore = "needs Metal"]
fn the_best_expert_weighs_its_probability() {
    let (n, experts) = (40usize, 40usize);
    let mut logits = noise(n * (experts + 1), 16, 4.0);
    // Every other token ranks five equal logits.
    for row in logits.chunks_exact_mut(experts + 1).step_by(2) {
        for e in [3, 11, 17, 30, 38] {
            row[e] = 6.0;
        }
    }
    // And every third has a good class after the experts.
    for row in logits.chunks_exact_mut(experts + 1).step_by(3) {
        row[experts] = 7.5;
    }
    // One bias for the five, which are so still equal.
    let mut bias = noise(experts + 1, 17, 0.2);
    for e in [3, 11, 17, 30, 38] {
        bias[e] = 0.1;
    }
    let (ids, weights, ran) = pick(&logits, &bias);
    let ties = crate::score_order::argsort_ties(&shared_metal().unwrap().device);
    let (mut skipped, mut moved) = (0, 0);
    for (t, row) in logits.chunks_exact(experts + 1).enumerate() {
        let most = row.iter().copied().fold(f32::MIN, f32::max);
        let exps = row.iter().map(|x| {
            let x = sum(&[v(*x), v(-most)]);
            apply(x, f64::exp, x.0.exp() * 1.01, 2.0)
        });
        let exps: Vec<V> = exps.collect();
        let all = sum(&exps);
        let part = apply(all, |a| 1.0 / a, 1.01 / (all.0 * all.0), 2.5);
        let probs: Vec<V> = exps.iter().map(|e| mul(*e, part)).collect();
        let scores: Vec<f32> = probs
            .iter()
            .zip(&bias)
            .map(|(p, b)| p.0 as f32 + b)
            .collect();
        let best = ties.top_k(&scores[..experts], 1)[0];
        assert_eq!(ids[t], best as i32, "token {t}");
        moved += usize::from(best != 3 && t % 2 == 0);
        if scores[experts] > scores[best] {
            skipped += 1;
            assert_eq!((weights[t], ran[t]), (0.0, experts as i32), "token {t}");
        } else {
            within(&weights[t..=t], &[(probs[best].0, probs[best].1)], "weight");
            assert_eq!(ran[t], best as i32, "token {t}");
        }
    }
    assert!((1..n).contains(&skipped), "{skipped} of {n} skipped");
    assert!(moved > 0, "the lowest index always won");
}

const D: usize = 64;
const H: usize = 32;
const EXPERTS: usize = 3;
const FF: usize = 32;

/// The weights of a two-layer model, one pool for both layers.
struct Small {
    square: Vec<f32>,
    vector: Arc<[f32]>,
    ones: Arc<[f32]>,
    taps: Arc<[f32]>,
}

fn launch(w: &[f32], rows: usize, cols: usize) -> MulMmSgLaunch<'_> {
    f32_mul_mm_sg_launch(&w[..rows * cols], rows, cols, false).expect("an f32 GEMM")
}

impl Small {
    const HEADS: usize = 2;
    const HD: usize = 32;

    fn new() -> Self {
        let wide = (Self::HEADS + N_KV) * Self::HD;
        Self {
            square: noise(4 * D * wide, 20, 0.2),
            vector: noise(2 * wide, 21, 0.3).into(),
            ones: vec![1.0; 2 * wide].into(),
            taps: noise(2 * wide * Self::HD, 22, 0.2).into(),
        }
    }

    fn layer<'a>(&'a self, il: usize, v: &'a Views) -> LayerMetal<'a> {
        let (q, kv) = (Self::HEADS * Self::HD, N_KV * Self::HD);
        let join = || JoinMetal {
            s_hs: &v.ones_d,
            s_x: &v.ones_d,
            bias: &v.small_d,
        };
        let affine = |cols| AffineMetal {
            w: launch(&self.square[D..], H, cols),
            b: &v.small_h,
        };
        let plane = |from: usize, rows: usize, cols: usize| {
            crate::host_copy::bytes_of(&self.square[from..][..EXPERTS * rows * cols])
        };
        LayerMetal {
            attn_norm: &v.ones_d,
            cca: CcaMetal {
                attn: PrefillAttnBlock {
                    eps: 1e-5,
                    fold_x: None,
                    q: launch(&self.square, q, D),
                    k: launch(&self.square[7..], kv, D),
                    v: launch(&self.square[11..], kv, D),
                    n_heads: Self::HEADS,
                    q_gate: false,
                    value_anchor: None,
                    window: None,
                    extras: Default::default(),
                    rope: MetalRope::new(MetalRopeLayout::Neox),
                    layer_rope: Some(LayerRope {
                        theta: 10_000.0,
                        freq_factors: None,
                        attn_factor: None,
                    }),
                    o_proj: launch(&self.square[13..], D, q),
                    fold_branch: None,
                },
                head_dim: Self::HD,
                depthwise: &self.vector,
                depthwise_b: &v.small_qk,
                grouped: &self.taps,
                grouped_b: &v.small_qk,
                temperature: &v.temperature,
            },
            attn_join: join(),
            ffn_norm: &v.ones_d,
            router: RouterMetal {
                down: affine(D),
                eda: (il > 0).then_some(&v.small_h),
                norm: &v.ones_h,
                fc1: affine(H),
                fc2: affine(H),
                out: launch(&self.square[17..], EXPERTS + 1, H),
                selection_bias: &v.classes,
            },
            experts: MoePackedQ4 {
                gate: plane(0, FF, D).into(),
                up: plane(64, FF, D).into(),
                down: plane(128, D, FF).into(),
                gate_stride: FF * D * 4,
                up_stride: FF * D * 4,
                down_stride: D * FF * 4,
                n_experts: EXPERTS,
                ffn_rows: FF,
                hidden_rows: D,
                gate_row_bytes: D * 4,
                up_row_bytes: D * 4,
                down_row_bytes: FF * 4,
                gate_kind: "F32",
                up_kind: "F32",
                down_kind: "F32",
                scales: Default::default(),
            },
            ffn_join: join(),
            report: None,
        }
    }
}

/// The pool's vectors by their widths.
struct Views {
    ones_d: Arc<[f32]>,
    ones_h: Arc<[f32]>,
    small_d: Arc<[f32]>,
    small_h: Arc<[f32]>,
    small_qk: Arc<[f32]>,
    temperature: Arc<[f32]>,
    classes: Arc<[f32]>,
}

impl Views {
    fn new(s: &Small) -> Self {
        let cut = |v: &Arc<[f32]>, n: usize| -> Arc<[f32]> { v[..n].into() };
        Self {
            ones_d: cut(&s.ones, D),
            ones_h: cut(&s.ones, H),
            small_d: cut(&s.vector, D),
            small_h: cut(&s.vector, H),
            small_qk: cut(&s.vector, (Small::HEADS + N_KV) * Small::HD),
            temperature: cut(&s.ones, N_KV),
            classes: cut(&s.vector, EXPERTS + 1),
        }
    }
}

/// A batch the device did not finish leaves every row the sequence carries
/// as it was: run again, it and the token after it are what they are in a
/// sequence that never failed. Each is one wait.
#[test]
#[ignore = "needs Metal"]
fn a_batch_the_device_gave_up_on_leaves_the_sequence() {
    let small = Small::new();
    let views = Views::new(&small);
    let model = Zaya1Metal {
        n_embd: D,
        rms_eps: 1e-5,
        layers: (0..2).map(|il| small.layer(il, &views)).collect(),
        output_norm: &views.ones_d,
        output: launch(&small.square[19..], 50, D),
    };
    model.check().expect("the kernels serve it");
    let batches = [
        noise(5 * D, 30, 1.0),
        noise(D, 31, 1.0),
        noise(12 * D, 32, 1.0),
    ];
    let run = |fail: bool| -> Vec<Vec<f32>> {
        let mut dev = Zaya1Device::new(&model).expect("a state");
        let mut out = Vec::new();
        for rows in &batches {
            let held = dev.n_past();
            if fail {
                FAIL_NEXT.set(true);
                let failed = run_batch(&mut dev, &model, rows, true);
                assert!(matches!(failed, Err(MetalError::CommandFailed)));
                assert_eq!(dev.n_past(), held);
            }
            let before = crate::metal_waits_on_this_thread();
            out.push(run_batch(&mut dev, &model, rows, true).expect("a batch"));
            assert_eq!(crate::metal_waits_on_this_thread() - before, 1);
            assert_eq!(dev.n_past(), held + rows.len() / D);
        }
        out
    };
    let (clean, again) = (run(false), run(true));
    assert!(clean.iter().flatten().all(|x| x.is_finite()));
    assert_ne!(clean[0], clean[1]);
    assert_eq!(clean, again);
}
