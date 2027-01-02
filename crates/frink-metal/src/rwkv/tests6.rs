//! The kernels that only RWKV-6 has against their scalar twins, by the rules of
//! `tests.rs`: what goes through `rounded` and `added` alone is to the bit on
//! any GPU, and what fast math may contract or reorder is within a derived
//! bound.

use super::kernels::{self, Act, Join};
use super::kernels6::{self, Heads, Mix};
use super::tests::{launched, less, vs, D, HEADS};
use super::*;
use crate::bind::testing::{buf, noise, read, run, EPS};
use crate::bind::At;
use crate::error_bound::{apply, close, mul, sum, v, V};

/// An RMS norm with a bias is not centred.
///
/// Sabotage: take the mean in it too.
#[test]
#[ignore = "needs Metal"]
fn an_rms_norm_with_a_bias_keeps_its_mean() {
    let (eps, n) = (1e-3, 3);
    for d in [60usize, D, 320] {
        let mut x = noise(n * d, 60, 1.5);
        x.iter_mut().for_each(|x| *x += 0.7);
        let (w, b) = (noise(d, 61, 1.5), noise(d, 62, 0.5));
        let mut want = Vec::new();
        for row in x.chunks(d) {
            let squares: Vec<V> = row.iter().map(|x| mul(v(*x), v(*x))).collect();
            let squares = sum(&squares);
            let part = d as f64;
            let mean = V(
                squares.0 / part,
                squares.1 / part + 1.01 * EPS * (squares.0 + squares.1) / part,
            );
            let mean = sum(&[mean, v(eps)]);
            let slope = 0.51 * mean.0.powf(-1.5);
            let scale = apply(mean, |x| 1.0 / x.sqrt(), slope, 4.0);
            let scaled = row.iter().zip(w.iter().zip(&b));
            want.extend(scaled.map(|(x, (w, b))| sum(&[mul(mul(v(*x), scale), v(*w)), v(*b)])));
        }
        let got = launched(&[&x, &w, &b], &[n * d], |enc, dev, i, o| {
            let how = (eps, false);
            kernels::encode_norm(enc, dev, [i[0], o[0]], [i[1], i[2]], (n, d), how).unwrap();
        });
        close(&got[0], &want, "normed");
    }
}

fn acted(x: &[f32], b: &[f32], act: impl for<'b> Fn(At<'b>) -> Act<'b>) -> Vec<f32> {
    let mut got = None;
    run(|enc, dev| {
        let (out, other) = (buf(dev, x), buf(dev, b));
        let act = act(At::of(&other));
        kernels::encode_act(enc, dev, At::of(&out), act, (x.len(), b.len())).unwrap();
        got = Some(out);
    });
    read(&got.unwrap(), x.len())
}

/// Sabotage: swap two of them.
#[test]
#[ignore = "needs Metal"]
// A variant by its name is of one lifetime, and `acted` needs any.
#[allow(clippy::redundant_closure)]
fn rwkv_6s_activations_are_the_hosts() {
    let (d, n) = (40, 3);
    let (x, b) = (noise(n * d, 63, 3.0), noise(d, 64, 2.0));
    let each = |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> {
        let x = x.iter().enumerate();
        x.map(|(i, x)| f(*x, b[i % d])).collect()
    };
    // One op of ggml's each, which rounds once.
    assert_eq!(acted(&x, &b, |b| Act::Plus(b)), each(&|x, b| x + b));
    assert_eq!(acted(&x, &b, |b| Act::Times(b)), each(&|x, b| x * b));
    assert_eq!(acted(&x, &b, |_| Act::Half), each(&|x, _| x * 0.5));

    let silu = |x: f64| x / (1.0 + (-x).exp());
    let want: Vec<V> = x.iter().map(|x| apply(v(*x), silu, 1.1, 8.0)).collect();
    close(&acted(&x, &b, |_| Act::Silu), &want, "silu");
    let twice = |(i, x): (usize, &f32)| {
        let x = sum(&[v(*x), v(b[i % d])]);
        let grown = apply(x, f64::exp, x.0.exp() * 1.01, 4.0);
        let V(y, off) = apply(V(-grown.0, grown.1), f64::exp, (-grown.0).exp() * 1.01, 4.0);
        // Below the smallest normal number fast math has a zero.
        V(y, off + f64::from(f32::MIN_POSITIVE))
    };
    let want: Vec<V> = x.iter().enumerate().map(twice).collect();
    close(&acted(&x, &b, |b| Act::DoubleExp(b)), &want, "exp of exp");
}

/// Every token's row by its own term of this mix and the row before it, the
/// kept one at the batch's edge, for ranks of each of the kernel's ways
/// through a row: short, in blocks, and with columns after the last block.
///
/// Sabotage: take the term of the mix before, or leave the last columns out.
#[test]
#[ignore = "needs Metal"]
fn a_row_is_mixed_by_its_own_term() {
    let (n, mix) = (3, 2);
    for rank in [16usize, 32, 40, 64] {
        let (terms, up) = (noise(n * 5 * rank, 65, 1.0), noise(D * rank, 66, 0.5));
        let (lerp, x, kept) = (noise(D, 67, 1.0), noise(n * D, 68, 1.0), noise(D, 69, 1.0));
        let got = launched(
            &[&terms, &up, &lerp, &x, &kept],
            &[n * D],
            |enc, dev, i, o| {
                let bufs = Mix {
                    terms: i[0],
                    up: i[1],
                    lerp: i[2],
                    x: i[3],
                    kept: i[4],
                    out: o[0],
                };
                kernels6::encode_mix(enc, dev, bufs, mix, (n, D, rank)).unwrap();
            },
        );
        let seen = [&kept[..], &x[..]].concat();
        let mut want = Vec::new();
        for t in 0..n {
            let term = &terms[(t * 5 + mix) * rank..][..rank];
            for c in 0..D {
                let row = up[c * rank..][..rank].iter().zip(term);
                let row: Vec<V> = row.map(|(a, b)| mul(v(*a), v(*b))).collect();
                let (before, now) = (v(seen[t * D + c]), v(seen[(t + 1) * D + c]));
                let share = sum(&[sum(&row), v(lerp[c])]);
                want.push(sum(&[mul(share, less(before, now)), now]));
            }
        }
        close(&got[0], &want, &format!("rank {rank}"));
    }
}

/// Six heads in a row share two of keys: `AAABBB`, each token's, less what the
/// decay keeps where it is asked for. To the bit.
///
/// Sabotage: repeat them as `ABABAB`.
#[test]
#[ignore = "needs Metal"]
fn heads_in_a_row_share_their_keys() {
    let (n, heads, times) = (2, 6, 3);
    let len = n * heads * HEAD_SIZE;
    let (x, w) = (noise(len / times, 70, 1.0), noise(len, 71, 1.0));
    let shared: Vec<f32> = x.chunks(HEAD_SIZE).flat_map(|h| h.repeat(times)).collect();
    let less: Vec<f32> = shared.iter().zip(&w).map(|(x, w)| x - x * w).collect();
    let got = launched(&[&x, &w], &[len, len], |enc, dev, i, o| {
        let shape = (n, heads, times);
        kernels6::encode_heads(enc, dev, [i[0], o[0]], None, shape).unwrap();
        kernels6::encode_heads(enc, dev, [i[0], o[1]], Some(i[1]), shape).unwrap();
    });
    assert_eq!(got[0], shared);
    assert_eq!(got[1], less);
}

/// Both recurrences over every head's own matrix, in one batch and in two: what
/// each token is given, `wkv6` of the matrix before its step and the gated
/// linear attention of the one after, and the matrix that is left, which is not
/// written over the one that was read.
///
/// The gated linear attention's twin is the CPU's op
/// (`ggml_compute_forward_gla_f32`), the only one upstream has for a Mac.
///
/// Sabotage: give `wkv6` the matrix after the step; leave the receptance
/// unscaled.
#[test]
#[ignore = "needs Metal"]
fn a_head_carries_its_matrix_in_both_recurrences() {
    let n = 5;
    const S: usize = HEAD_SIZE;
    // `k, v, r, w`, with decays below one, as a model's are.
    let mut x = [72, 73, 74, 75].map(|seed| noise(n * D, seed, 0.3));
    x[3].iter_mut().for_each(|w| *w += 0.6);
    let (first, state) = (noise(D, 76, 1.0), noise(D * S, 77, 0.5));
    for linear in [false, true] {
        let mut held = vs(&state);
        let mut want = Vec::new();
        for row in 0..n * HEADS {
            let h = row % HEADS;
            let of = |which: usize, i: usize| v(x[which][row * S + i]);
            for i in 0..S {
                let seen: Vec<V> = (0..S)
                    .map(|j| {
                        let s = &mut held[(h * S + j) * S + i];
                        let kv = mul(of(0, j), of(1, i));
                        let before = sum(&[mul(v(first[h * S + j]), kv), *s]);
                        *s = sum(&[mul(*s, of(3, j)), kv]);
                        match linear {
                            true => mul(mul(of(2, j), v(0.125)), *s),
                            false => mul(of(2, j), before),
                        }
                    })
                    .collect();
                want.push(sum(&seen));
            }
        }
        let wkv = |from: usize, to: usize, state: &[f32]| {
            let mut ins: Vec<&[f32]> = x.iter().map(|x| &x[from * D..to * D]).collect();
            ins.extend([&first[..], state]);
            launched(&ins, &[(to - from) * D, D * S], |enc, dev, i, o| {
                let heads = Heads {
                    rows: std::array::from_fn(|k| i[k]),
                    first: (!linear).then_some(i[4]),
                    state: [i[5], o[1]],
                    out: o[0],
                };
                kernels6::encode_wkv(enc, dev, heads, (to - from, HEADS)).unwrap();
            })
        };
        let whole = wkv(0, n, &state);
        close(&whole[0], &want, "given");
        close(&whole[1], &held, "left");
        let begun = wkv(0, 2, &state);
        let rest = wkv(2, n, &begun[1]);
        assert_eq!([&begun[0][..], &rest[0]].concat(), whole[0]);
        assert_eq!(rest[1], whole[1]);
    }
}

/// Without a value of the token's own there is none in the sum: the gate alone,
/// to the bit.
///
/// Sabotage: join whatever is bound.
#[test]
#[ignore = "needs Metal"]
fn a_join_without_an_own_term_is_the_gate() {
    let n = 2;
    let (x, gate) = (noise(n * D, 78, 1.0), noise(n * D, 79, 1.0));
    let mut got = None;
    run(|enc, dev| {
        let (out, gate) = (buf(dev, &x), buf(dev, &gate));
        let join = Join {
            x: At::of(&out),
            own: None,
            norm: None,
            gate: Some(At::of(&gate)),
        };
        kernels::encode_join(enc, dev, join, (n, HEADS)).unwrap();
        got = Some(out);
    });
    let want: Vec<f32> = x.iter().zip(&gate).map(|(x, g)| x * g).collect();
    assert_eq!(read(&got.unwrap(), n * D), want);
}
