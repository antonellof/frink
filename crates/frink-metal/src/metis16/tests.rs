//! Each Metis 1.6 kernel against its scalar twin: the engine's host body
//! (`frink_models::models::metis16`), restated here in `f64` with the error
//! single precision may add ([`V`]). Hardware tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored metis16`.

use std::sync::Arc;

use super::kernels::{self, Act, Bank, Choice};
use super::*;
use crate::attn::{MetalRope, MetalRopeLayout};
use crate::bind::testing::{buf, noise, read, run, Buf};
use crate::bind::At;
use crate::error_bound::{apply, close, mul, softmax, sum, v, V};
use crate::gpu::{f32_mul_mm_sg_launch, shared_metal};
use crate::timing::FAIL_NEXT;

fn sigmoid(x: V) -> V {
    let e = apply(V(-x.0, x.1), f64::exp, (-x.0).exp() * 1.01, 2.0);
    let all = sum(&[v(1.0), e]);
    apply(all, |a| 1.0 / a, 1.01 / (all.0 * all.0), 2.5)
}

/// `precise::tanh`.
fn tanh(x: V) -> V {
    apply(x, f64::tanh, 1.0, 5.0)
}

/// The steps that touch one element of each row: where the streams start, the
/// cuts of the fused projection, a pass' difference and the history.
#[test]
#[ignore = "needs Metal"]
fn the_elementwise_steps_are_the_hosts() {
    let (n, s, d) = (3usize, 3usize, 7usize);
    let (nq, nk, route) = (11usize, 5usize, 9usize);
    let width = nq + 2 * nk;
    let (emb, starts) = (noise(n * d, 1, 2.0), noise(s * d, 2, 2.0));
    let (fused, low) = (noise(n * width, 3, 2.0), noise(n * width, 4, 2.0));
    let (now, before) = (noise(n * d, 5, 2.0), noise(n * d, 6, 2.0));
    let meta = noise(n * (route + 3), 7, 2.0);
    let held = noise(n * route, 8, 2.0);
    let gate = -0.37f32;
    let room = [n * s * d, n * nq, n * nk, n * nk, n * d];
    let mut got: Vec<Buf> = Vec::new();
    run(|enc, dev| {
        got.extend(room.iter().map(|&len| buf(dev, &vec![9.0; len])));
        got.extend([buf(dev, &held), buf(dev, &held)]);
        let held = [&emb, &starts, &fused, &low, &now, &before, &meta].map(|x| buf(dev, x));
        let [emb, starts, fused, low, now, before, meta] = held.each_ref().map(|b| At::of(b));
        let at = |i: usize| At::of(&got[i]);
        kernels::encode_start(enc, dev, [emb, starts, at(0)], n, (s, d)).unwrap();
        let to = [at(1), at(2), at(3)];
        kernels::encode_qkv(enc, dev, [fused, low], to, n, (nq, nk), gate).unwrap();
        kernels::encode_diff(enc, dev, [now, before, at(4)], n * d).unwrap();
        let summary = (meta, route + 3);
        kernels::encode_history(enc, dev, at(5), summary, n, route, true).unwrap();
        kernels::encode_history(enc, dev, at(6), summary, n, route, false).unwrap();
    });

    let start = (0..n * s * d).map(|i| {
        let (t, at) = (i / (s * d), i % (s * d));
        sum(&[v(emb[t * d + at % d]), v(starts[at])])
    });
    let cut = |from: usize, len: usize| -> Vec<V> {
        let at = (0..n).flat_map(|t| (0..len).map(move |c| t * width + from + c));
        at.map(|i| sum(&[v(fused[i]), mul(v(low[i]), v(gate))]))
            .collect()
    };
    let diff = (0..n * d).map(|i| sum(&[v(now[i]), v(-before[i])]));
    let half = |x: f32| V(f64::from(x) * 0.5, 0.0);
    let left = |i: usize| half(meta[i / route * (route + 3) + i % route]);
    let first = (0..n * route).map(left);
    let later = (0..n * route).map(|i| sum(&[half(held[i]), left(i)]));
    for (i, (want, what)) in [
        (start.collect(), "the streams"),
        (cut(0, nq), "the queries"),
        (cut(nq, nk), "the keys"),
        (cut(nq + nk, nk), "the values"),
        (diff.collect::<Vec<V>>(), "the difference"),
        (first.collect(), "the first history"),
        (later.collect(), "the history"),
    ]
    .into_iter()
    .enumerate()
    {
        close(&read(&got[i], want.len()), &want, what);
    }
}

/// The mean of the streams is their sum by their number, a product that
/// upstream rounds in a kernel of its own is rounded here too, to the bit, and
/// a stream is written from what all of them were.
#[test]
#[ignore = "needs Metal"]
fn products_are_rounded_where_upstream_rounds_them() {
    let (n, s, d) = (3usize, 3usize, 50usize);
    let (x, out) = (noise(n * s * d, 1, 2.0), noise(n * d, 2, 2.0));
    let (fused, low) = (noise(n * d, 3, 2.0), noise(n * d, 4, 2.0));
    let gate = -0.37f32;
    let table = noise(s * (2 + s), 5, 1.0);
    // Every stream keeps itself: nothing but the one product is rounded.
    let mut alone = table.clone();
    for (i, m) in alone[2 * s..].iter_mut().enumerate() {
        *m = f32::from(i % (s + 1) == 0);
    }
    let mut got: Vec<Buf> = Vec::new();
    run(|enc, dev| {
        got.extend([buf(dev, &x), buf(dev, &x), buf(dev, &vec![9.0; n * d])]);
        got.extend((0..3).map(|_| buf(dev, &vec![9.0; n * d])));
        let held = [&x, &out, &table, &alone, &fused, &low].map(|x| buf(dev, x));
        let [x, out, table, alone, fused, low] = held.each_ref().map(|b| At::of(b));
        let at = |i: usize| At::of(&got[i]);
        kernels::encode_write(enc, dev, [at(0), out, table], n, (s, d)).unwrap();
        kernels::encode_write(enc, dev, [at(1), out, alone], n, (s, d)).unwrap();
        kernels::encode_mean(enc, dev, [x, at(2)], n, (s, d)).unwrap();
        // All queries but two columns.
        let to = [at(3), at(4), at(5)];
        kernels::encode_qkv(enc, dev, [fused, low], to, n, (d - 2, 1), gate).unwrap();
    });
    // The stream, the token and the column of element `i` of `x`.
    let place = |i: usize| (i / d % s, i / (s * d), i % d);
    let mixed = (0..n * s * d).map(|i| {
        let (dst, t, c) = place(i);
        let of = |src: usize| mul(v(table[(2 + src) * s + dst]), v(x[(t * s + src) * d + c]));
        let mixed = sum(&(0..s).map(of).collect::<Vec<_>>());
        sum(&[mixed, mul(v(table[s + dst]), v(out[t * d + c]))])
    });
    close(
        &read(&got[0], x.len()),
        &mixed.collect::<Vec<_>>(),
        "the write",
    );
    let mean = (0..n * d).map(|i| {
        let of = |k: usize| v(x[(i / d * s + k) * d + i % d]);
        let all = sum(&(0..s).map(of).collect::<Vec<_>>());
        apply(all, |a| a / s as f64, 1.0 / s as f64, 2.5)
    });
    close(&read(&got[2], n * d), &mean.collect::<Vec<_>>(), "the mean");

    let twice = |a: f32, b: f32, c: f32| (a + b * c, b.mul_add(c, a));
    let kept: Vec<_> = (0..x.len())
        .map(|i| {
            let (dst, t, c) = place(i);
            twice(x[i], table[s + dst], out[t * d + c])
        })
        .collect();
    let cut: Vec<_> = (0..n * d)
        .filter(|i| i % d < d - 2)
        .map(|i| twice(fused[i], low[i], gate))
        .collect();
    for (got, want) in [
        (read(&got[1], x.len()), kept),
        (read(&got[3], n * (d - 2)), cut),
    ] {
        let (two, one): (Vec<f32>, Vec<f32>) = want.into_iter().unzip();
        assert_ne!(two, one, "the rows cannot tell one rounding from two");
        assert_eq!(got, two);
    }
}

/// A term that is not there is none, not a zero through the bias, and a row
/// goes where the stride says.
#[test]
#[ignore = "needs Metal"]
fn a_sum_has_the_terms_there_are() {
    let (n, w, stride) = (3usize, 10usize, 13usize);
    let parts = [1, 2, 3, 4].map(|seed| noise(n * w, seed, 1.5));
    let bias = noise(w, 5, 1.0);
    for (there, act) in [
        ([true, false, false, false], Act::None),
        ([true, true, false, true], Act::Tanh),
        ([true, false, true, false], Act::Tanh),
        ([true; 4], Act::Silu),
    ] {
        let mut got = None;
        run(|enc, dev| {
            let bufs = parts.each_ref().map(|p| buf(dev, p));
            let terms = [0, 1, 2, 3].map(|i: usize| there[i].then_some(At::of(&bufs[i])));
            let (bias, out) = (buf(dev, &bias), buf(dev, &vec![9.0; n * stride]));
            let to = (At::of(&out), stride);
            kernels::encode_join(enc, dev, terms, At::of(&bias), to, n, w, act).unwrap();
            got = Some(out);
        });
        let got = read(&got.unwrap(), n * stride);
        for (t, row) in got.chunks_exact(stride).enumerate() {
            let want = (0..w).map(|c| {
                let terms = (0..4).filter(|&i| there[i]);
                let terms = terms.map(|i| v(parts[i][t * w + c]));
                let x = sum(&terms.chain([v(bias[c])]).collect::<Vec<_>>());
                match act {
                    Act::None => x,
                    Act::Tanh => tanh(x),
                    Act::Silu => mul(x, sigmoid(x)),
                }
            });
            let want: Vec<V> = want.collect();
            close(&row[..w], &want, &format!("{there:?} {act:?}"));
            assert!(row[w..].iter().all(|x| *x == 9.0), "past the row");
        }
    }
}

/// The terms of a sum go in one by one, in upstream's order: fast math is free
/// to take `a + (b + c)` for `(a + b) + c` and the other way.
#[test]
#[ignore = "needs Metal"]
fn sums_are_taken_in_upstreams_order() {
    let apart = |got: &[f32], want: Vec<(f32, f32)>, what: &str| {
        let (ours, other): (Vec<f32>, Vec<f32>) = want.into_iter().unzip();
        assert_ne!(ours, other, "{what}: cannot tell the orders apart");
        assert_eq!(got, ours, "{what}");
    };
    let (n, s, d) = (2usize, 2usize, 40usize);
    let parts = [1, 2, 3, 4].map(|seed| noise(n * d, seed, 1.5));
    let bias = noise(d, 5, 1.0);
    let (x, found) = (noise(n * s * d, 6, 1.0), noise(n * s * d, 7, 1.0));
    // `sigmoid(100)` is 1. The continuation's two first terms all but cancel,
    // and a pass that moved nothing leaves `tanh(0) - 0.5`.
    let (logit, near) = (1024.25f32, [-1023.8f32, -1023.93, -1023.71]);
    let mut got: Vec<Buf> = Vec::new();
    let mut conts: Vec<[Buf; 2]> = Vec::new();
    run(|enc, dev| {
        let bufs = parts.each_ref().map(|p| buf(dev, p));
        let by = buf(dev, &bias);
        got.push(buf(dev, &vec![9.0; n * d]));
        let to = (At::of(&got[0]), d);
        let terms = bufs.each_ref().map(|b| Some(At::of(b)));
        kernels::encode_join(enc, dev, terms, At::of(&by), to, n, d, Act::None).unwrap();
        got.extend([buf(dev, &x), buf(dev, &found)]);
        let rows = [At::of(&got[1]), At::of(&got[2])];
        let gate = [&vec![0.0; s * d], &vec![100.0; s]].map(|x| buf(dev, x));
        let with = [At::of(&by), At::of(&gate[0]), At::of(&gate[1])];
        kernels::encode_blend(enc, dev, rows, with, n, (s, d)).unwrap();
        let (state, still) = (buf(dev, &vec![1.0; d]), buf(dev, &vec![0.0; d]));
        for b in near {
            conts.push([(logit, b), (logit + b, 0.0)].map(|(logit, b)| {
                let (logit, b, out) = (buf(dev, &[logit]), buf(dev, &[b]), buf(dev, &[9.0]));
                let from = [&logit, &b, &state, &still, &out].map(|b| At::of(b));
                kernels::encode_cont(enc, dev, from, 1, d, 8.0).unwrap();
                out
            }));
        }
    });
    let [a, b, c, e] = &parts;
    let joined = (0..n * d).map(|i| {
        let bias = bias[i % d];
        let other = a[i] + (b[i] + (c[i] + (e[i] + bias)));
        (a[i] + b[i] + c[i] + e[i] + bias, other)
    });
    apart(&read(&got[0], n * d), joined.collect(), "the join");
    let blended = (0..n * s * d).map(|i| {
        let bias = bias[i % d];
        (x[i] + (found[i] + bias), x[i] + found[i] + bias)
    });
    apart(&read(&got[1], n * s * d), blended.collect(), "the blend");
    assert!(near.iter().any(|b| logit + b - 0.5 != logit + (b - 0.5)));
    for (b, [three, two]) in near.iter().zip(&conts) {
        assert_eq!(read(three, 1), read(two, 1), "a bias of {b}");
    }
}

/// Every stream asks its own token's entries and none that is not written
/// yet: those have a share, and values no other has. (Fast math may drop a
/// NaN.)
#[test]
#[ignore = "needs Metal"]
fn a_stream_finds_its_tokens_entries() {
    let (n, s, room) = (2usize, 3usize, 40usize);
    for (m, held) in [(12usize, 1usize), (12, 4), (40, 37)] {
        let q = noise(n * s * m, 1, 2.0);
        let bias = noise(m, 2, 1.0);
        let entries = |seed, unwritten| {
            let mut x = noise(n * room * m, seed, 2.0);
            for bank in x.chunks_exact_mut(room * m) {
                bank[held * m..].fill(unwritten);
            }
            x
        };
        let (keys, values) = (entries(3, 0.0), entries(4, 1e9));
        let mut got = None;
        run(|enc, dev| {
            let bufs = [&q, &bias, &keys, &values].map(|x| buf(dev, x));
            let out = buf(dev, &vec![9.0; n * s * m]);
            let bank = Bank {
                keys: At::of(&bufs[2]),
                values: At::of(&bufs[3]),
                width: m,
                room,
                held,
            };
            let rows = [&bufs[0], &bufs[1], &out].map(|b| At::of(b));
            kernels::encode_find(enc, dev, rows, bank, n, s).unwrap();
            got = Some(out);
        });
        let scale = v(1.0 / (m as f32).sqrt());
        let mut want = Vec::new();
        for (i, q) in q.chunks_exact(m).enumerate() {
            let at = |e: usize| (i / s * room + e) * m;
            let scores = (0..held).map(|e| {
                let key = &keys[at(e)..][..m];
                let asked = q.iter().zip(&bias).map(|(q, b)| sum(&[v(*q), v(*b)]));
                let terms: Vec<V> = asked.zip(key).map(|(q, k)| mul(q, v(*k))).collect();
                mul(sum(&terms), scale)
            });
            let share = softmax(&scores.collect::<Vec<_>>());
            want.extend((0..m).map(|c| {
                let found = share.iter().enumerate();
                let found = found.map(|(e, p)| mul(v(values[at(e) + c]), *p));
                sum(&found.collect::<Vec<_>>())
            }));
        }
        close(
            &read(&got.unwrap(), n * s * m),
            &want,
            &format!("{held} of {m}"),
        );
    }
}

/// The gate is taken from the stream as it was, and what was found is left
/// with its bias and ahead of the gate, for the mean.
#[test]
#[ignore = "needs Metal"]
fn a_stream_takes_its_share_of_what_it_found() {
    let (n, s) = (2usize, 3usize);
    for d in [20usize, 64, 1500] {
        let (x, found) = (noise(n * s * d, 1, 1.0), noise(n * s * d, 2, 1.0));
        let bias = noise(d, 3, 0.5);
        let gate = noise(s * d, 4, 2.0 / (d as f32).sqrt());
        let gate_b = noise(s, 5, 1.0);
        let mut got = None;
        run(|enc, dev| {
            let rows = [&x, &found].map(|x| buf(dev, x));
            let by = [&bias, &gate, &gate_b].map(|x| buf(dev, x));
            let (at, by) = (
                rows.each_ref().map(|b| At::of(b)),
                by.each_ref().map(|b| At::of(b)),
            );
            kernels::encode_blend(enc, dev, at, by, n, (s, d)).unwrap();
            got = Some(rows);
        });
        let (mut streams, mut left) = (Vec::new(), Vec::new());
        for i in 0..n * s {
            let row = &x[i * d..][..d];
            let w = &gate[i % s * d..][..d];
            let terms: Vec<V> = row.iter().zip(w).map(|(x, w)| mul(v(*x), v(*w))).collect();
            let open = sigmoid(sum(&[sum(&terms), v(gate_b[i % s])]));
            for c in 0..d {
                let add = sum(&[v(found[i * d + c]), v(bias[c])]);
                left.push(add);
                streams.push(sum(&[v(row[c]), mul(add, open)]));
            }
        }
        let got = got.unwrap();
        close(&read(&got[0], n * s * d), &streams, "the streams");
        close(&read(&got[1], n * s * d), &left, "what was found");
    }
}

/// Chosen by logits and bias in the order ggml-metal's argsort leaves, equal
/// ones too, weighed by the logits alone, and the certainty is of every
/// expert.
#[test]
#[ignore = "needs Metal"]
fn the_experts_are_picked_with_the_bias_and_weighed_without() {
    let (n, route) = (12usize, 35usize);
    for (experts, used) in [(6usize, 4usize), (40, 3), (40, 34)] {
        let mut logits = noise(n * experts, 1, 3.0);
        let mut bias = noise(experts, 2, 4.0);
        // Every other token ranks four equal scores.
        let equal = [1, 2, 4, 5];
        equal.iter().for_each(|&e| bias[e] = 0.5);
        for row in logits.chunks_exact_mut(experts).step_by(2) {
            equal.iter().for_each(|&e| row[e] = 3.5);
        }
        let identity = noise(experts * route, 3, 1.0);
        let mut got = None;
        run(|enc, dev| {
            let from = [&logits, &bias, &identity].map(|x| buf(dev, x));
            let to = [n * used, n * used, n * (route + 3)].map(|len| buf(dev, &vec![9.0; len]));
            let by = Choice {
                selection_bias: At::of(&from[1]),
                identity: At::of(&from[2]),
                experts,
                used,
                route,
            };
            let out = to.each_ref().map(|b| At::of(b));
            kernels::encode_pick(enc, dev, At::of(&from[0]), by, out, n).unwrap();
            got = Some(to);
        });
        let [ids, weights, meta] = got.unwrap();
        let ids = crate::host_copy::read::<i32>(&ids, n * used);
        let (weights, meta) = (read(&weights, n * used), read(&meta, n * (route + 3)));
        let ties = crate::score_order::argsort_ties(&shared_metal().unwrap().device);
        let mut moved = 0;
        for (t, row) in logits.chunks_exact(experts).enumerate() {
            let scores: Vec<f32> = row.iter().zip(&bias).map(|(x, b)| x + b).collect();
            let best = ties.top_k(&scores, used);
            let ids: Vec<usize> = ids[t * used..][..used]
                .iter()
                .map(|e| *e as usize)
                .collect();
            assert_eq!(ids, best, "token {t} of {experts}");
            let bare = frink_quant::tie_order::TieOrder::LowestIndex;
            moved += usize::from(bare.top_k(row, used) != best);
            let of = |ids: &[usize]| softmax(&ids.iter().map(|&e| v(row[e])).collect::<Vec<_>>());
            let want = of(&best);
            close(&weights[t * used..][..used], &want, "the weights");
            let summary = (0..route).map(|c| {
                let terms = best.iter().zip(&want);
                let terms = terms.map(|(e, w)| mul(v(identity[e * route + c]), *w));
                sum(&terms.collect::<Vec<_>>())
            });
            let all = of(&(0..experts).collect::<Vec<_>>());
            let terms = all.iter().map(|p| {
                // Off by 2^-21 near 1, where three units in the last place
                // are fewer (Metal's table).
                let log = apply(*p, f64::ln, 1.01 / p.0, 3.0);
                mul(*p, V(log.0, log.1 + 2f64.powi(-21)))
            });
            let entropy = sum(&terms.collect::<Vec<_>>());
            let most = all.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0));
            let want: Vec<V> = summary
                .chain([V(-entropy.0, entropy.1), most.unwrap()])
                .collect();
            let left = &meta[t * (route + 3)..][..route + 3];
            close(&left[..route + 2], &want, "what they leave");
            assert_eq!(left[route + 2], 9.0, "the continuation's place");
        }
        assert!(moved > 0, "the bias changed no choice");
    }
}

/// The continuation, its logit held on either side and free between, and a
/// state of nothing divided by what upstream allows at the least, which a
/// small difference can tell from none.
#[test]
#[ignore = "needs Metal"]
fn the_continuation_reads_how_far_a_pass_moved() {
    let (n, limit) = (5usize, 0.8f32);
    let (logit, bias) = ([-4.0f32, -0.3, 0.1, 0.4, 4.0], 0.05f32);
    for d in [20usize, 64, 1500] {
        let mut state = noise(n * d, 1, 1.0);
        state[2 * d..3 * d].fill(0.0);
        let mut diff = noise(n * d, 2, 0.7);
        diff[2 * d..3 * d].iter_mut().for_each(|x| *x *= 1e-6);
        let mut got = None;
        run(|enc, dev| {
            let from = [&logit[..], &[bias], &state, &diff].map(|x| buf(dev, x));
            let out = buf(dev, &vec![9.0; n]);
            let [a, b, c, e] = from.each_ref().map(|b| At::of(b));
            kernels::encode_cont(enc, dev, [a, b, c, e, At::of(&out)], n, d, limit).unwrap();
            got = Some(out);
        });
        let rms = |x: &[f32]| {
            let squares: Vec<V> = x.iter().map(|x| mul(v(*x), v(*x))).collect();
            let mean = apply(sum(&squares), |s| s / d as f64, 1.0 / d as f64, 2.5);
            match mean.0 > 0.0 {
                true => apply(mean, f64::sqrt, 0.51 / mean.0.sqrt(), 3.0),
                false => V(0.0, 0.0),
            }
        };
        let (mut held, mut want) = (0, Vec::new());
        for t in 0..n {
            let (was, moved) = (rms(&state[t * d..][..d]), rms(&diff[t * d..][..d]));
            let was = V(was.0.max(f64::from(1.0e-6f32)), was.1);
            let one = apply(was, |x| 1.0 / x, 1.01 / (was.0 * was.0), 2.5);
            let x = sum(&[v(logit[t]), v(bias), tanh(mul(moved, one)), v(-0.5)]);
            let most = f64::from(limit);
            held += usize::from(x.0.abs() > most);
            want.push(sigmoid(V(x.0.clamp(-most, most), x.1)));
        }
        assert!((1..n).contains(&held), "{held} of {n} held");
        close(&read(&got.unwrap(), n), &want, "the continuation");
    }
}

const D: usize = 64;
const Z: usize = 32;
const ROUTE: usize = 32;
const MEM: usize = 32;
const S: usize = 3;
const PASSES: usize = 2;
const EXPERTS: usize = 3;

/// One pool of weights for every matrix of a small model, and the vectors by
/// their widths.
struct Small {
    pool: Vec<f32>,
    ones: Arc<[f32]>,
    z: Arc<[f32]>,
    d: Arc<[f32]>,
    experts: Arc<[f32]>,
    identity: Arc<[f32]>,
    table: Vec<Arc<[f32]>>,
    entries: Arc<[f32]>,
    streams: Arc<[f32]>,
    one: Arc<[f32]>,
    gate_b: Arc<[f32]>,
    conv: Arc<[f32]>,
    conv_b: Arc<[f32]>,
    decay: Arc<[f32]>,
}

impl Small {
    const HD: usize = 32;
    const GROUP_STATE: usize = 4;

    fn new() -> Self {
        let vector = |n: usize, seed| -> Arc<[f32]> { noise(n, seed, 0.3).into() };
        let wide = D + 2 * Self::GROUP_STATE;
        Self {
            pool: noise(64 * 1024, 20, 0.2),
            ones: vec![1.0; D].into(),
            z: vector(Z, 21),
            d: vector(D, 22),
            experts: vector(EXPERTS, 23),
            identity: vector(EXPERTS * ROUTE, 24),
            table: (0..PASSES as u32)
                .map(|p| vector(S * (2 + S), 25 + p))
                .collect(),
            entries: vector(PASSES * 2 * MEM, 27),
            streams: vector(S * D, 28),
            one: vec![0.1].into(),
            gate_b: vector(S, 29),
            conv: vector(4 * wide, 30),
            conv_b: vector(wide, 31),
            decay: vec![-1.0; 2].into(),
        }
    }

    /// A matrix that starts `at` floats into the pool.
    fn m(&self, at: usize, rows: usize, cols: usize) -> MulMmSgLaunch<'_> {
        f32_mul_mm_sg_launch(&self.pool[at..][..rows * cols], rows, cols, false).expect("f32")
    }

    fn affine<'a>(&'a self, at: usize, b: &'a Arc<[f32]>, cols: usize) -> AffineMetal<'a> {
        AffineMetal {
            w: self.m(at, b.len(), cols),
            b,
        }
    }

    fn joined(&self, at: usize) -> JoinedMetal<'_> {
        let part = |i: usize, cols| self.m(at + i, ROUTE, cols);
        JoinedMetal {
            parts: [part(0, D), part(1, D), part(2, D), part(3, ROUTE)],
            b: &self.z,
        }
    }

    fn site(&self) -> SiteMetal<'_> {
        SiteMetal {
            norm: &self.ones,
            tables: &self.table,
        }
    }

    fn attention(&self) -> MixerMetal<'_> {
        let (q, k) = (2 * Self::HD, Self::HD);
        let qkv = |from: usize, rows| self.m(40 + from * D, rows, D);
        MixerMetal::Attention(Box::new(AttentionMetal {
            attn: PrefillAttnBlock {
                eps: 1e-5,
                fold_x: None,
                q: qkv(0, q),
                k: qkv(q, k),
                v: qkv(q + k, k),
                n_heads: 2,
                q_gate: false,
                value_anchor: None,
                window: None,
                extras: Default::default(),
                rope: MetalRope::new(MetalRopeLayout::Neox),
                layer_rope: None,
                o_proj: self.m(41, D, q),
                fold_branch: None,
            },
            n_kv: 1,
            head_dim: Self::HD,
            qkv: qkv(0, q + 2 * k),
            lora_down: self.m(42, 3, D),
            lora_up: self.m(43, q + 2 * k, 3),
            gates: &[0.5, -0.5],
        }))
    }

    fn mamba2(&self) -> MixerMetal<'_> {
        let wide = D + 2 * Self::GROUP_STATE;
        MixerMetal::Mamba2(Box::new(Mamba2Weights {
            in_proj: self.m(44, D + wide + 2, D),
            conv1d: &self.conv,
            conv_bias: &self.conv_b,
            d_conv: 4,
            dt_bias: &self.decay,
            a: &self.decay,
            d: &self.decay,
            norm: Some(&self.ones),
            norm_eps: 1e-5,
            out_proj: self.m(45, D, D),
            d_inner: D,
            d_state: Self::GROUP_STATE,
            n_head: 2,
            n_group: 1,
        }))
    }

    fn layer<'a>(&'a self, mixer: MixerMetal<'a>) -> LayerMetal<'a> {
        let plane = |at: usize| crate::host_copy::bytes_of(&self.pool[at..][..EXPERTS * Z * Z]);
        LayerMetal {
            mixer,
            mixer_site: self.site(),
            moe: FeatureMoeMetal {
                down: self.m(46, Z, D),
                router: self.affine(47, &self.experts, Z + ROUTE),
                selection_bias: &self.experts,
                used: 2,
                experts: MoePackedQ4 {
                    gate: plane(0).into(),
                    up: plane(64).into(),
                    down: plane(128).into(),
                    gate_stride: Z * Z * 4,
                    up_stride: Z * Z * 4,
                    down_stride: Z * Z * 4,
                    n_experts: EXPERTS,
                    ffn_rows: Z,
                    hidden_rows: Z,
                    gate_row_bytes: Z * 4,
                    up_row_bytes: Z * 4,
                    down_row_bytes: Z * 4,
                    gate_kind: "F32",
                    up_kind: "F32",
                    down_kind: "F32",
                    scales: Default::default(),
                },
                identity: &self.identity,
                shared: [48, 49, 50].map(|at| self.m(at, Z, Z)),
                up: self.m(51, D, Z),
                report: None,
            },
            ffn_site: self.site(),
        }
    }

    fn model(&self) -> Metis16Metal<'_> {
        Metis16Metal {
            n_embd: D,
            rms_eps: 1e-5,
            passes: PASSES,
            starts: &self.streams,
            streams: S,
            layers: vec![self.layer(self.mamba2()), self.layer(self.attention())],
            memory: MemoryMetal {
                state_write: self.m(52, MEM, D),
                meta_write: self.m(53, MEM, ROUTE + 3),
                entry_bias: &self.entries,
                query: self.affine(54, &self.z, D),
                key: self.affine(55, &self.z, MEM),
                value: self.affine(56, &self.z, MEM),
                out: self.affine(57, &self.d, MEM),
                gate: &self.streams,
                gate_b: &self.gate_b,
                route: self.joined(58),
            },
            continuation: ContinuationMetal {
                hidden: self.joined(70),
                output: self.affine(80, &self.one, ROUTE),
                limit: 0.8,
            },
            output_norm: &self.ones,
            output: self.m(81, 50, D),
        }
    }
}

/// A batch the device did not finish leaves all that the sequence carries as
/// it was, Mamba-2's states too: run again, it and the token after it are
/// what they are in a sequence that never failed. Each is one wait.
#[test]
#[ignore = "needs Metal"]
fn a_batch_the_device_gave_up_on_leaves_the_sequence() {
    let small = Small::new();
    let model = small.model();
    model.check().expect("the kernels serve it");
    let batches = [
        noise(5 * D, 90, 1.0),
        noise(D, 91, 1.0),
        noise(12 * D, 92, 1.0),
    ];
    let run = |fail: bool| -> Vec<Vec<f32>> {
        let mut dev = Metis16Device::new(&model).expect("a state");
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
