//! Each RWKV kernel against its scalar twin: the engine's host body
//! (`frink_models::models::rwkv7_base`, and `rwkv6_base` in `tests6.rs`),
//! restated here in `f64` with the error single precision may add ([`V`]).
//! Hardware tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored rwkv`.

use std::sync::Arc;

use super::kernels::{self, Act, Join, Keys};
use super::*;
use crate::bind::testing::{buf, noise, read, run, Buf, EPS};
use crate::bind::At;
use crate::error_bound::{apply, close, mul, sum, v, V};
use crate::gpu::f32_mul_mm_sg_launch;
use crate::timing::FAIL_NEXT;

pub(super) const HEADS: usize = 3;
pub(super) const D: usize = HEADS * HEAD_SIZE;

pub(super) fn less(a: V, b: V) -> V {
    sum(&[a, V(-b.0, b.1)])
}

pub(super) fn vs(x: &[f32]) -> Vec<V> {
    x.iter().copied().map(v).collect()
}

/// Metal allows `exp` four ulps with fast math, and the two roundings after
/// it one each and a half.
fn sigmoid(x: V) -> V {
    apply(x, |x| 1.0 / (1.0 + (-x).exp()), 0.25, 8.0)
}

/// Runs `f` over `ins` and one `out` of each length, and reads those.
pub(super) fn launched(
    ins: &[&[f32]],
    outs: &[usize],
    f: impl FnOnce(&crate::bind::Enc, &Dev, &[At<'_>], &[At<'_>]),
) -> Vec<Vec<f32>> {
    let mut held: Vec<Buf> = Vec::new();
    run(|enc, dev| {
        let ins: Vec<Buf> = ins.iter().map(|x| buf(dev, x)).collect();
        held = outs.iter().map(|n| buf(dev, &vec![9.0; *n])).collect();
        let ins: Vec<At<'_>> = ins.iter().map(|b| At::of(b)).collect();
        let outs: Vec<At<'_>> = held.iter().map(|b| At::of(b)).collect();
        f(enc, dev, &ins, &outs);
    });
    held.iter().zip(outs).map(|(b, n)| read(b, *n)).collect()
}

/// A row of `x` centred and scaled to a variance of one.
fn normed(x: &[f32], eps: f32) -> Vec<V> {
    let n = x.len() as f64;
    let part = |v: V| V(v.0 / n, v.1 / n + 1.01 * EPS * (v.0.abs() + v.1) / n);
    let mean = part(sum(&vs(x)));
    let centred: Vec<V> = x.iter().map(|x| less(v(*x), mean)).collect();
    let squares: Vec<V> = centred.iter().map(|c| mul(*c, *c)).collect();
    let variance = sum(&[part(sum(&squares)), v(eps)]);
    let slope = 0.51 * variance.0.powf(-1.5);
    let scale = apply(variance, |x| 1.0 / x.sqrt(), slope, 4.0);
    centred.iter().map(|c| mul(*c, scale)).collect()
}

/// A LayerNorm with a bias, of a width that leaves the last lanes without a
/// four, and of one with more than one simdgroup.
#[test]
#[ignore = "needs Metal"]
fn a_layer_norm_is_centred_scaled_and_moved() {
    let eps = 1e-3;
    for d in [60usize, D, 320] {
        let n = 3;
        let mut x = noise(n * d, 1, 1.5);
        x.iter_mut().for_each(|x| *x += 0.7);
        let (w, b) = (noise(d, 2, 1.5), noise(d, 3, 0.5));
        let want = x.chunks(d).flat_map(|row| {
            let scaled = normed(row, eps).into_iter().enumerate();
            let moved = |(i, y): (usize, V)| sum(&[mul(y, v(w[i])), v(b[i])]);
            scaled.map(moved).collect::<Vec<_>>()
        });
        let want: Vec<V> = want.collect();
        let got = launched(&[&x, &w, &b], &[n * d], |enc, dev, i, o| {
            kernels::encode_norm(enc, dev, [i[0], o[0]], [i[1], i[2]], (n, d), (eps, true))
                .unwrap();
        });
        close(&got[0], &want, "normed");
    }
}

/// A row is mixed with the one before it, across the edge of the batch with the
/// one that was kept, and from a row in the middle on as from the first.
#[test]
#[ignore = "needs Metal"]
fn a_row_is_mixed_with_the_one_before() {
    let n = 4;
    let (x, kept, lerp) = (noise(n * D, 4, 1.0), noise(D, 5, 1.0), noise(D, 6, 1.0));
    let seen = [&kept[..], &x[..]].concat();
    for skip in [0usize, 1, n - 1] {
        let rows = n - skip;
        let got = launched(&[&x, &kept, &lerp], &[rows * D], |enc, dev, i, o| {
            kernels::encode_mix(enc, dev, [i[0], i[1], i[2], o[0]], (skip, rows, D)).unwrap();
        });
        let want = (skip * D..n * D).map(|at| {
            let (now, before) = (v(seen[at + D]), v(seen[at]));
            sum(&[mul(less(before, now), v(lerp[at % D])), now])
        });
        close(&got[0], &want.collect::<Vec<_>>(), "mixed");
    }
}

/// Each activation is the one its name says, with the bias of its channel.
#[test]
#[ignore = "needs Metal"]
fn the_activations_are_the_hosts() {
    let (d, n) = (40, 3);
    let (x, b) = (noise(n * d, 7, 3.0), noise(d, 8, 2.0));
    type Twin = fn(V, V) -> V;
    let twins: [Twin; 5] = [
        |x, _| apply(x, f64::tanh, 1.0, 4.0),
        |x, _| sigmoid(x),
        |x, b| sigmoid(sum(&[x, b])),
        |x, b| {
            let open = sigmoid(sum(&[x, b]));
            apply(mul(open, v(-0.606_531)), f64::exp, 1.01, 4.0)
        },
        |x, _| mul(V(x.0.max(0.0), x.1), V(x.0.max(0.0), x.1)),
    ];
    for (kind, twin) in twins.iter().enumerate() {
        let mut got = None;
        run(|enc, dev| {
            let (out, bias) = (buf(dev, &x), buf(dev, &b));
            let act = match kind {
                0 => Act::Tanh,
                1 => Act::Sigmoid,
                2 => Act::SigmoidOf(At::of(&bias)),
                3 => Act::Decay(At::of(&bias)),
                _ => Act::ReluSquared,
            };
            kernels::encode_act(enc, dev, At::of(&out), act, (n * d, d)).unwrap();
            got = Some(out);
        });
        let want = x.iter().enumerate().map(|(i, x)| twin(v(*x), v(b[i % d])));
        let want: Vec<V> = want.collect();
        close(&read(&got.unwrap(), n * d), &want, &format!("act {kind}"));
    }
}

/// A later layer's value moves towards the first one's as far as its share
/// says, and the gated feed-forward's product is opened by a SiLU.
#[test]
#[ignore = "needs Metal"]
fn a_value_moves_to_the_first_one_and_a_gate_opens() {
    let n = 3;
    let [x, first, share] = [9, 10, 11].map(|seed| noise(n * D, seed, 2.0));
    let bias = noise(D, 12, 1.0);
    let mut got = Vec::new();
    run(|enc, dev| {
        got = vec![buf(dev, &x), buf(dev, &x)];
        let [f, s, b] = [&first, &share, &bias].map(|x| buf(dev, x));
        let at = [&got[0], &f, &s, &b].map(|b| At::of(b));
        kernels::encode_value(enc, dev, at, (n, D)).unwrap();
        kernels::encode_silu(enc, dev, [&got[1], &s].map(|b| At::of(b)), n * D).unwrap();
    });
    let moved = (0..n * D).map(|i| {
        let open = sigmoid(sum(&[v(share[i]), v(bias[i % D])]));
        let (x, first) = (v(x[i]), v(first[i]));
        sum(&[x, mul(less(first, x), open)])
    });
    close(&read(&got[0], n * D), &moved.collect::<Vec<_>>(), "moved");
    let opened = (0..n * D).map(|i| {
        let silu = |x: f64| x / (1.0 + (-x).exp());
        mul(apply(v(share[i]), silu, 1.1, 8.0), v(x[i]))
    });
    close(&read(&got[1], n * D), &opened.collect::<Vec<_>>(), "opened");
}

/// The key's three readers: of length one and negated, that by the learning
/// rate, and the sum of what stays of it. A head of zeros is divided by the
/// epsilon.
#[test]
#[ignore = "needs Metal"]
fn a_key_has_three_readers() {
    let n = 2;
    let mut k = noise(n * D, 13, 1.0);
    k[HEAD_SIZE..2 * HEAD_SIZE].fill(0.0);
    let [a, r] = [14, 15].map(|seed| noise(n * D, seed, 1.0));
    let [k_k, k_a, r_k] = [16, 17, 18].map(|seed| noise(D, seed, 1.5));
    let mut got = Vec::new();
    run(|enc, dev| {
        let ins = [&a, &r, &k_k, &k_a, &r_k].map(|x| buf(dev, x));
        got = vec![buf(dev, &k)];
        got.extend([n * D, n * D, n * HEADS].map(|n| buf(dev, &vec![9.0; n])));
        let at = |i: usize| At::of(&ins[i]);
        let keys = Keys {
            k: At::of(&got[0]),
            a: at(0),
            r: at(1),
            scales: [at(2), at(3), at(4)],
            minus: At::of(&got[1]),
            by_a: At::of(&got[2]),
            own: At::of(&got[3]),
        };
        kernels::encode_keys(enc, dev, keys, (n, HEADS)).unwrap();
    });
    let [mut keys, mut minus, mut by_a, mut own] = [const { Vec::new() }; 4];
    for head in 0..n * HEADS {
        let (at, c) = (head * HEAD_SIZE, head % HEADS * HEAD_SIZE);
        let scaled: Vec<V> = (0..HEAD_SIZE)
            .map(|i| mul(v(k[at + i]), v(k_k[c + i])))
            .collect();
        let squares: Vec<V> = scaled.iter().map(|x| mul(*x, *x)).collect();
        let squares = sum(&squares);
        let scale = match squares.0 == 0.0 {
            true => V(1e12, 1e6),
            false => apply(
                squares,
                |x| 1.0 / x.sqrt(),
                0.51 * squares.0.powf(-1.5),
                4.0,
            ),
        };
        let mut seen = Vec::new();
        for i in 0..HEAD_SIZE {
            let (key, a) = (v(k[at + i]), v(a[at + i]));
            let one = mul(scaled[i], scale);
            minus.push(V(-one.0, one.1));
            by_a.push(mul(one, a));
            let ka = mul(key, v(k_a[c + i]));
            let stays = sum(&[key, less(mul(a, ka), ka)]);
            seen.push(mul(mul(stays, v(r[at + i])), v(r_k[c + i])));
            keys.push(stays);
        }
        own.push(sum(&seen));
    }
    for ((got, want), what) in got
        .iter()
        .zip([&keys, &minus, &by_a, &own])
        .zip(["key", "minus", "by a", "own"])
    {
        close(&read(got, want.len()), want, what);
    }
}

/// The recurrence of every head over its own matrix, in one batch and in two:
/// what it gives for each token, and the matrix it leaves, which is not written
/// over the one it read.
#[test]
#[ignore = "needs Metal"]
fn a_head_carries_its_matrix_from_token_to_token() {
    let n = 5;
    const S: usize = HEAD_SIZE;
    // `r, w, k, v, a, b` with decays below one, as a model's are.
    let mut x = [19, 20, 21, 22, 23, 24].map(|seed| noise(n * D, seed, 0.2));
    x[1].iter_mut().for_each(|w| *w += 0.7);
    let state = noise(D * S, 25, 0.5);
    let mut held = vs(&state);
    let mut want = vec![V(0.0, 0.0); n * D];
    let mut after_two = Vec::new();
    for t in 0..n {
        for h in 0..HEADS {
            let of = |which: usize, i: usize| v(x[which][(t * HEADS + h) * S + i]);
            for i in 0..S {
                let row = &mut held[(h * S + i) * S..][..S];
                let seen: Vec<V> = (0..S).map(|j| mul(of(4, j), row[j])).collect();
                let sa = sum(&seen);
                for (j, s) in row.iter_mut().enumerate() {
                    let terms = [
                        mul(*s, of(1, j)),
                        mul(of(2, j), of(3, i)),
                        mul(sa, of(5, j)),
                    ];
                    *s = sum(&terms);
                }
                let out: Vec<V> = (0..S).map(|j| mul(row[j], of(0, j))).collect();
                want[(t * HEADS + h) * S + i] = sum(&out);
            }
        }
        if t == 1 {
            after_two = held.clone();
        }
    }
    let wkv = |from: usize, to: usize, state: &[f32]| {
        let mut rows: Vec<&[f32]> = x.iter().map(|x| &x[from * D..to * D]).collect();
        rows.push(state);
        launched(&rows, &[(to - from) * D, D * S], |enc, dev, i, o| {
            let rows: [At<'_>; 6] = std::array::from_fn(|k| i[k]);
            kernels::encode_wkv(enc, dev, rows, [i[6], o[1]], o[0], (to - from, HEADS)).unwrap();
        })
    };
    let whole = wkv(0, n, &state);
    close(&whole[0], &want, "given");
    close(&whole[1], &held, "left");
    let first = wkv(0, 2, &state);
    close(&first[1], &after_two, "left after two");
    let rest = wkv(2, n, &first[1]);
    assert_eq!([&first[0][..], &rest[0]].concat(), whole[0]);
    assert_eq!(rest[1], whole[1]);
}

/// The group norm, the token's own term and the gate, each of them there or
/// not.
#[test]
#[ignore = "needs Metal"]
fn what_follows_the_recurrence_is_normed_joined_and_gated() {
    let n = 2;
    let x = noise(n * D, 26, 1.0);
    let [value, gate] = [27, 28].map(|seed| noise(n * D, seed, 1.0));
    let (w, b) = (noise(D, 29, 1.5), noise(D, 30, 0.5));
    let own = noise(n * HEADS, 31, 1.0);
    for (norm, gated) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut got = None;
        run(|enc, dev| {
            let out = buf(dev, &x);
            let ins = [&value, &own, &w, &b, &gate].map(|x| buf(dev, x));
            let at = |i: usize| At::of(&ins[i]);
            let join = Join {
                x: At::of(&out),
                own: Some([at(0), at(1)]),
                norm: norm.then(|| ([at(2), at(3)], GROUP_EPS)),
                gate: gated.then(|| at(4)),
            };
            kernels::encode_join(enc, dev, join, (n, HEADS)).unwrap();
            got = Some(out);
        });
        let mut want = Vec::new();
        for (row, head) in x.chunks(HEAD_SIZE).enumerate() {
            let c = row % HEADS * HEAD_SIZE;
            let y = match norm {
                false => vs(head),
                true => {
                    let y = normed(head, GROUP_EPS).into_iter().enumerate();
                    y.map(|(i, y)| sum(&[mul(y, v(w[c + i])), v(b[c + i])]))
                        .collect()
                }
            };
            for (i, y) in y.into_iter().enumerate() {
                let at = row * HEAD_SIZE + i;
                let z = sum(&[y, mul(v(value[at]), v(own[row]))]);
                want.push(match gated {
                    true => mul(z, v(gate[at])),
                    false => z,
                });
            }
        }
        let what = format!("norm {norm}, gate {gated}");
        close(&read(&got.unwrap(), n * D), &want, &what);
    }
}

/// The four models there are: whether the feed-forward is gated, and whether
/// the time mix is RWKV-6's.
const MODELS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// A small model of two layers, of any of [`MODELS`].
struct Small {
    square: Vec<f32>,
    ones: Arc<[f32]>,
    small: Arc<[f32]>,
    lerp: Arc<[f32]>,
    lerp6: Arc<[f32]>,
    mix_up: Arc<[f32]>,
    head: Arc<[f32]>,
}

const RANK: usize = 32;
const FF: usize = 96;

fn launch(w: &[f32], rows: usize, cols: usize) -> MulMmSgLaunch<'_> {
    f32_mul_mm_sg_launch(&w[..rows * cols], rows, cols, false).expect("an f32 GEMM")
}

impl Small {
    fn new() -> Self {
        Self {
            square: noise(2 * D * D, 40, 0.1),
            ones: vec![1.0; D].into(),
            small: noise(D, 41, 0.3).into(),
            lerp: noise(6 * D, 42, 0.5).into(),
            lerp6: noise(5 * D, 43, 0.5).into(),
            mix_up: noise(5 * D * RANK, 44, 0.1).into(),
            head: noise(HEAD_SIZE, 45, 0.3).into(),
        }
    }

    fn low_rank(&self, from: usize, bias: bool) -> LowRankMetal<'_> {
        LowRankMetal {
            down: launch(&self.square[from..], RANK, D),
            up: launch(&self.square[from + 5..], D, RANK),
            bias: bias.then_some(&self.small),
        }
    }

    /// RWKV-6's, and with one head of keys and values where it is `linear`.
    fn time6(&self, linear: bool) -> TimeMix6Metal<'_> {
        let w = |from: usize| launch(&self.square[from..], D, D);
        let projected = |from: usize| LinearMetal {
            weight: match linear {
                true => launch(&self.square[from..], HEAD_SIZE, D),
                false => w(from),
            },
            bias: linear.then_some(&self.head),
        };
        TimeMix6Metal {
            lerp_x: &self.small,
            mix_down: launch(&self.square[6..], 5 * RANK, D),
            mix_up: &self.mix_up,
            lerp: &self.lerp6,
            decay: self.low_rank(10, true),
            key: projected(2),
            value: projected(3),
            receptance: LinearMetal {
                weight: w(1),
                bias: linear.then_some(&self.small),
            },
            gate: w(5),
            output: w(4),
            recurrence: match linear {
                true => Recurrence::GatedLinear,
                false => Recurrence::Wkv6 {
                    first: &self.small,
                    group_norm: [&self.ones, &self.small],
                },
            },
        }
    }

    fn time7(&self, il: usize) -> TimeMixMetal<'_> {
        let w = |from: usize| launch(&self.square[from..], D, D);
        TimeMixMetal {
            lerp: &self.lerp,
            receptance: w(1),
            key: w(2),
            value: w(3),
            output: w(4),
            decay: self.low_rank(10, true),
            learning_rate: self.low_rank(20, true),
            first_value: (il > 0).then(|| self.low_rank(30, true)),
            gate: Some(self.low_rank(40, false)),
            k_k: &self.small,
            k_a: &self.small,
            r_k: &self.small,
            group_norm: Some([&self.ones, &self.small]),
        }
    }

    fn model(&self, (gated, six): (bool, bool)) -> RwkvMetal<'_> {
        let norm = NormMetal {
            weight: &self.ones,
            bias: (!gated).then_some(&self.small),
            centred: !gated,
        };
        let layer = |il: usize| LayerMetal {
            time_norm: norm,
            time: match six {
                true => TimeMetal::Rwkv6(Box::new(self.time6(gated))),
                false => TimeMetal::Rwkv7(Box::new(self.time7(il))),
            },
            ffn_norm: norm,
            ffn: match gated {
                false => FfnMetal::ChannelMix {
                    lerp: &self.small,
                    key: launch(&self.square[50..], FF, D),
                    value: launch(&self.square[60..], D, FF),
                    receptance: six.then(|| (&self.small, launch(&self.square[65..], D, D))),
                },
                true => FfnMetal::Gated {
                    gate: launch(&self.square[50..], FF, D),
                    up: launch(&self.square[55..], FF, D),
                    down: launch(&self.square[60..], D, FF),
                },
            },
        };
        RwkvMetal {
            n_embd: D,
            head_size: HEAD_SIZE,
            eps: 1e-5,
            rescale_every: usize::from(six && !gated),
            tok_norm: (!gated).then_some(norm),
            layers: (0..2).map(layer).collect(),
            output_norm: norm,
            output: launch(&self.square[70..], 50, D),
        }
    }
}

/// A batch the device did not finish leaves the state as it was: run again, it
/// and the token after it are what they are in a sequence that never failed.
/// Each is one wait, and a batch whose logits nobody wants leaves the same
/// state as one whose logits are read: the last is a token alone, which reads
/// what every layer kept.
#[test]
#[ignore = "needs Metal"]
fn a_batch_the_device_gave_up_on_leaves_the_sequence() {
    let small = Small::new();
    for kind in MODELS {
        let model = small.model(kind);
        model.check().expect("the kernels serve it");
        let batches = [(5, 50), (12, 51), (1, 52)].map(|(n, seed)| noise(n * D, seed, 1.0));
        let run = |fail: bool, all_logits: bool| -> Vec<Vec<f32>> {
            let mut dev = RwkvDevice::new(&model).expect("a state");
            let mut out = Vec::new();
            for (i, rows) in batches.iter().enumerate() {
                let want = all_logits || i + 1 == batches.len();
                if fail {
                    let side = dev.side;
                    FAIL_NEXT.set(true);
                    let failed = run_batch(&mut dev, &model, rows, want);
                    assert!(matches!(failed, Err(MetalError::CommandFailed)));
                    assert_eq!(dev.side, side);
                }
                let before = crate::metal_waits_on_this_thread();
                out.push(run_batch(&mut dev, &model, rows, want).expect("a batch"));
                assert_eq!(crate::metal_waits_on_this_thread() - before, 1);
                assert_eq!(out[i].len(), if want { 50 } else { 0 });
            }
            out
        };
        let clean = run(false, true);
        assert!(clean.iter().flatten().all(|x| x.is_finite()));
        assert_ne!(clean[0], clean[1]);
        assert_eq!(clean, run(true, true), "{kind:?}");
        assert_eq!(clean[2], run(false, false)[2], "{kind:?}");
    }
}
