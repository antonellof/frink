//! Each Inkling kernel against its scalar twin: the engine's host body
//! (`frink_models::models::inkling2::graph`), restated here. Hardware
//! tests, `#[ignore]`d: `cargo test -p frink-metal --features metal --
//! --ignored inkling`.

use super::kernels::{self, At, Tokens};
use crate::bind::testing::{buf, close, noise, read, run, Buf};
use crate::gpu::shared_metal;

fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    1.0 / (ss / x.len() as f32 + eps).sqrt()
}

/// The depth mix: the states taken in the order `rows` names, normed,
/// scored, softmaxed, summed; the query rows are separate.
#[test]
#[ignore = "needs Metal"]
fn mix_matches_the_host_body() {
    let (n, n_q) = (96usize, 3usize);
    // The last two of a batch of three.
    let (places, of, tokens) = (5usize, 3usize, 1..3usize);
    let pool = noise(places * of * n, 1, 2.0);
    let query = noise(n_q * n, 2, 1.0);
    // A state order that is not the identity.
    let rows: Vec<u32> = vec![3, 0, 4, 1];
    let eps = 1e-6;
    let scale = 1.0 / (n as f32).sqrt();
    let mut want = vec![0f32; n_q * tokens.len() * n];
    for (t, token) in tokens.clone().enumerate() {
        let states: Vec<Vec<f32>> = rows
            .iter()
            .map(|&r| {
                let x = &pool[(r as usize * of + token) * n..][..n];
                let s = rms_scale(x, eps);
                x.iter().map(|v| v * s).collect()
            })
            .collect();
        for q in 0..n_q {
            let qv = &query[q * n..(q + 1) * n];
            let mut p: Vec<f32> = states
                .iter()
                .map(|s| s.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let m = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            p.iter_mut().for_each(|v| *v = (*v - m).exp());
            let sum: f32 = p.iter().sum();
            p.iter_mut().for_each(|v| *v /= sum);
            for e in 0..n {
                want[(q * tokens.len() + t) * n + e] =
                    states.iter().zip(&p).map(|(s, w)| w * s[e]).sum();
            }
        }
    }
    let shared = shared_metal().unwrap();
    let (pool_b, q_b) = (buf(&shared.device, &pool), buf(&shared.device, &query));
    let out = buf(&shared.device, &vec![0.0; want.len()]);
    run(|enc, dev| {
        kernels::encode_mix(
            enc,
            dev,
            &pool_b,
            &rows,
            At::of(&q_b),
            At::of(&out),
            n,
            n_q,
            eps,
            Tokens {
                first: tokens.start,
                n: tokens.len(),
                of,
            },
        )
        .unwrap()
    });
    close(&read(&out, want.len()), &want, 1e-4, "mix");
}

/// The host `convolve`: taps oldest first, the newest on the last tap,
/// the dynamic taps per head with lag 0 on the current input, the
/// residual under `1/sqrt(k n_conv + 1)`, the state shifted.
fn host_conv(
    cur: &[f32],
    w: &[f32],
    dynamic: Option<&[f32]>,
    hist: &mut [f32],
    n_conv: usize,
) -> Vec<f32> {
    let c_len = cur.len();
    let h = n_conv - 1;
    let x = |hist: &[f32], i: usize, c: usize| if i < h { hist[i * c_len + c] } else { cur[c] };
    let mut out: Vec<f32> = (0..c_len)
        .map(|c| (0..n_conv).map(|i| x(hist, i, c) * w[c * n_conv + i]).sum())
        .collect();
    if let Some(d) = dynamic {
        let per_head = c_len / (d.len() / n_conv);
        for lag in 0..n_conv {
            for (c, o) in out.iter_mut().enumerate() {
                *o += x(hist, n_conv - 1 - lag, c) * d[(c / per_head) * n_conv + lag];
            }
        }
    }
    hist.copy_within(c_len.., 0);
    hist[(h - 1) * c_len..].copy_from_slice(cur);
    let k = if dynamic.is_some() { 2 } else { 1 };
    let s = 1.0 / ((k * n_conv + 1) as f32).sqrt();
    out.iter().zip(cur).map(|(o, c)| (c + o) * s).collect()
}

#[test]
#[ignore = "needs Metal"]
fn conv_matches_the_host_body_with_and_without_dynamic_taps() {
    let (c_len, n_conv, heads) = (64usize, 4usize, 4usize);
    // More tokens than the state keeps, and fewer.
    for rows in [1usize, 2, 5] {
        for with_dyn in [false, true] {
            let cur = noise(rows * c_len, 3, 1.0);
            let w = noise(c_len * n_conv, 4, 1.0);
            let d = noise(rows * heads * n_conv, 5, 1.0);
            let hist0 = noise((n_conv - 1) * c_len, 6, 1.0);
            let mut host_hist = hist0.clone();
            let want: Vec<f32> = cur
                .chunks_exact(c_len)
                .zip(d.chunks_exact(heads * n_conv))
                .flat_map(|(cur, d)| {
                    host_conv(cur, &w, with_dyn.then_some(d), &mut host_hist, n_conv)
                })
                .collect();
            let shared = shared_metal().unwrap();
            let dev = &shared.device;
            let (cur_b, w_b, d_b, h_b) =
                (buf(dev, &cur), buf(dev, &w), buf(dev, &d), buf(dev, &hist0));
            let out = buf(dev, &vec![0.0; want.len()]);
            run(|enc, dev| {
                kernels::encode_conv(
                    enc,
                    dev,
                    At::of(&cur_b),
                    At::of(&w_b),
                    At::of(&h_b),
                    with_dyn.then_some((At::of(&d_b), c_len / heads)),
                    At::of(&out),
                    c_len,
                    n_conv,
                    rows,
                )
                .unwrap()
            });
            close(&read(&out, want.len()), &want, 1e-5, "conv");
            assert_eq!(read(&h_b, hist0.len()), host_hist, "conv state");
        }
    }
}

#[test]
#[ignore = "needs Metal"]
fn clip_bounds_rows_and_applies_scale_and_tau() {
    let (heads, width, t, taus) = (5usize, 128usize, 3.0f32, [1.25f32, 1.0, 1.5]);
    let rows = heads * taus.len();
    // Row 0 short enough that the threshold does not bind.
    let mut x = noise(rows * width, 7, 1.0);
    x[..width].iter_mut().for_each(|v| *v *= 0.01);
    let s = noise(heads * width, 8, 2.0);
    for with_s in [false, true] {
        let want: Vec<f32> = x
            .chunks_exact(width)
            .zip(s.chunks_exact(width).cycle())
            .enumerate()
            .flat_map(|(r, (xr, sr))| {
                let tau = taus[r / heads];
                let v: Vec<f32> = xr
                    .iter()
                    .zip(sr)
                    .map(|(a, b)| if with_s { a * b } else { *a })
                    .collect();
                let ss: f32 = v.iter().map(|a| a * a).sum();
                let inv = 1.0 / ss.sqrt().max(t);
                v.into_iter().map(move |a| ((a * inv) * t) * tau)
            })
            .collect();
        let shared = shared_metal().unwrap();
        let (x_b, s_b) = (buf(&shared.device, &x), buf(&shared.device, &s));
        run(|enc, dev| {
            kernels::encode_clip(
                enc,
                dev,
                At::of(&x_b),
                with_s.then_some(At::of(&s_b)),
                heads,
                width,
                t,
                &taus,
            )
            .unwrap()
        });
        close(&read(&x_b, rows * width), &want, 1e-5, "clip");
    }
}

#[test]
#[ignore = "needs Metal"]
fn rel_table_has_the_padded_zero_row_and_the_sink_off_every_row() {
    let (n_head, extent, n_rel) = (3usize, 37usize, 16usize);
    let rows = noise(extent * n_rel, 9, 1.0);
    let r = noise(n_head * n_rel, 10, 1.0);
    let sinks = noise(n_head, 11, 3.0);
    let mut want = Vec::new();
    for h in 0..n_head {
        for b in 0..=extent {
            let dot: f32 = if b < extent {
                rows[b * n_rel..(b + 1) * n_rel]
                    .iter()
                    .zip(&r[h * n_rel..(h + 1) * n_rel])
                    .map(|(a, c)| a * c)
                    .sum()
            } else {
                0.0
            };
            want.push(dot - sinks[h]);
        }
    }
    // As ggml-metal's GEMM leaves it: the products, without the zero row.
    let products: Vec<f32> = want
        .chunks_exact(extent + 1)
        .zip(&sinks)
        .flat_map(|(row, sink)| row[..extent].iter().map(move |v| v + sink))
        .collect();
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let (r_b, s_b) = (buf(dev, &r), buf(dev, &sinks));
    for (rows, multiplied) in [(&rows, false), (&products, true)] {
        let rows_b = buf(dev, rows);
        let table = buf(dev, &vec![0.0; want.len()]);
        run(|enc, dev| {
            kernels::encode_rel_table(
                enc,
                dev,
                At::of(&rows_b),
                At::of(&r_b),
                At::of(&s_b),
                At::of(&table),
                n_head,
                extent,
                n_rel,
                multiplied,
            )
            .unwrap()
        });
        close(&read(&table, want.len()), &want, 1e-5, "rel table");
    }
}

/// Sigmoid gating with the selection bias: the bias decides WHICH
/// experts, the unbiased probabilities their weights.
#[test]
#[ignore = "needs Metal"]
fn route_selects_on_the_biased_probs_and_weighs_the_plain_ones() {
    let (n, k, scale) = (128usize, 8usize, 8.0f32);
    let rows = 3;
    let logits = noise(rows * n, 12, 4.0);
    let bias = noise(n, 13, 0.5);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (mut order, mut w) = (Vec::new(), Vec::new());
    for logits in logits.chunks_exact(n) {
        let probs: Vec<f32> = logits.iter().map(|&v| sig(v)).collect();
        let top = |of: &[f32]| {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| of[b].total_cmp(&of[a]));
            order.truncate(k);
            order
        };
        let sel: Vec<f32> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
        let chosen = top(&sel);
        // The plain-probability top-k differs: the bias binds.
        assert_ne!(
            top(&probs),
            chosen,
            "the bias does not change the selection"
        );
        let sum = chosen.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
        w.extend(chosen.iter().map(|&e| (probs[e] / sum) * scale));
        order.extend(chosen);
    }
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let (l_b, b_b) = (buf(dev, &logits), buf(dev, &bias));
    let ids = buf(dev, &vec![0.0; rows * k]);
    let wb = buf(dev, &vec![0.0; rows * k]);
    run(|enc, dev| {
        kernels::encode_route(
            enc,
            dev,
            At::of(&l_b),
            Some(At::of(&b_b)),
            At::of(&ids),
            At::of(&wb),
            n,
            k,
            scale,
            frink_quant::tie_order::TieOrder::LowestIndex,
            rows,
        )
        .unwrap()
    });
    let got: Vec<usize> = crate::host_copy::read::<u32>(&ids, rows * k)
        .into_iter()
        .map(|i| i as usize)
        .collect();
    assert_eq!(got, order);
    close(&read(&wb, rows * k), &w, 1e-5, "route weights");
}

/// A NaN is taken, so that it reaches the logits, where it is refused
/// (#1205), and no expert twice.
///
/// Sabotage: compare the scores as floats; red.
#[test]
#[ignore = "needs Metal"]
fn the_router_takes_a_nan() {
    let (n, k) = (40, 4);
    let plain: Vec<f32> = (0..n).map(|e| ((e * 7) % n) as f32 * 0.05).collect();
    let mut rows = plain.repeat(4);
    rows[33] = f32::NAN;
    rows[n + 33] = -f32::NAN;
    rows[2 * n..3 * n].fill(f32::NAN);
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let logits = buf(dev, &rows);
    let (ids, w) = (buf(dev, &[0.0; 16]), buf(dev, &[0.0; 16]));
    run(|enc, dev| {
        let [l, i, w] = [&logits, &ids, &w].map(|b| At::of(b));
        kernels::encode_route(
            enc,
            dev,
            l,
            None,
            i,
            w,
            n,
            k,
            1.0,
            frink_quant::tie_order::TieOrder::LowestIndex,
            4,
        )
        .unwrap()
    });
    let ids = crate::host_copy::read::<u32>(&ids, 16);
    // 7e mod 40 is 39, 38, 37 and 36 at these.
    let best = [17, 34, 11, 28];
    assert_eq!(&ids[..4], [33, 17, 34, 11]);
    assert_eq!(&ids[4..8], [33, 17, 34, 11]);
    assert_eq!(&ids[8..12], [0, 1, 2, 3]);
    assert_eq!(&ids[12..], best);
    let w = read(&w, 16);
    assert!(w[..12].iter().all(|w| w.is_nan()) && w[12..].iter().all(|w| w.is_finite()));
}

#[test]
#[ignore = "needs Metal"]
fn situ_moe_sum_control_and_add_match_the_host() {
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    // situ over two slots of a merged gate/up.
    let (n_ff, k, beta, lb) = (40usize, 2usize, 4.0f32, 25.0f32);
    let gu = noise(k * 2 * n_ff, 14, 30.0);
    let want: Vec<f32> = (0..k)
        .flat_map(|s| {
            let row = &gu[s * 2 * n_ff..(s + 1) * 2 * n_ff];
            (0..n_ff)
                .map(|j| {
                    let (g, u) = (row[j], row[n_ff + j]);
                    let a = ((g * (1.0 / beta)).tanh() * beta) * (1.0 / (1.0 + (-g).exp()));
                    a * ((u * (1.0 / lb)).tanh() * lb)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let (gu_b, act) = (buf(dev, &gu), buf(dev, &vec![0.0; k * n_ff]));
    run(|enc, dev| {
        kernels::encode_situ(enc, dev, At::of(&gu_b), At::of(&act), n_ff, k, beta, lb).unwrap()
    });
    close(&read(&act, k * n_ff), &want, 1e-5, "situ");

    // The weighted sum in selection order.
    let n = 50;
    let eo = noise(2 * 3 * n, 15, 1.0);
    let w = [0.5f32, -0.25, 2.0, 1.5, 0.75, -1.0];
    let want: Vec<f32> = (0..2 * n)
        .map(|i| {
            let (t, c) = (i / n, i % n);
            let term = |j: usize| eo[(t * 3 + j) * n + c] * w[t * 3 + j];
            term(0) + term(1) + term(2)
        })
        .collect();
    let (eo_b, w_b, out) = (buf(dev, &eo), buf(dev, &w), buf(dev, &vec![0.0; 2 * n]));
    run(|enc, dev| {
        let (eo, w, out) = (At::of(&eo_b), At::of(&w_b), At::of(&out));
        kernels::encode_moe_sum(enc, dev, eo, w, out, n, 3, 2).unwrap()
    });
    close(&read(&out, 2 * n), &want, 1e-6, "moe sum");

    // control's input: each token's `cur`, then its message.
    let (a, b) = (noise(2 * n, 20, 1.0), noise(2 * n, 21, 1.0));
    let want: Vec<f32> = a
        .chunks_exact(n)
        .zip(b.chunks_exact(n))
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    let bs = [buf(dev, &a), buf(dev, &b), buf(dev, &vec![0.0; 4 * n])];
    run(|enc, dev| {
        let [a, b, out] = [0, 1, 2].map(|i| At::of(&bs[i]));
        kernels::encode_pair(enc, dev, [a, b, out], n, 2).unwrap()
    });
    assert_eq!(read(&bs[2], 4 * n), want, "pair");

    // control's combine.
    let (c, m, g, f) = (
        noise(n, 16, 1.0),
        noise(n, 17, 1.0),
        noise(n, 18, 2.0),
        noise(n, 19, 2.0),
    );
    let want: Vec<f32> = (0..n)
        .map(|i| (c[i] - f[i].tanh() * c[i]) + g[i].tanh() * m[i])
        .collect();
    let bs: Vec<Buf> = [&c, &m, &g, &f].iter().map(|v| buf(dev, v)).collect();
    let out = buf(dev, &vec![0.0; n]);
    run(|enc, dev| {
        kernels::encode_control(
            enc,
            dev,
            At::of(&bs[0]),
            At::of(&bs[1]),
            At::of(&bs[2]),
            At::of(&bs[3]),
            At::of(&out),
            n,
        )
        .unwrap()
    });
    close(&read(&out, n), &want, 1e-5, "control");

    // add, with and without the residual.
    for with_a in [false, true] {
        let want: Vec<f32> = (0..n)
            .map(|i| if with_a { c[i] + m[i] } else { m[i] })
            .collect();
        let out = buf(dev, &vec![0.0; n]);
        run(|enc, dev| {
            kernels::encode_add(
                enc,
                dev,
                with_a.then_some(At::of(&bs[0])),
                At::of(&bs[1]),
                At::of(&out),
                n,
            )
            .unwrap()
        });
        close(&read(&out, n), &want, 0.0, "add");
    }
}
