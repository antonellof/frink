//! Each Inkling kernel against its scalar twin: the engine's host body
//! (`frink_models::models::inkling2::graph`), restated here. Hardware
//! tests, `#[ignore]`d: `cargo test -p frink-metal --features metal --
//! --ignored inkling`.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLDevice};

use super::kernels::{self, At};
use crate::gpu::shared_metal;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;
type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

fn buf(dev: &Dev, v: &[f32]) -> Buf {
    crate::attn::upload_f32(dev, v).expect("buffer")
}

fn read(b: &Buf, n: usize) -> Vec<f32> {
    // SAFETY: a shared buffer of at least `n` f32s, read after the
    // command buffer that wrote it completed.
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr() as *const f32, n) }.to_vec()
}

/// Encodes `f` into one serial command buffer and waits for it.
fn run(f: impl FnOnce(&ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>, &Dev)) {
    let shared = shared_metal().expect("metal");
    let cmd = shared.queue.commandBuffer().expect("cmd");
    let enc = cmd.computeCommandEncoder().expect("enc");
    f(&enc, &shared.device);
    enc.endEncoding();
    cmd.commit();
    crate::dispatch::wait_counted(&cmd);
}

/// A deterministic pseudo-random vector in `[-scale, scale)`.
fn noise(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{what}[{i}]: gpu {g} vs host {w}"
        );
    }
}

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
    let pool_rows = 5;
    let pool = noise(pool_rows * n, 1, 2.0);
    let query = noise(n_q * n, 2, 1.0);
    // A state order that is not the identity.
    let rows: Vec<u32> = vec![3, 0, 4, 1];
    let eps = 1e-6;
    let scale = 1.0 / (n as f32).sqrt();
    let states: Vec<Vec<f32>> = rows
        .iter()
        .map(|&r| {
            let x = &pool[r as usize * n..(r as usize + 1) * n];
            let s = rms_scale(x, eps);
            x.iter().map(|v| v * s).collect()
        })
        .collect();
    let mut want = vec![0f32; n_q * n];
    for q in 0..n_q {
        let qv = &query[q * n..(q + 1) * n];
        let mut p: Vec<f32> = states
            .iter()
            .map(|s| s.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * scale)
            .collect();
        let m = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = p
            .iter_mut()
            .map(|v| {
                *v = (*v - m).exp();
                *v
            })
            .sum();
        p.iter_mut().for_each(|v| *v /= sum);
        for e in 0..n {
            want[q * n + e] = states.iter().zip(&p).map(|(s, w)| w * s[e]).sum();
        }
    }
    let shared = shared_metal().unwrap();
    let (pool_b, q_b) = (buf(&shared.device, &pool), buf(&shared.device, &query));
    let out = buf(&shared.device, &vec![0.0; n_q * n]);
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
        )
        .unwrap()
    });
    close(&read(&out, n_q * n), &want, 1e-4, "mix");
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
    for with_dyn in [false, true] {
        let cur = noise(c_len, 3, 1.0);
        let w = noise(c_len * n_conv, 4, 1.0);
        let d = noise(heads * n_conv, 5, 1.0);
        let hist0 = noise((n_conv - 1) * c_len, 6, 1.0);
        let mut host_hist = hist0.clone();
        let want = host_conv(&cur, &w, with_dyn.then_some(&d[..]), &mut host_hist, n_conv);
        let shared = shared_metal().unwrap();
        let dev = &shared.device;
        let (cur_b, w_b, d_b, h_b) = (buf(dev, &cur), buf(dev, &w), buf(dev, &d), buf(dev, &hist0));
        let out = buf(dev, &vec![0.0; c_len]);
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
            )
            .unwrap()
        });
        close(&read(&out, c_len), &want, 1e-5, "conv");
        assert_eq!(read(&h_b, hist0.len()), host_hist, "conv state");
    }
}

#[test]
#[ignore = "needs Metal"]
fn clip_bounds_rows_and_applies_scale_and_tau() {
    let (rows, width, t, tau) = (5usize, 128usize, 3.0f32, 1.25f32);
    // Row 0 short enough that the threshold does not bind.
    let mut x = noise(rows * width, 7, 1.0);
    x[..width].iter_mut().for_each(|v| *v *= 0.01);
    let s = noise(rows * width, 8, 2.0);
    for with_s in [false, true] {
        let want: Vec<f32> = x
            .chunks_exact(width)
            .zip(s.chunks_exact(width))
            .flat_map(|(xr, sr)| {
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
                rows,
                width,
                t,
                tau,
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
    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let (rows_b, r_b, s_b) = (buf(dev, &rows), buf(dev, &r), buf(dev, &sinks));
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
        )
        .unwrap()
    });
    close(&read(&table, want.len()), &want, 1e-5, "rel table");
}

/// Sigmoid gating with the selection bias: the bias decides WHICH
/// experts, the unbiased probabilities their weights.
#[test]
#[ignore = "needs Metal"]
fn route_selects_on_the_biased_probs_and_weighs_the_plain_ones() {
    let (n, k, scale) = (128usize, 8usize, 8.0f32);
    let logits = noise(n, 12, 4.0);
    let bias = noise(n, 13, 0.5);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let probs: Vec<f32> = logits.iter().map(|&v| sig(v)).collect();
    let sel: Vec<f32> = probs.iter().zip(&bias).map(|(p, b)| p + b).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]));
    order.truncate(k);
    let mut w: Vec<f32> = order.iter().map(|&e| probs[e]).collect();
    let sum = w.iter().sum::<f32>() + 1e-20;
    w.iter_mut().for_each(|v| *v = (*v / sum) * scale);
    // The plain-probability top-k differs: the bias binds.
    let mut plain: Vec<usize> = (0..n).collect();
    plain.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    assert_ne!(
        plain[..k],
        order[..],
        "the fixture's bias does not change the selection"
    );

    let shared = shared_metal().unwrap();
    let dev = &shared.device;
    let (l_b, b_b) = (buf(dev, &logits), buf(dev, &bias));
    let ids = buf(dev, &[0.0; 8]);
    let wb = buf(dev, &[0.0; 8]);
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
        )
        .unwrap()
    });
    // SAFETY: 8 i32s written by the kernel, read after the wait.
    let got_ids: Vec<usize> =
        unsafe { std::slice::from_raw_parts(ids.contents().as_ptr() as *const i32, k) }
            .iter()
            .map(|&i| i as usize)
            .collect();
    assert_eq!(got_ids, order);
    close(&read(&wb, k), &w, 1e-5, "route weights");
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
    let eo = noise(3 * n, 15, 1.0);
    let w = [0.5f32, -0.25, 2.0];
    let want: Vec<f32> = (0..n)
        .map(|i| {
            let mut acc = eo[i] * w[0];
            for j in 1..3 {
                acc += eo[j * n + i] * w[j];
            }
            acc
        })
        .collect();
    let (eo_b, w_b, out) = (buf(dev, &eo), buf(dev, &w), buf(dev, &vec![0.0; n]));
    run(|enc, dev| {
        kernels::encode_moe_sum(enc, dev, At::of(&eo_b), At::of(&w_b), At::of(&out), n, 3).unwrap()
    });
    close(&read(&out, n), &want, 1e-6, "moe sum");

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
