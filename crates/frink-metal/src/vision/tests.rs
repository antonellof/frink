//! Each vision op against a scalar twin in f64. The towers' goldens
//! (`frink-models/tests/mmproj_metal_graphs.rs`) hold the composition
//! to libmtmd; these hold each op to its formula, so a fault is found
//! where it is.

use super::*;

/// A deterministic spread of values in `[-scale, scale)`.
fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn session() -> Option<VisionSession> {
    if crate::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return None;
    }
    Some(VisionSession::new().unwrap())
}

fn max_diff(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0.0, f64::max)
}

fn half(v: f32) -> f64 {
    f64::from(f16::from_f32(v).to_f32())
}

/// The divisor turns the NEOX kernel's band `i` angle, `pos /
/// 10000^(2i/d)`, into the vision rule's, `pos / 10000^(4 (i mod
/// d/4) / d)`: the second section's exponent restarts at 0. Without it
/// the column's bands would turn as slowly as the row's last ones.
#[test]
fn the_rope_divisors_restart_each_sections_exponent() {
    for d in [16usize, 64, 72, 80] {
        let ff = vision_rope_divisors(d);
        assert_eq!(ff.len(), d / 2);
        for (i, f) in ff.iter().enumerate() {
            let neox = 10000f64.powf(-2.0 * i as f64 / d as f64);
            let vision = 10000f64.powf(-4.0 * (i % (d / 4)) as f64 / d as f64);
            let got = neox / f64::from(*f);
            assert!(
                (got - vision).abs() <= 1e-6 * vision,
                "d {d} band {i}: {got} for {vision}"
            );
        }
        assert_eq!(ff[0], 1.0, "the first band turns at the base rate");
    }
}

/// A product of any width: K = 108 and 588 (a 6- and a 14-pixel
/// patch's im2col row) are not whole 32-wide blocks, so the weight and
/// the input are zero-padded. Either zero alone cancels the tail for a
/// finite other side; both are kept so an uninitialised NaN on one side
/// cannot reach the sum, and a pad that zeroes neither moves it. The reference rounds both sides to half
/// (`kernel_mul_mm`'s tile) and sums in f64; an F16 weight gives the
/// F32 weight's bits.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_product_of_any_width_is_the_half_staged_sum() {
    let Some(mut s) = session() else {
        return;
    };
    for (rows, cols, n) in [
        (70usize, 108usize, 37usize),
        (64, 588, 33),
        (24, 128, 5),
        (48, 32, 70),
    ] {
        let w = values(rows * cols, rows as u32, 0.8);
        let x = values(n * cols, cols as u32, 6.0);
        let bias = values(rows, 7, 1.0);
        let xb = s.upload(&x).unwrap();
        let got = s
            .matmul(VisionWeight::F32(&w), rows, cols, Some(&bias), &xb, n)
            .unwrap();
        let got = s.read(&got).unwrap();
        let mut want = vec![0f64; n * rows];
        for t in 0..n {
            for r in 0..rows {
                let dot: f64 = (0..cols)
                    .map(|c| half(w[r * cols + c]) * half(x[t * cols + c]))
                    .sum();
                want[t * rows + r] = dot + f64::from(bias[r]);
            }
        }
        let d = max_diff(&got, &want);
        assert!(d <= 2e-3, "{rows}x{cols} by {n}: max diff {d}");

        let w16: Vec<f16> = w.iter().map(|v| f16::from_f32(*v)).collect();
        let w16_wide: Vec<f32> = w16.iter().map(|v| v.to_f32()).collect();
        let a = s
            .matmul(VisionWeight::F16(&w16), rows, cols, None, &xb, n)
            .unwrap();
        let b = s
            .matmul(VisionWeight::F32(&w16_wide), rows, cols, None, &xb, n)
            .unwrap();
        assert_eq!(
            s.read(&a).unwrap(),
            s.read(&b).unwrap(),
            "F16 is its widened F32"
        );
    }
}

/// `ggml_norm` then `build_norm`'s weight and bias, with and without
/// each: the mean is taken out before the variance (a one-pass
/// `E[x^2] - E[x]^2` loses digits on rows with a large mean, which this
/// one has), at widths below, at and past a threadgroup.
#[test]
#[ignore = "needs a real Metal GPU"]
fn layer_norm_is_ggml_norms_two_passes() {
    let Some(mut s) = session() else {
        return;
    };
    for (width, rows) in [(32usize, 3usize), (80, 5), (1280, 2), (4304, 2)] {
        let x: Vec<f32> = values(width * rows, width as u32, 3.0)
            .iter()
            .map(|v| v + 40.0)
            .collect();
        let w = values(width, 3, 1.5);
        let b = values(width, 4, 0.5);
        let xb = s.upload(&x).unwrap();
        for (ww, bb) in [
            (Some(&w[..]), Some(&b[..])),
            (Some(&w[..]), None),
            (None, None),
        ] {
            let got = s.norm(VisionNorm::Layer, &xb, width, 1e-6, ww, bb).unwrap();
            let got = s.read(&got).unwrap();
            let mut want = Vec::with_capacity(x.len());
            for row in x.chunks_exact(width) {
                let mean = row.iter().map(|v| f64::from(*v)).sum::<f64>() / width as f64;
                let var = row
                    .iter()
                    .map(|v| (f64::from(*v) - mean).powi(2))
                    .sum::<f64>()
                    / width as f64;
                let scale = 1.0 / (var + 1e-6).sqrt();
                for (i, v) in row.iter().enumerate() {
                    let mut y = (f64::from(*v) - mean) * scale;
                    if let Some(w) = ww {
                        y *= f64::from(w[i]);
                    }
                    if let Some(b) = bb {
                        y += f64::from(b[i]);
                    }
                    want.push(y);
                }
            }
            let d = max_diff(&got, &want);
            assert!(d <= 1e-4, "width {width}: max diff {d}");
        }
    }
}

/// GELU in ggml-metal's tanh form and quick GELU, against the formulas
/// in f64, over a range that reaches both tails.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gelu_and_quick_gelu_are_ggml_metals_formulas() {
    let Some(mut s) = session() else {
        return;
    };
    let x = values(1000, 11, 8.0);
    let a = s.upload(&x).unwrap();
    s.gelu(&a).unwrap();
    let b = s.upload(&x).unwrap();
    s.gelu_quick(&b).unwrap();
    let (a, b) = (s.read(&a).unwrap(), s.read(&b).unwrap());
    let gelu: Vec<f64> = x
        .iter()
        .map(|v| {
            let v = f64::from(*v);
            let k = 0.797_884_560_802_865_4 * v * (1.0 + 0.044715 * v * v);
            0.5 * v * (1.0 + k.tanh())
        })
        .collect();
    let quick: Vec<f64> = x
        .iter()
        .map(|v| {
            let v = f64::from(*v);
            v / (1.0 + (-1.702 * v).exp())
        })
        .collect();
    assert!(max_diff(&a, &gelu) <= 2e-6, "gelu: {}", max_diff(&a, &gelu));
    assert!(
        max_diff(&b, &quick) <= 2e-6,
        "gelu_quick: {}",
        max_diff(&b, &quick)
    );
}

/// The vision M-RoPE: in a head of `d`, band `i < d/4` turns by the
/// patch row and the rest by the column, each section's exponent from
/// 0, pairs `(i, i + d/2)`. Positions with row != column, so a swap of
/// the two shows.
#[test]
#[ignore = "needs a real Metal GPU"]
fn the_vision_rope_turns_rows_then_columns() {
    let Some(mut s) = session() else {
        return;
    };
    for d in [16usize, 72, 80] {
        let n_head = 3;
        let pos = [(0usize, 0usize), (1, 4), (5, 2), (7, 9), (12, 3)];
        let x = values(pos.len() * n_head * d, d as u32, 2.0);
        let table = s.rope_table(&pos, d).unwrap();
        let xb = s.upload(&x).unwrap();
        s.rope(&xb, n_head, &table).unwrap();
        let got = s.read(&xb).unwrap();
        let (half_d, q) = (d / 2, d / 4);
        let mut want: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        for (t, &(y, xx)) in pos.iter().enumerate() {
            for h in 0..n_head {
                let at = (t * n_head + h) * d;
                for i in 0..half_d {
                    let p = if i < q { y } else { xx } as f64;
                    let a = p * 10000f64.powf(-4.0 * (i % q) as f64 / d as f64);
                    let (x0, x1) = (want[at + i], want[at + i + half_d]);
                    want[at + i] = x0 * a.cos() - x1 * a.sin();
                    want[at + i + half_d] = x0 * a.sin() + x1 * a.cos();
                }
            }
        }
        let diff = max_diff(&got, &want);
        assert!(diff <= 1e-4, "d {d}: max diff {diff}");
    }
}

/// Attention where query `t` sees keys `[lo, hi)`: whole, and in
/// windows of uneven size (Qwen2.5-VL's), K and V rounded to f16 first.
/// A query that read past its window, or a softmax over the wrong
/// keys, moves the output far past the bound.
#[test]
#[ignore = "needs a real Metal GPU"]
fn attention_sees_only_each_querys_keys() {
    let Some(mut s) = session() else {
        return;
    };
    let (n, n_head) = (13usize, 2usize);
    for d in [16usize, 72, 80] {
        let w = n * n_head * d;
        let (q, k, v) = (values(w, 1, 2.0), values(w, 2, 2.0), values(w, 3, 2.0));
        let windows: Vec<(u32, u32)> = (0..n as u32)
            .map(|t| match t {
                0..=3 => (0, 4),
                4..=8 => (4, 9),
                _ => (9, 13),
            })
            .collect();
        for visible in [vec![(0u32, n as u32); n], windows] {
            let (qb, kb, vb) = (
                s.upload(&q).unwrap(),
                s.upload(&k).unwrap(),
                s.upload(&v).unwrap(),
            );
            let got = s.attention(&qb, &kb, &vb, (n_head, d), &visible).unwrap();
            let got = s.read(&got).unwrap();
            let scale = 1.0 / (d as f64).sqrt();
            let mut want = vec![0f64; w];
            for (t, &(lo, hi)) in visible.iter().enumerate() {
                let (lo, hi) = (lo as usize, hi as usize);
                for h in 0..n_head {
                    let qa = (t * n_head + h) * d;
                    let scores: Vec<f64> = (lo..hi)
                        .map(|j| {
                            let ka = (j * n_head + h) * d;
                            (0..d)
                                .map(|c| f64::from(q[qa + c]) * half(k[ka + c]))
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for (jj, j) in (lo..hi).enumerate() {
                        let va = (j * n_head + h) * d;
                        for c in 0..d {
                            want[qa + c] += e[jj] / z * half(v[va + c]);
                        }
                    }
                }
            }
            let diff = max_diff(&got, &want);
            assert!(diff <= 1e-3, "d {d}: max diff {diff}");
        }
    }
}
