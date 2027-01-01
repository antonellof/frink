//! Each vision op against a scalar twin in f64. The towers' goldens
//! (`frink-models/tests/mmproj_metal_graphs.rs`) hold the composition
//! to libmtmd; these hold each op to its formula, so a fault is found
//! where it is.

use super::*;
use half::f16;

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

/// An activation as ggml-metal's GEMM multiplies it: rounded to half in a
/// simdgroup tile, cut to as many bits by the tensor units.
fn activation(v: f32) -> f64 {
    f64::from(crate::few_row::tests::read_by_half_gemm(&[v])[0])
}

/// The divisor turns the NEOX kernel's band `i` angle, `pos /
/// 10000^(2i/d)`, into the vision rule's, `pos / 10000^(4 (i mod
/// d/4) / d)`: the second section's exponent restarts at 0. Without it
/// the column's bands would turn as slowly as the row's last ones.
#[test]
fn the_rope_divisors_restart_each_sections_exponent() {
    for d in [16usize, 64, 72, 80] {
        let ff = vision_rope_divisors(d, VisionRopeLayout::Mrope);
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

/// Pixtral's 2D RoPE on the NORM kernel (pair `(2i, 2i + 1)` at `pos /
/// 10000^(2i/d)`): the row's bands take the even exponents `4i / d`, the
/// column's the odd `(4 (i - d/4) + 2) / d`, so between them every
/// frequency of a `d`-wide rope is used once. The Qwen divisors here
/// would turn the column at the row's rates.
#[test]
fn the_two_d_rope_divisors_interleave_the_frequencies() {
    for d in [16usize, 64, 72, 80] {
        let ff = vision_rope_divisors(d, VisionRopeLayout::TwoD);
        let q = d / 4;
        let mut exponents = Vec::new();
        for (i, f) in ff.iter().enumerate() {
            let norm = 10000f64.powf(-2.0 * i as f64 / d as f64);
            let e = if i < q { 4 * i } else { 4 * (i - q) + 2 };
            exponents.push(e);
            let want = 10000f64.powf(-(e as f64) / d as f64);
            let got = norm / f64::from(*f);
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "d {d} band {i}: {got} for {want}"
            );
        }
        exponents.sort();
        assert_eq!(exponents, (0..d / 2).map(|i| 2 * i).collect::<Vec<_>>());
    }
}

/// A product of any width: K = 108 and 588 (a 6- and a 14-pixel
/// patch's im2col row) are not whole 32-wide blocks, so the weight and
/// the input are zero-padded. Either zero alone cancels the tail for a
/// finite other side; both are kept so an uninitialised NaN on one side
/// cannot reach the sum, and a pad that zeroes neither moves it. The reference takes the weight as half and
/// the input as [`activation`] says, and sums in f64; an F16 weight gives the
/// F32 weight's bits.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_product_of_any_width_is_ggml_metals_sum() {
    let Some(mut s) = session() else {
        return;
    };
    for (rows, cols, n) in [
        (70usize, 108usize, 37usize),
        (64, 588, 33),
        (24, 128, 17),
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
                    .map(|c| half(w[r * cols + c]) * activation(x[t * cols + c]))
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

/// Q4_1 blocks over `w`: `d` and `m` as halves, then the codes, the
/// block's first sixteen in the low nibbles.
fn q4_1(w: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for b in w.as_chunks::<32>().0 {
        let (lo, hi) = b
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        let d = (hi - lo) / 15.0;
        out.extend(half::f16::from_f32(d).to_le_bytes());
        out.extend(half::f16::from_f32(lo).to_le_bytes());
        let code = |v: f32| (((v - lo) / d).round() as u8).min(15);
        out.extend((0..16).map(|i| code(b[i]) | code(b[i + 16]) << 4));
    }
    out
}

/// A BF16, Q8_0 or Q4_1 weight in the GEMM, at whole and ragged
/// widths, against ggml-metal's tile in f64:
///
/// - Q8_0 (`kernel_mul_mm_q8_0_f32`): each weight `half(q * d)`, the
///   activation as [`activation`] says, NOT quantized to Q8_0 as the
///   CPU's is;
/// - Q4_1 (`kernel_mul_mm_q4_1_f32`): the same with `half(q * d + m)`;
/// - BF16 (`kernel_mul_mm_bf16_f32`, bfloat tiles): the weight's bf16
///   and the activation as `read_by_bfloat_gemm` says.
///
/// A BF16 weight past half's range multiplies like any other. On a GPU without
/// bfloat a BF16 matrix is refused, whatever it holds.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_bf16_or_quantized_product_is_ggml_metals_tile() {
    let Some(mut s) = session() else {
        return;
    };
    let bf16 = |v: f32| f32::from_bits(v.to_bits() & 0xffff_0000);
    for (rows, cols, n) in [(70usize, 128usize, 37usize), (64, 588, 33), (24, 96, 9)] {
        let w = values(rows * cols, rows as u32 + 3, 0.8);
        let x = values(n * cols, cols as u32 + 5, 6.0);
        let xb = s.upload(&x).unwrap();
        let reference = |wv: &dyn Fn(usize) -> f64, xv: &dyn Fn(f32) -> f64| {
            let mut want = vec![0f64; n * rows];
            for t in 0..n {
                for r in 0..rows {
                    want[t * rows + r] = (0..cols)
                        .map(|c| wv(r * cols + c) * xv(x[t * cols + c]))
                        .sum();
                }
            }
            want
        };

        let wb: Vec<f32> = w.iter().map(|v| bf16(*v)).collect();
        let got = s.matmul(VisionWeight::Bf16(&wb), rows, cols, None, &xb, n);
        if crate::tensor_mm::has_bfloat() {
            let want = reference(&|i| f64::from(wb[i]), &|v| {
                f64::from(crate::few_row::tests::read_by_bfloat_gemm(&[v])[0])
            });
            let d = max_diff(&s.read(&got.unwrap()).unwrap(), &want);
            assert!(d <= 2e-3, "BF16 {rows}x{cols} by {n}: max diff {d}");
        } else {
            let why = got.err().expect("no BF16 tile").to_string();
            assert!(why.contains("without bfloat"), "{why}");
        }

        if cols.is_multiple_of(32) {
            let q = frink_quant::quantize_q8_0(&w);
            let wq = frink_quant::dequant_q8_0(&q).unwrap();
            let got = s
                .matmul(VisionWeight::Q8_0(&q), rows, cols, None, &xb, n)
                .unwrap();
            let want = reference(&|i| half(wq[i]), &activation);
            let d = max_diff(&s.read(&got).unwrap(), &want);
            assert!(d <= 2e-3, "Q8_0 {rows}x{cols} by {n}: max diff {d}");

            let q = q4_1(&w);
            let wq = frink_quant::dequant_q4_1(&q).unwrap();
            let got = s
                .matmul(VisionWeight::Q4_1(&q), rows, cols, None, &xb, n)
                .unwrap();
            let want = reference(&|i| half(wq[i]), &activation);
            let d = max_diff(&s.read(&got).unwrap(), &want);
            assert!(d <= 2e-3, "Q4_1 {rows}x{cols} by {n}: max diff {d}");
        }
    }

    if !crate::tensor_mm::has_bfloat() {
        return;
    }
    let mut big = values(32 * 32, 1, 0.8);
    big[5] = 70144.0;
    let xb = s.upload(&values(32, 2, 1.0)).unwrap();
    let y = s
        .matmul(VisionWeight::Bf16(&big), 32, 32, None, &xb, 1)
        .unwrap();
    assert!(s.read(&y).unwrap().iter().all(|v| v.is_finite()));
}

/// `ggml_conv_2d`'s product with the kernel as `src1`: cut to 11 bits on a
/// tensor unit, rounded to half elsewhere, against patches in half. The
/// widths are padded (588) and whole (96). Twelve patches are not the rows
/// ggml's rule counts: 192 wide, they would be a few-row kernel's.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_patch_kernel_is_ggmls_second_operand() {
    let Some(mut s) = session() else { return };
    let cut = |v: f32| f64::from(f32::from_bits(v.to_bits() & !0x1fff));
    for (cols, n) in [(588usize, 45usize), (96, 45), (192, 12)] {
        let rows = 70;
        let w = values(rows * cols, 5, 1.0);
        let x: Vec<f32> = values(n * cols, 6, 2.0)
            .iter()
            .map(|v| f16::from_f32(*v).to_f32())
            .collect();
        let xb = s.upload(&x).unwrap();
        let out = s.conv(VisionWeight::F32(&w), rows, cols, &xb, n).unwrap();
        let got = s.read(&out).unwrap();
        let sum = |stage: &dyn Fn(f32) -> f64| -> Vec<f64> {
            let dot = |t: usize, r: usize| {
                let (w, x) = (&w[r * cols..][..cols], &x[t * cols..][..cols]);
                w.iter()
                    .zip(x)
                    .map(|(w, x)| stage(*w) * f64::from(*x))
                    .sum()
            };
            (0..n * rows).map(|i| dot(i / rows, i % rows)).collect()
        };
        let (cut, half) = (max_diff(&got, &sum(&cut)), max_diff(&got, &sum(&half)));
        eprintln!("{cols}: {cut:.2e} from the cut kernel, {half:.2e} from the rounded one");
        let (near, far) = if crate::tensor_mm::has_tensor() {
            (cut, half)
        } else {
            (half, cut)
        };
        assert!(near < 1e-4 && far > 10.0 * near, "{cols}: {near:e} {far:e}");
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

/// Every row times the same vector, at widths that are and are not a
/// threadgroup's.
///
/// Sabotage: index the scale by `i / width`; red.
#[test]
#[ignore = "needs a real Metal GPU"]
fn rows_are_scaled_column_by_column() {
    let Some(mut s) = session() else {
        return;
    };
    for (width, rows) in [(5usize, 7usize), (256, 2), (1000, 3)] {
        let x = values(width * rows, 21, 3.0);
        let scale = values(width, 22, 1.0);
        let buf = s.upload(&x).unwrap();
        s.mul_rows(&buf, &scale).unwrap();
        let want: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v * scale[i % width])
            .collect();
        assert_eq!(s.read(&buf).unwrap(), want, "width {width}");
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

/// ggml-metal's erf GELU against `0.5 x erfc(-x / sqrt 2)`: its `erf` is
/// a polynomial within 1.5e-7, times half of an `x` up to 8.
///
/// Sabotage: run `vision_gelu_f32` in its place.
#[test]
#[ignore = "needs a real Metal GPU"]
fn the_erf_gelu_is_ggml_metals_formula() {
    let Some(mut s) = session() else {
        return;
    };
    let x = values(1000, 11, 8.0);
    let a = s.upload(&x).unwrap();
    s.gelu_erf(&a).unwrap();
    // erf by its Maclaurin series, whose terms f64 holds to 1e-9 here.
    let erf = |v: f64| {
        let (mut term, mut sum) = (v, v);
        for n in 1..200 {
            term *= -v * v / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    };
    let want: Vec<f64> = x
        .iter()
        .map(|v| {
            let v = f64::from(*v);
            // Past 5.5 the series cancels badly, and erf is 1 within 4e-8.
            let e = if v.abs() > 5.5 {
                v.signum()
            } else {
                erf(v * std::f64::consts::FRAC_1_SQRT_2)
            };
            0.5 * v * (1.0 + e)
        })
        .collect();
    let d = max_diff(&s.read(&a).unwrap(), &want);
    assert!(d <= 3e-6, "gelu_erf: max diff {d}");
}

/// The vision M-RoPE: in a head of `d`, band `i < d/4` turns by the
/// patch row and the rest by the column, each section's exponent from
/// 0, pairs `(i, i + d/2)`; and Pixtral's 2D RoPE, the same split over
/// pairs `(2i, 2i + 1)` with interleaved exponents. Positions with row
/// != column, so a swap of the two shows.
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
        for layout in [
            VisionRopeLayout::Mrope,
            VisionRopeLayout::TwoD,
            VisionRopeLayout::TwoDSame,
        ] {
            let table = s.rope_table(&pos, d, layout).unwrap();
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
                        let (e, ia, ib) = match layout {
                            VisionRopeLayout::Mrope => (4 * (i % q), i, i + half_d),
                            VisionRopeLayout::TwoD => {
                                (4 * (i % q) + 2 * usize::from(i >= q), 2 * i, 2 * i + 1)
                            }
                            VisionRopeLayout::TwoDSame => (4 * (i % q), 2 * i, 2 * i + 1),
                        };
                        let a = p * 10000f64.powf(-(e as f64) / d as f64);
                        let (x0, x1) = (want[at + ia], want[at + ib]);
                        want[at + ia] = x0 * a.cos() - x1 * a.sin();
                        want[at + ib] = x0 * a.sin() + x1 * a.cos();
                    }
                }
            }
            let diff = max_diff(&got, &want);
            assert!(diff <= 1e-4, "d {d} {layout:?}: max diff {diff}");
        }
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
    let n_head = 2usize;
    // A resampler's queries (MiniCPM-V) are fewer than the patches or
    // more: 6 over 130, 96 over 20.
    let shapes = [(13usize, 13usize), (6, 130), (96, 20)];
    for (d, (n, n_kv)) in [16usize, 72, 80, 128]
        .into_iter()
        .flat_map(|d| shapes.map(|s| (d, s)))
    {
        let w = n * n_head * d;
        let kw = n_kv * n_head * d;
        let (q, k, v) = (values(w, 1, 2.0), values(kw, 2, 2.0), values(kw, 3, 2.0));
        let windows: Vec<(u32, u32)> = (0..n as u32)
            .map(|t| match t {
                0..=3 => (0, 4),
                4..=8 => (4, 9),
                _ => (9, 13),
            })
            .collect();
        for visible in [vec![(0u32, n_kv as u32); n], windows] {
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

/// The tower's product has the bits of ggml-metal's plain one over the same
/// f32 rows, on tensor units too, which cut the activations themselves.
///
/// Sabotage: round them wherever the weight is not BF16; red on tensor units.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_tower_product_is_the_plain_product() {
    let Some(mut s) = session() else {
        return;
    };
    let (rows, cols, n) = (70usize, 96usize, 20usize);
    let (w, x) = (values(rows * cols, 1, 1.0), values(n * cols, 2, 1.0));
    let xb = s.upload(&x).unwrap();
    let out = s
        .matmul(VisionWeight::F32(&w), rows, cols, None, &xb, n)
        .unwrap();
    let got = s.read(&out).unwrap();
    let l = crate::gpu::f32_mul_mm_sg_launch(&w, rows, cols, false).unwrap();
    let mut plain = None;
    crate::bind::testing::run(|enc, dev| {
        let bound =
            crate::gpu::resident_weight_buffer(dev, crate::host_copy::bytes_of(&w)).unwrap();
        let out = crate::bind::testing::buf(dev, &vec![f32::NAN; n * rows]);
        let x = crate::bind::testing::buf(dev, &x);
        crate::gpu::encode_gemm_tiles(enc, dev, &l, &bound, &x, &out, n).unwrap();
        plain = Some(out);
    });
    let plain = crate::bind::testing::read(&plain.unwrap(), n * rows);
    assert!(got
        .iter()
        .zip(&plain)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// The products ggml-metal does not give its GEMM keep both sides in f32, for
/// every weight type a tower has: up to eight rows, up to sixteen where the
/// width is whole steps of the few-row kernels, and any batch over a matrix
/// narrower than 32. The next row count or width up is the GEMM's, which
/// rounds and lies farther off.
///
/// Sabotage: send [`VisionSession::matmul`] to the GEMM whatever the rule
/// says; every case but the GEMM's own goes red.
#[test]
#[ignore = "needs a real Metal GPU"]
fn a_product_the_gemm_does_not_take_rounds_nothing() {
    let Some(mut s) = session() else {
        return;
    };
    let rows = 70;
    for (cols, n, gemm) in [
        (128usize, 1usize, false),
        (128, 2, false),
        (128, 6, false),
        (128, 9, false),
        (128, 16, false),
        (128, 17, true),
        (96, 8, false),
        (96, 9, true),
        (16, 9, false),
        (24, 66, false),
        (32, 66, true),
    ] {
        let w = values(rows * cols, 3, 0.8);
        let x = values(n * cols, 4, 6.0);
        let bias = values(rows, 7, 1.0);
        let xb = s.upload(&x).unwrap();
        let half: Vec<f16> = w.iter().map(|v| f16::from_f32(*v)).collect();
        let bf16: Vec<f32> = w
            .iter()
            .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
            .collect();
        let mut kinds = vec![
            (VisionWeight::F32(&w), w.clone()),
            (
                VisionWeight::F16(&half),
                half.iter().map(|v| v.to_f32()).collect(),
            ),
        ];
        if crate::tensor_mm::has_bfloat() {
            kinds.push((VisionWeight::Bf16(&bf16), bf16.clone()));
        }
        let (q8, q4) = (frink_quant::quantize_q8_0(&w), q4_1(&w));
        if cols.is_multiple_of(32) {
            kinds.push((
                VisionWeight::Q8_0(&q8),
                frink_quant::dequant_q8_0(&q8).unwrap(),
            ));
            kinds.push((
                VisionWeight::Q4_1(&q4),
                frink_quant::dequant_q4_1(&q4).unwrap(),
            ));
        }
        for (i, (kind, held)) in kinds.into_iter().enumerate() {
            let got = s.matmul(kind, rows, cols, Some(&bias), &xb, n).unwrap();
            let got = s.read(&got).unwrap();
            let dot = |t: usize, r: usize| -> f64 {
                let (w, x) = (&held[r * cols..][..cols], &x[t * cols..][..cols]);
                let sum: f64 = w
                    .iter()
                    .zip(x)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum();
                sum + f64::from(bias[r])
            };
            let want: Vec<f64> = (0..n * rows).map(|i| dot(i / rows, i % rows)).collect();
            let d = max_diff(&got, &want);
            eprintln!("kind {i} {cols} wide by {n}: {d:.1e}");
            assert!(got.iter().all(|v| v.is_finite()));
            assert!((d > 1e-4) == gemm, "kind {i} {cols} wide by {n}: {d:e}");
        }
    }
}
