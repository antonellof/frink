//! ggml's small F32 matrix products and softmax, rounded as the pin's
//! CPU backend rounds them.
//!
//! A `ggml_mul_mat` over two F32 tensors takes one of two kernels on the
//! CPU (`ggml-cpu.c`, `ggml_compute_forward_mul_mat`): llamafile's
//! `tinyBLAS` when it accepts the shape ([`takes_sgemm`]), else
//! `ggml_vec_dot_f32` per output cell. The two reduce in different
//! orders, so which one ran is part of the answer. Both are written
//! here as plain scalar arithmetic in the order the vector code adds,
//! one product per lane, one FMA where the vector code fuses:
//!
//! - [`vec_dot`]: `ggml_vec_dot_f32` (`vec.cpp`). NEON: four registers
//!   of four fused lanes over 16-element steps, `GGML_F32x4_REDUCE`,
//!   `vaddvq_f32`, then the leftovers added UNfused (`sumf +=
//!   x[i]*y[i]`, measured against libllama `ee467158` on Apple silicon:
//!   a fused tail misses it by one ulp). AVX2: the same over eight
//!   lanes, closed by `GGML_F32x8_REDUCE`'s two `hadd`s.
//! - [`sgemm_dot`]: one `tinyBLAS` cell, one register of fused lanes
//!   over `KN`-element steps closed by `hsum` (`sgemm.cpp`).
//!
//! Elsewhere (no `GGML_SIMD`) `ggml_vec_dot_f32` sums f32 products in
//! f64 and llamafile is not built for F32; [`vec_dot`] and
//! [`takes_sgemm`] say so.
//!
//! Inkling 2's relative-bias table, router, depth mix and loop
//! controllers are the users (`frink_models::models::inkling2`).

/// `(l0 + l1) + (l2 + l3)`: `vaddvq_f32` (two `FADDP`).
#[inline]
fn vaddvq(l: [f32; 4]) -> f32 {
    (l[0] + l[1]) + (l[2] + l[3])
}

/// `GGML_F32x8_REDUCE`'s close of one `__m256`: low half plus high half,
/// then two `_mm_hadd_ps`.
#[inline]
fn hadd8(l: [f32; 8]) -> f32 {
    let t = [l[0] + l[4], l[1] + l[5], l[2] + l[6], l[3] + l[7]];
    (t[0] + t[1]) + (t[2] + t[3])
}

/// `ggml_vec_dot_f32(n, &s, x, y)` as the host's ggml computes it.
pub fn vec_dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    if cfg!(target_arch = "aarch64") {
        vec_dot_neon(x, y)
    } else if cfg!(target_arch = "x86_64") {
        vec_dot_lanes::<8>(x, y, hadd8_any, 8)
    } else {
        x.iter().zip(y).map(|(a, b)| f64::from(a * b)).sum::<f64>() as f32
    }
}

/// `ggml_vec_dot_f32`'s NEON form wherever it runs (the one-chunk flash
/// attention's dot widens K and calls it, `attention::ggml_fa`).
pub fn vec_dot_neon(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    vec_dot_lanes::<4>(x, y, vaddvq_any, 4)
}

fn vaddvq_any(l: &[f32]) -> f32 {
    vaddvq([l[0], l[1], l[2], l[3]])
}

fn hadd8_any(l: &[f32]) -> f32 {
    hadd8(std::array::from_fn(|i| l[i]))
}

/// The `GGML_SIMD` body: `ARR` (4) registers of `EPR` fused lanes per
/// `4 * EPR`-element step, `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`,
/// the register closed by `close`, then the unfused leftovers.
fn vec_dot_lanes<const EPR: usize>(
    x: &[f32],
    y: &[f32],
    close: fn(&[f32]) -> f32,
    vf: usize,
) -> f32 {
    let (reg, np) = lanes::<EPR>(x, y);
    tail(close(&reg), &x[np..], &y[np..], vf)
}

/// Four registers of `EPR` fused lanes over every whole `4 * EPR`-element
/// step, folded to one as `x[0] += x[2]; x[1] += x[3]; x[0] += x[1]`;
/// with the count of elements they cover. The body both
/// `ggml_vec_dot_f32` and `ggml_vec_dot_bf16` (`ggml_bf16`) run on AVX2.
pub(crate) fn lanes<const EPR: usize>(x: &[f32], y: &[f32]) -> ([f32; EPR], usize) {
    const ARR: usize = 4;
    let step = ARR * EPR;
    let np = x.len() - x.len() % step;
    let mut sum = [[0f32; EPR]; ARR];
    for i in (0..np).step_by(step) {
        for (j, reg) in sum.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + j * EPR + l;
                *lane = x[e].mul_add(y[e], *lane);
            }
        }
    }
    for l in 0..EPR {
        sum[0][l] += sum[2][l];
        sum[1][l] += sum[3][l];
    }
    for l in 0..EPR {
        sum[0][l] += sum[1][l];
    }
    (sum[0], np)
}

/// `ggml_vec_sum_f32` (`ggml_sum_rows`): `vDSP_sve` where ggml is built
/// with Accelerate (every macOS build at the pin), the sum in f64
/// elsewhere. `vDSP_sve` over a multiple of four elements, as measured
/// on Apple silicon against libllama `ee467158` (the MoE weight sum of
/// eight experts), adds lane `i % 4` in order and closes with
/// `vaddvq_f32`; any other length is not measured, and takes the f64
/// sum.
pub fn vec_sum(x: &[f32]) -> f32 {
    if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") && x.len().is_multiple_of(4) {
        let mut l = [0f32; 4];
        for c in x.as_chunks::<4>().0 {
            for (acc, v) in l.iter_mut().zip(c) {
                *acc += v;
            }
        }
        return vaddvq(l);
    }
    x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32
}

/// A scalar C loop `float s = 0; for i: s += x[i]*y[i];` in ggml's CPU
/// backend as clang compiles it at the pin ([`tail`] from zero), e.g.
/// `ggml_ssm_conv`'s window dot.
pub fn scalar_loop_dot(x: &[f32], y: &[f32]) -> f32 {
    tail(0.0, x, y, LOOP_VF)
}

/// The width clang vectorizes a strict float reduction loop at.
const LOOP_VF: usize = if cfg!(target_arch = "x86_64") { 8 } else { 4 };

/// The leftover loop `sumf += x[i]*y[i]` as clang compiles it: vectorized
/// `vf` elements at a time with the products rounded and added in order
/// (a strict reduction keeps the order and cannot fuse), and the last
/// `len % vf` elements scalar, where the add contracts into an FMA.
/// Measured against libllama `ee467158` on Apple silicon: a 4-element
/// row sums unfused, a 2-element one fused.
fn tail(mut sumf: f32, x: &[f32], y: &[f32], vf: usize) -> f32 {
    let split = x.len() - x.len() % vf;
    for (a, b) in x[..split].iter().zip(&y[..split]) {
        sumf += a * b;
    }
    for (a, b) in x[split..].iter().zip(&y[split..]) {
        sumf = a.mul_add(*b, sumf);
    }
    sumf
}

/// One `tinyBLAS` cell: `KN` fused lanes over `KN`-element steps, then
/// `hsum`. On x86 a remainder is loaded zero-padded and fused like a
/// full step (`load_partial`); on NEON `tinyBLAS` refuses such a `k`
/// ([`takes_sgemm`]).
pub fn sgemm_dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "sgemm_dot: rows differ in width");
    if cfg!(target_arch = "aarch64") {
        let mut c = [0f32; 4];
        for (xs, ys) in x.as_chunks::<4>().0.iter().zip(y.as_chunks::<4>().0) {
            for ((acc, a), b) in c.iter_mut().zip(xs).zip(ys) {
                *acc = a.mul_add(*b, *acc);
            }
        }
        vaddvq(c)
    } else {
        let mut c = [0f32; 8];
        for (xs, ys) in x.chunks(8).zip(y.chunks(8)) {
            for (l, (a, b)) in xs.iter().zip(ys).enumerate() {
                c[l] = a.mul_add(*b, c[l]);
            }
        }
        hsum8(c)
    }
}

/// `hsum(__m256)` (`sgemm.cpp`), and `ggml_vec_dot_bf16`'s AVX2 close
/// (`vec.cpp`), which spells the same steps out: high half plus low
/// half, then `movehl` and `movehdup`.
pub(crate) fn hsum8(c: [f32; 8]) -> f32 {
    let t = [c[4] + c[0], c[5] + c[1], c[6] + c[2], c[7] + c[3]];
    (t[0] + t[2]) + (t[1] + t[3])
}

/// Whether `ggml_mul_mat` of an `[k, m]` F32 tensor by a contiguous
/// `[k, n]` F32 one goes to `tinyBLAS` (`llamafile_sgemm` and
/// `tinyBLAS::matmul` at the pin): two columns or more, four on NEON,
/// `k` whole steps on NEON, and `m` a multiple of 4.
pub fn takes_sgemm(m: usize, n: usize, k: usize) -> bool {
    if cfg!(target_arch = "aarch64") {
        n >= 4 && k.is_multiple_of(4) && m.is_multiple_of(4)
    } else if cfg!(target_arch = "x86_64") {
        n >= 2 && m.is_multiple_of(4)
    } else {
        false
    }
}

/// Row `r` of `ggml_mul_mat(a, b)` for one column `b_col` of a `[k, n]`
/// right-hand side: `a_rows` is the `[m, k]` left-hand side row-major.
pub fn mul_mat_col(a_rows: &[f32], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    let m = a_rows.len() / k;
    let sgemm = takes_sgemm(m, n, k);
    a_rows
        .chunks_exact(k)
        .map(|row| {
            if sgemm {
                sgemm_dot(row, b_col)
            } else {
                vec_dot(row, b_col)
            }
        })
        .collect()
}

/// `ggml_v_expf` one lane at a time, for an argument in the normal
/// range (`|n| <= 126`, every softmax argument of a finite row).
pub fn v_expf(x: f32) -> f32 {
    use crate::vexp::*;
    let z = x.mul_add(EXP_LOG2E, EXP_SHIFT);
    let n = z - EXP_SHIFT;
    let b = (-n).mul_add(EXP_LN2_LO, (-n).mul_add(EXP_LN2_HI, x));
    let k = f32::from_bits((z.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let u = b * b;
    let j = EXP_C4
        .mul_add(b, EXP_C3)
        .mul_add(u, EXP_C2.mul_add(b, EXP_C1))
        .mul_add(u, EXP_C0 * b);
    j.mul_add(k, k)
}

/// `ggml_soft_max_ext(x, NULL, scale, 0)` over one row: the row scaled,
/// its max, `ggml_vec_soft_max_f32` (groups of four through
/// `ggml_v_expf` and `vaddvq_f32` on NEON, `expf` for the rest, the sum
/// in f64), then each term times `(float)(1.0/sum)`.
pub fn soft_max(x: &mut [f32], scale: f32) {
    for v in x.iter_mut() {
        *v *= scale;
    }
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    let mut i = 0;
    if cfg!(target_arch = "aarch64") {
        while i + 4 <= x.len() {
            let mut l = [0f32; 4];
            for (j, v) in l.iter_mut().enumerate() {
                *v = v_expf(x[i + j] - max);
                x[i + j] = *v;
            }
            sum += f64::from(vaddvq(l));
            i += 4;
        }
    }
    for v in &mut x[i..] {
        *v = (*v - max).exp();
        sum += f64::from(*v);
    }
    let inv = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values whose products and sums round differently fused and
    /// unfused, so each order below is told apart from the others.
    fn rows(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let x = (0..n)
            .map(|i| ((i as u32 * 7 + seed) as f32 * 0.37).sin() * 1.7)
            .collect();
        let y = (0..n)
            .map(|i| ((i as u32 * 3 + seed) as f32 * 0.11).cos() * 0.9)
            .collect();
        (x, y)
    }

    /// The leftover loop: the products of every whole group of
    /// `LOOP_VF` added unfused in order, the rest fused. Measured: a
    /// 4-wide `attn_rel_bias` row and an 8-wide head are unfused, a
    /// 2-state depth mix fused (libllama `ee467158`, Apple silicon).
    #[test]
    fn the_leftover_loop_is_unfused_by_groups_and_fused_after() {
        for n in [1, 2, 3, 4, 6, 8, 12] {
            let (x, y) = rows(n, n as u32);
            let split = n - n % LOOP_VF;
            let mut want = 0f32;
            for i in 0..split {
                want += x[i] * y[i];
            }
            for i in split..n {
                want = x[i].mul_add(y[i], want);
            }
            assert_eq!(vec_dot(&x, &y).to_bits(), want.to_bits(), "n = {n}");
            assert_eq!(scalar_loop_dot(&x, &y).to_bits(), want.to_bits(), "n = {n}");
        }
        // The two halves must disagree somewhere, or this pins nothing.
        let differs = (1..64u32).any(|s| {
            let (x, y) = rows(LOOP_VF, s);
            let fused = x.iter().zip(&y).fold(0f32, |a, (p, q)| p.mul_add(*q, a));
            fused.to_bits() != scalar_loop_dot(&x, &y).to_bits()
        });
        assert!(differs);
    }

    /// The vector body on NEON: four registers of four fused lanes per
    /// 16 elements, `x0 += x2; x1 += x3; x0 += x1`, then `vaddvq`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_body_reduces_as_ggml_f32x4_reduce() {
        let (x, y) = rows(32, 5);
        let mut s = [[0f32; 4]; 4];
        for i in (0..32).step_by(16) {
            for (j, reg) in s.iter_mut().enumerate() {
                for (l, lane) in reg.iter_mut().enumerate() {
                    let e = i + 4 * j + l;
                    *lane = x[e].mul_add(y[e], *lane);
                }
            }
        }
        let r: [f32; 4] = std::array::from_fn(|l| (s[0][l] + s[2][l]) + (s[1][l] + s[3][l]));
        let want = (r[0] + r[1]) + (r[2] + r[3]);
        assert_eq!(vec_dot(&x, &y).to_bits(), want.to_bits());
    }

    /// `tinyBLAS` on NEON: one register of fused lanes, then `vaddvq`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn a_tinyblas_cell_is_one_register_of_fused_lanes() {
        let (x, y) = rows(32, 9);
        let mut c = [0f32; 4];
        for i in (0..32).step_by(4) {
            for (l, lane) in c.iter_mut().enumerate() {
                *lane = x[i + l].mul_add(y[i + l], *lane);
            }
        }
        assert_eq!(
            sgemm_dot(&x, &y).to_bits(),
            ((c[0] + c[1]) + (c[2] + c[3])).to_bits()
        );
        let differs = (0..64u32).any(|s| {
            let (x, y) = rows(32, s);
            vec_dot(&x, &y) != sgemm_dot(&x, &y)
        });
        assert!(differs, "the two kernels must round differently somewhere");
    }

    /// `llamafile_sgemm` takes two columns or more (four on NEON), whole
    /// `KN` steps on NEON, and rows in fours.
    #[test]
    fn tinyblas_takes_the_shapes_llamafile_accepts() {
        assert!(
            !takes_sgemm(128, 1, 2304),
            "a decode token is ggml_vec_dot_f32"
        );
        if cfg!(target_arch = "aarch64") {
            assert!(takes_sgemm(128, 5, 2304), "a 5-token prompt is tinyBLAS");
            assert!(
                !takes_sgemm(1025, 24, 16),
                "m % 4 refused (the relative bias)"
            );
            assert!(!takes_sgemm(1, 32, 2), "k % 4 refused (the depth mix)");
            assert!(
                !takes_sgemm(128, 3, 2304),
                "fewer than four columns refused"
            );
        }
    }

    /// `ggml_sum_rows` follows the host's ggml: `vDSP_sve` on macOS (lane
    /// `i % 4`, then `vaddvq`, measured on the MoE weight sum of eight
    /// experts), an f64 loop elsewhere, which is what CI's Linux oracle
    /// runs.
    #[test]
    fn vec_sum_follows_the_target_os() {
        // Weights whose two sums round apart, so the test can tell them.
        let (x, f64_sum, vdsp) = (0..256u32)
            .map(|seed| {
                let x: Vec<f32> = (0..8)
                    .map(|i| 0.1 + ((i * 13 + seed) as f32 * 1.3).sin() * 0.07)
                    .collect();
                let f64_sum = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
                let l: [f32; 4] = std::array::from_fn(|i| x[i] + x[i + 4]);
                (x, f64_sum, (l[0] + l[1]) + (l[2] + l[3]))
            })
            .find(|(_, a, b)| a != b)
            .expect("some eight weights sum differently in the two orders");
        let want = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            vdsp
        } else {
            f64_sum
        };
        assert_eq!(vec_sum(&x).to_bits(), want.to_bits());
        assert_eq!(
            vec_sum(&x[..3]).to_bits(),
            (x[..3].iter().map(|&v| f64::from(v)).sum::<f64>() as f32).to_bits()
        );
    }

    /// `ggml_mul_mat`'s kernel follows the shape: a prompt ubatch of five
    /// tokens through a `[32, 4]` router takes `tinyBLAS` on NEON, a
    /// decode token `ggml_vec_dot_f32`.
    #[test]
    fn mul_mat_col_takes_the_kernel_the_shape_selects() {
        let (a, x) = (0..256u32)
            .map(|seed| {
                let (a, _) = rows(4 * 32, seed);
                let (x, _) = rows(32, seed + 1);
                (a, x)
            })
            .find(|(a, x)| {
                a.as_chunks::<32>()
                    .0
                    .iter()
                    .any(|r| vec_dot(r, x) != sgemm_dot(r, x))
            })
            .expect("the two kernels round apart somewhere");
        let decode = mul_mat_col(&a, 32, &x, 1);
        let prompt = mul_mat_col(&a, 32, &x, 5);
        for (r, row) in a.as_chunks::<32>().0.iter().enumerate() {
            assert_eq!(decode[r].to_bits(), vec_dot(row, &x).to_bits());
            let want = if takes_sgemm(4, 5, 32) {
                sgemm_dot(row, &x)
            } else {
                vec_dot(row, &x)
            };
            assert_eq!(prompt[r].to_bits(), want.to_bits());
        }
        if cfg!(target_arch = "aarch64") {
            assert_ne!(decode, prompt);
        }
    }

    #[test]
    fn v_expf_is_expf_to_within_an_ulp() {
        for i in -200..=0 {
            let x = i as f32 * 0.37;
            let (a, b) = (v_expf(x), x.exp());
            assert!((a - b).abs() <= b * 2.0 * f32::EPSILON, "{x}: {a} vs {b}");
        }
    }

    /// Groups of four through `ggml_v_expf` and `vaddvq` on NEON, the
    /// rest through `expf`; the sum's reciprocal in f64.
    #[test]
    fn soft_max_takes_v_expf_for_whole_groups() {
        let mut x = [1.0f32, 2.0, 3.0, 0.5, -1.0];
        let mut want = x;
        let scale = 0.7f32;
        for v in want.iter_mut() {
            *v *= scale;
        }
        let max = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let neon = cfg!(target_arch = "aarch64");
        let mut sum = 0f64;
        for (i, v) in want.iter_mut().enumerate() {
            *v = if neon && i < 4 {
                v_expf(*v - max)
            } else {
                (*v - max).exp()
            };
        }
        if neon {
            sum += f64::from((want[0] + want[1]) + (want[2] + want[3]));
            sum += f64::from(want[4]);
        } else {
            sum = want.iter().map(|&v| f64::from(v)).sum();
        }
        let inv = (1.0 / sum) as f32;
        for v in want.iter_mut() {
            *v *= inv;
        }
        soft_max(&mut x, scale);
        for (a, b) in x.iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
