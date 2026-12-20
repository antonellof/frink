//! ggml's CPU matrix product over a BF16 weight, rounded as the pin's
//! CPU backend rounds it.
//!
//! `type_traits_cpu[GGML_TYPE_BF16].vec_dot_type` is `GGML_TYPE_BF16`
//! (`ggml-cpu.c`), so `ggml_compute_forward_mul_mat` first converts the
//! f32 activations to bf16 with `ggml_cpu_fp32_to_bf16`, one
//! `GGML_FP32_TO_BF16` each ([`round`]: round to nearest even, a NaN
//! kept quiet), and then dots two bf16 rows. A bf16 is an f32's top
//! sixteen bits, so both operands are held here as the f32 values they
//! widen to, and the product of two of them (eight significant bits
//! each) is exact in f32: a fused and an unfused multiply-add round
//! alike, and only the order the products are added in is left to
//! match.
//!
//! - [`vec_dot`]: `ggml_vec_dot_bf16` (`vec.cpp`). AVX2: four registers
//!   of eight lanes over 32-element steps, folded `(c1 + c3) + (c2 +
//!   c4)`, closed as `hsum` closes ([`ggml_f32::hsum8`]), then added to
//!   an f64 sum with the leftovers, each product widened to f64 on its
//!   own. NEON has no branch in it at the pin: every product goes into
//!   the f64 sum in order, as on any host without AVX.
//! - A prompt batch on x86 takes llamafile's `tinyBLAS<8, __m256, __m256,
//!   ggml_bf16_t, ggml_bf16_t, float>` when it accepts the shape
//!   ([`takes_sgemm`]), whose cell is [`ggml_f32::sgemm_dot`]. NEON has
//!   no BF16 `tinyBLAS` at the pin.
//! - `ggml_mul_mat_id` (the routed experts) never calls llamafile: every
//!   cell is [`vec_dot`], whatever the batch.
//!
//! AVX-512 hosts run other kernels (`_mm512_dpbf16_ps`, sixteen lanes);
//! the x86 forms here are the AVX2 ones CI's oracle is built at
//! (`tools/oracle/llama_build.sh`), as in [`ggml_f32`].

use crate::ggml_f32;

/// `GGML_FP32_TO_BF16(x)` (`ggml_compute_fp32_to_bf16`, `ggml-impl.h`),
/// widened back to the f32 it stands for.
pub fn round(x: f32) -> f32 {
    let u = x.to_bits();
    let h = if (u & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: truncated, and forced quiet.
        (u >> 16) | 64
    } else {
        (u + (0x7fff + ((u >> 16) & 1))) >> 16
    };
    f32::from_bits(h << 16)
}

/// `ggml_cpu_fp32_to_bf16` over a whole activation row (or batch).
pub fn round_all(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| round(v)).collect()
}

/// `ggml_vec_dot_bf16(n, &s, x, y)` as the host's ggml computes it, on
/// two rows of bf16 values held as f32.
pub fn vec_dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len(), "vec_dot: rows differ in width");
    let (mut sumf, np) = if cfg!(target_arch = "x86_64") {
        // `_mm256_add_ps(_mm256_mul_ps(..))`, which the compiler contracts
        // in a build with FMA and cannot in one without.
        let (reg, np) = if ggml_f32::loop_contracts() {
            ggml_f32::lanes::<8>(x, y, f32::mul_add)
        } else {
            ggml_f32::lanes::<8>(x, y, ggml_f32::unfused)
        };
        (f64::from(ggml_f32::hsum8(reg)), np)
    } else {
        (0f64, 0)
    };
    for (a, b) in x[np..].iter().zip(&y[np..]) {
        sumf += f64::from(a * b);
    }
    sumf as f32
}

/// Whether `ggml_mul_mat` of an `[k, m]` BF16 weight by a contiguous
/// `[k, n]` activation goes to `tinyBLAS` (`llamafile_sgemm` at the
/// pin): only on x86, from two columns, with `m` a multiple of 4 (AVX
/// loads a partial `k` step zero-padded, so `k` is free).
pub fn takes_sgemm(m: usize, n: usize) -> bool {
    cfg!(target_arch = "x86_64") && n >= 2 && m.is_multiple_of(4)
}

/// One cell of a BF16 product: the `tinyBLAS` cell when `sgemm`
/// (from [`takes_sgemm`]), else [`vec_dot`]. Both operands already
/// bf16 values.
pub fn cell(row: &[f32], x: &[f32], sgemm: bool) -> f32 {
    if sgemm {
        ggml_f32::sgemm_dot(row, x)
    } else {
        vec_dot(row, x)
    }
}

/// Column `b_col` of `ggml_mul_mat(a, b)` for a BF16 `a` (`a_rows`, the
/// `[m, k]` weight row-major) and a `[k, n]` right-hand side: `b_col`
/// rounded to bf16, then every row through the kernel the shape
/// selects ([`takes_sgemm`]). The single-column form of
/// `WeightMatrix::Bf16`'s product, for a graph that walks a ubatch one
/// token at a time.
pub fn mul_mat_col(a_rows: &[f32], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    let sgemm = takes_sgemm(a_rows.len() / k, n);
    let b = round_all(b_col);
    a_rows
        .chunks_exact(k)
        .map(|row| cell(row, &b, sgemm))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bf16 values (the low sixteen bits clear) whose sums round apart in
    /// different orders.
    fn bf16_rows(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let x = (0..n)
            .map(|i| round(((i as u32 * 7 + seed) as f32 * 0.37).sin() * 1.7))
            .collect();
        let y = (0..n)
            .map(|i| round(((i as u32 * 3 + seed) as f32 * 0.11).cos() * 0.9 * 1e-3))
            .collect();
        (x, y)
    }

    /// `ggml_compute_fp32_to_bf16` on the cases its three branches tell
    /// apart: a tie to even each way, a carry into the exponent, a
    /// NaN made quiet, infinities and signed zero kept.
    #[test]
    fn round_is_ggml_fp32_to_bf16() {
        let cases: [(u32, u32); 10] = [
            (0x3f80_0000, 0x3f80_0000), // 1.0 exact
            (0x3f80_8000, 0x3f80_0000), // tie, even below
            (0x3f81_8000, 0x3f82_0000), // tie, odd below: up
            (0x3f80_8001, 0x3f81_0000), // above the tie
            (0x3f80_7fff, 0x3f80_0000), // below the tie
            (0x3fff_ffff, 0x4000_0000), // carry into the exponent
            (0x7f80_0001, 0x7fc0_0000), // signalling NaN quieted
            (0x7f80_0000, 0x7f80_0000), // +inf
            (0xff80_0000, 0xff80_0000), // -inf
            (0x8000_0000, 0x8000_0000), // -0
        ];
        for (inp, want) in cases {
            assert_eq!(round(f32::from_bits(inp)).to_bits(), want, "{inp:#010x}");
        }
        // The largest finite f32 rounds to +inf, as ggml's add carries.
        assert_eq!(round(f32::MAX), f32::INFINITY);
    }

    /// The host's `ggml_vec_dot_bf16`: on AVX2 the 32-wide body closed
    /// by `hsum` and widened, the leftovers each widened and added; any
    /// other host, every product in an f64 sum in order.
    #[test]
    fn vec_dot_is_the_host_ggml_vec_dot_bf16() {
        for n in [1, 5, 31, 32, 33, 64, 100] {
            let (x, y) = bf16_rows(n, n as u32);
            let want = if cfg!(target_arch = "x86_64") {
                let np = n - n % 32;
                let mut c = [[0f32; 8]; 4];
                for i in (0..np).step_by(32) {
                    for (j, reg) in c.iter_mut().enumerate() {
                        for (l, lane) in reg.iter_mut().enumerate() {
                            let e = i + 8 * j + l;
                            *lane += x[e] * y[e];
                        }
                    }
                }
                let r: [f32; 8] =
                    std::array::from_fn(|l| (c[0][l] + c[2][l]) + (c[1][l] + c[3][l]));
                let t = [r[4] + r[0], r[5] + r[1], r[6] + r[2], r[7] + r[3]];
                let mut s = f64::from((t[0] + t[2]) + (t[1] + t[3]));
                for i in np..n {
                    s += f64::from(x[i] * y[i]);
                }
                s as f32
            } else {
                x.iter().zip(&y).map(|(a, b)| f64::from(a * b)).sum::<f64>() as f32
            };
            assert_eq!(vec_dot(&x, &y).to_bits(), want.to_bits(), "n = {n}");
        }
        // The f64 sum must round apart from an f32 one somewhere, or
        // this pins nothing about the accumulator.
        let differs = (0..64u32).any(|s| {
            let (x, y) = bf16_rows(100, s);
            let f32_sum = x.iter().zip(&y).fold(0f32, |a, (p, q)| a + p * q);
            f32_sum.to_bits() != vec_dot(&x, &y).to_bits()
        });
        assert!(differs);
    }

    /// `tinyBLAS` takes a BF16 product only on x86, from two columns,
    /// with rows in fours; a decode token never.
    #[test]
    fn tinyblas_takes_bf16_only_on_x86() {
        assert!(!takes_sgemm(128, 1));
        assert_eq!(takes_sgemm(128, 2), cfg!(target_arch = "x86_64"));
        assert!(!takes_sgemm(129, 8));
        let (x, y) = bf16_rows(64, 3);
        assert_eq!(cell(&x, &y, false).to_bits(), vec_dot(&x, &y).to_bits());
    }
}
