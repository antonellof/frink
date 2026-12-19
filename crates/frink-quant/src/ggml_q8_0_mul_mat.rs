//! ggml's CPU matrix product over a Q8_0 weight, rounded as the pin's
//! CPU backend rounds it, for a graph that multiplies one column of a
//! batch at a time (the vision towers, docs/plans/multimodal.md).
//!
//! `type_traits_cpu[GGML_TYPE_Q8_0].vec_dot_type` is `GGML_TYPE_Q8_0`
//! (`ggml-cpu.c`), so `ggml_compute_forward_mul_mat` quantizes the f32
//! activations with `quantize_row_q8_0` ([`crate::quantize_activations_q8`],
//! this host's body) and dots two Q8_0 rows. The integer part is exact;
//! what is left is the f32 order, and the shape picks it:
//!
//! - **`llamafile_sgemm`, from two columns** ([`takes_sgemm`]: it
//!   declines `n < 2`). Its first call, with the f32 activations,
//!   declines too (a Q8_0 `Atype` wants a Q8_0 `Btype`); the retry
//!   after the quantization takes the product.
//!   - x86 with AVX: `tinyBLAS_Q0_AVX`, whose cell is
//!     `ggml_vec_dot_q8_0_q8_0`'s (eight fused lanes closed by `hsum`,
//!     [`crate::ggml_x86_q8_0`]), so [`crate::dot_q8_0_q8`] either way.
//!   - ARM with DotProd: `tinyBLAS_Q0_ARM` ([`tinyblas_arm_dot`]). Each
//!     block is two `vdotq_s32` into four lanes (lane `l` is products
//!     `4l..4l+4` and `16+4l..16+4l+4`), converted to f32 and fused into
//!     ONE four-lane accumulator with `d_w * d_a` (`vmlaq_n_f32`, which
//!     clang contracts to `fmla`), closed by `vaddvq_f32`.
//! - **One column**: `ggml_vec_dot_q8_0_q8_0` ([`crate::dot_q8_0_q8`]).
//!   On NEON it takes blocks in pairs into two accumulators, so the
//!   one-column cell and the batch cell round apart. An i8mm build's
//!   two-row `vec_dot` needs an even column count, so it never runs on
//!   the one column that reaches `vec_dot` here.
//!
//! No repacked form: libmtmd allocates the mmproj's weights in the CPU
//! device's default buffer type (`mtmd.cpp`, `mtmd_model_load`), not
//! the `CPU_REPACK` extra buffer the text model's Q8_0 weights get on
//! NEON.

use half::f16;

use crate::{quantize_activations_q8, Q8Activations, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

/// Whether `llamafile_sgemm` takes a Q8_0 product of `n` columns: from
/// two columns on the x86 (AVX) and ARM (DotProd) builds this repo
/// follows. Its other gates (`Ctype` F32, contiguous rows) always hold
/// for a weight times an activation batch.
pub fn takes_sgemm(n: usize) -> bool {
    n >= 2
}

/// One cell of a Q8_0 product: `tinyBLAS_Q0_ARM`'s order on aarch64
/// when `sgemm` (from [`takes_sgemm`]), else `ggml_vec_dot_q8_0_q8_0`'s,
/// which is also `tinyBLAS_Q0_AVX`'s on x86.
pub fn cell(row: &[u8], act: &Q8Activations, sgemm: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if sgemm {
        return tinyblas_arm_dot(row, act);
    }
    let _ = sgemm;
    crate::dot_q8_0_q8(row, act)
}

/// Column `b_col` of `ggml_mul_mat(a, b)` for a Q8_0 `a` (`a`, the
/// file's blocks, `k` values a row) and a `[k, n]` right-hand side:
/// `b_col` quantized to Q8_0, then every row through the cell the
/// batch width selects ([`takes_sgemm`]).
pub fn mul_mat_col(a: &[u8], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    assert!(
        k.is_multiple_of(Q8_0_BLOCK_ELEMS),
        "Q8_0 rows are whole blocks"
    );
    assert_eq!(b_col.len(), k, "mul_mat_col: column is not k long");
    let row_bytes = k / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES;
    assert!(
        a.len().is_multiple_of(row_bytes),
        "mul_mat_col: weight is not whole rows"
    );
    let act = quantize_activations_q8(b_col);
    let sgemm = takes_sgemm(n);
    a.chunks_exact(row_bytes)
        .map(|row| cell(row, &act, sgemm))
        .collect()
}

/// `tinyBLAS_Q0_ARM<block_q8_0>`'s cell (`llamafile/sgemm.cpp`): the
/// NEON body where the host has DotProd, else its scalar twin.
pub fn tinyblas_arm_dot(row: &[u8], act: &Q8Activations) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: DotProd was just detected; `aarch64::dot` reads
            // whole Q8_0 blocks of `row` and one activation block per
            // row block, which it asserts.
            return unsafe { aarch64::dot(row, act) };
        }
    }
    tinyblas_arm_dot_scalar(row, act)
}

/// The four SDOT lanes of one block: lane `l` is products `4l..4l+4`
/// plus `16+4l..16+4l+4`, exact in `i32`.
fn sdot_lanes(w: &[u8], q: &[i8]) -> [i32; 4] {
    std::array::from_fn(|l| {
        (4 * l..4 * l + 4)
            .map(|e| {
                i32::from(w[e] as i8) * i32::from(q[e])
                    + i32::from(w[16 + e] as i8) * i32::from(q[16 + e])
            })
            .sum()
    })
}

/// [`tinyblas_arm_dot`] as scalar arithmetic: the twin the NEON body is
/// held to, bit for bit.
pub fn tinyblas_arm_dot_scalar(row: &[u8], act: &Q8Activations) -> f32 {
    assert_eq!(row.len() % Q8_0_BLOCK_BYTES, 0, "whole Q8_0 blocks");
    assert_eq!(
        row.len() / Q8_0_BLOCK_BYTES,
        act.n_blocks(),
        "one activation block per row block"
    );
    let mut acc = [0f32; 4];
    for (b, block) in row.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32() * act.d[b];
        let q = &act.q[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for (a, lane) in acc.iter_mut().zip(sdot_lanes(&block[2..], q)) {
            *a = (lane as f32).mul_add(d, *a);
        }
    }
    // `vaddvq_f32`: pairwise.
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::*;
    use crate::repack::sdot;

    /// `tinyBLAS_Q0_ARM`'s cell; [`tinyblas_arm_dot_scalar`] is its twin.
    ///
    /// # Safety
    /// The host has DotProd. The asserts below make every read in
    /// bounds: `row` is whole Q8_0 blocks and `act` holds one block of
    /// 32 quants per row block.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot(row: &[u8], act: &Q8Activations) -> f32 {
        assert_eq!(row.len() % Q8_0_BLOCK_BYTES, 0, "whole Q8_0 blocks");
        let nb = row.len() / Q8_0_BLOCK_BYTES;
        assert!(act.d.len() >= nb && act.q.len() >= nb * Q8_0_BLOCK_ELEMS);
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let x = row.as_ptr().add(b * Q8_0_BLOCK_BYTES);
            let q = act.q.as_ptr().add(b * Q8_0_BLOCK_ELEMS);
            let d = f16::from_le_bytes([*x, *x.add(1)]).to_f32() * act.d[b];
            let lo = sdot(vdupq_n_s32(0), vld1q_s8(x.add(2) as *const i8), vld1q_s8(q));
            let lanes = sdot(lo, vld1q_s8(x.add(18) as *const i8), vld1q_s8(q.add(16)));
            acc = vfmaq_n_f32(acc, vcvtq_f32_s32(lanes), d);
        }
        vaddvq_f32(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            s >> 8
        }
    }

    /// `nb` Q8_0 blocks of full-range quants with sane f16 scales.
    fn row(nb: usize, seed: u32) -> Vec<u8> {
        let mut next = lcg(seed);
        let mut out = Vec::with_capacity(nb * Q8_0_BLOCK_BYTES);
        for _ in 0..nb {
            let d = 0.002 + (next() % 1000) as f32 * 3e-5;
            out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
            out.extend((0..32).map(|_| (next() % 255) as u8 ^ 0x80));
        }
        out
    }

    fn col(nb: usize, seed: u32) -> Vec<f32> {
        let mut next = lcg(seed);
        (0..nb * Q8_0_BLOCK_ELEMS)
            .map(|_| (next() % 20001) as f32 / 4000.0 - 2.5)
            .collect()
    }

    /// The NEON body and its scalar twin give a row the same bits, odd
    /// and even block counts alike (the cell has no pair unroll). On a
    /// host without DotProd this is the twin against itself.
    #[test]
    fn the_tinyblas_arm_cell_is_its_scalar_twin_bit_for_bit() {
        for nb in 1..=9 {
            for seed in 0..16u32 {
                let w = row(nb, seed);
                let act = quantize_activations_q8(&col(nb, seed + 100));
                assert_eq!(
                    tinyblas_arm_dot(&w, &act).to_bits(),
                    tinyblas_arm_dot_scalar(&w, &act).to_bits(),
                    "nb {nb} seed {seed}"
                );
            }
        }
    }

    /// The batch cell rounds apart from both one-column orders somewhere:
    /// one block's integer sum scaled outside the add (the generic
    /// `vec_dot`), and NEON's blocks in pairs into two accumulators. If
    /// it did not, the form would pin nothing.
    #[test]
    fn the_tinyblas_arm_cell_is_its_own_order() {
        let (mut vs_generic, mut vs_pairs) = (false, false);
        for seed in 0..64u32 {
            let w = row(7, seed);
            let act = quantize_activations_q8(&col(7, seed + 7));
            let t = tinyblas_arm_dot_scalar(&w, &act).to_bits();
            vs_generic |= t != crate::dot_q8_0_q8_scalar(&w, &act).to_bits();
            // `ggml_vec_dot_q8_0_q8_0`'s NEON body, spelled out.
            let mut sumv = [[0f32; 4]; 2];
            for b in 0..6 {
                let blk = &w[b * Q8_0_BLOCK_BYTES..];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * act.d[b];
                let lanes = sdot_lanes(&blk[2..], &act.q[b * 32..]);
                for (a, l) in sumv[b % 2].iter_mut().zip(lanes) {
                    *a = (l as f32).mul_add(d, *a);
                }
            }
            let vaddv = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
            let mut pairs = vaddv(sumv[0]) + vaddv(sumv[1]);
            let blk = &w[6 * Q8_0_BLOCK_BYTES..];
            let isum: i32 = sdot_lanes(&blk[2..], &act.q[6 * 32..]).iter().sum();
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * act.d[6];
            pairs = (isum as f32).mul_add(d, pairs);
            vs_pairs |= t != pairs.to_bits();
        }
        assert!(vs_generic && vs_pairs);
    }

    /// One column takes `vec_dot`, two or more `tinyBLAS`; on x86 the two
    /// cells are one, on aarch64 the batch cell is `tinyBLAS_Q0_ARM`'s.
    #[test]
    fn the_batch_width_picks_the_cell() {
        assert!(!takes_sgemm(1));
        assert!(takes_sgemm(2) && takes_sgemm(140));
        let (nb, rows) = (5, 3);
        let w: Vec<u8> = (0..rows as u32).flat_map(|r| row(nb, r)).collect();
        let x = col(nb, 9);
        let act = quantize_activations_q8(&x);
        let k = nb * Q8_0_BLOCK_ELEMS;
        let one = mul_mat_col(&w, k, &x, 1);
        let many = mul_mat_col(&w, k, &x, 2);
        for (r, wr) in w.chunks_exact(nb * Q8_0_BLOCK_BYTES).enumerate() {
            assert_eq!(one[r].to_bits(), crate::dot_q8_0_q8(wr, &act).to_bits());
            let batch = if cfg!(target_arch = "aarch64") {
                tinyblas_arm_dot(wr, &act)
            } else {
                crate::dot_q8_0_q8(wr, &act)
            };
            assert_eq!(many[r].to_bits(), batch.to_bits());
        }
    }
}
