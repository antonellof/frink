//! **Q4_1 x Q8_1**: `ggml_vec_dot_q4_1_q8_1`. On ARM, both bodies of
//! `arch/arm/quants.c` (#838); off ARM, [`crate::q8_1_x86_order`] (#895).
//!
//! A Q4_1 block is `d * w + m` for 32 nibbles `w`, so its dot with a
//! Q8_1 activation block is `d * y.d * sum(w * q) + m * y.s`, where
//! `y.s` is the f16 of `d * sum(q)` with the activation's f32 scale
//! ([`Q8Activations::s`]). The integer sums are exact; what is left is
//! the f32 order, and ggml has two:
//!
//! - **One row at a time** (`nrc == 1`, every decode token): the NEON
//!   body takes blocks in pairs. Each block's four SDOT lanes stay
//!   apart and fold into their own accumulator, `fma(lane, d * y.d,
//!   acc)`, even blocks into one register and odd into another; the
//!   `m * s` terms of a pair go into a scalar as `fma(m0, s0, m1 *
//!   s1)`. At the end each register is summed pairwise, the two sums
//!   added, then the scalar. A leftover odd block is `fma(d * y.d,
//!   isum, m * s)` added on.
//! - **Two rows by two activations** (`nrc == 2`, an i8mm build, when
//!   the matmul's rows and its batch are both even): the SMMLA body
//!   closes each block whole, `fma(isum, d * y.d, acc)`, keeps the
//!   rounded `m * s` products in a second accumulator, and adds the two
//!   at the end. ggml's `ggml_compute_forward_mul_mat` picks it per
//!   chunk ([`q4_1_q8_1_batch_dot`]).
//!
//! Before #838 frink closed every block as `y.d * (d * isum + m *
//! sum(q))`, the min term from the f16-rounded `d`, which put pure Q4_1
//! Llama-3.2-1B at decode KL 1.2e-3 against libllama.

use half::f16;

use crate::{Q8Activations, Q4_1_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

const QS: usize = 4;

#[inline]
fn f16_at(block: &[u8], o: usize) -> f32 {
    f16::from_le_bytes([block[o], block[o + 1]]).to_f32()
}

/// The four SDOT lanes of one block: lane `k` is elements `4k..4k+4`
/// of the low nibbles against `q[4k..]` plus the same of the high
/// nibbles against `q[16 + 4k..]`.
#[inline]
fn sdot_lanes(block: &[u8], q: &[i8]) -> [i32; 4] {
    let qs = &block[QS..QS + 16];
    let mut lanes = [0i32; 4];
    for (k, lane) in lanes.iter_mut().enumerate() {
        for i in 4 * k..4 * k + 4 {
            *lane += (qs[i] & 0xF) as i32 * q[i] as i32 + (qs[i] >> 4) as i32 * q[16 + i] as i32;
        }
    }
    lanes
}

/// `vaddvq_f32`: pairwise, `(a0 + a1) + (a2 + a3)`.
#[inline]
fn pairwise_sum(v: [f32; 4]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// ggml's `nrc == 1` NEON body, written out lane by lane: the twin the
/// NEON arm is held to, and the answer on an aarch64 host without
/// DotProd (ggml emulates `vdotq_s32` there, same order).
pub fn dot_q4_1_q8_1_scalar(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_1_BLOCK_BYTES, 0);
    let nb = row_bytes.len() / Q4_1_BLOCK_BYTES;
    debug_assert_eq!(nb, act.n_blocks());
    let block = |i: usize| &row_bytes[i * Q4_1_BLOCK_BYTES..(i + 1) * Q4_1_BLOCK_BYTES];
    let q = |i: usize| &act.q[i * Q8_0_BLOCK_ELEMS..(i + 1) * Q8_0_BLOCK_ELEMS];
    let mut sumv = [[0f32; 4]; 2];
    let mut summs = 0f32;
    let mut ib = 0;
    while ib + 1 < nb {
        let (x0, x1) = (block(ib), block(ib + 1));
        summs += f16_at(x0, 2).mul_add(act.s[ib], f16_at(x1, 2) * act.s[ib + 1]);
        for (h, acc) in sumv.iter_mut().enumerate() {
            let x = block(ib + h);
            let scale = f16_at(x, 0) * act.d[ib + h];
            for (a, lane) in acc.iter_mut().zip(sdot_lanes(x, q(ib + h))) {
                *a = (lane as f32).mul_add(scale, *a);
            }
        }
        ib += 2;
    }
    let mut sumf = pairwise_sum(sumv[0]) + pairwise_sum(sumv[1]) + summs;
    for i in ib..nb {
        let x = block(i);
        let isum: i32 = sdot_lanes(x, q(i)).iter().sum();
        sumf += (f16_at(x, 0) * act.d[i]).mul_add(isum as f32, f16_at(x, 2) * act.s[i]);
    }
    sumf
}

/// ggml's `nrc == 2` SMMLA body for one (row, activation) cell: each
/// block's whole integer sum fused into one accumulator, the rounded
/// `m * s` products summed in another, the two added last. The cell
/// does not depend on its partner row or activation.
pub fn dot_q4_1_q8_1_pair_form(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_1_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_1_BLOCK_BYTES, act.n_blocks());
    let mut acc = 0f32;
    let mut summs = 0f32;
    for (b, x) in row_bytes
        .as_chunks::<Q4_1_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let q = &act.q[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let isum = block_isum(x, q);
        summs += f16_at(x, 2) * act.s[b];
        acc = (isum as f32).mul_add(f16_at(x, 0) * act.d[b], acc);
    }
    acc + summs
}

#[inline]
fn block_isum(x: &[u8], q: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: DotProd detected; `x` is one 20-byte block and `q`
            // its 32 activations, as `aarch64::isum` reads them.
            return unsafe { aarch64::isum(x, q) };
        }
    }
    sdot_lanes(x, q).iter().sum()
}

/// Q4_1 row x Q8_1 activations for one activation (`nrc == 1`).
///
/// On aarch64 this is ggml's ARM body, elsewhere its AVX2 or generic one
/// ([`crate::q8_1_x86_order`]).
pub fn dot_q4_1_q8(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    act.assert_covers(row_bytes.len() / crate::Q4_1_BLOCK_BYTES);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: DotProd detected; `row_bytes` is whole Q4_1 blocks,
            // one Q8_1 block each in `act` (checked above).
            return unsafe { aarch64::dot_neon(row_bytes, act) };
        }
        dot_q4_1_q8_1_scalar(row_bytes, act)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        crate::q8_1_x86_order::dot::<crate::legacy_q8::Q4_1>(row_bytes, act)
    }
}

/// The row dot ggml's CPU matmul gives a Q4_1 weight of `rows` rows
/// against `batch` activations. An i8mm build declares Q4_1's
/// `vec_dot` two rows wide, and `ggml_compute_forward_mul_mat` uses that
/// form when the rows and the batch are both even (and so is the chunk,
/// which it is whenever the chunk is the 16 rows ggml starts from;
/// ADR 0009 lists the re-chunked small matrix as a residual). Every
/// other shape, and every host without i8mm, is [`dot_q4_1_q8`].
pub fn q4_1_q8_1_batch_dot(rows: usize, batch: usize) -> fn(&[u8], &Q8Activations) -> f32 {
    if pair_form_runs(rows, batch) {
        dot_q4_1_q8_1_pair_form
    } else {
        dot_q4_1_q8
    }
}

/// Column `b_col` of `ggml_mul_mat(a, b)` for a Q4_1 `a` (the file's
/// blocks, `k` values a row) and a `[k, n]` right-hand side, for a graph
/// that multiplies one column of a batch at a time (the vision towers):
/// `b_col` quantized to Q8_1, then [`q4_1_q8_1_batch_dot`]'s dot per row.
/// `llamafile_sgemm` has no Q4_1 arm.
pub fn mul_mat_col(a: &[u8], k: usize, b_col: &[f32], n: usize) -> Vec<f32> {
    assert!(
        k > 0 && k.is_multiple_of(Q8_0_BLOCK_ELEMS),
        "Q4_1 rows are whole blocks"
    );
    assert_eq!(b_col.len(), k, "mul_mat_col: column is not k long");
    let row_bytes = k / Q8_0_BLOCK_ELEMS * Q4_1_BLOCK_BYTES;
    assert!(
        a.len().is_multiple_of(row_bytes),
        "mul_mat_col: weight is not whole rows"
    );
    let act = crate::quantize_activations_q8(b_col);
    let dot = q4_1_q8_1_batch_dot(a.len() / row_bytes, n);
    a.chunks_exact(row_bytes)
        .map(|row| dot(row, &act))
        .collect()
}

pub(crate) fn pair_form_runs(rows: usize, batch: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        rows.is_multiple_of(2)
            && batch.is_multiple_of(2)
            && std::arch::is_aarch64_feature_detected!("i8mm")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (rows, batch);
        false
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::*;
    use crate::repack::sdot;

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn lanes(x: *const u8, q: *const i8) -> int32x4_t {
        let v = vld1q_u8(x.add(QS));
        let lo = vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0xF)));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(v));
        sdot(
            sdot(vdupq_n_s32(0), lo, vld1q_s8(q)),
            hi,
            vld1q_s8(q.add(16)),
        )
    }

    /// One block's integer sum.
    ///
    /// # Safety
    /// The host has DotProd; `x` holds a whole Q4_1 block and `q` at
    /// least 32 activations.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn isum(x: &[u8], q: &[i8]) -> i32 {
        debug_assert!(x.len() >= Q4_1_BLOCK_BYTES && q.len() >= Q8_0_BLOCK_ELEMS);
        vaddvq_s32(lanes(x.as_ptr(), q.as_ptr()))
    }

    /// ggml's `nrc == 1` NEON body; [`dot_q4_1_q8_1_scalar`] is its twin.
    ///
    /// # Safety
    /// The host has DotProd; `row_bytes` is whole Q4_1 blocks and `act`
    /// has one Q8_1 block per row block (asserted in debug).
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_neon(row_bytes: &[u8], act: &Q8Activations) -> f32 {
        debug_assert_eq!(row_bytes.len() % Q4_1_BLOCK_BYTES, 0);
        let nb = row_bytes.len() / Q4_1_BLOCK_BYTES;
        debug_assert_eq!(nb, act.n_blocks());
        debug_assert_eq!(act.q.len(), nb * Q8_0_BLOCK_ELEMS);
        let x = row_bytes.as_ptr();
        let q = act.q.as_ptr();
        let mut sumv0 = vdupq_n_f32(0.0);
        let mut sumv1 = vdupq_n_f32(0.0);
        let mut summs = 0f32;
        let mut ib = 0;
        while ib + 1 < nb {
            let x0 = &row_bytes[ib * Q4_1_BLOCK_BYTES..];
            let x1 = &row_bytes[(ib + 1) * Q4_1_BLOCK_BYTES..];
            summs += f16_at(x0, 2).mul_add(act.s[ib], f16_at(x1, 2) * act.s[ib + 1]);
            let p0 = lanes(x.add(ib * Q4_1_BLOCK_BYTES), q.add(ib * Q8_0_BLOCK_ELEMS));
            let p1 = lanes(
                x.add((ib + 1) * Q4_1_BLOCK_BYTES),
                q.add((ib + 1) * Q8_0_BLOCK_ELEMS),
            );
            sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(p0), f16_at(x0, 0) * act.d[ib]);
            sumv1 = vfmaq_n_f32(sumv1, vcvtq_f32_s32(p1), f16_at(x1, 0) * act.d[ib + 1]);
            ib += 2;
        }
        let mut sumf = vaddvq_f32(sumv0) + vaddvq_f32(sumv1) + summs;
        for i in ib..nb {
            let xi = &row_bytes[i * Q4_1_BLOCK_BYTES..];
            let isum = vaddvq_s32(lanes(xi.as_ptr(), q.add(i * Q8_0_BLOCK_ELEMS)));
            sumf += (f16_at(xi, 0) * act.d[i]).mul_add(isum as f32, f16_at(xi, 2) * act.s[i]);
        }
        sumf
    }
}

#[cfg(test)]
mod tests;
