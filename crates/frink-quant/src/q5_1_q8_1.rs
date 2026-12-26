//! **Q5_1 x Q8_1**: `ggml_vec_dot_q5_1_q8_1`. On ARM it is the NEON body
//! of `arch/arm/quants.c` below; off ARM, [`crate::q8_1_x86_order`].
//!
//! The NEON body takes blocks in pairs, as Q4_1's does
//! ([`crate::q4_1_q8_1`]): even blocks fuse their four SDOT lanes into
//! one register and odd blocks into another. Unlike Q4_1's, each parity
//! keeps its own `m * s` scalar (`summs0`, `summs1`), and the row closes
//! as `((v0 + v1) + summs0) + summs1`. A leftover block is
//! `fma(d * y.d, isum, m * s)` added on. Before #895 frink closed every
//! block as `y.d * (d * isum + m * sum(q))`.

use crate::legacy_q8::{f16_at, Block, MinBlock, Q5_1};
use crate::{Q8Activations, Q8_0_BLOCK_ELEMS};

/// Q5_1 row x Q8_1 activations, as this host's ggml adds it.
pub fn dot_q5_1_q8(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    act.assert_covers(row_bytes.len() / crate::Q5_1_BLOCK_BYTES);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: DotProd was just detected.
            return unsafe { aarch64::dot_neon(row_bytes, act) };
        }
        // ggml emulates `vdotq_s32` there, in the same order.
        dot_q5_1_q8_1_scalar(row_bytes, act)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        crate::q8_1_x86_order::dot::<Q5_1>(row_bytes, act)
    }
}

/// The four SDOT lanes of one block: lane `k` is elements `4k..4k+4` of
/// the low half plus the same of the high half.
#[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
fn sdot_lanes(x: &[u8], q: &[i8]) -> [i32; 4] {
    let w = Q5_1::decode(x);
    std::array::from_fn(|k| {
        (4 * k..4 * k + 4)
            .map(|i| w[i] as i32 * q[i] as i32 + w[16 + i] as i32 * q[16 + i] as i32)
            .sum()
    })
}

/// ggml's NEON body written out lane by lane: the twin the NEON arm is
/// held to, and the answer on an aarch64 host without DotProd.
#[cfg_attr(not(any(test, target_arch = "aarch64")), allow(dead_code))]
fn dot_q5_1_q8_1_scalar(row: &[u8], act: &Q8Activations) -> f32 {
    assert_eq!(row.len() % Q5_1::BYTES, 0, "whole blocks");
    let nb = row.len() / Q5_1::BYTES;
    assert_eq!(nb, act.n_blocks(), "one Q8_1 block each");
    let mut sumv = [[0f32; 4]; 2];
    let mut summs = [0f32; 2];
    let mut tail = None;
    for (b, x) in row.as_chunks::<{ Q5_1::BYTES }>().0.iter().enumerate() {
        let lanes = sdot_lanes(x, &act.q[b * Q8_0_BLOCK_ELEMS..][..Q8_0_BLOCK_ELEMS]);
        let (scale, m) = (Q5_1::scale(x) * act.d[b], f16_at(x, Q5_1::MIN));
        if b == nb - 1 && nb % 2 == 1 {
            let isum: i32 = lanes.iter().sum();
            tail = Some(scale.mul_add(isum as f32, m * act.s[b]));
            break;
        }
        summs[b % 2] = m.mul_add(act.s[b], summs[b % 2]);
        for (a, lane) in sumv[b % 2].iter_mut().zip(lanes) {
            *a = (lane as f32).mul_add(scale, *a);
        }
    }
    let pairwise = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
    let sumf = pairwise(sumv[0]) + pairwise(sumv[1]) + summs[0] + summs[1];
    sumf + tail.unwrap_or(0.0)
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::*;
    use crate::legacy_q8::aarch64::decode;
    use crate::repack::sdot;

    /// ggml's NEON body; [`dot_q5_1_q8_1_scalar`] is its twin.
    ///
    /// # Safety
    /// The host has DotProd. Lengths are asserted.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_neon(row: &[u8], act: &Q8Activations) -> f32 {
        assert_eq!(row.len() % Q5_1::BYTES, 0);
        let nb = row.len() / Q5_1::BYTES;
        assert_eq!(nb, act.n_blocks());
        assert!(act.q.len() >= nb * Q8_0_BLOCK_ELEMS);
        let mut sumv = [vdupq_n_f32(0.0); 2];
        let mut summs = [0f32; 2];
        let mut tail = None;
        for (b, x) in row.as_chunks::<{ Q5_1::BYTES }>().0.iter().enumerate() {
            // SAFETY: a whole block, and 32 activations at `b` (asserted).
            let (lo, hi) = decode::<Q5_1>(x.as_ptr());
            let q = act.q.as_ptr().add(b * Q8_0_BLOCK_ELEMS);
            let lanes = sdot(vdupq_n_s32(0), lo, vld1q_s8(q));
            let lanes = sdot(lanes, hi, vld1q_s8(q.add(16)));
            let (scale, m) = (Q5_1::scale(x) * act.d[b], f16_at(x, Q5_1::MIN));
            if b == nb - 1 && nb % 2 == 1 {
                let isum = vaddvq_s32(lanes);
                tail = Some(scale.mul_add(isum as f32, m * act.s[b]));
                break;
            }
            summs[b % 2] = m.mul_add(act.s[b], summs[b % 2]);
            sumv[b % 2] = vfmaq_n_f32(sumv[b % 2], vcvtq_f32_s32(lanes), scale);
        }
        let sumf = vaddvq_f32(sumv[0]) + vaddvq_f32(sumv[1]) + summs[0] + summs[1];
        sumf + tail.unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests;
