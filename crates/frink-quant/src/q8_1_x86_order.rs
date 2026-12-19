//! **Q4_1 and Q5_1 x Q8_1 off ARM**: `ggml_vec_dot_q4_1_q8_1` and
//! `ggml_vec_dot_q5_1_q8_1` in the f32 order of ggml's AVX2 bodies
//! (`arch/x86/quants.c`) and of its generic C (`quants.c`) (#895).
//!
//! A block is `d * w + m`, so its dot with a Q8_1 block is
//! `d * y.d * sum(w * q) + m * y.s`, `y.s` being ggml's own f16
//! ([`Q8Activations::s`]). The two orders:
//!
//! - **AVX2**: the codes' products fold into eight `i32` lanes, fused
//!   into an eight-lane accumulator with `d * y.d` and closed by
//!   `hsum_float_8`; `m * y.s` goes into a scalar of its own, added last.
//!   Both factors are f16 values, so their product is exact in f32 and it
//!   does not matter that GCC 13 fuses it.
//! - **Generic**: `sumf += (d * y.d) * isum + m * y.s`, unfused.
//!
//! The pin repacks neither kind and `tinyBLAS` takes neither on x86, so
//! one column and many are the same dot. The ARM bodies are
//! [`crate::q4_1_q8_1`] and [`crate::q5_1_q8_1`].

// As in `crate::kquant_vec_dot`: on aarch64 only the tests run these.
#![cfg_attr(target_arch = "aarch64", allow(dead_code))]

use crate::ggml_x86_q8_0::{block_lanes, fuse_block, hsum8};
use crate::legacy_q8::{f16_at, Block, MinBlock};
use crate::{Q8Activations, Q8_0_BLOCK_ELEMS};

/// The row's blocks, each with its 32 activations.
fn blocks<'a, B: Block>(
    row: &'a [u8],
    act: &'a Q8Activations,
) -> impl Iterator<Item = (usize, &'a [u8], &'a [i8])> {
    assert_eq!(row.len() % B::BYTES, 0, "whole blocks");
    assert_eq!(row.len() / B::BYTES, act.n_blocks(), "one Q8_1 block each");
    (0..act.n_blocks()).map(|b| {
        (
            b,
            &row[b * B::BYTES..(b + 1) * B::BYTES],
            &act.q[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS],
        )
    })
}

/// ggml's AVX2 body as scalar arithmetic, the twin of the AVX2 arm.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn avx2_order<B: MinBlock>(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = [0f32; 8];
    let mut summs = 0f32;
    for (b, x, q) in blocks::<B>(row, act) {
        summs = f16_at(x, B::MIN).mul_add(act.s[b], summs);
        fuse_block(
            &mut acc,
            B::scale(x) * act.d[b],
            block_lanes(&B::decode(x), |e| q[e]),
        );
    }
    hsum8(acc) + summs
}

/// ggml's generic C body.
pub(crate) fn generic_order<B: MinBlock>(row: &[u8], act: &Q8Activations) -> f32 {
    let mut sumf = 0f32;
    for (b, x, q) in blocks::<B>(row, act) {
        let isum: i32 = block_lanes(&B::decode(x), |e| q[e]).iter().sum();
        sumf += B::scale(x) * act.d[b] * isum as f32 + f16_at(x, B::MIN) * act.s[b];
    }
    sumf
}

/// One row as this host's ggml would add it.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn dot<B: MinBlock>(row: &[u8], act: &Q8Activations) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: both features the kernel enables were just detected.
            return unsafe { x86::dot_avx2::<B>(row, act) };
        }
    }
    generic_order::<B>(row, act)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;
    use crate::kquant_vec_dot::x86::hsum_float_8;
    use crate::legacy_q8::x86::decode;

    /// The codes are unsigned (at most 31), so `maddubs` takes them as
    /// they are, as ggml's `mul_sum_us8_pairs_float` does.
    ///
    /// # Safety
    /// The host has AVX2 and FMA. Lengths are asserted.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_avx2<B: MinBlock>(row: &[u8], act: &Q8Activations) -> f32 {
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut summs = 0f32;
        for (b, x, q) in blocks::<B>(row, act) {
            summs = f16_at(x, B::MIN).mul_add(act.s[b], summs);
            // SAFETY: `blocks` yields a whole block and 32 activations.
            let y = _mm256_loadu_si256(q.as_ptr() as *const __m256i);
            let p16 = _mm256_maddubs_epi16(decode::<B>(x.as_ptr()), y);
            let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(B::scale(x) * act.d[b]), p, acc);
        }
        hsum_float_8(acc) + summs
    }
}

#[cfg(test)]
mod tests;
