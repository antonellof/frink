//! The AVX2 kernels. Each is tested against its scalar twin.

use super::{
    e8m0_scale, q3_k_unpack_scales, q4_k_scale_min, q5_fifth_bits, Q8Activations,
    IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, MXFP4_GROUP_SIZE,
    Q2_K_BLOCK_BYTES, Q2_K_SCALE_BYTES, Q3_K_BLOCK_BYTES, Q3_K_SCALE_BYTES, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMS, Q4_1_BLOCK_BYTES, Q4_1_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_SCALE_BYTES,
    Q5_0_BLOCK_BYTES, Q5_0_BLOCK_ELEMS, Q5_1_BLOCK_BYTES, Q5_1_BLOCK_ELEMS, Q5_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, Q8_1_BLOCK_BYTES,
    Q8_1_BLOCK_ELEMS,
};
use half::f16;
use std::arch::x86_64::*;

mod low_bit;
pub use low_bit::*;

/// AVX2+FMA fused Q8_0 dot product. Each 32-element block is
/// processed as four 8-wide lanes: sign-extend 8 int8 quantized
/// values to i32 (`_mm256_cvtepi8_epi32`), convert to f32, and
/// fused-multiply-accumulate against the matching 8 activation
/// values, then horizontally sum and apply the block's shared f16
/// scale. Safety: caller must have already checked
/// `is_x86_feature_detected!("avx2")` and `"fma"`; the function
/// itself additionally asserts the buffer lengths line up, same as
/// the scalar path.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_0_BLOCK_BYTES, 0);
    debug_assert_eq!(
        row_bytes.len() / Q8_0_BLOCK_BYTES * Q8_0_BLOCK_ELEMS,
        x.len()
    );
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q8_0_BLOCK_ELEMS;
        let qs = &block[2..34];

        let mut block_acc = _mm256_setzero_ps();
        for g in 0..4 {
            let raw8 = _mm_loadl_epi64(qs.as_ptr().add(g * 8) as *const __m128i);
            let i32x8 = _mm256_cvtepi8_epi32(raw8);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let xv = _mm256_loadu_ps(x.as_ptr().add(base + g * 8));
            block_acc = _mm256_fmadd_ps(f32x8, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * scale;
    }
    acc
}

/// AVX2 integer Q8_0 × Q8 dot, `ggml_vec_dot_q8_0_q8_0`'s AVX2 body:
/// per block, `_mm256_madd_epi16(maddubs(|w|, sign(a, w)), 1)` leaves
/// eight `i32` lanes of four products each, fused as f32 into an
/// eight-lane accumulator with `d_w * d_a`, closed by `hsum_float_8`.
/// Bit for bit [`crate::dot_q8_0_q8_avx2_order`], its scalar twin.
///
/// The sign trick needs no activation of `-128`, which
/// `quantize_activations_q8` never makes (it clamps to `±127`).
///
/// # Safety
/// The caller checked `is_x86_feature_detected!("avx2")` and
/// `"fma"`; `row_bytes` holds `act.n_blocks()` whole Q8_0 blocks.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_q8_avx2(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    assert_eq!(row_bytes.len() % Q8_0_BLOCK_BYTES, 0);
    assert_eq!(row_bytes.len() / Q8_0_BLOCK_BYTES, act.n_blocks());
    assert!(act.q.len() >= act.n_blocks() * Q8_0_BLOCK_ELEMS);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    for (b, block) in row_bytes
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q8_0_BLOCK_ELEMS;
        // SAFETY: the block holds 32 quants after its 2-byte scale,
        // and `act.q` 32 per block (asserted above).
        let w = _mm256_loadu_si256(block.as_ptr().add(2) as *const __m256i);
        let a = _mm256_loadu_si256(act.q.as_ptr().add(base) as *const __m256i);
        let ax = _mm256_sign_epi8(w, w);
        let sy = _mm256_sign_epi8(a, w);
        let q = _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dw * act.d[b]), q, acc);
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    crate::ggml_x86_q8_0::hsum8(lanes)
}

/// AVX2 Q4_0 × Q8 int-dot. Nibble unpack + signed bias, then
/// `_mm256_madd_epi16` against activation i16. Safety: caller
/// checked `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q4_0_q8_avx2(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_0_BLOCK_BYTES, act.n_blocks());
    let low_mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let qs = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);
        let lo = _mm_sub_epi8(_mm_and_si128(qs, low_mask), bias);
        let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), low_mask), bias);
        // Interleave lo (0..15) then hi (16..31) into 32 i8 → widen to i16.
        let w = _mm256_set_m128i(hi, lo);
        let a = _mm256_loadu_si256(act.q.as_ptr().add(base) as *const __m256i);
        let w_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
        let w_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
        let a_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
        let a_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));
        let prod = _mm256_add_epi32(_mm256_madd_epi16(w_lo, a_lo), _mm256_madd_epi16(w_hi, a_hi));
        let hi128 = _mm256_extracti128_si256(prod, 1);
        let lo128 = _mm256_castsi256_si128(prod);
        let mut sum128 = _mm_add_epi32(lo128, hi128);
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b01_00_11_10));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0b00_00_00_01));
        let isum = _mm_cvtsi128_si32(sum128);
        acc += dw * act.d[b] * isum as f32;
    }
    acc
}

/// AVX2+FMA fused Q4_0 dot product. Each block packs 32 4-bit
/// values into 16 bytes: byte `i`'s low nibble is element `i`,
/// high nibble is element `i+16`, both biased by -8. High-nibble
/// extraction uses the standard `_mm_srli_epi16(bytes, 4) & 0x0F`
/// trick (shifting as 16-bit lanes, then masking per-byte, avoids
/// needing a per-byte shift instruction which x86 SIMD doesn't
/// have below AVX-512). Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_0_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_0_BLOCK_BYTES, 0);
    let bias = _mm_set1_epi8(8);
    let low_mask = _mm_set1_epi8(0x0F);

    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let nibbles = _mm_loadu_si128(block.as_ptr().add(2) as *const __m128i);

        let lo_nibbles = _mm_sub_epi8(_mm_and_si128(nibbles, low_mask), bias);
        let hi_nibbles = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(nibbles, 4), low_mask), bias);

        let mut block_acc = _mm256_setzero_ps();
        // elements 0..16 (lo_nibbles), two 8-wide groups
        for (group_idx, half) in [
            (0usize, lo_nibbles),
            (1usize, _mm_srli_si128(lo_nibbles, 8)),
            (2usize, hi_nibbles),
            (3usize, _mm_srli_si128(hi_nibbles, 8)),
        ] {
            let i32x8 = _mm256_cvtepi8_epi32(half);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let elem_base = base + group_idx * 8;
            let xv = _mm256_loadu_ps(x.as_ptr().add(elem_base));
            block_acc = _mm256_fmadd_ps(f32x8, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * scale;
    }
    acc
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(hi, lo);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let sums2 = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(sums2)
}

/// Widens 16 unsigned nibble-derived byte values (0..=15, or 0..=31
/// once Q5_K has OR'd in a 5th bit) held in the low and high halves
/// of `part` into 8 lanes of f32 via `_mm256_cvtepu8_epi32` (zero-
/// extending unsigned widen, unlike Q8_0/Q4_0's signed
/// `_mm256_cvtepi8_epi32` -- K-quant nibbles are never negative
/// before the affine `d*q - min` transform is applied), then
/// dequantizes as `d*q - min` and fused-multiply-accumulates
/// against the matching 8 activations. Called twice per 16-byte
/// group (`part` = the low 8 bytes, then the high 8 bytes via
/// `_mm_srli_si128(part, 8)`) to cover all 16 lanes, mirroring the
/// existing Q4_0 AVX2 kernel's `_mm_srli_si128(lo_nibbles, 8)`
/// idiom for the same reason (AVX2 has no direct 16-lane u8->i32
/// widen).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_affine8(
    part: __m128i,
    d: f32,
    min: f32,
    x: &[f32],
    x_base: usize,
    acc: __m256,
) -> __m256 {
    let i32x8 = _mm256_cvtepu8_epi32(part);
    let f32x8 = _mm256_cvtepi32_ps(i32x8);
    let weight = _mm256_fmsub_ps(f32x8, _mm256_set1_ps(d), _mm256_set1_ps(min));
    let xv = _mm256_loadu_ps(x.as_ptr().add(x_base));
    _mm256_fmadd_ps(weight, xv, acc)
}

/// AVX2+FMA fused Q4_K dot product. Mirrors `dot_q4_0_f32_avx2`'s
/// nibble-splitting structure (low/high nibble of each byte are two
/// independent output elements, each 16-byte load's nibbles split
/// into two 8-wide `_mm256_cvtepu8_epi32` groups via
/// `_mm_srli_si128(_, 8)`), scaled up from Q4_0's 16 bytes/block to
/// Q4_K's 32 bytes/sub-block (two 16-byte loads instead of one),
/// with the affine `d*q - min` transform (independent (scale, min)
/// pairs for the low-nibble half and the high-nibble half) instead
/// of Q4_0's single symmetric `d*(q-8)`. Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_K_BLOCK_BYTES, 0);
    let low_mask = _mm_set1_epi8(0x0F);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];

        let mut is = 0usize;
        let mut q_off = 0usize;
        for _ in 0..4 {
            let (sc1, m1) = q4_k_scale_min(is, &scales);
            let (sc2, m2) = q4_k_scale_min(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let mut lo_acc = _mm256_setzero_ps();
            let mut hi_acc = _mm256_setzero_ps();
            for g in 0..2 {
                let raw16 = _mm_loadu_si128(qs.as_ptr().add(q_off + g * 16) as *const __m128i);
                let lo_nib = _mm_and_si128(raw16, low_mask);
                let hi_nib = _mm_and_si128(_mm_srli_epi16(raw16, 4), low_mask);

                for (part_idx, part) in [lo_nib, _mm_srli_si128(lo_nib, 8)].into_iter().enumerate()
                {
                    lo_acc = fma_affine8(part, d1, min1, x, x_base + g * 16 + part_idx * 8, lo_acc);
                }
                for (part_idx, part) in [hi_nib, _mm_srli_si128(hi_nib, 8)].into_iter().enumerate()
                {
                    hi_acc = fma_affine8(
                        part,
                        d2,
                        min2,
                        x,
                        x_base + 32 + g * 16 + part_idx * 8,
                        hi_acc,
                    );
                }
            }
            acc += hsum256_ps(lo_acc) + hsum256_ps(hi_acc);
            q_off += 32;
            x_base += 64;
            is += 2;
        }
    }
    acc
}

/// AVX2+FMA fused Q5_K dot product: identical structure to
/// `dot_q4_k_f32_avx2`, but before widening, each nibble gets a 5th
/// bit OR'd in from the block's `qh` bitplane. The per-lane "is bit
/// `u1`/`u2` set in this byte of `qh`" test uses an equality-based
/// mask (`_mm_cmpeq_epi8(masked, zero)`, inverted via
/// `_mm_andnot_si128`) rather than `_mm_cmpgt_epi8`: `u1`/`u2` sweep
/// up to 128 (`u2` reaches `0x80`), which as a *signed* i8 is
/// negative, so a signed greater-than comparison would silently
/// misclassify a set high bit as "not greater than zero" -- the
/// equality test is agnostic to that sign issue since it only asks
/// "is the masked byte zero or not." Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q5_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_K_BLOCK_BYTES, 0);
    let low_mask = _mm_set1_epi8(0x0F);
    let zero = _mm_setzero_si128();
    let sixteen = _mm_set1_epi8(16);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<Q5_K_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _oi in 0..4 {
            let (sc1, m1) = q4_k_scale_min(is, &scales);
            let (sc2, m2) = q4_k_scale_min(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            let ql = &qs[is / 2 * 32..is / 2 * 32 + 32];
            let u1_vec = _mm_set1_epi8(u1 as i8);
            let u2_vec = _mm_set1_epi8(u2 as i8);

            let mut lo_acc = _mm256_setzero_ps();
            let mut hi_acc = _mm256_setzero_ps();
            for g in 0..2 {
                let raw16 = _mm_loadu_si128(ql.as_ptr().add(g * 16) as *const __m128i);
                let qh16 = _mm_loadu_si128(qh.as_ptr().add(g * 16) as *const __m128i);

                let lo_nib = _mm_and_si128(raw16, low_mask);
                let hi_nib = _mm_and_si128(_mm_srli_epi16(raw16, 4), low_mask);

                let is_zero1 = _mm_cmpeq_epi8(_mm_and_si128(qh16, u1_vec), zero);
                let hi_bit1 = _mm_andnot_si128(is_zero1, sixteen);
                let is_zero2 = _mm_cmpeq_epi8(_mm_and_si128(qh16, u2_vec), zero);
                let hi_bit2 = _mm_andnot_si128(is_zero2, sixteen);

                let lo_full = _mm_or_si128(lo_nib, hi_bit1);
                let hi_full = _mm_or_si128(hi_nib, hi_bit2);

                for (part_idx, part) in [lo_full, _mm_srli_si128(lo_full, 8)]
                    .into_iter()
                    .enumerate()
                {
                    lo_acc = fma_affine8(part, d1, min1, x, x_base + g * 16 + part_idx * 8, lo_acc);
                }
                for (part_idx, part) in [hi_full, _mm_srli_si128(hi_full, 8)]
                    .into_iter()
                    .enumerate()
                {
                    hi_acc = fma_affine8(
                        part,
                        d2,
                        min2,
                        x,
                        x_base + 32 + g * 16 + part_idx * 8,
                        hi_acc,
                    );
                }
            }
            acc += hsum256_ps(lo_acc) + hsum256_ps(hi_acc);
            x_base += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc
}

/// AVX2+FMA fused Q6_K dot product. Each 32-element group (`q1..q4`
/// in the scalar reference) is processed 16 lanes at a time: the
/// 6-bit value is `(ql nibble) | (qh 2-bit field << 4)`. Unlike the
/// NEON kernel (which centers by `-32` in the signed-int domain
/// before converting to f32), this widens the raw *unsigned* 0..=63
/// value straight to f32 via `_mm256_cvtepu8_epi32` and subtracts
/// `32.0` as a float afterward (`_mm256_sub_ps`) -- simpler here
/// since x86 has no cheap signed-widen-with-bias trick to match
/// NEON's, and float subtraction of a small exact integer bias from
/// a small exact integer value is itself exact, so the two
/// approaches agree bit-for-bit on every representable input. The
/// `qh` 2-bit-field shift amount (0/2/4/6) must be a compile-time
/// constant at `_mm_srli_epi16`'s call site (`rustc` rejects a
/// plain runtime `i32` there with "attempt to use a non-constant
/// value in a constant" -- confirmed directly, not assumed), hence
/// `q6_k_group_avx2`'s `const QH_SHIFT` generic, monomorphized once
/// per group at its four call sites below (unlike NEON's equivalent
/// split, x86's shift-by-immediate accepts N=0 fine, so no separate
/// zero-shift function is needed here). Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn q6_k_group_avx2<const QH_SHIFT: i32, const HI_NIBBLE: bool>(
    ql: &[u8],
    ql_off: usize,
    qh: &[u8],
    sc: &[u8],
    sc_base: usize,
    d: f32,
    x: &[f32],
    x_base: usize,
    out_off: usize,
    low_mask: __m128i,
    two_bit_mask: __m128i,
    bias: __m256,
) -> f32 {
    let mut acc = 0f32;
    for sub in 0..2usize {
        let byte_off = sub * 16;
        let ql_raw = _mm_loadu_si128(ql.as_ptr().add(ql_off + byte_off) as *const __m128i);
        let qh_raw = _mm_loadu_si128(qh.as_ptr().add(byte_off) as *const __m128i);

        let nib = if HI_NIBBLE {
            _mm_and_si128(_mm_srli_epi16(ql_raw, 4), low_mask)
        } else {
            _mm_and_si128(ql_raw, low_mask)
        };
        let qh_field = _mm_and_si128(_mm_srli_epi16(qh_raw, QH_SHIFT), two_bit_mask);
        let raw6 = _mm_or_si128(nib, _mm_slli_epi16(qh_field, 4));

        let scale = d * (sc[sc_base + sub] as i8) as f32;
        let elem_base = x_base + out_off + sub * 16;
        for (part_idx, part) in [raw6, _mm_srli_si128(raw6, 8)].into_iter().enumerate() {
            let i32x8 = _mm256_cvtepu8_epi32(part);
            let f32x8 = _mm256_sub_ps(_mm256_cvtepi32_ps(i32x8), bias);
            let xv = _mm256_loadu_ps(x.as_ptr().add(elem_base + part_idx * 8));
            let weighted = _mm256_mul_ps(f32x8, _mm256_set1_ps(scale));
            acc += hsum256_ps(_mm256_mul_ps(weighted, xv));
        }
    }
    acc
}

/// AVX2+FMA fused Q6_K dot product: dispatches each of the four
/// 32-element groups per half-block (`q1..q4` in the scalar
/// reference) to `q6_k_group_avx2`, monomorphized once per group's
/// (compile-time-constant) `qh` shift amount and nibble half.
/// Safety: same contract as `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q6_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q6_K_BLOCK_BYTES, 0);
    debug_assert_eq!(
        row_bytes.len() / Q6_K_BLOCK_BYTES * Q6_K_BLOCK_ELEMS,
        x.len()
    );
    let low_mask = _mm_set1_epi8(0x0F);
    let two_bit_mask = _mm_set1_epi8(0x03);
    let bias = _mm256_set1_ps(32.0);

    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<Q6_K_BLOCK_BYTES>().0 {
        let ql_full = &block[0..128];
        let qh_full = &block[128..192];
        let sc_full = &block[192..208];
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();

        for half in 0..2 {
            let ql = &ql_full[half * 64..half * 64 + 64];
            let qh = &qh_full[half * 32..half * 32 + 32];
            let sc = &sc_full[half * 8..half * 8 + 8];
            let half_base = x_base + half * 128;

            acc += q6_k_group_avx2::<0, false>(
                ql,
                0,
                qh,
                sc,
                0,
                d,
                x,
                half_base,
                0,
                low_mask,
                two_bit_mask,
                bias,
            );
            acc += q6_k_group_avx2::<2, false>(
                ql,
                32,
                qh,
                sc,
                2,
                d,
                x,
                half_base,
                32,
                low_mask,
                two_bit_mask,
                bias,
            );
            acc += q6_k_group_avx2::<4, true>(
                ql,
                0,
                qh,
                sc,
                4,
                d,
                x,
                half_base,
                64,
                low_mask,
                two_bit_mask,
                bias,
            );
            acc += q6_k_group_avx2::<6, true>(
                ql,
                32,
                qh,
                sc,
                6,
                d,
                x,
                half_base,
                96,
                low_mask,
                two_bit_mask,
                bias,
            );
        }
        x_base += Q6_K_BLOCK_ELEMS;
    }
    acc
}
