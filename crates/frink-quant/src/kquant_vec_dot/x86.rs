//! ggml's AVX2 `vec_dot` bodies for Q4_K, Q5_K and Q6_K
//! (`arch/x86/quants.c`), each held bit for bit to `avx2_order`, their
//! scalar twin. Q2_K and Q3_K are in [`crate::q2_q3_k_q8`].
//!
//! The codes go into `maddubs` unsigned. The largest pair sum is Q6_K's
//! `2 * 63 * 127 = 16002`, inside `i16`, and each is widened by `madd`
//! before it is added to anything.

use std::arch::x86_64::*;

use super::{f16_at, QK};
use crate::{q4_k_scale_min, Q8KActivations, Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES};

/// `hsum_float_8` (`arch/x86/quants.c`): high half plus low half, then
/// `movehl`, then `movehdup`. [`crate::ggml_x86_q8_0::hsum8`] is the twin.
///
/// # Safety
/// The host has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn hsum_float_8(x: __m256) -> f32 {
    let r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    let r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)))
}

/// Checks what every body below reads: whole super-blocks, and an
/// activation block for each.
#[inline]
fn check(row: &[u8], bytes: usize, act: &Q8KActivations) {
    assert_eq!(row.len() % bytes, 0);
    let nb = row.len() / bytes;
    assert_eq!(nb, act.n_blocks());
    assert!(act.q.len() >= nb * QK && act.bsums.len() >= nb * 16);
}

/// The 6-bit scales of a Q4_K or Q5_K super-block, and the four `i32`
/// lanes of `min * bsum` ggml's `madd(mins, hadd(bsums))` leaves: lane
/// `l` is sub-blocks `2l` and `2l + 1`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scales_and_min_lanes(block: &[u8], bsums: *const i16) -> ([i16; 8], __m128i) {
    let packed = block[4..16].try_into().unwrap();
    let mut scales = [0i16; 8];
    let mut mins = [0i16; 8];
    for j in 0..8 {
        let (s, m) = q4_k_scale_min(j, packed);
        (scales[j], mins[j]) = (s as i16, m as i16);
    }
    let sums = _mm_hadd_epi16(
        _mm_loadu_si128(bsums as *const __m128i),
        _mm_loadu_si128(bsums.add(8) as *const __m128i),
    );
    let mins = _mm_loadu_si128(mins.as_ptr() as *const __m128i);
    (scales, _mm_madd_epi16(mins, sums))
}

/// `sumi + madd(scale, maddubs(codes, q8))`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled(sumi: __m256i, codes: __m256i, q8: *const i8, scale: __m256i) -> __m256i {
    let y = _mm256_loadu_si256(q8 as *const __m256i);
    _mm256_add_epi32(
        sumi,
        _mm256_madd_epi16(scale, _mm256_maddubs_epi16(codes, y)),
    )
}

/// `ggml_vec_dot_q4_K_q8_K`, AVX2.
///
/// # Safety
/// The host has AVX2 and FMA. Lengths are asserted.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q4_k(row: &[u8], act: &Q8KActivations) -> f32 {
    check(row, Q4_K_BLOCK_BYTES, act);
    let m4 = _mm256_set1_epi8(0xF);
    let mut acc = _mm256_setzero_ps();
    let mut acc_m = _mm_setzero_ps();
    for (b, block) in row.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
        let (d, dmin) = (act.d[b] * f16_at(block, 0), -act.d[b] * f16_at(block, 2));
        // SAFETY: `check` holds 256 codes and 16 sums for block `b`; the
        // block has 128 code bytes from byte 16.
        let q8 = act.q.as_ptr().add(b * QK);
        let (scales, mins) = scales_and_min_lanes(block, act.bsums.as_ptr().add(b * 16));
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(mins), acc_m);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let bits = _mm256_loadu_si256(block.as_ptr().add(16 + 32 * j) as *const __m256i);
            let lo = _mm256_and_si256(bits, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            sumi = add_scaled(sumi, lo, q8.add(64 * j), _mm256_set1_epi16(scales[2 * j]));
            let sc = _mm256_set1_epi16(scales[2 * j + 1]);
            sumi = add_scaled(sumi, hi, q8.add(64 * j + 32), sc);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    let acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    let acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    hsum_float_8(acc) + _mm_cvtss_f32(acc_m)
}

/// `ggml_vec_dot_q5_K_q8_K`, AVX2.
///
/// # Safety
/// The host has AVX2 and FMA. Lengths are asserted.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q5_k(row: &[u8], act: &Q8KActivations) -> f32 {
    check(row, Q5_K_BLOCK_BYTES, act);
    let m4 = _mm256_set1_epi8(0xF);
    let m1 = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_ps();
    let mut summs = 0f32;
    for (b, block) in row.as_chunks::<Q5_K_BLOCK_BYTES>().0.iter().enumerate() {
        let (d, dmin) = (act.d[b] * f16_at(block, 0), -act.d[b] * f16_at(block, 2));
        // SAFETY: as in `dot_q4_k`; here 32 fifth-bit bytes from byte 16
        // and 128 code bytes from byte 48.
        let q8 = act.q.as_ptr().add(b * QK);
        let (scales, mins) = scales_and_min_lanes(block, act.bsums.as_ptr().add(b * 16));
        let zero = _mm_setzero_si128();
        let sum = _mm_hadd_epi32(_mm_hadd_epi32(mins, zero), zero);
        summs = dmin.mul_add(_mm_cvtsi128_si32(sum) as f32, summs);
        let mut hbits = _mm256_loadu_si256(block.as_ptr().add(16) as *const __m256i);
        let mut sumi = _mm256_setzero_si256();
        for j in 0..4 {
            let bits = _mm256_loadu_si256(block.as_ptr().add(48 + 32 * j) as *const __m256i);
            let nibbles = [
                _mm256_and_si256(bits, m4),
                _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4),
            ];
            for (i, &low) in nibbles.iter().enumerate() {
                let fifth = _mm256_slli_epi16(_mm256_and_si256(hbits, m1), 4);
                hbits = _mm256_srli_epi16(hbits, 1);
                let sc = _mm256_set1_epi16(scales[2 * j + i]);
                let codes = _mm256_or_si256(low, fifth);
                sumi = add_scaled(sumi, codes, q8.add(64 * j + 32 * i), sc);
            }
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_float_8(acc) + summs
}

/// `ggml_vec_dot_q6_K_q8_K`, AVX2. The codes stay `0..=63`, and the 32
/// they are over comes off the `i32` lanes as `32 * scale * bsum`.
///
/// # Safety
/// The host has AVX2 and FMA. Lengths are asserted.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_q6_k(row: &[u8], act: &Q8KActivations) -> f32 {
    check(row, Q6_K_BLOCK_BYTES, act);
    let m4 = _mm256_set1_epi8(0xF);
    let m2 = _mm256_set1_epi8(3);
    let mut acc = _mm256_setzero_ps();
    for (b, block) in row.as_chunks::<Q6_K_BLOCK_BYTES>().0.iter().enumerate() {
        let d = act.d[b] * f16_at(block, 208);
        // SAFETY: as in `dot_q4_k`; here 128 nibble bytes, 64 top-bit
        // bytes and 16 signed scales.
        let x = block.as_ptr();
        let q8 = act.q.as_ptr().add(b * QK);
        let bsums = _mm256_loadu_si256(act.bsums.as_ptr().add(b * 16) as *const __m256i);
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(x.add(192) as *const __m128i));
        let bias = _mm256_slli_epi32(_mm256_madd_epi16(bsums, scales), 5);
        let mut sumi = _mm256_setzero_si256();
        for half in 0..2 {
            let lo = _mm256_loadu_si256(x.add(64 * half) as *const __m256i);
            let hi = _mm256_loadu_si256(x.add(64 * half + 32) as *const __m256i);
            let mut top = _mm256_loadu_si256(x.add(128 + 32 * half) as *const __m256i);
            let nibbles = [lo, hi, _mm256_srli_epi16(lo, 4), _mm256_srli_epi16(hi, 4)];
            for (i, &low) in nibbles.iter().enumerate() {
                let codes = _mm256_or_si256(
                    _mm256_and_si256(low, m4),
                    _mm256_slli_epi16(_mm256_and_si256(top, m2), 4),
                );
                top = _mm256_srli_epi16(top, 2);
                let at = 8 * half + 2 * i;
                let sc = |j: usize| _mm_set1_epi16(*x.add(192 + j) as i8 as i16);
                let sc = _mm256_set_m128i(sc(at + 1), sc(at));
                sumi = add_scaled(sumi, codes, q8.add(128 * half + 32 * i), sc);
            }
        }
        sumi = _mm256_sub_epi32(sumi, bias);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_float_8(acc)
}
