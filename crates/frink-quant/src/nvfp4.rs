//! ggml's `NVFP4` (tag 40): a block of 64 weights in 36 bytes,
//! `{ u8 d[4]; u8 qs[32] }` (`ggml-common.h`). Each `d` is the UE4M3
//! scale of sixteen weights, and each weight a nibble of E2M1, the code
//! `MXFP4` has too. A run of sixteen is the low nibbles of its eight
//! bytes, then their high ones.
//!
//! The file holds one more factor, `<tensor>.scale`, that ggml multiplies
//! into the product and not into the weights. It is not in the block, so
//! it is not here: `frink_core::WeightMatrix::Scaled` carries it.
//!
//! The dot is against Q8_0, and ggml adds the four exact integer sums of
//! a block up in f32 in a different order per ISA. Each order is a
//! portable function here, held to libggml's answers on every host, and
//! the SIMD arms are held to those.

use crate::{Q8Activations, QuantError};

pub const NVFP4_BLOCK_BYTES: usize = 36;
pub const NVFP4_BLOCK_ELEMS: usize = 64;

type Block = [u8; NVFP4_BLOCK_BYTES];

/// `kvalues_mxfp4`: E2M1 times two, so that the codes are integers.
const CODES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `ggml_ue4m3_to_fp32`: four exponent bits (bias 7) and three of
/// mantissa, halved because [`CODES`] is doubled. The top bit is ignored
/// and `0x7F`, NaN in E4M3, is zero, as ggml decodes them.
pub const fn ue4m3_half(x: u8) -> f32 {
    if x == 0x7F {
        return 0.0;
    }
    let (exp, man) = ((x >> 3) & 0xF, (x & 7) as u32);
    if exp == 0 {
        return man as f32 / 1024.0; // 2^-9, halved
    }
    f32::from_bits(((exp as u32 + 119) << 23) | (man << 20))
}

/// `ggml_fp32_to_ue4m3`, its rounding included.
fn fp32_to_ue4m3(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    let bits = x.min(448.0).to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 120;
    if exp <= 0 {
        return ((x * 512.0 + 0.5) as i32).min(7) as u8;
    }
    if exp >= 15 {
        return 0x7E;
    }
    // A mantissa that rounds past 7 carries into the exponent.
    let code = ((exp as u32) << 3) + ((bits >> 20) & 7) + ((bits >> 19) & 1);
    if code >= 15 << 3 {
        return 0x7E;
    }
    code as u8
}

const D: [f32; 256] = {
    let mut t = [0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = ue4m3_half(i as u8);
        i += 1;
    }
    t
};

fn blocks(row: &[u8]) -> Result<&[Block], QuantError> {
    let (blocks, rest) = row.as_chunks::<NVFP4_BLOCK_BYTES>();
    if !rest.is_empty() {
        return Err(QuantError::Misaligned(row.len(), NVFP4_BLOCK_BYTES));
    }
    Ok(blocks)
}

/// Sixteen codes of run `s`, in element order.
fn run_codes(block: &Block, s: usize) -> [i8; 16] {
    let qs = &block[4 + 8 * s..][..8];
    std::array::from_fn(|j| CODES[usize::from((qs[j % 8] >> (4 * (j / 8))) & 0xF)])
}

/// `dequantize_row_nvfp4`, any number of blocks.
pub fn dequant_nvfp4(row: &[u8]) -> Result<Vec<f32>, QuantError> {
    let blocks = blocks(row)?;
    let mut out = Vec::with_capacity(blocks.len() * NVFP4_BLOCK_ELEMS);
    for block in blocks {
        for s in 0..4 {
            let d = D[usize::from(block[s])];
            out.extend(run_codes(block, s).map(|q| f32::from(q) * d));
        }
    }
    Ok(out)
}

/// `sum_i w_i * x_i` over one row against f32 activations.
pub fn dot_nvfp4_f32(row: &[u8], x: &[f32]) -> f32 {
    crate::assert_covers(row, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, x);
    let mut acc = 0f32;
    let runs = blocks(row)
        .expect("whole blocks")
        .iter()
        .flat_map(|b| (0..4).map(move |s| (b, s)));
    for ((block, s), xs) in runs.zip(x.as_chunks::<16>().0) {
        let codes = run_codes(block, s);
        let sum: f32 = codes.iter().zip(xs).map(|(&q, &v)| f32::from(q) * v).sum();
        acc += D[usize::from(block[s])] * sum;
    }
    acc
}

/// `quantize_row_nvfp4_ref`, for the tests and for anyone writing a
/// fixture; frink does not quantize models to this format.
pub fn quantize_nvfp4(x: &[f32]) -> Vec<u8> {
    let (blocks, rest) = x.as_chunks::<NVFP4_BLOCK_ELEMS>();
    assert!(rest.is_empty(), "whole blocks");
    let mut out = Vec::with_capacity(blocks.len() * NVFP4_BLOCK_BYTES);
    for xs in blocks {
        let mut block = [0u8; NVFP4_BLOCK_BYTES];
        for (s, xs) in xs.as_chunks::<16>().0.iter().enumerate() {
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            block[s] = fp32_to_ue4m3(amax / 6.0);
            let d = D[usize::from(block[s])];
            for (j, &v) in xs.iter().enumerate() {
                let far = |c: usize| (v - d * f32::from(CODES[c])).abs();
                let best = (0..16).fold(0, |b, c| if far(c) < far(b) { c } else { b });
                block[4 + 8 * s + j % 8] |= (best as u8) << (4 * (j / 8));
            }
        }
        out.extend(block);
    }
    out
}

/// Calls `f` with each run's scale `d * dy` and its four sums of four
/// products.
fn for_runs(row: &[u8], act: &Q8Activations, mut f: impl FnMut(usize, f32, [i32; 4])) {
    let blocks = blocks(row).expect("whole blocks");
    act.assert_covers(blocks.len() * 2);
    for (b, block) in blocks.iter().enumerate() {
        for s in 0..4 {
            let y = &act.q[64 * b + 16 * s..][..16];
            let w = run_codes(block, s);
            let lanes = std::array::from_fn(|l| {
                (4 * l..4 * l + 4)
                    .map(|e| i32::from(w[e]) * i32::from(y[e]))
                    .sum()
            });
            f(s, D[usize::from(block[s])] * act.d[2 * b + s / 2], lanes);
        }
    }
}

/// `ggml_vec_dot_nvfp4_q8_0_generic`: one run after another.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn generic_order(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = 0f32;
    for_runs(row, act, |_, d, l| acc += d * l.iter().sum::<i32>() as f32);
    acc
}

/// ggml's NEON body: a run's whole sum fused into the lane of its place
/// in the block.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
fn neon_order(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = [0f32; 4];
    for_runs(row, act, |s, d, l| {
        acc[s] = (l.iter().sum::<i32>() as f32).mul_add(d, acc[s]);
    });
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// ggml's AVX2 body: a run's four sums fused into the low or the high
/// half of one accumulator.
#[cfg_attr(not(test), allow(dead_code))]
fn avx2_order(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = [0f32; 8];
    for_runs(row, act, |s, d, l| {
        for (a, v) in acc[4 * (s % 2)..].iter_mut().zip(l) {
            *a = d.mul_add(v as f32, *a);
        }
    });
    crate::ggml_x86_q8_0::hsum8(acc)
}

/// One row x Q8_0 activations, `ggml_vec_dot_nvfp4_q8_0` as this host's
/// ggml adds it. ggml interleaves no `NVFP4` weight, so this is every
/// product's order.
pub fn dot_nvfp4_q8(row: &[u8], act: &Q8Activations) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: `dotprod` was just detected; lengths are asserted.
            return unsafe { aarch64::dot(row, act) };
        }
        neon_order(row, act)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: both features were just detected; lengths are
            // asserted.
            return unsafe { x86::dot(row, act) };
        }
        generic_order(row, act)
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::*;
    use crate::repack::sdot;

    /// [`neon_order`].
    ///
    /// # Safety
    /// The host has `dotprod`. Lengths are asserted.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot(row: &[u8], act: &Q8Activations) -> f32 {
        let blocks = blocks(row).expect("whole blocks");
        act.assert_covers(blocks.len() * 2);
        let table = vld1q_s8(CODES.as_ptr());
        let mut acc = vdupq_n_f32(0.0);
        for (b, block) in blocks.iter().enumerate() {
            // Two runs at a time: their low nibbles, then their high
            // ones, against the activations put in the same order.
            let pair = |k: usize| {
                let qs = vld1q_u8(block.as_ptr().add(4 + 16 * k));
                let lo = vqtbl1q_s8(table, vandq_u8(qs, vdupq_n_u8(15)));
                let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(qs));
                let y = act.q.as_ptr().add(64 * b + 32 * k);
                let (y0, y1) = (vld1q_s8(y), vld1q_s8(y.add(16)));
                let y_lo = vcombine_s8(vget_low_s8(y0), vget_low_s8(y1));
                let y_hi = vcombine_s8(vget_high_s8(y0), vget_high_s8(y1));
                sdot(sdot(vdupq_n_s32(0), lo, y_lo), hi, y_hi)
            };
            let sums = vpaddq_s32(pair(0), pair(1));
            let d: [f32; 4] =
                std::array::from_fn(|s| D[usize::from(block[s])] * act.d[2 * b + s / 2]);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vld1q_f32(d.as_ptr()));
        }
        vaddvq_f32(acc)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;
    use crate::kquant_vec_dot::x86::hsum_float_8;

    /// [`avx2_order`]. `maddubs` wants an unsigned left operand, so the
    /// weight's sign moves onto the activation; `|w| <= 12`, so a pair
    /// stays inside `i16`.
    ///
    /// # Safety
    /// The host has AVX2 and FMA. Lengths are asserted.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot(row: &[u8], act: &Q8Activations) -> f32 {
        let blocks = blocks(row).expect("whole blocks");
        act.assert_covers(blocks.len() * 2);
        let table = _mm_loadu_si128(CODES.as_ptr() as *const __m128i);
        let low = _mm_set1_epi8(15);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        for (b, block) in blocks.iter().enumerate() {
            for k in 0..2 {
                let qs = _mm_loadu_si128(block.as_ptr().add(4 + 16 * k) as *const __m128i);
                let lo = _mm_shuffle_epi8(table, _mm_and_si128(qs, low));
                let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(qs), low));
                let w = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
                let y = _mm256_loadu_si256(act.q.as_ptr().add(64 * b + 32 * k) as *const __m256i);
                let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(y, w));
                let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                let d = |s: usize| _mm_set1_ps(D[usize::from(block[s])] * act.d[2 * b + k]);
                acc = _mm256_fmadd_ps(_mm256_set_m128(d(2 * k + 1), d(2 * k)), p, acc);
            }
        }
        hsum_float_8(acc)
    }
}

#[cfg(test)]
mod tests;
