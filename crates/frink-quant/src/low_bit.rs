//! ggml's one- and two-bit linear formats: `Q1_0` (tag 41), `Q2_0`
//! (tag 42) and `TQ2_0` (tag 35). A block is one f16 scale and packed
//! codes, a value `code * d`:
//!
//! | kind | block (`ggml-common.h`) | weights | codes |
//! |---|---|---|---|
//! | `Q1_0` | `{ half d; u8 qs[16] }` | 128 | a bit: -1, 1 |
//! | `Q2_0` | `{ half d; u8 qs[16] }` | 64 | two bits: -1, 0, 1, 2 |
//! | `TQ2_0` | `{ u8 qs[64]; half d }` | 256 | two bits: -1, 0, 1 (2 is never written) |
//!
//! `TQ2_0`'s dot is against Q8_K and lives in [`crate::iq_q8k`]. The
//! other two are dotted with Q8_0, and ggml adds the exact integer sums
//! up in f32 in a different order per ISA. Each order is a portable
//! function here, held to libggml's answers on every host, and the SIMD
//! arms are held to those.

use half::f16;

#[cfg(target_arch = "aarch64")]
use crate::Q8_0_BLOCK_ELEMS;
use crate::{Q8Activations, QuantError};

/// A format whose block is small integers times one f16 scale.
pub trait CodeLayout: Copy {
    fn block_bytes(self) -> usize;
    /// At most 256.
    fn block_elems(self) -> usize;
    /// One block's codes, in element order, to `out[..block_elems]`.
    fn unpack(self, block: &[u8], out: &mut [i8]);
    /// Byte offset of the f16 scale.
    fn scale_at(self) -> usize;
    fn scale(self, block: &[u8]) -> f32 {
        let at = self.scale_at();
        f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
    }
}

/// Dequantizes a whole row (any number of blocks) to f32.
pub fn dequant_codes(row: &[u8], layout: impl CodeLayout) -> Result<Vec<f32>, QuantError> {
    let (bytes, elems) = (layout.block_bytes(), layout.block_elems());
    if !row.len().is_multiple_of(bytes) {
        return Err(QuantError::Misaligned(row.len(), bytes));
    }
    let mut out = Vec::with_capacity(row.len() / bytes * elems);
    let mut codes = [0i8; 256];
    for block in row.chunks_exact(bytes) {
        let d = layout.scale(block);
        layout.unpack(block, &mut codes);
        out.extend(codes[..elems].iter().map(|&q| f32::from(q) * d));
    }
    Ok(out)
}

/// `sum_i w_i * x_i` over one row against f32 activations.
pub fn dot_codes_f32(row: &[u8], layout: impl CodeLayout, x: &[f32]) -> f32 {
    let (bytes, elems) = (layout.block_bytes(), layout.block_elems());
    assert_eq!(row.len() / bytes * elems, x.len());
    let mut codes = [0i8; 256];
    let mut acc = 0f32;
    for (block, xs) in row.chunks_exact(bytes).zip(x.chunks_exact(elems)) {
        layout.unpack(block, &mut codes);
        let sum: f32 = codes.iter().zip(xs).map(|(&q, &v)| f32::from(q) * v).sum();
        acc += layout.scale(block) * sum;
    }
    acc
}

/// One row against Q8_0 activations in the order of ggml's generic C
/// (`ggml_vec_dot_{q1_0,q2_0,ptq1_0}_q8_0_generic`): each run of 32
/// times its activation scale, summed, times the block's scale.
pub fn dot_codes_q8(row: &[u8], layout: impl CodeLayout, act: &Q8Activations) -> f32 {
    let mut acc = 0f32;
    for_runs(row, layout, act, |d, runs| {
        let block = runs.iter().fold(0f32, |sum, &(lanes, dy)| {
            sum + lanes.iter().sum::<i32>() as f32 * dy
        });
        acc += d * block;
    });
    acc
}

/// Eight sums of four products and the activation scale, for one run of
/// 32 weights.
type Run = ([i32; 8], f32);

/// Calls `f` with each block's scale and its runs.
fn for_runs(
    row: &[u8],
    layout: impl CodeLayout,
    act: &Q8Activations,
    mut f: impl FnMut(f32, &[Run]),
) {
    let (bytes, runs) = (layout.block_bytes(), layout.block_elems() / 32);
    assert_eq!(row.len() % bytes, 0, "whole blocks");
    act.assert_covers(row.len() / bytes * runs);
    let mut codes = [0i8; 256];
    let mut out = [([0i32; 8], 0f32); 8];
    for (b, block) in row.chunks_exact(bytes).enumerate() {
        layout.unpack(block, &mut codes);
        for (k, run) in out[..runs].iter_mut().enumerate() {
            let y = &act.q[(b * runs + k) * 32..][..32];
            let lanes = crate::ggml_x86_q8_0::block_lanes(&codes[32 * k..][..32], |e| y[e]);
            *run = (lanes, act.d[b * runs + k]);
        }
        f(layout.scale(block), &out[..runs]);
    }
}

/// The three formats of this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowBit {
    Q1_0,
    Q2_0,
    Tq2_0,
}

pub const Q1_0_BLOCK_BYTES: usize = 18;
pub const Q1_0_BLOCK_ELEMS: usize = 128;
pub const Q2_0_BLOCK_BYTES: usize = 18;
pub const Q2_0_BLOCK_ELEMS: usize = 64;
pub const TQ2_0_BLOCK_BYTES: usize = 66;
pub const TQ2_0_BLOCK_ELEMS: usize = 256;

impl CodeLayout for LowBit {
    fn block_bytes(self) -> usize {
        match self {
            LowBit::Q1_0 => Q1_0_BLOCK_BYTES,
            LowBit::Q2_0 => Q2_0_BLOCK_BYTES,
            LowBit::Tq2_0 => TQ2_0_BLOCK_BYTES,
        }
    }

    fn block_elems(self) -> usize {
        match self {
            LowBit::Q1_0 => Q1_0_BLOCK_ELEMS,
            LowBit::Q2_0 => Q2_0_BLOCK_ELEMS,
            LowBit::Tq2_0 => TQ2_0_BLOCK_ELEMS,
        }
    }

    fn scale_at(self) -> usize {
        match self {
            LowBit::Q1_0 | LowBit::Q2_0 => 0,
            LowBit::Tq2_0 => 64,
        }
    }

    #[inline]
    fn unpack(self, block: &[u8], out: &mut [i8]) {
        match self {
            LowBit::Q1_0 => {
                for (o, &b) in out.as_chunks_mut::<8>().0.iter_mut().zip(&block[2..18]) {
                    *o = std::array::from_fn(|j| ((b >> j) & 1) as i8 * 2 - 1);
                }
            }
            LowBit::Q2_0 => {
                for (o, &b) in out.as_chunks_mut::<4>().0.iter_mut().zip(&block[2..18]) {
                    *o = std::array::from_fn(|j| ((b >> (2 * j)) & 3) as i8 - 1);
                }
            }
            // Two halves of 32 bytes; bit pair `l` of a half's bytes is
            // its elements 32l..32l + 32.
            LowBit::Tq2_0 => {
                for (g, o) in out[..256].as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let (half, l) = (&block[32 * (g / 4)..][..32], g % 4);
                    for (o, &b) in o.iter_mut().zip(half) {
                        *o = ((b >> (2 * l)) & 3) as i8 - 1;
                    }
                }
            }
        }
    }
}

/// `quantize_row_{q1_0,q2_0,tq2_0}_ref`, for the tests and for anyone
/// writing a fixture; frink does not quantize models to these formats.
pub fn quantize_low_bit(x: &[f32], layout: LowBit) -> Vec<u8> {
    let elems = layout.block_elems();
    assert!(x.len().is_multiple_of(elems), "whole blocks");
    let mut out = Vec::with_capacity(x.len() / elems * layout.block_bytes());
    for xs in x.chunks_exact(elems) {
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax > 0.0 { 1.0 / amax } else { 0.0 };
        let code = |v: f32| ((v * id).round() as i32 + 1).clamp(0, 3) as u8;
        let mut block = vec![0u8; layout.block_bytes()];
        let mut d = amax;
        match layout {
            LowBit::Q1_0 => {
                d = xs.iter().fold(0f32, |s, v| s + v.abs()) / elems as f32;
                for (j, &v) in xs.iter().enumerate() {
                    block[2 + j / 8] |= u8::from(v >= 0.0) << (j % 8);
                }
            }
            LowBit::Q2_0 => {
                for (j, &v) in xs.iter().enumerate() {
                    block[2 + j / 4] |= code(v) << (2 * (j % 4));
                }
            }
            LowBit::Tq2_0 => {
                for (j, &v) in xs.iter().enumerate() {
                    block[32 * (j / 128) + j % 32] |= code(v) << (2 * (j % 128 / 32));
                }
            }
        }
        let at = layout.scale_at();
        block[at..at + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend(block);
    }
    out
}

/// A run's sums as the four lanes of ggml's NEON and SSSE3 bodies: four
/// products of each half of the run.
fn four_lanes(l: [i32; 8]) -> [f32; 4] {
    std::array::from_fn(|j| (l[j] + l[j + 4]) as f32)
}

/// ggml's NEON `ggml_vec_dot_{q1_0,q2_0}_q8_0`: every run fused into one
/// four-lane accumulator.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
fn neon_order(row: &[u8], layout: LowBit, act: &Q8Activations) -> f32 {
    let mut acc = [0f32; 4];
    for_runs(row, layout, act, |d, runs| {
        for &(lanes, dy) in runs {
            for (a, v) in acc.iter_mut().zip(four_lanes(lanes)) {
                *a = v.mul_add(d * dy, *a);
            }
        }
    });
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// A cell of the `Q1_0` weight ggml interleaves on ARM
/// (`ggml_ge{mv,mm}_q1_0_{4x4,4x8}_q8_0`): whole integer sums fused into
/// the block's own accumulator, and that into the row's.
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
fn repacked_order(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = 0f32;
    for_runs(row, LowBit::Q1_0, act, |d, runs| {
        let block = runs.iter().fold(0f32, |sum, &(lanes, dy)| {
            (lanes.iter().sum::<i32>() as f32).mul_add(dy, sum)
        });
        acc = block.mul_add(d, acc);
    });
    acc
}

/// ggml's AVX2 bodies as scalar arithmetic. `Q1_0` closes a block in an
/// accumulator of its own; `Q2_0` puts its blocks into two accumulators
/// in turn.
#[cfg_attr(not(test), allow(dead_code))]
fn avx2_order(row: &[u8], layout: LowBit, act: &Q8Activations) -> f32 {
    use crate::ggml_x86_q8_0::{fuse_block, hsum8};
    let mut acc = [[0f32; 8]; 2];
    let mut b = 0;
    for_runs(row, layout, act, |d, runs| {
        if layout == LowBit::Q1_0 {
            let mut block = [0f32; 8];
            for &(lanes, dy) in runs {
                fuse_block(&mut block, dy, lanes);
            }
            for (a, v) in acc[0].iter_mut().zip(block) {
                *a = d.mul_add(v, *a);
            }
        } else {
            for &(lanes, dy) in runs {
                fuse_block(&mut acc[b % 2], d * dy, lanes);
            }
        }
        b += 1;
    });
    hsum8(std::array::from_fn(|l| acc[0][l] + acc[1][l]))
}

/// ggml's SSSE3 `ggml_vec_dot_q1_0_q8_0`, what an x86 build without AVX
/// runs: an unfused accumulator for each of a block's four runs.
#[cfg_attr(not(any(target_arch = "x86_64", test)), allow(dead_code))]
fn q1_0_ssse3_order(row: &[u8], act: &Q8Activations) -> f32 {
    let mut acc = [[0f32; 4]; 4];
    for_runs(row, LowBit::Q1_0, act, |d, runs| {
        for (a, &(lanes, dy)) in acc.iter_mut().zip(runs) {
            for (a, v) in a.iter_mut().zip(four_lanes(lanes)) {
                *a += (d * dy) * v;
            }
        }
    });
    let [a, b, c, d] = acc.map(|v| (v[0] + v[1]) + (v[2] + v[3]));
    (a + b) + (c + d)
}

/// `Q1_0` row x Q8_0 activations, `ggml_vec_dot_q1_0_q8_0` as this
/// host's ggml adds it.
pub fn dot_q1_0_q8(row: &[u8], act: &Q8Activations) -> f32 {
    dot::<Q1_0>(row, act)
}

/// `Q2_0` row x Q8_0 activations, `ggml_vec_dot_q2_0_q8_0` as this
/// host's ggml adds it.
pub fn dot_q2_0_q8(row: &[u8], act: &Q8Activations) -> f32 {
    dot::<Q2_0>(row, act)
}

/// Whether ggml interleaves a `rows`-row `Q1_0` weight
/// (`ggml_repack_get_optimal_repack_type`): four rows at a time with
/// NEON dotprod, and nowhere else at the pin.
pub fn q1_0_repacked(rows: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        rows.is_multiple_of(4) && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = rows;
        false
    }
}

/// A `Q1_0` row of a weight ggml interleaves ([`q1_0_repacked`]).
pub fn dot_q1_0_q8_repacked(row: &[u8], act: &Q8Activations) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: `dotprod` was just detected; lengths are asserted.
            return unsafe { aarch64::dot_q1_0_repacked(row, act) };
        }
    }
    repacked_order(row, act)
}

/// A format dotted with Q8_0, and its SIMD decoders of one run of 32.
trait RunCodes {
    const LAYOUT: LowBit;

    /// # Safety
    /// `block` points at a whole block and run `k` is inside it.
    #[cfg(target_arch = "aarch64")]
    unsafe fn neon(
        block: *const u8,
        k: usize,
    ) -> (std::arch::aarch64::int8x16_t, std::arch::aarch64::int8x16_t);

    /// # Safety
    /// The host has AVX2; otherwise as `neon`.
    #[cfg(target_arch = "x86_64")]
    unsafe fn avx2(block: *const u8, k: usize) -> std::arch::x86_64::__m256i;
}

struct Q1_0;
struct Q2_0;

fn dot<B: RunCodes>(row: &[u8], act: &Q8Activations) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: `dotprod` was just detected; lengths are asserted.
            return unsafe { aarch64::dot::<B>(row, act) };
        }
        neon_order(row, B::LAYOUT, act)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: both features were just detected; lengths are
            // asserted.
            return unsafe { x86::dot::<B>(row, act) };
        }
        if B::LAYOUT == LowBit::Q1_0 {
            return q1_0_ssse3_order(row, act);
        }
        dot_codes_q8(row, B::LAYOUT, act)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        dot_codes_q8(row, B::LAYOUT, act)
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use std::arch::aarch64::*;

    use super::*;
    use crate::repack::sdot;

    impl RunCodes for Q1_0 {
        const LAYOUT: LowBit = LowBit::Q1_0;
        #[inline(always)]
        unsafe fn neon(block: *const u8, k: usize) -> (int8x16_t, int8x16_t) {
            const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            let bit = vld1q_u8(BIT.as_ptr());
            let bits = block.add(2 + 4 * k);
            let signs = |at: usize| {
                let b = vcombine_u8(vdup_n_u8(*bits.add(at)), vdup_n_u8(*bits.add(at + 1)));
                // All ones where set: `(0xFF & 2) - 1`, else `0 - 1`.
                let two = vandq_u8(vtstq_u8(b, bit), vdupq_n_u8(2));
                vsubq_s8(vreinterpretq_s8_u8(two), vdupq_n_s8(1))
            };
            (signs(0), signs(2))
        }
    }

    impl RunCodes for Q2_0 {
        const LAYOUT: LowBit = LowBit::Q2_0;
        #[inline(always)]
        unsafe fn neon(block: *const u8, k: usize) -> (int8x16_t, int8x16_t) {
            const BYTE: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
            const SHIFT: [i8; 16] = [0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6];
            let (byte, shift) = (vld1q_u8(BYTE.as_ptr()), vld1q_s8(SHIFT.as_ptr()));
            let raw = vld1_u8(block.add(2 + 8 * k));
            let raw = vcombine_u8(raw, raw);
            let codes = |idx: uint8x16_t| {
                let q = vandq_u8(vshlq_u8(vqtbl1q_u8(raw, idx), shift), vdupq_n_u8(3));
                vsubq_s8(vreinterpretq_s8_u8(q), vdupq_n_s8(1))
            };
            (codes(byte), codes(vaddq_u8(byte, vdupq_n_u8(4))))
        }
    }

    /// Run `k` of the block at `block` against 32 activations.
    ///
    /// # Safety
    /// The host has `dotprod`, `block` is a whole block that has run `k`,
    /// and `y` points at 32 activations.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn run<B: RunCodes>(block: *const u8, k: usize, y: *const i8) -> int32x4_t {
        let (lo, hi) = B::neon(block, k);
        let p = sdot(vdupq_n_s32(0), lo, vld1q_s8(y));
        sdot(p, hi, vld1q_s8(y.add(16)))
    }

    /// [`neon_order`].
    ///
    /// # Safety
    /// The host has `dotprod`. Lengths are asserted.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot<B: RunCodes>(row: &[u8], act: &Q8Activations) -> f32 {
        let (bytes, runs) = (B::LAYOUT.block_bytes(), B::LAYOUT.block_elems() / 32);
        assert_eq!(row.len() % bytes, 0, "whole blocks");
        act.assert_covers(row.len() / bytes * runs);
        let mut acc = vdupq_n_f32(0.0);
        for (b, block) in row.chunks_exact(bytes).enumerate() {
            let d = B::LAYOUT.scale(block);
            for k in 0..runs {
                let at = b * runs + k;
                let p = run::<B>(block.as_ptr(), k, act.q.as_ptr().add(at * Q8_0_BLOCK_ELEMS));
                acc = vfmaq_n_f32(acc, vcvtq_f32_s32(p), d * act.d[at]);
            }
        }
        vaddvq_f32(acc)
    }

    /// [`repacked_order`].
    ///
    /// # Safety
    /// The host has `dotprod`. Lengths are asserted.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_q1_0_repacked(row: &[u8], act: &Q8Activations) -> f32 {
        const RUNS: usize = Q1_0_BLOCK_ELEMS / Q8_0_BLOCK_ELEMS;
        let (blocks, rest) = row.as_chunks::<Q1_0_BLOCK_BYTES>();
        assert!(rest.is_empty(), "whole blocks");
        act.assert_covers(blocks.len() * RUNS);
        let mut acc = 0f32;
        for (b, block) in blocks.iter().enumerate() {
            let mut sum = 0f32;
            for k in 0..RUNS {
                let at = b * RUNS + k;
                let y = act.q.as_ptr().add(at * Q8_0_BLOCK_ELEMS);
                let isum = vaddvq_s32(run::<Q1_0>(block.as_ptr(), k, y));
                sum = (isum as f32).mul_add(act.d[at], sum);
            }
            acc = sum.mul_add(LowBit::Q1_0.scale(block), acc);
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::*;
    use crate::kquant_vec_dot::x86::hsum_float_8;
    use crate::legacy_q8::x86::bytes_from_bits_32;

    impl RunCodes for Q1_0 {
        const LAYOUT: LowBit = LowBit::Q1_0;
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(block: *const u8, k: usize) -> __m256i {
            // All ones where set: `(0xFF & 2) - 1`, else `0 - 1`.
            let set = bytes_from_bits_32(block.add(2 + 4 * k));
            _mm256_sub_epi8(
                _mm256_and_si256(set, _mm256_set1_epi8(2)),
                _mm256_set1_epi8(1),
            )
        }
    }

    impl RunCodes for Q2_0 {
        const LAYOUT: LowBit = LowBit::Q2_0;
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(block: *const u8, k: usize) -> __m256i {
            // A byte to a 32-bit lane, bit pair `j` moved into byte `j`.
            let raw = _mm_loadl_epi64(block.add(2 + 8 * k) as *const __m128i);
            let v = _mm256_cvtepu8_epi32(raw);
            let v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
            let v = _mm256_or_si256(v, _mm256_slli_epi32(v, 6));
            _mm256_sub_epi8(
                _mm256_and_si256(v, _mm256_set1_epi8(3)),
                _mm256_set1_epi8(1),
            )
        }
    }

    /// [`avx2_order`]. `maddubs` wants an unsigned left operand, so the
    /// weight's sign moves onto the activation; `|w| <= 2`, so a pair
    /// stays inside `i16`.
    ///
    /// # Safety
    /// The host has AVX2 and FMA. Lengths are asserted.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot<B: RunCodes>(row: &[u8], act: &Q8Activations) -> f32 {
        let (bytes, runs) = (B::LAYOUT.block_bytes(), B::LAYOUT.block_elems() / 32);
        assert_eq!(row.len() % bytes, 0, "whole blocks");
        act.assert_covers(row.len() / bytes * runs);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 2];
        for (b, block) in row.chunks_exact(bytes).enumerate() {
            let d = B::LAYOUT.scale(block);
            let mut sum = _mm256_setzero_ps();
            for k in 0..runs {
                let at = b * runs + k;
                let w = B::avx2(block.as_ptr(), k);
                let y = _mm256_loadu_si256(act.q.as_ptr().add(at * 32) as *const __m256i);
                let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(y, w));
                let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                if B::LAYOUT == LowBit::Q1_0 {
                    sum = _mm256_fmadd_ps(_mm256_set1_ps(act.d[at]), p, sum);
                } else {
                    let dw = _mm256_set1_ps(d * act.d[at]);
                    acc[b % 2] = _mm256_fmadd_ps(dw, p, acc[b % 2]);
                }
            }
            if B::LAYOUT == LowBit::Q1_0 {
                acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(d), sum, acc[0]);
            }
        }
        hsum_float_8(_mm256_add_ps(acc[0], acc[1]))
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod portable {
    use super::*;
    impl RunCodes for Q1_0 {
        const LAYOUT: LowBit = LowBit::Q1_0;
    }
    impl RunCodes for Q2_0 {
        const LAYOUT: LowBit = LowBit::Q2_0;
    }
}

#[cfg(test)]
mod tests;
