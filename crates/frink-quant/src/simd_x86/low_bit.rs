//! MXFP4, the legacy affine formats, Q2_K, Q3_K and the IQ formats.

use super::*;

/// Decodes 8 real E2M1 codebook values (one nibble byte per lane,
/// each 0..=15, held in the low 8 bytes of `nib`) into `__m256`,
/// arithmetically rather than via a 16-entry float lookup table --
/// see `simd_aarch64::mxfp4_nibbles_to_f32_quads`'s doc comment for
/// the derivation (identical formula, just AVX2 intrinsics:
/// `_mm_shuffle_epi8` for the 2-bit-exponent -> `{pow2,bias}` lookup
/// instead of NEON's `vqtbl1q_u8`, `_mm256_cvtepu8_epi32` to widen
/// instead of NEON's `widen_u8x16_to_f32_quads`).
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn mxfp4_nibbles_to_f32x8(nib: __m128i) -> __m256 {
    let sign_bit = _mm_and_si128(nib, _mm_set1_epi8(0x8));
    let e = _mm_and_si128(_mm_srli_epi16(nib, 1), _mm_set1_epi8(0x3));
    let m = _mm_and_si128(nib, _mm_set1_epi8(0x1));

    let pow2_table = _mm_setr_epi8(1, 1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let bias_table = _mm_setr_epi8(0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let pow2_u8 = _mm_shuffle_epi8(pow2_table, e);
    let bias_u8 = _mm_shuffle_epi8(bias_table, e);

    let pow2_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(pow2_u8));
    let bias_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bias_u8));
    let m_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m));
    let sign_f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(sign_bit));

    // magnitude = pow2 * (bias + 0.5*m); value = magnitude * (1 - 0.25*sign)
    let magnitude = _mm256_mul_ps(pow2_f, _mm256_fmadd_ps(m_f, _mm256_set1_ps(0.5), bias_f));
    let sign_mul = _mm256_fnmadd_ps(sign_f, _mm256_set1_ps(0.25), _mm256_set1_ps(1.0));
    _mm256_mul_ps(magnitude, sign_mul)
}

/// AVX2+FMA fused MXFP4 dequant+dot -- same real math as
/// `dot_mxfp4_row_f32_scalar` (real E2M1 codebook + E8M0 scale),
/// decoded via `mxfp4_nibbles_to_f32x8` instead of the scalar
/// path's 16-entry `KVALUES_MXFP4` table lookup. Cross-validated
/// against the scalar reference across many packed-byte patterns
/// (see this module's tests) -- CI runs this on real x86_64
/// hardware, matching the project's established
/// verify-on-real-hardware-not-just-compile discipline for every
/// other AVX2 kernel here.
pub unsafe fn dot_mxfp4_row_f32_avx2(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(packed.len(), scales.len() * (MXFP4_GROUP_SIZE / 2));
    let low_mask = _mm_set1_epi8(0x0F);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for (g, &e_byte) in scales.iter().enumerate() {
        let d = e8m0_scale(e_byte);
        let group = &packed[g * 16..(g + 1) * 16];
        let bytes = _mm_loadu_si128(group.as_ptr() as *const __m128i);
        let lo_nib = _mm_and_si128(bytes, low_mask);
        let hi_nib = _mm_and_si128(_mm_srli_epi16(bytes, 4), low_mask);

        let mut block_acc = _mm256_setzero_ps();
        for (half_idx, nib) in [
            (0usize, lo_nib),
            (1usize, _mm_srli_si128(lo_nib, 8)),
            (2usize, hi_nib),
            (3usize, _mm_srli_si128(hi_nib, 8)),
        ] {
            let vals = mxfp4_nibbles_to_f32x8(nib);
            let elem_base = x_base + half_idx * 8;
            let xv = _mm256_loadu_ps(x.as_ptr().add(elem_base));
            block_acc = _mm256_fmadd_ps(vals, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * d;
        x_base += MXFP4_GROUP_SIZE;
    }
    acc
}

/// AVX2+FMA fused Q8_1 dot product. Mathematically identical to
/// `dot_q8_0_f32_avx2` (`y = q*d`, no `min` term) -- Q8_1's block
/// just has an extra 2-byte field between `d` and the int8 values,
/// so the quantized bytes start at offset 4 instead of offset 2.
/// Safety: same contract as `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_1_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_1_BLOCK_BYTES, 0);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q8_1_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q8_1_BLOCK_ELEMS;
        let qs = &block[4..36];

        let mut block_acc = _mm256_setzero_ps();
        for g in 0..4 {
            let raw8 = _mm_loadl_epi64(qs.as_ptr().add(g * 8) as *const __m128i);
            let i32x8 = _mm256_cvtepi8_epi32(raw8);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let xv = _mm256_loadu_ps(x.as_ptr().add(base + g * 8));
            block_acc = _mm256_fmadd_ps(f32x8, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * d;
    }
    acc
}

/// AVX2+FMA fused Q4_1 dot product. Same nibble-splitting structure
/// as `dot_q4_0_f32_avx2`, but asymmetric (`y = nibble*d + m`, no
/// bias subtraction) -- reuses `fma_affine8` (which computes `q*d -
/// min`) by passing `-m` as `min`, since `q*d - (-m) == q*d + m`.
/// Safety: same contract as `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_1_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_1_BLOCK_BYTES, 0);
    let low_mask = _mm_set1_epi8(0x0F);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_1_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let base = b * Q4_1_BLOCK_ELEMS;
        let nibbles = _mm_loadu_si128(block.as_ptr().add(4) as *const __m128i);

        let lo_nibbles = _mm_and_si128(nibbles, low_mask);
        let hi_nibbles = _mm_and_si128(_mm_srli_epi16(nibbles, 4), low_mask);

        let mut lo_acc = _mm256_setzero_ps();
        let mut hi_acc = _mm256_setzero_ps();
        for (part_idx, part) in [lo_nibbles, _mm_srli_si128(lo_nibbles, 8)]
            .into_iter()
            .enumerate()
        {
            lo_acc = fma_affine8(part, d, -m, x, base + part_idx * 8, lo_acc);
        }
        for (part_idx, part) in [hi_nibbles, _mm_srli_si128(hi_nibbles, 8)]
            .into_iter()
            .enumerate()
        {
            hi_acc = fma_affine8(part, d, -m, x, base + 16 + part_idx * 8, hi_acc);
        }
        acc += hsum256_ps(lo_acc) + hsum256_ps(hi_acc);
    }
    acc
}

/// AVX2+FMA fused Q5_0 dot product. The 5th-bit-per-element
/// extraction (`q5_fifth_bits`) is done in scalar prep, once per
/// block, into a stack-local `[i8; 32]` array (each value already
/// includes the `-16` symmetric bias) -- deliberately not
/// vectorized, since the real per-lane-varying bit-position test
/// this needs is a correctness-sensitive detail not worth risking a
/// hand-rolled SIMD mistake on for a single already-small (16-bit)
/// bitplane; the actual per-element multiply-accumulate over all 32
/// elements, where the real throughput cost lives, is fully
/// vectorized exactly like `dot_q8_0_f32_avx2`. Safety: same
/// contract as `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q5_0_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_0_BLOCK_BYTES, 0);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q5_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qh = u32::from_le_bytes(block[2..6].try_into().unwrap());
        let qs = &block[6..22];
        let base = b * Q5_0_BLOCK_ELEMS;

        let mut vals = [0i8; 32];
        for j in 0..16 {
            let (xh_0, xh_1) = q5_fifth_bits(qh, j);
            vals[j] = (((qs[j] & 0x0F) | xh_0) as i32 - 16) as i8;
            vals[j + 16] = (((qs[j] >> 4) | xh_1) as i32 - 16) as i8;
        }

        let mut block_acc = _mm256_setzero_ps();
        for g in 0..4 {
            let raw8 = _mm_loadl_epi64(vals.as_ptr().add(g * 8) as *const __m128i);
            let i32x8 = _mm256_cvtepi8_epi32(raw8);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let xv = _mm256_loadu_ps(x.as_ptr().add(base + g * 8));
            block_acc = _mm256_fmadd_ps(f32x8, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * d;
    }
    acc
}

/// AVX2+FMA fused Q5_1 dot product. Same 5th-bit scalar-prep
/// approach as `dot_q5_0_f32_avx2`, but asymmetric (`y = q*d + m`,
/// no `-16` bias) -- see that function's doc comment for why the
/// bit extraction stays scalar. Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q5_1_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_1_BLOCK_BYTES, 0);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q5_1_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let qh = u32::from_le_bytes(block[4..8].try_into().unwrap());
        let qs = &block[8..24];
        let base = b * Q5_1_BLOCK_ELEMS;

        let mut vals = [0u8; 32];
        for j in 0..16 {
            let (xh_0, xh_1) = q5_fifth_bits(qh, j);
            vals[j] = (qs[j] & 0x0F) | xh_0;
            vals[j + 16] = (qs[j] >> 4) | xh_1;
        }

        let mut block_acc = _mm256_setzero_ps();
        for g in 0..4 {
            let raw8 = _mm_loadl_epi64(vals.as_ptr().add(g * 8) as *const __m128i);
            let i32x8 = _mm256_cvtepu8_epi32(raw8);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let weight = _mm256_fmadd_ps(f32x8, _mm256_set1_ps(d), _mm256_set1_ps(m));
            let xv = _mm256_loadu_ps(x.as_ptr().add(base + g * 8));
            block_acc = _mm256_fmadd_ps(weight, xv, block_acc);
        }
        acc += hsum256_ps(block_acc);
    }
    acc
}

/// AVX2+FMA fused Q2_K dot product. Mirrors `dot_q4_k_f32_avx2`'s
/// sub-block loop, but each element is a 2-bit value (`(byte >>
/// shift) & 3`) instead of a nibble, and each sub-block's
/// (scale, min) is one plain byte (`sc & 0x0F` / `sc >> 4`), not
/// Q4_K's cross-byte 6-bit packing. `shift` only ever takes the
/// values 0/2/4/6, and `_mm_srli_epi16` requires a compile-time-
/// constant shift amount, so the 4 shift values are unrolled as 4
/// literal call sites via this macro rather than a runtime loop --
/// same reason this file's `q6_k_group_avx2` takes `QH_SHIFT` as a
/// const generic. The same "shift 16-bit lanes, mask per byte"
/// trick `dot_q4_0_f32_avx2` uses for nibbles generalizes exactly
/// to 2-bit fields: masking with `0x03` after `_mm_srli_epi16`
/// discards the neighboring byte's bits that leak into the shift,
/// for any of the 4 shift amounts. Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q2_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q2_K_BLOCK_BYTES, 0);
    let two_bit_mask = _mm_set1_epi8(3);
    let mut acc = 0f32;
    let mut x_base = 0usize;

    macro_rules! q2_k_sub_block {
        ($shift:literal, $q:expr, $scales:expr, $is:expr, $d:expr, $dmin:expr, $x:expr, $x_base:expr, $acc:expr) => {{
            let sc1 = $scales[$is];
            $is += 1;
            let dl1 = $d * (sc1 & 0x0F) as f32;
            let ml1 = $dmin * (sc1 >> 4) as f32;
            let sc2 = $scales[$is];
            $is += 1;
            let dl2 = $d * (sc2 & 0x0F) as f32;
            let ml2 = $dmin * (sc2 >> 4) as f32;

            let lo16 = _mm_loadu_si128($q.as_ptr() as *const __m128i);
            let hi16 = _mm_loadu_si128($q.as_ptr().add(16) as *const __m128i);
            let lo2 = _mm_and_si128(_mm_srli_epi16(lo16, $shift), two_bit_mask);
            let hi2 = _mm_and_si128(_mm_srli_epi16(hi16, $shift), two_bit_mask);

            let mut lo_acc = _mm256_setzero_ps();
            let mut hi_acc = _mm256_setzero_ps();
            for (part_idx, part) in [lo2, _mm_srli_si128(lo2, 8)].into_iter().enumerate() {
                lo_acc = fma_affine8(part, dl1, ml1, $x, $x_base + part_idx * 8, lo_acc);
            }
            for (part_idx, part) in [hi2, _mm_srli_si128(hi2, 8)].into_iter().enumerate() {
                hi_acc = fma_affine8(part, dl2, ml2, $x, $x_base + 16 + part_idx * 8, hi_acc);
            }
            $acc += hsum256_ps(lo_acc) + hsum256_ps(hi_acc);
            $x_base += 32;
        }};
    }

    for block in row_bytes.as_chunks::<Q2_K_BLOCK_BYTES>().0 {
        let scales: &[u8; Q2_K_SCALE_BYTES] = block[0..16].try_into().unwrap();
        let qs = &block[16..80];
        let d = f16::from_le_bytes([block[80], block[81]]).to_f32();
        let dmin = f16::from_le_bytes([block[82], block[83]]).to_f32();

        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            q2_k_sub_block!(0, q, scales, is, d, dmin, x, x_base, acc);
            q2_k_sub_block!(2, q, scales, is, d, dmin, x, x_base, acc);
            q2_k_sub_block!(4, q, scales, is, d, dmin, x, x_base, acc);
            q2_k_sub_block!(6, q, scales, is, d, dmin, x, x_base, acc);
        }
    }
    acc
}

/// AVX2+FMA fused Q3_K dot product. Same 2-bit-field extraction
/// trick as `dot_q2_k_f32_avx2` (shift-then-mask, 4 literal shift
/// values), plus a 3rd bit tested from `hmask` the same way
/// `dot_q5_k_f32_avx2` tests Q5_K's 5th bit (`_mm_cmpeq_epi8`
/// against zero, inverted, since the tested bit position `m` sweeps
/// up to `0x80`, which as signed i8 would misclassify under a
/// signed greater-than test). `bias` (4 or 0) is applied as a
/// per-lane select between two constant vectors rather than a
/// branch. The 6-bit per-sub-block scale unpacking
/// (`q3_k_unpack_scales`) runs once per block on the scalar side
/// (cheap, real bit-shuffling not worth vectorizing for a
/// once-per-block cost), reusing the existing scalar helper exactly
/// rather than re-deriving it. Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q3_k_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q3_K_BLOCK_BYTES, 0);
    let two_bit_mask = _mm_set1_epi8(3);
    let zero = _mm_setzero_si128();
    let four = _mm_set1_epi8(4);
    let mut acc = 0f32;
    let mut x_base = 0usize;

    macro_rules! q3_k_sub_block {
        ($shift:literal, $q:expr, $hmask:expr, $m_vec:expr, $dl1:expr, $dl2:expr, $x:expr, $x_base:expr, $acc:expr) => {{
            let lo16 = _mm_loadu_si128($q.as_ptr() as *const __m128i);
            let hi16 = _mm_loadu_si128($q.as_ptr().add(16) as *const __m128i);
            let lo2 = _mm_and_si128(_mm_srli_epi16(lo16, $shift), two_bit_mask);
            let hi2 = _mm_and_si128(_mm_srli_epi16(hi16, $shift), two_bit_mask);

            let hmask_lo = _mm_loadu_si128($hmask.as_ptr() as *const __m128i);
            let hmask_hi = _mm_loadu_si128($hmask.as_ptr().add(16) as *const __m128i);
            // bit_clear_* is all-ones (0xFF) per lane where the hmask bit is
            // CLEAR (bias=4), all-zero where it's set (bias=0) -- matching
            // the scalar reference's `if hmask[l] & m != 0 { 0 } else { 4 }`.
            let bit_clear_lo = _mm_cmpeq_epi8(_mm_and_si128(hmask_lo, $m_vec), zero);
            let bit_clear_hi = _mm_cmpeq_epi8(_mm_and_si128(hmask_hi, $m_vec), zero);
            let bias_lo = _mm_and_si128(bit_clear_lo, four);
            let bias_hi = _mm_and_si128(bit_clear_hi, four);
            let raw_lo = _mm_sub_epi8(lo2, bias_lo);
            let raw_hi = _mm_sub_epi8(hi2, bias_hi);

            let mut lo_acc = _mm256_setzero_ps();
            let mut hi_acc = _mm256_setzero_ps();
            for (part_idx, part) in [raw_lo, _mm_srli_si128(raw_lo, 8)].into_iter().enumerate() {
                let i32x8 = _mm256_cvtepi8_epi32(part);
                let f32x8 = _mm256_cvtepi32_ps(i32x8);
                let xv = _mm256_loadu_ps($x.as_ptr().add($x_base + part_idx * 8));
                lo_acc = _mm256_fmadd_ps(f32x8, xv, lo_acc);
            }
            for (part_idx, part) in [raw_hi, _mm_srli_si128(raw_hi, 8)].into_iter().enumerate() {
                let i32x8 = _mm256_cvtepi8_epi32(part);
                let f32x8 = _mm256_cvtepi32_ps(i32x8);
                let xv = _mm256_loadu_ps($x.as_ptr().add($x_base + 16 + part_idx * 8));
                hi_acc = _mm256_fmadd_ps(f32x8, xv, hi_acc);
            }
            $acc += hsum256_ps(lo_acc) * $dl1 + hsum256_ps(hi_acc) * $dl2;
            $x_base += 32;
        }};
    }

    for block in row_bytes.as_chunks::<Q3_K_BLOCK_BYTES>().0 {
        let hmask = &block[0..32];
        let qs = &block[32..96];
        let scales_raw: &[u8; Q3_K_SCALE_BYTES] = block[96..108].try_into().unwrap();
        let d_all = f16::from_le_bytes([block[108], block[109]]).to_f32();
        let scales = q3_k_unpack_scales(scales_raw);

        let mut is = 0usize;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n * 32..n * 32 + 32];
            for shift in [0u32, 2, 4, 6] {
                let dl1 = d_all * (scales[is] as f32 - 32.0);
                let dl2 = d_all * (scales[is + 1] as f32 - 32.0);
                is += 2;
                let m_vec = _mm_set1_epi8(m as i8);
                match shift {
                    0 => q3_k_sub_block!(0, q, hmask, m_vec, dl1, dl2, x, x_base, acc),
                    2 => q3_k_sub_block!(2, q, hmask, m_vec, dl1, dl2, x, x_base, acc),
                    4 => q3_k_sub_block!(4, q, hmask, m_vec, dl1, dl2, x, x_base, acc),
                    6 => q3_k_sub_block!(6, q, hmask, m_vec, dl1, dl2, x, x_base, acc),
                    _ => unreachable!(),
                }
                m <<= 1;
            }
        }
    }
    acc
}

/// AVX2 fused IQ4_NL dot product. `KVALUES_IQ4NL`'s 16 entries are
/// arbitrary (non-arithmetic) signed values, so unlike MXFP4's
/// bit-twiddled reconstruction, the natural AVX2 idiom is a direct
/// 16-entry table lookup via `_mm_shuffle_epi8` (`pshufb`), which is
/// exactly a 4-bit-index-into-16-byte-table lookup within each
/// 128-bit lane -- precisely this shape. Safety: same contract as
/// `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4_nl_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % IQ4_NL_BLOCK_BYTES, 0);
    let low_mask = _mm_set1_epi8(0x0F);
    let codebook = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<IQ4_NL_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..18];
        let bytes = _mm_loadu_si128(qs.as_ptr() as *const __m128i);
        let lo_idx = _mm_and_si128(bytes, low_mask);
        let hi_idx = _mm_and_si128(_mm_srli_epi16(bytes, 4), low_mask);
        let lo_vals = _mm_shuffle_epi8(codebook, lo_idx);
        let hi_vals = _mm_shuffle_epi8(codebook, hi_idx);

        let mut block_acc = _mm256_setzero_ps();
        for (half_idx, vals) in [
            (0usize, lo_vals),
            (1usize, _mm_srli_si128(lo_vals, 8)),
            (2usize, hi_vals),
            (3usize, _mm_srli_si128(hi_vals, 8)),
        ] {
            let i32x8 = _mm256_cvtepi8_epi32(vals);
            let f32x8 = _mm256_cvtepi32_ps(i32x8);
            let xv = _mm256_loadu_ps(x.as_ptr().add(x_base + half_idx * 8));
            block_acc = _mm256_fmadd_ps(f32x8, xv, block_acc);
        }
        acc += hsum256_ps(block_acc) * d;
        x_base += IQ4_NL_BLOCK_ELEMS;
    }
    acc
}

/// AVX2 fused IQ4_XS dot product. Same codebook lookup as
/// `dot_iq4_nl_f32_avx2`, repeated per 32-element sub-block (8 per
/// 256-element block), each with its own 6-bit scale unpacked
/// exactly as the scalar reference does (once per sub-block, cheap,
/// not vectorized). Safety: same contract as `dot_q8_0_f32_avx2`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_iq4_xs_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % IQ4_XS_BLOCK_BYTES, 0);
    let low_mask = _mm_set1_epi8(0x0F);
    let codebook = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<IQ4_XS_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..8];
        let qs = &block[8..136];

        for ib in 0..8 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                | (((scales_h >> (2 * ib)) & 3) as u8) << 4;
            let dl = d * (ls as f32 - 32.0);
            let sub = &qs[ib * 16..ib * 16 + 16];
            let bytes = _mm_loadu_si128(sub.as_ptr() as *const __m128i);
            let lo_idx = _mm_and_si128(bytes, low_mask);
            let hi_idx = _mm_and_si128(_mm_srli_epi16(bytes, 4), low_mask);
            let lo_vals = _mm_shuffle_epi8(codebook, lo_idx);
            let hi_vals = _mm_shuffle_epi8(codebook, hi_idx);

            let mut sub_acc = _mm256_setzero_ps();
            for (half_idx, vals) in [
                (0usize, lo_vals),
                (1usize, _mm_srli_si128(lo_vals, 8)),
                (2usize, hi_vals),
                (3usize, _mm_srli_si128(hi_vals, 8)),
            ] {
                let i32x8 = _mm256_cvtepi8_epi32(vals);
                let f32x8 = _mm256_cvtepi32_ps(i32x8);
                let xv = _mm256_loadu_ps(x.as_ptr().add(x_base + half_idx * 8));
                sub_acc = _mm256_fmadd_ps(f32x8, xv, sub_acc);
            }
            acc += hsum256_ps(sub_acc) * dl;
            x_base += 32;
        }
    }
    acc
}

/// Expands one 8-value grid row of *unsigned* byte magnitudes into
/// 8 f32 lanes with the format's per-element signs applied --
/// shared by the IQ2_XXS/IQ3_XXS kernels below. `signs` is the
/// 8-bit `ksigns_iq2xs` pattern for this row; a set bit `j` (the
/// same `kmask_iq2xs` convention the scalar path uses) negates
/// lane `j`, done here by XORing the f32 sign bit from a bit-test
/// mask rather than multiplying by ±1.0.
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn iq_grid_row_signed_f32(row_le: u64, signs: u8) -> __m256 {
    let mags = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_set_epi64x(0, row_le as i64)));
    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let bits = _mm256_and_si256(_mm256_set1_epi32(signs as i32), bit_mask);
    let neg = _mm256_cmpeq_epi32(bits, bit_mask);
    let sign_bit = _mm256_and_si256(neg, _mm256_set1_epi32(0x8000_0000_u32 as i32));
    _mm256_xor_ps(mags, _mm256_castsi256_ps(sign_bit))
}

/// AVX2+FMA fused IQ1_S dot: same walk as the scalar reference
/// (grid rows of signed int8, per-group scale `dl` and additive
/// `delta`), vectorized 8 elements at a time. Verified directly
/// against the scalar path on real x86_64 hardware (this module's
/// tests), whose goldens are themselves cross-validated against
/// the compiled ggml implementation.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_iq1_s_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % crate::IQ1_S_BLOCK_BYTES, 0);
    let mut acc = _mm256_setzero_ps();
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<{ crate::IQ1_S_BLOCK_BYTES }>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..34];
        let qh = &block[34..50];
        for ib in 0..8 {
            let h = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let dl = d * (2.0 * ((h >> 12) & 7) as f32 + 1.0);
            let delta = if h & 0x8000 != 0 {
                -crate::IQ1S_DELTA
            } else {
                crate::IQ1S_DELTA
            };
            let dl_v = _mm256_set1_ps(dl);
            let delta_v = _mm256_set1_ps(delta);
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | ((((h >> (3 * l)) & 7) as usize) << 8);
                let row = crate::iq_tables::IQ1S_GRID[idx];
                let g = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_set_epi64x(0, row as i64)));
                let vals = _mm256_mul_ps(dl_v, _mm256_add_ps(g, delta_v));
                let xv = _mm256_loadu_ps(x.as_ptr().add(x_base));
                acc = _mm256_fmadd_ps(vals, xv, acc);
                x_base += 8;
            }
        }
    }
    hsum256_ps(acc)
}

/// AVX2+FMA fused IQ2_XXS dot -- same decode as the scalar
/// reference (u16 codes -> grid rows + ksigns patterns + packed
/// 4-bit group scale), 8 elements per FMA. Verification: see
/// `dot_iq1_s_f32_avx2`'s doc comment.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_iq2_xxs_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % crate::IQ2_XXS_BLOCK_BYTES, 0);
    let mut acc = _mm256_setzero_ps();
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<{ crate::IQ2_XXS_BLOCK_BYTES }>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for ib32 in 0..8 {
            let g0 = u16::from_le_bytes([block[2 + 8 * ib32], block[3 + 8 * ib32]]);
            let g1 = u16::from_le_bytes([block[4 + 8 * ib32], block[5 + 8 * ib32]]);
            let g2 = u16::from_le_bytes([block[6 + 8 * ib32], block[7 + 8 * ib32]]);
            let g3 = u16::from_le_bytes([block[8 + 8 * ib32], block[9 + 8 * ib32]]);
            let aux32_1 = g2 as u32 | ((g3 as u32) << 16);
            let db = _mm256_set1_ps(d * (0.5 + (aux32_1 >> 28) as f32) * 0.25);
            let aux8 = [
                (g0 & 0xFF) as usize,
                (g0 >> 8) as usize,
                (g1 & 0xFF) as usize,
                (g1 >> 8) as usize,
            ];
            for (l, &code) in aux8.iter().enumerate() {
                let signs = crate::iq_tables::KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
                let vals = iq_grid_row_signed_f32(crate::iq_tables::IQ2XXS_GRID[code], signs);
                let xv = _mm256_loadu_ps(x.as_ptr().add(x_base));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(db, vals), xv, acc);
                x_base += 8;
            }
        }
    }
    hsum256_ps(acc)
}

/// AVX2+FMA fused IQ3_XXS dot -- two u32 grid rows per 8 elements,
/// combined into one 8-byte magnitude row, then the shared
/// sign/scale path. Verification: see `dot_iq1_s_f32_avx2`'s doc
/// comment.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_iq3_xxs_f32_avx2(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % crate::IQ3_XXS_BLOCK_BYTES, 0);
    let mut acc = _mm256_setzero_ps();
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<{ crate::IQ3_XXS_BLOCK_BYTES }>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..66];
        let sas = &block[66..98];
        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                sas[4 * ib32],
                sas[4 * ib32 + 1],
                sas[4 * ib32 + 2],
                sas[4 * ib32 + 3],
            ]);
            let db = _mm256_set1_ps(d * (0.5 + (aux32 >> 28) as f32) * 0.5);
            for l in 0..4 {
                let signs = crate::iq_tables::KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let r1 = crate::iq_tables::IQ3XXS_GRID[qs[8 * ib32 + 2 * l] as usize];
                let r2 = crate::iq_tables::IQ3XXS_GRID[qs[8 * ib32 + 2 * l + 1] as usize];
                let row = (r1 as u64) | ((r2 as u64) << 32);
                let vals = iq_grid_row_signed_f32(row, signs);
                let xv = _mm256_loadu_ps(x.as_ptr().add(x_base));
                acc = _mm256_fmadd_ps(_mm256_mul_ps(db, vals), xv, acc);
                x_base += 8;
            }
        }
    }
    hsum256_ps(acc)
}
