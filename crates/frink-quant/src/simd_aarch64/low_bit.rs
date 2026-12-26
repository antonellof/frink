//! MXFP4, the legacy affine formats, Q2_K, Q3_K and IQ4.

use super::*;

/// Decodes 16 real E2M1 codebook values (one nibble byte per lane,
/// each 0..=15, in `nib`) into four `float32x4_t` quads --
/// arithmetically, not via a 16-entry float lookup table. Real
/// E2M1 bit layout: bit3=sign, bits2:1=exponent `e` (0..3),
/// bit0=mantissa `m` (0 or 1). Derivation (verified by hand against
/// every real `KVALUES_MXFP4` entry): for `e=0`, `magnitude = 0.5*m`;
/// for `e>=1`, `magnitude = 2^(e-1) * (1 + 0.5*m)`. Both cases are one
/// formula, `magnitude = pow2(e) * (bias(e) + 0.5*m)`, where
/// `pow2(e) = [1,1,2,4][e]` and `bias(e) = [0,1,1,1][e]` -- looked up
/// via `vqtbl1q_u8` (a real 16-entry byte-table-lookup instruction;
/// `e` is always in 0..3, so this is always an exact, in-range
/// lookup, never the "index >=16 -> zero" out-of-range case). Sign
/// is folded in as a multiplier (`1.0 - 0.25*sign_bit`, where
/// `sign_bit` is 0 or 8) to avoid a branch/select. Cross-validated
/// against the scalar `KVALUES_MXFP4` table across every real
/// nibble value (see this module's tests).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn mxfp4_nibbles_to_f32_quads(
    nib: uint8x16_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let sign_bit = vandq_u8(nib, vdupq_n_u8(0x8));
    let e = vandq_u8(vshrq_n_u8(nib, 1), vdupq_n_u8(0x3));
    let m = vandq_u8(nib, vdupq_n_u8(0x1));

    let pow2_table: [u8; 16] = [1, 1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let bias_table: [u8; 16] = [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let pow2_u8 = vqtbl1q_u8(vld1q_u8(pow2_table.as_ptr()), e);
    let bias_u8 = vqtbl1q_u8(vld1q_u8(bias_table.as_ptr()), e);

    let (p0, p1, p2, p3) = widen_u8x16_to_f32_quads(pow2_u8);
    let (b0, b1, b2, b3) = widen_u8x16_to_f32_quads(bias_u8);
    let (m0, m1, m2, m3) = widen_u8x16_to_f32_quads(m);
    let (s0, s1, s2, s3) = widen_u8x16_to_f32_quads(sign_bit);

    let half = vdupq_n_f32(0.5);
    let quarter = vdupq_n_f32(0.25);
    let one = vdupq_n_f32(1.0);

    let decode = |p: float32x4_t, b: float32x4_t, m: float32x4_t, s: float32x4_t| {
        let magnitude = vmulq_f32(p, vfmaq_f32(b, m, half)); // p * (b + 0.5*m)
        let sign_mul = vfmsq_f32(one, s, quarter); // 1.0 - 0.25*s
        vmulq_f32(magnitude, sign_mul)
    };

    (
        decode(p0, b0, m0, s0),
        decode(p1, b1, m1, s1),
        decode(p2, b2, m2, s2),
        decode(p3, b3, m3, s3),
    )
}

/// NEON fused MXFP4 dequant+dot -- same real math as
/// `dot_mxfp4_row_f32_scalar` (real E2M1 codebook + E8M0 scale),
/// decoded via `mxfp4_nibbles_to_f32_quads` instead of the scalar
/// path's 16-entry `KVALUES_MXFP4` table lookup. Cross-validated
/// against the scalar reference across many packed-byte patterns
/// (see this module's tests) -- verified directly on real aarch64
/// hardware (Apple M2 Pro), matching the project's established
/// verify-on-real-hardware discipline for every other NEON kernel
/// here.
#[target_feature(enable = "neon")]
pub unsafe fn dot_mxfp4_row_f32_neon(packed: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(packed.len(), scales.len() * (MXFP4_GROUP_SIZE / 2));
    let low_mask = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for (g, &e_byte) in scales.iter().enumerate() {
        let d = e8m0_scale(e_byte);
        let group = &packed[g * 16..(g + 1) * 16];
        let bytes = vld1q_u8(group.as_ptr());
        let lo_nib = vandq_u8(bytes, low_mask);
        let hi_nib = vshrq_n_u8(bytes, 4);

        let mut block_acc = vdupq_n_f32(0.0);
        for (half_idx, nib) in [lo_nib, hi_nib].into_iter().enumerate() {
            let (v0, v1, v2, v3) = mxfp4_nibbles_to_f32_quads(nib);
            let elem_base = x_base + half_idx * 16;
            for (i, v) in [v0, v1, v2, v3].into_iter().enumerate() {
                let xv = vld1q_f32(x.as_ptr().add(elem_base + i * 4));
                block_acc = vfmaq_f32(block_acc, v, xv);
            }
        }
        acc += vaddvq_f32(block_acc) * d;
        x_base += MXFP4_GROUP_SIZE;
    }
    acc
}

/// NEON fused Q8_1 dot product. Mathematically identical to
/// `dot_q8_0_f32_neon` (`y = q*d`) -- see the AVX2 sibling's doc
/// comment for why. Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q8_1_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_1_BLOCK_BYTES, 0);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q8_1_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q8_1_BLOCK_ELEMS;
        let qs = &block[4..36];

        let mut block_acc = vdupq_n_f32(0.0);
        for g in 0..2 {
            let raw16 = vld1q_s8(qs.as_ptr().add(g * 16) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(raw16));
            let hi16 = vmovl_s8(vget_high_s8(raw16));
            for (half_idx, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vmovl_s16(vget_low_s16(half16));
                let hi32 = vmovl_s16(vget_high_s16(half16));
                let f_lo = vcvtq_f32_s32(lo32);
                let f_hi = vcvtq_f32_s32(hi32);
                let elem_base = base + g * 16 + half_idx * 8;
                let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                block_acc = vfmaq_f32(block_acc, f_lo, x_lo);
                block_acc = vfmaq_f32(block_acc, f_hi, x_hi);
            }
        }
        acc += vaddvq_f32(block_acc) * scale;
    }
    acc
}

/// NEON fused Q4_1 dot product. Same nibble-splitting structure as
/// `dot_q4_0_f32_neon`, but asymmetric (`y = nibble*d + m`, no bias
/// subtraction): widens each nibble as unsigned (0..=15) then
/// applies `q*d + m` directly instead of `(q-8)*d`. Safety: same
/// contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_1_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_1_BLOCK_BYTES, 0);
    let low_mask = vdupq_n_u8(0x0F);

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
        let nibbles = vld1q_u8(block.as_ptr().add(4));

        let lo_nibbles = vandq_u8(nibbles, low_mask); // elements 0..16
        let hi_nibbles = vshrq_n_u8(nibbles, 4); // elements 16..32

        let mut block_acc = vdupq_n_f32(0.0);
        for (group_idx, nib_u8) in [lo_nibbles, hi_nibbles].into_iter().enumerate() {
            let lo16 = vmovl_u8(vget_low_u8(nib_u8));
            let hi16 = vmovl_u8(vget_high_u8(nib_u8));
            for (half_idx, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(half16)));
                let hi32 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(half16)));
                let elem_base = base + group_idx * 16 + half_idx * 8;
                let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                let w_lo = vfmaq_n_f32(vdupq_n_f32(m), lo32, d);
                let w_hi = vfmaq_n_f32(vdupq_n_f32(m), hi32, d);
                block_acc = vfmaq_f32(block_acc, w_lo, x_lo);
                block_acc = vfmaq_f32(block_acc, w_hi, x_hi);
            }
        }
        acc += vaddvq_f32(block_acc);
    }
    acc
}

/// NEON fused Q5_0 dot product. Same scalar-prep-then-vectorize
/// approach as `simd_x86::dot_q5_0_f32_avx2` -- see that function's
/// doc comment for why the 5th-bit extraction stays scalar while
/// the 32-element multiply-accumulate is fully vectorized. Safety:
/// same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q5_0_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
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

        let mut block_acc = vdupq_n_f32(0.0);
        for g in 0..2 {
            let raw16 = vld1q_s8(vals.as_ptr().add(g * 16));
            let lo16 = vmovl_s8(vget_low_s8(raw16));
            let hi16 = vmovl_s8(vget_high_s8(raw16));
            for (half_idx, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half16)));
                let hi32 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half16)));
                let elem_base = base + g * 16 + half_idx * 8;
                let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                block_acc = vfmaq_f32(block_acc, lo32, x_lo);
                block_acc = vfmaq_f32(block_acc, hi32, x_hi);
            }
        }
        acc += vaddvq_f32(block_acc) * d;
    }
    acc
}

/// NEON fused Q5_1 dot product. Same 5th-bit scalar-prep approach
/// as `dot_q5_0_f32_neon`, but asymmetric (`y = q*d + m`, no `-16`
/// bias). Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q5_1_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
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

        let mut block_acc = vdupq_n_f32(0.0);
        for g in 0..2 {
            let raw16 = vld1q_u8(vals.as_ptr().add(g * 16));
            let lo16 = vmovl_u8(vget_low_u8(raw16));
            let hi16 = vmovl_u8(vget_high_u8(raw16));
            for (half_idx, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(half16)));
                let hi32 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(half16)));
                let elem_base = base + g * 16 + half_idx * 8;
                let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                let w_lo = vfmaq_n_f32(vdupq_n_f32(m), lo32, d);
                let w_hi = vfmaq_n_f32(vdupq_n_f32(m), hi32, d);
                block_acc = vfmaq_f32(block_acc, w_lo, x_lo);
                block_acc = vfmaq_f32(block_acc, w_hi, x_hi);
            }
        }
        acc += vaddvq_f32(block_acc);
    }
    acc
}

/// NEON fused Q2_K dot product. Mirrors `dot_q4_k_f32_neon`'s
/// sub-block loop with a 2-bit field (`(byte >> shift) & 3`) instead
/// of a nibble, and a trivial one-byte-per-sub-block (scale, min)
/// pairing. `shift` only ever takes 0/2/4/6, and NEON's
/// `vshrq_n_u8` accepts a literal immediate the same way this file's
/// `vshrq_n_u8::<4>`/`vshrq_n_u8(_, 4)` calls elsewhere do -- unrolled
/// via a macro over the 4 literal shift values, same reasoning as
/// the AVX2 sibling. Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q2_k_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q2_K_BLOCK_BYTES, 0);
    let two_bit_mask = vdupq_n_u8(3);
    let mut acc = 0f32;
    let mut x_base = 0usize;

    // NEON's `vshrq_n_u8` requires its immediate shift in 1..=8 (a
    // shift of 0 fails a compile-time static assertion) -- unlike
    // AVX2's `_mm_srli_epi16`, which allows 0. The `0` literal
    // pattern below is matched before the general `$shift:literal`
    // arm, so the shift=0 case never generates a call to
    // `vshrq_n_u8` at all, just the plain mask.
    macro_rules! shr2 {
        (0, $v:expr) => {
            vandq_u8($v, two_bit_mask)
        };
        ($shift:literal, $v:expr) => {
            vandq_u8(vshrq_n_u8($v, $shift), two_bit_mask)
        };
    }

    macro_rules! q2_k_sub_block {
        ($shift:tt, $q:expr, $scales:expr, $is:expr, $d:expr, $dmin:expr, $x:expr, $x_base:expr, $acc:expr) => {{
            let sc1 = $scales[$is];
            $is += 1;
            let dl1 = $d * (sc1 & 0x0F) as f32;
            let min1_vec = vdupq_n_f32($dmin * (sc1 >> 4) as f32);
            let sc2 = $scales[$is];
            $is += 1;
            let dl2 = $d * (sc2 & 0x0F) as f32;
            let min2_vec = vdupq_n_f32($dmin * (sc2 >> 4) as f32);

            let lo16 = vld1q_u8($q.as_ptr());
            let hi16 = vld1q_u8($q.as_ptr().add(16));
            let lo2 = shr2!($shift, lo16);
            let hi2 = shr2!($shift, hi16);

            let lo_acc = fma_affine16(
                widen_u8x16_to_f32_quads(lo2),
                dl1,
                min1_vec,
                $x,
                $x_base,
                vdupq_n_f32(0.0),
            );
            let hi_acc = fma_affine16(
                widen_u8x16_to_f32_quads(hi2),
                dl2,
                min2_vec,
                $x,
                $x_base + 16,
                vdupq_n_f32(0.0),
            );
            $acc += vaddvq_f32(lo_acc) + vaddvq_f32(hi_acc);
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

/// NEON fused Q3_K dot product. Same 2-bit-field extraction as
/// `dot_q2_k_f32_neon` (4 literal shift values), plus a 3rd bit
/// tested from `hmask` via `vtstq_u8` (real bit-test intrinsic,
/// all-ones per lane where the AND is nonzero) -- inverted with
/// `vmvnq_u8` since Q3_K's bias is 4 when the bit is CLEAR, the
/// opposite of Q5_K's "add 16 when set" convention. The 6-bit
/// per-sub-block scale unpacking (`q3_k_unpack_scales`) runs once
/// per block on the scalar side, same as the AVX2 sibling. Safety:
/// same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q3_k_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q3_K_BLOCK_BYTES, 0);
    let two_bit_mask = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let mut acc = 0f32;
    let mut x_base = 0usize;

    // See `dot_q2_k_f32_neon`'s `shr2!` for why shift=0 needs its
    // own arm: NEON's `vshrq_n_u8` requires its immediate in 1..=8.
    macro_rules! shr2 {
        (0, $v:expr) => {
            vandq_u8($v, two_bit_mask)
        };
        ($shift:literal, $v:expr) => {
            vandq_u8(vshrq_n_u8($v, $shift), two_bit_mask)
        };
    }

    macro_rules! q3_k_sub_block {
        ($shift:tt, $q:expr, $hmask:expr, $m_vec:expr, $dl1:expr, $dl2:expr, $x:expr, $x_base:expr, $acc:expr) => {{
            let lo16 = vld1q_u8($q.as_ptr());
            let hi16 = vld1q_u8($q.as_ptr().add(16));
            let lo2 = shr2!($shift, lo16);
            let hi2 = shr2!($shift, hi16);

            let hmask_lo = vld1q_u8($hmask.as_ptr());
            let hmask_hi = vld1q_u8($hmask.as_ptr().add(16));
            // bit_clear_* is all-ones per lane where the hmask bit is
            // CLEAR (bias=4), all-zero where it's set (bias=0) --
            // matching the scalar reference's `if hmask[l] & m != 0
            // { 0 } else { 4 }`.
            let bit_clear_lo = vmvnq_u8(vtstq_u8(hmask_lo, $m_vec));
            let bit_clear_hi = vmvnq_u8(vtstq_u8(hmask_hi, $m_vec));
            let bias_lo = vandq_u8(bit_clear_lo, four);
            let bias_hi = vandq_u8(bit_clear_hi, four);

            let raw_lo_i16_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo2))), {
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bias_lo)))
            });
            let raw_lo_i16_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo2))), {
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(bias_lo)))
            });
            let raw_hi_i16_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi2))), {
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(bias_hi)))
            });
            let raw_hi_i16_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi2))), {
                vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(bias_hi)))
            });

            let mut lo_acc = vdupq_n_f32(0.0);
            let mut hi_acc = vdupq_n_f32(0.0);
            for (i, half16) in [raw_lo_i16_lo, raw_lo_i16_hi].into_iter().enumerate() {
                let lo32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half16)));
                let hi32 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half16)));
                let elem_base = $x_base + i * 8;
                let x_lo = vld1q_f32($x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32($x.as_ptr().add(elem_base + 4));
                lo_acc = vfmaq_f32(lo_acc, lo32, x_lo);
                lo_acc = vfmaq_f32(lo_acc, hi32, x_hi);
            }
            for (i, half16) in [raw_hi_i16_lo, raw_hi_i16_hi].into_iter().enumerate() {
                let lo32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half16)));
                let hi32 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half16)));
                let elem_base = $x_base + 16 + i * 8;
                let x_lo = vld1q_f32($x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32($x.as_ptr().add(elem_base + 4));
                hi_acc = vfmaq_f32(hi_acc, lo32, x_lo);
                hi_acc = vfmaq_f32(hi_acc, hi32, x_hi);
            }
            $acc += vaddvq_f32(lo_acc) * $dl1 + vaddvq_f32(hi_acc) * $dl2;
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
                let m_vec = vdupq_n_u8(m);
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

/// NEON fused IQ4_NL dot product. `KVALUES_IQ4NL`'s 16 arbitrary
/// entries are looked up via `vqtbl1q_s8` (a real 16-entry
/// byte-table-lookup instruction; every index is 0..=15 via the
/// `& 0x0F` mask, so this is always an in-range lookup) -- same
/// idea as `mxfp4_nibbles_to_f32_quads`'s use of `vqtbl1q_u8` for
/// its sub-tables, but a direct value lookup instead of an
/// arithmetic reconstruction, since `KVALUES_IQ4NL` isn't a clean
/// power-of-2 pattern. Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_iq4_nl_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % IQ4_NL_BLOCK_BYTES, 0);
    let low_mask = vdupq_n_u8(0x0F);
    let codebook = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<IQ4_NL_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..18];
        let bytes = vld1q_u8(qs.as_ptr());
        let lo_idx = vandq_u8(bytes, low_mask);
        let hi_idx = vshrq_n_u8(bytes, 4);
        let lo_vals = vqtbl1q_s8(codebook, lo_idx);
        let hi_vals = vqtbl1q_s8(codebook, hi_idx);

        let mut block_acc = vdupq_n_f32(0.0);
        for (half_idx, vals) in [lo_vals, hi_vals].into_iter().enumerate() {
            let lo16 = vmovl_s8(vget_low_s8(vals));
            let hi16 = vmovl_s8(vget_high_s8(vals));
            for (i, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half16)));
                let hi32 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half16)));
                let elem_base = x_base + half_idx * 16 + i * 8;
                let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                block_acc = vfmaq_f32(block_acc, lo32, x_lo);
                block_acc = vfmaq_f32(block_acc, hi32, x_hi);
            }
        }
        acc += vaddvq_f32(block_acc) * d;
        x_base += IQ4_NL_BLOCK_ELEMS;
    }
    acc
}

/// NEON fused IQ4_XS dot product. Same codebook lookup as
/// `dot_iq4_nl_f32_neon`, repeated per 32-element sub-block, each
/// with its own 6-bit scale unpacked exactly as the scalar
/// reference does. Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_iq4_xs_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % IQ4_XS_BLOCK_BYTES, 0);
    let low_mask = vdupq_n_u8(0x0F);
    let codebook = vld1q_s8(KVALUES_IQ4NL.as_ptr());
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
            let bytes = vld1q_u8(sub.as_ptr());
            let lo_idx = vandq_u8(bytes, low_mask);
            let hi_idx = vshrq_n_u8(bytes, 4);
            let lo_vals = vqtbl1q_s8(codebook, lo_idx);
            let hi_vals = vqtbl1q_s8(codebook, hi_idx);

            let mut sub_acc = vdupq_n_f32(0.0);
            for (half_idx, vals) in [lo_vals, hi_vals].into_iter().enumerate() {
                let lo16 = vmovl_s8(vget_low_s8(vals));
                let hi16 = vmovl_s8(vget_high_s8(vals));
                for (i, half16) in [lo16, hi16].into_iter().enumerate() {
                    let lo32 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(half16)));
                    let hi32 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(half16)));
                    let elem_base = x_base + half_idx * 16 + i * 8;
                    let x_lo = vld1q_f32(x.as_ptr().add(elem_base));
                    let x_hi = vld1q_f32(x.as_ptr().add(elem_base + 4));
                    sub_acc = vfmaq_f32(sub_acc, lo32, x_lo);
                    sub_acc = vfmaq_f32(sub_acc, hi32, x_hi);
                }
            }
            acc += vaddvq_f32(sub_acc) * dl;
            x_base += 32;
        }
    }
    acc
}
