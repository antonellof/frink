//! Q4_0, Q4_K, Q5_K and Q6_K against `f32`.

use super::*;

/// NEON fused Q4_0 dot product. Each block's 16 nibble-packed bytes
/// are loaded once, split into low/high nibbles with
/// `vandq_u8`/`vshrq_n_u8` (a per-byte shift, simpler than AVX2's
/// 16-bit-lane-shift-then-mask trick since NEON shifts natively at
/// byte granularity), then each 16-lane nibble group goes through
/// the same unsigned-widen -> signed-bias-subtract -> widen-to-i32
/// -> f32 -> FMA sequence as Q8_0 above. Safety: same contract as
/// `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_0_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_0_BLOCK_BYTES, 0);
    let bias = vdupq_n_s16(8);
    let low_mask = vdupq_n_u8(0x0F);

    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let nibbles = vld1q_u8(block.as_ptr().add(2));

        let lo_nibbles = vandq_u8(nibbles, low_mask); // elements 0..16
        let hi_nibbles = vshrq_n_u8(nibbles, 4); // elements 16..32

        let mut block_acc = vdupq_n_f32(0.0);
        for (group_idx, nib_u8) in [lo_nibbles, hi_nibbles].into_iter().enumerate() {
            let lo16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(nib_u8))), bias);
            let hi16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(nib_u8))), bias);
            for (half_idx, half16) in [lo16, hi16].into_iter().enumerate() {
                let lo32 = vmovl_s16(vget_low_s16(half16));
                let hi32 = vmovl_s16(vget_high_s16(half16));
                let f_lo = vcvtq_f32_s32(lo32);
                let f_hi = vcvtq_f32_s32(hi32);
                let elem_base = base + group_idx * 16 + half_idx * 8;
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

/// Widens 16 unsigned nibble values (0..=15 or 0..=31 once a 5th
/// bit has been OR'd in for Q5_K) into four `float32x4_t` quads, in
/// lane order -- the shared u8 -> u16 -> u32 -> f32 widening step
/// every K-quant NEON kernel below needs, factored out once rather
/// than repeated per format.
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn widen_u8x16_to_f32_quads(
    v: uint8x16_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let u16_lo = vmovl_u8(vget_low_u8(v)); // lanes 0..8
    let u16_hi = vmovl_u8(vget_high_u8(v)); // lanes 8..16
    (
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo))), // lanes 0..4
        vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo))), // lanes 4..8
        vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi))), // lanes 8..12
        vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi))), // lanes 12..16
    )
}

/// Dequantizes 16 nibble-derived f32 values (`quads`, in element
/// order) as `d * q - min` and fused-multiply-accumulates each
/// against the matching 16 activations starting at `x[x_base..]`,
/// into `acc`. Shared by Q4_K's and Q5_K's NEON kernels, which both
/// use this exact affine (scale, min) dequant form per 32-element
/// sub-block.
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn fma_affine16(
    quads: (float32x4_t, float32x4_t, float32x4_t, float32x4_t),
    d: f32,
    min_vec: float32x4_t,
    x: &[f32],
    x_base: usize,
    mut acc: float32x4_t,
) -> float32x4_t {
    let (q0, q1, q2, q3) = quads;
    let mut i = 0usize;
    for q in [q0, q1, q2, q3] {
        let w = vsubq_f32(vmulq_n_f32(q, d), min_vec);
        let xv = vld1q_f32(x.as_ptr().add(x_base + i));
        acc = vfmaq_f32(acc, w, xv);
        i += 4;
    }
    acc
}

/// NEON fused Q4_K dot product. Mirrors `dot_q4_0_f32_neon`'s
/// nibble-splitting structure (low/high nibble of each byte are two
/// independent output elements), scaled up from Q4_0's 16
/// bytes/block to Q4_K's 32 bytes/sub-block, with the affine `d*q -
/// min` transform (two independent (scale, min) pairs, one for the
/// low-nibble half and one for the high-nibble half) instead of
/// Q4_0's single symmetric `d*(q-8)`. Safety: same contract as
/// `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_k_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_K_BLOCK_BYTES, 0);
    let low_mask = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    let mut x_base = 0usize;
    for block in row_bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0 {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];

        // One vector accumulator per block — avoid a horizontal
        // reduce on every 32-element group (4× per super-block).
        let mut vec_acc = vdupq_n_f32(0.0);
        let mut is = 0usize;
        let mut q_off = 0usize;
        for _ in 0..4 {
            let (sc1, m1) = q4_k_scale_min(is, &scales);
            let (sc2, m2) = q4_k_scale_min(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let min1_vec = vdupq_n_f32(dmin * m1 as f32);
            let d2 = d * sc2 as f32;
            let min2_vec = vdupq_n_f32(dmin * m2 as f32);

            for g in 0..2 {
                let raw16 = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let lo_nib = vandq_u8(raw16, low_mask);
                let hi_nib = vshrq_n_u8(raw16, 4);
                vec_acc = fma_affine16(
                    widen_u8x16_to_f32_quads(lo_nib),
                    d1,
                    min1_vec,
                    x,
                    x_base + g * 16,
                    vec_acc,
                );
                vec_acc = fma_affine16(
                    widen_u8x16_to_f32_quads(hi_nib),
                    d2,
                    min2_vec,
                    x,
                    x_base + 32 + g * 16,
                    vec_acc,
                );
            }
            q_off += 32;
            x_base += 64;
            is += 2;
        }
        acc += vaddvq_f32(vec_acc);
    }
    acc
}

/// NEON fused Q5_K dot product: identical structure to
/// `dot_q4_k_f32_neon`, but before widening, each nibble gets a 5th
/// bit OR'd in from the block's `qh` bitplane. The per-lane "is bit
/// `u1`/`u2` set in this byte of `qh`" test uses
/// `vtstq_u8`(bitwise-AND-then-nonzero-test, giving an all-ones or
/// all-zeros mask per lane) `AND`ed with a lane of `16` -- the
/// standard NEON idiom for a per-lane conditional add when the
/// condition is itself a bitwise test. Safety: same contract as
/// `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q5_k_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_K_BLOCK_BYTES, 0);
    let low_mask = vdupq_n_u8(0x0F);
    let sixteen = vdupq_n_u8(16);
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
        for oi in 0..4 {
            let (sc1, m1) = q4_k_scale_min(is, &scales);
            let (sc2, m2) = q4_k_scale_min(is + 1, &scales);
            let d1 = d * sc1 as f32;
            let min1_vec = vdupq_n_f32(dmin * m1 as f32);
            let d2 = d * sc2 as f32;
            let min2_vec = vdupq_n_f32(dmin * m2 as f32);
            let ql = &qs[oi * 32..oi * 32 + 32];
            let u1_vec = vdupq_n_u8(u1);
            let u2_vec = vdupq_n_u8(u2);

            let mut lo_acc = vdupq_n_f32(0.0);
            let mut hi_acc = vdupq_n_f32(0.0);
            for g in 0..2 {
                let raw16 = vld1q_u8(ql.as_ptr().add(g * 16));
                let qh16 = vld1q_u8(qh.as_ptr().add(g * 16));

                let lo_nib = vandq_u8(raw16, low_mask);
                let hi_nib = vshrq_n_u8(raw16, 4);
                let hi_bit1 = vandq_u8(vtstq_u8(qh16, u1_vec), sixteen);
                let hi_bit2 = vandq_u8(vtstq_u8(qh16, u2_vec), sixteen);

                lo_acc = fma_affine16(
                    widen_u8x16_to_f32_quads(vorrq_u8(lo_nib, hi_bit1)),
                    d1,
                    min1_vec,
                    x,
                    x_base + g * 16,
                    lo_acc,
                );
                hi_acc = fma_affine16(
                    widen_u8x16_to_f32_quads(vorrq_u8(hi_nib, hi_bit2)),
                    d2,
                    min2_vec,
                    x,
                    x_base + 32 + g * 16,
                    hi_acc,
                );
            }
            acc += vaddvq_f32(lo_acc) + vaddvq_f32(hi_acc);
            x_base += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc
}

/// Widens 16 raw 6-bit values (0..=63, already `nibble | (2bit <<
/// 4)`-assembled) into four `float32x4_t` quads, centered by `-32`
/// (Q6_K's fixed bias -- unlike Q4_K/Q5_K's per-sub-block `min`,
/// this is the same constant for every element). The 0..=63 range
/// fits safely in an `i16` after a bit-cast from `u16`, so
/// subtracting the bias in the signed 16-bit domain before the
/// final widen-to-i32-then-f32 step is exact.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen_u8x16_centered_to_f32_quads(
    v: uint8x16_t,
    bias16: int16x8_t,
) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
    let s16_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))), bias16);
    let s16_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(v))), bias16);
    (
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_lo))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_lo))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16_hi))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(s16_hi))),
    )
}

/// Multiplies 16 f32 values (`quads`) by the single shared scalar
/// `scale` and fused-multiply-accumulates each against the matching
/// 16 activations starting at `x[x_base..]`. Q6_K's dequant is pure
/// `scale * centered_value` (no per-element `min` subtraction, only
/// a fixed bias already folded in by the caller), unlike Q4_K/Q5_K's
/// `fma_affine16`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn fma_scaled16(
    quads: (float32x4_t, float32x4_t, float32x4_t, float32x4_t),
    scale: f32,
    x: &[f32],
    x_base: usize,
    mut acc: float32x4_t,
) -> float32x4_t {
    let (q0, q1, q2, q3) = quads;
    let mut i = 0usize;
    for q in [q0, q1, q2, q3] {
        let xv = vld1q_f32(x.as_ptr().add(x_base + i));
        acc = vfmaq_f32(acc, vmulq_n_f32(q, scale), xv);
        i += 4;
    }
    acc
}

/// One (q1/q2/q3/q4 in the scalar reference) 32-element group
/// within a Q6_K half-block: 16 lanes at a time (`sub` selects
/// which 16), the 6-bit value is `(ql nibble) | (qh 2-bit field <<
/// 4)`, scaled by `sc[sc_base + sub]` (elements 0..16 of the group
/// use one sub-block scale, 16..32 use the next) and `d`. The `qh`
/// 2-bit field's shift amount is a NEON shift-by-immediate, which
/// Rust's intrinsics require as a compile-time constant -- hence
/// this being a `const QH_SHIFT` generic, monomorphized once per
/// group (0/2/4/6) at its four call sites below, rather than a
/// runtime loop variable. Safety: same contract as
/// `dot_q8_0_f32_neon`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn q6_k_group<const QH_SHIFT: i32, const HI_NIBBLE: bool>(
    ql: &[u8],
    ql_off: usize,
    qh: &[u8],
    sc: &[u8],
    sc_base: usize,
    d: f32,
    x: &[f32],
    x_base: usize,
    out_off: usize,
    low_mask: uint8x16_t,
    two_bit_mask: uint8x16_t,
    bias16: int16x8_t,
) -> f32 {
    let mut acc = 0f32;
    for sub in 0..2usize {
        let byte_off = sub * 16;
        let ql_raw = vld1q_u8(ql.as_ptr().add(ql_off + byte_off));
        let qh_raw = vld1q_u8(qh.as_ptr().add(byte_off));

        let nib = if HI_NIBBLE {
            vshrq_n_u8::<4>(ql_raw)
        } else {
            vandq_u8(ql_raw, low_mask)
        };
        // QH_SHIFT is only ever 2, 4, or 6 here (q1's shift-0 case
        // is handled separately by `q6_k_group_q1` below): NEON's
        // shift-by-immediate intrinsics require their N in 1..=8 as
        // a genuine compile-time constant, and that assertion is
        // checked at monomorphization time even inside a dead
        // branch, so a runtime `if QH_SHIFT == 0` guard here would
        // still fail to compile for the QH_SHIFT=0 instantiation.
        let qh_field = vandq_u8(vshrq_n_u8::<QH_SHIFT>(qh_raw), two_bit_mask);
        let raw6 = vorrq_u8(nib, vshlq_n_u8::<4>(qh_field));

        let scale = d * (sc[sc_base + sub] as i8) as f32;
        let quads = widen_u8x16_centered_to_f32_quads(raw6, bias16);
        let acc_vec = fma_scaled16(
            quads,
            scale,
            x,
            x_base + out_off + sub * 16,
            vdupq_n_f32(0.0),
        );
        acc += vaddvq_f32(acc_vec);
    }
    acc
}

/// Same as `q6_k_group`, specialized for q1 (`QH_SHIFT` would be 0,
/// which is out of NEON's valid shift-immediate range) -- the `qh`
/// 2-bit field is already at bit position 0, so no shift is needed
/// before masking. Always low-nibble (`HI_NIBBLE = false` in
/// `q6_k_group`'s terms), matching the scalar reference's `q1`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn q6_k_group_q1(
    ql: &[u8],
    qh: &[u8],
    sc: &[u8],
    d: f32,
    x: &[f32],
    x_base: usize,
    low_mask: uint8x16_t,
    two_bit_mask: uint8x16_t,
    bias16: int16x8_t,
) -> f32 {
    let mut acc = 0f32;
    // `sub` drives both the byte offset into `ql`/`qh` and the
    // index into `sc` -- not just the latter, so clippy's
    // iterator-based rewrite doesn't fit.
    #[allow(clippy::needless_range_loop)]
    for sub in 0..2usize {
        let byte_off = sub * 16;
        let ql_raw = vld1q_u8(ql.as_ptr().add(byte_off));
        let qh_raw = vld1q_u8(qh.as_ptr().add(byte_off));

        let nib = vandq_u8(ql_raw, low_mask);
        let qh_field = vandq_u8(qh_raw, two_bit_mask);
        let raw6 = vorrq_u8(nib, vshlq_n_u8::<4>(qh_field));

        let scale = d * (sc[sub] as i8) as f32;
        let quads = widen_u8x16_centered_to_f32_quads(raw6, bias16);
        let acc_vec = fma_scaled16(quads, scale, x, x_base + sub * 16, vdupq_n_f32(0.0));
        acc += vaddvq_f32(acc_vec);
    }
    acc
}

/// NEON fused Q6_K dot product: dispatches each of the four
/// 32-element groups per half-block (`q1..q4` in the scalar
/// reference) to `q6_k_group`, monomorphized once per group's
/// (compile-time-constant) `qh` shift amount and nibble half.
/// Safety: same contract as `dot_q8_0_f32_neon`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q6_k_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q6_K_BLOCK_BYTES, 0);
    debug_assert_eq!(
        row_bytes.len() / Q6_K_BLOCK_BYTES * Q6_K_BLOCK_ELEMS,
        x.len()
    );
    let low_mask = vdupq_n_u8(0x0F);
    let two_bit_mask = vdupq_n_u8(0x03);
    let bias16 = vdupq_n_s16(32);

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

            // q1: ql[0..32] low nibble, no qh shift needed, out 0, sc[0..2]
            acc += q6_k_group_q1(ql, qh, sc, d, x, half_base, low_mask, two_bit_mask, bias16);
            // q2: ql[32..64] low nibble, qh shift 2, out 32, sc[2..4]
            acc += q6_k_group::<2, false>(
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
                bias16,
            );
            // q3: ql[0..32] high nibble, qh shift 4, out 64, sc[4..6]
            acc += q6_k_group::<4, true>(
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
                bias16,
            );
            // q4: ql[32..64] high nibble, qh shift 6, out 96, sc[6..8]
            acc += q6_k_group::<6, true>(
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
                bias16,
            );
        }
        x_base += Q6_K_BLOCK_ELEMS;
    }
    acc
}
