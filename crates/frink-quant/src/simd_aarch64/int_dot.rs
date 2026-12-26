//! Against activations quantized to `i8`, with and without SDOT.

use super::*;

/// NEON integer Q8_0 × Q8 dot via widening multiply (no SDOT).
/// Prefer [`dot_q8_0_q8_neon_sdot`] when `dotprod` is available.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q8_0_q8_neon(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q8_0_BLOCK_BYTES, act.n_blocks());
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q8_0_BLOCK_ELEMS;
        let mut isum = vdupq_n_s32(0);
        for g in 0..2 {
            let w = vld1q_s8(block.as_ptr().add(2 + g * 16) as *const i8);
            let a = vld1q_s8(act.q.as_ptr().add(base + g * 16));
            let prod_lo = vmull_s8(vget_low_s8(w), vget_low_s8(a));
            let prod_hi = vmull_s8(vget_high_s8(w), vget_high_s8(a));
            isum = vpadalq_s16(isum, prod_lo);
            isum = vpadalq_s16(isum, prod_hi);
        }
        acc += dw * act.d[b] * vaddvq_s32(isum) as f32;
    }
    acc
}

/// Stable SDOT via inline asm (`vdotq_s32` is nightly-only).
#[target_feature(enable = "neon,dotprod")]
unsafe fn neon_sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    acc
}

/// NEON Q8_0 × Q8 int-dot with SDOT (Apple Silicon / ARMv8.2+):
/// `ggml_vec_dot_q8_0_q8_0`'s NEON body, bit for bit. Two blocks per
/// step into two float4 accumulators; ggml's `vmlaq_n_f32` is
/// `a + b*c` in the compiler's `arm_neon.h`, which clang and gcc
/// contract to one `fmla`, so the scale-accumulate here is fused
/// (`vfmaq_n_f32`), and so is the odd block's scalar
/// `sumf += sumi*(dx*dy)`. Unfused, a dot over four blocks was an
/// ulp off libggml's (`frink_core::kv_q8` tests, #535).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q8_0_q8_neon_sdot(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q8_0_BLOCK_BYTES, act.n_blocks());
    let nb = row_bytes.len() / Q8_0_BLOCK_BYTES;
    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);
    let mut b = 0usize;
    while b + 1 < nb {
        let block0 = row_bytes.as_ptr().add(b * Q8_0_BLOCK_BYTES);
        let block1 = row_bytes.as_ptr().add((b + 1) * Q8_0_BLOCK_BYTES);
        let dw0 = f16::from_le_bytes([*block0, *block0.add(1)]).to_f32();
        let dw1 = f16::from_le_bytes([*block1, *block1.add(1)]).to_f32();
        let base0 = b * Q8_0_BLOCK_ELEMS;
        let base1 = (b + 1) * Q8_0_BLOCK_ELEMS;
        let mut isum0 = vdupq_n_s32(0);
        let mut isum1 = vdupq_n_s32(0);
        for g in 0..2 {
            let w0 = vld1q_s8(block0.add(2 + g * 16) as *const i8);
            let w1 = vld1q_s8(block1.add(2 + g * 16) as *const i8);
            let a0 = vld1q_s8(act.q.as_ptr().add(base0 + g * 16));
            let a1 = vld1q_s8(act.q.as_ptr().add(base1 + g * 16));
            isum0 = neon_sdot(isum0, w0, a0);
            isum1 = neon_sdot(isum1, w1, a1);
        }
        sumv0 = vfmaq_n_f32(sumv0, vcvtq_f32_s32(isum0), dw0 * act.d[b]);
        sumv1 = vfmaq_n_f32(sumv1, vcvtq_f32_s32(isum1), dw1 * act.d[b + 1]);
        b += 2;
    }
    let mut acc = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    if b < nb {
        let block = row_bytes.as_ptr().add(b * Q8_0_BLOCK_BYTES);
        let dw = f16::from_le_bytes([*block, *block.add(1)]).to_f32();
        let base = b * Q8_0_BLOCK_ELEMS;
        let mut isum = vdupq_n_s32(0);
        for g in 0..2 {
            let w = vld1q_s8(block.add(2 + g * 16) as *const i8);
            let a = vld1q_s8(act.q.as_ptr().add(base + g * 16));
            isum = neon_sdot(isum, w, a);
        }
        acc = (vaddvq_s32(isum) as f32).mul_add(dw * act.d[b], acc);
    }
    acc
}

/// NEON Q4_0 × Q8 int-dot. Unpack nibbles → signed i8, then same
/// `vmull_s8`/`vpadalq_s16` reduction as Q8×Q8. Safety: caller
/// checked neon.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_0_q8_neon(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_0_BLOCK_BYTES, act.n_blocks());
    let bias = vdupq_n_s8(8);
    let low_mask = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let nibbles = vld1q_u8(block.as_ptr().add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nibbles, low_mask)), bias);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nibbles, 4)), bias);
        let mut isum = vdupq_n_s32(0);
        // lo = elems 0..15, hi = elems 16..31 — matches act layout.
        let a0 = vld1q_s8(act.q.as_ptr().add(base));
        let a1 = vld1q_s8(act.q.as_ptr().add(base + 16));
        let p0_lo = vmull_s8(vget_low_s8(lo), vget_low_s8(a0));
        let p0_hi = vmull_s8(vget_high_s8(lo), vget_high_s8(a0));
        let p1_lo = vmull_s8(vget_low_s8(hi), vget_low_s8(a1));
        let p1_hi = vmull_s8(vget_high_s8(hi), vget_high_s8(a1));
        isum = vpadalq_s16(isum, p0_lo);
        isum = vpadalq_s16(isum, p0_hi);
        isum = vpadalq_s16(isum, p1_lo);
        isum = vpadalq_s16(isum, p1_hi);
        acc += dw * act.d[b] * vaddvq_s32(isum) as f32;
    }
    acc
}

/// Two weight rows × one act: share Q8 loads, dual SDOT accumulate.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_0_q8_neon_sdot_2row(
    row0: &[u8],
    row1: &[u8],
    act: &Q8Activations,
) -> (f32, f32) {
    debug_assert_eq!(row0.len(), row1.len());
    debug_assert_eq!(row0.len() % Q4_0_BLOCK_BYTES, 0);
    let bias = vdupq_n_s8(8);
    let low_mask = vdupq_n_u8(0x0F);
    let nb = row0.len() / Q4_0_BLOCK_BYTES;
    let mut sum0 = vdupq_n_f32(0.0);
    let mut sum1 = vdupq_n_f32(0.0);
    for b in 0..nb {
        let p0 = row0.as_ptr().add(b * Q4_0_BLOCK_BYTES);
        let p1 = row1.as_ptr().add(b * Q4_0_BLOCK_BYTES);
        let dw0 = f16::from_le_bytes([*p0, *p0.add(1)]).to_f32();
        let dw1 = f16::from_le_bytes([*p1, *p1.add(1)]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let a_lo = vld1q_s8(act.q.as_ptr().add(base));
        let a_hi = vld1q_s8(act.q.as_ptr().add(base + 16));
        let nib0 = vld1q_u8(p0.add(2));
        let nib1 = vld1q_u8(p1.add(2));
        let lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nib0, low_mask)), bias);
        let hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib0, 4)), bias);
        let lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nib1, low_mask)), bias);
        let hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib1, 4)), bias);
        let mut is0 = neon_sdot(vdupq_n_s32(0), lo0, a_lo);
        is0 = neon_sdot(is0, hi0, a_hi);
        let mut is1 = neon_sdot(vdupq_n_s32(0), lo1, a_lo);
        is1 = neon_sdot(is1, hi1, a_hi);
        let scale = act.d[b];
        sum0 = vmlaq_n_f32(sum0, vcvtq_f32_s32(is0), dw0 * scale);
        sum1 = vmlaq_n_f32(sum1, vcvtq_f32_s32(is1), dw1 * scale);
    }
    (vaddvq_f32(sum0), vaddvq_f32(sum1))
}

/// NEON Q4_0 × Q8 with SDOT. Two-block unroll + float4 scale-accumulate.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_0_q8_neon_sdot(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_0_BLOCK_BYTES, act.n_blocks());
    let bias = vdupq_n_s8(8);
    let low_mask = vdupq_n_u8(0x0F);
    let nb = row_bytes.len() / Q4_0_BLOCK_BYTES;
    let mut sumv0 = vdupq_n_f32(0.0);
    let mut sumv1 = vdupq_n_f32(0.0);
    let mut b = 0usize;
    while b + 1 < nb {
        let block0 = row_bytes.as_ptr().add(b * Q4_0_BLOCK_BYTES);
        let block1 = row_bytes.as_ptr().add((b + 1) * Q4_0_BLOCK_BYTES);
        let dw0 = f16::from_le_bytes([*block0, *block0.add(1)]).to_f32();
        let dw1 = f16::from_le_bytes([*block1, *block1.add(1)]).to_f32();
        let base0 = b * Q4_0_BLOCK_ELEMS;
        let base1 = (b + 1) * Q4_0_BLOCK_ELEMS;
        let nib0 = vld1q_u8(block0.add(2));
        let nib1 = vld1q_u8(block1.add(2));
        let lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nib0, low_mask)), bias);
        let hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib0, 4)), bias);
        let lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nib1, low_mask)), bias);
        let hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nib1, 4)), bias);
        let mut isum0 = neon_sdot(vdupq_n_s32(0), lo0, vld1q_s8(act.q.as_ptr().add(base0)));
        isum0 = neon_sdot(isum0, hi0, vld1q_s8(act.q.as_ptr().add(base0 + 16)));
        let mut isum1 = neon_sdot(vdupq_n_s32(0), lo1, vld1q_s8(act.q.as_ptr().add(base1)));
        isum1 = neon_sdot(isum1, hi1, vld1q_s8(act.q.as_ptr().add(base1 + 16)));
        sumv0 = vmlaq_n_f32(sumv0, vcvtq_f32_s32(isum0), dw0 * act.d[b]);
        sumv1 = vmlaq_n_f32(sumv1, vcvtq_f32_s32(isum1), dw1 * act.d[b + 1]);
        b += 2;
    }
    let mut acc = vaddvq_f32(sumv0) + vaddvq_f32(sumv1);
    if b < nb {
        let block = &row_bytes[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let base = b * Q4_0_BLOCK_ELEMS;
        let nibbles = vld1q_u8(block.as_ptr().add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(nibbles, low_mask)), bias);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(nibbles, 4)), bias);
        let mut isum = neon_sdot(vdupq_n_s32(0), lo, vld1q_s8(act.q.as_ptr().add(base)));
        isum = neon_sdot(isum, hi, vld1q_s8(act.q.as_ptr().add(base + 16)));
        acc += dw * act.d[b] * vaddvq_s32(isum) as f32;
    }
    acc
}

#[target_feature(enable = "neon")]
unsafe fn neon_i8_dot_widen(mut isum: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    let prod_lo = vmull_s8(vget_low_s8(w), vget_low_s8(a));
    let prod_hi = vmull_s8(vget_high_s8(w), vget_high_s8(a));
    isum = vpadalq_s16(isum, prod_lo);
    vpadalq_s16(isum, prod_hi)
}

/// NEON Q4_K × Q8_K int-dot (widening path).
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4_k_q8_neon(row_bytes: &[u8], act: &Q8KActivations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_K_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_K_BLOCK_BYTES, act.n_blocks());
    let low_mask = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];
        let da = act.d[b];
        let q8 = act.q.as_ptr().add(b * Q4_K_BLOCK_ELEMS);
        let bsums = &act.bsums[b * 16..(b + 1) * 16];

        let mut sum_min = 0i32;
        for i in 0..8 {
            let (_, m) = q4_k_scale_min(i, &scales);
            sum_min += m as i32 * (bsums[2 * i] as i32 + bsums[2 * i + 1] as i32);
        }
        let mut isum = 0i32;

        let mut q_off = 0usize;
        let mut base = 0usize;
        let mut is = 0usize;
        for _ in 0..4 {
            let (sc1, _) = q4_k_scale_min(is, &scales);
            let (sc2, _) = q4_k_scale_min(is + 1, &scales);
            let mut isum1 = vdupq_n_s32(0);
            let mut isum2 = vdupq_n_s32(0);
            for g in 0..2 {
                let packed = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let lo = vreinterpretq_s8_u8(vandq_u8(packed, low_mask));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
                let a0 = vld1q_s8(q8.add(base + g * 16));
                let a1 = vld1q_s8(q8.add(base + 32 + g * 16));
                isum1 = neon_i8_dot_widen(isum1, lo, a0);
                isum2 = neon_i8_dot_widen(isum2, hi, a1);
            }
            isum += sc1 as i32 * vaddvq_s32(isum1) + sc2 as i32 * vaddvq_s32(isum2);
            q_off += 32;
            base += 64;
            is += 2;
        }
        acc = close_q4_k(acc, d * da, dmin * da, isum, sum_min);
    }
    acc
}

/// NEON Q4_K × Q8_K with SDOT.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q4_k_q8_neon_sdot(row_bytes: &[u8], act: &Q8KActivations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q4_K_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q4_K_BLOCK_BYTES, act.n_blocks());
    let low_mask = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q4_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];
        let da = act.d[b];
        let q8 = act.q.as_ptr().add(b * Q4_K_BLOCK_ELEMS);
        let bsums = &act.bsums[b * 16..(b + 1) * 16];

        let mut sum_min = 0i32;
        for i in 0..8 {
            let (_, m) = q4_k_scale_min(i, &scales);
            sum_min += m as i32 * (bsums[2 * i] as i32 + bsums[2 * i + 1] as i32);
        }
        let mut isum = 0i32;

        let mut q_off = 0usize;
        let mut base = 0usize;
        let mut is = 0usize;
        for _ in 0..4 {
            let (sc1, _) = q4_k_scale_min(is, &scales);
            let (sc2, _) = q4_k_scale_min(is + 1, &scales);
            let mut isum1 = vdupq_n_s32(0);
            let mut isum2 = vdupq_n_s32(0);
            for g in 0..2 {
                let packed = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let lo = vreinterpretq_s8_u8(vandq_u8(packed, low_mask));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8(packed, 4));
                let a0 = vld1q_s8(q8.add(base + g * 16));
                let a1 = vld1q_s8(q8.add(base + 32 + g * 16));
                isum1 = neon_sdot(isum1, lo, a0);
                isum2 = neon_sdot(isum2, hi, a1);
            }
            isum += sc1 as i32 * vaddvq_s32(isum1) + sc2 as i32 * vaddvq_s32(isum2);
            q_off += 32;
            base += 64;
            is += 2;
        }
        acc = close_q4_k(acc, d * da, dmin * da, isum, sum_min);
    }
    acc
}

/// NEON Q5_K × Q8_K int-dot (widening path).
#[target_feature(enable = "neon")]
pub unsafe fn dot_q5_k_q8_neon(row_bytes: &[u8], act: &Q8KActivations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_K_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q5_K_BLOCK_BYTES, act.n_blocks());
    let low_mask = vdupq_n_u8(0x0F);
    let sixteen = vdupq_n_u8(16);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q5_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qh = block.as_ptr().add(16);
        let qs = &block[48..176];
        let da = act.d[b];
        let q8 = act.q.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
        let bsums = &act.bsums[b * 16..(b + 1) * 16];

        let mut sum_min = 0i32;
        for i in 0..8 {
            let (_, m) = q4_k_scale_min(i, &scales);
            sum_min += m as i32 * (bsums[2 * i] as i32 + bsums[2 * i + 1] as i32);
        }
        let mut isum = 0i32;

        let mut q_off = 0usize;
        let mut base = 0usize;
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _ in 0..4 {
            let (sc1, _) = q4_k_scale_min(is, &scales);
            let (sc2, _) = q4_k_scale_min(is + 1, &scales);
            let mut isum1 = vdupq_n_s32(0);
            let mut isum2 = vdupq_n_s32(0);
            let u1_vec = vdupq_n_u8(u1);
            let u2_vec = vdupq_n_u8(u2);
            for g in 0..2 {
                let packed = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let qh16 = vld1q_u8(qh.add(g * 16));
                let lo_nib = vandq_u8(packed, low_mask);
                let hi_nib = vshrq_n_u8(packed, 4);
                let hi_bit1 = vandq_u8(vtstq_u8(qh16, u1_vec), sixteen);
                let hi_bit2 = vandq_u8(vtstq_u8(qh16, u2_vec), sixteen);
                let lo = vreinterpretq_s8_u8(vorrq_u8(lo_nib, hi_bit1));
                let hi = vreinterpretq_s8_u8(vorrq_u8(hi_nib, hi_bit2));
                let a0 = vld1q_s8(q8.add(base + g * 16));
                let a1 = vld1q_s8(q8.add(base + 32 + g * 16));
                isum1 = neon_i8_dot_widen(isum1, lo, a0);
                isum2 = neon_i8_dot_widen(isum2, hi, a1);
            }
            isum += sc1 as i32 * vaddvq_s32(isum1) + sc2 as i32 * vaddvq_s32(isum2);
            q_off += 32;
            base += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc = close_q5_k(acc, d * da, dmin * da, isum, sum_min);
    }
    acc
}

/// NEON Q5_K × Q8_K with SDOT (llama.cpp `ggml_vec_dot_q5_K_q8_K` ARM).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q5_k_q8_neon_sdot(row_bytes: &[u8], act: &Q8KActivations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q5_K_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q5_K_BLOCK_BYTES, act.n_blocks());
    let low_mask = vdupq_n_u8(0x0F);
    let sixteen = vdupq_n_u8(16);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q5_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qh = block.as_ptr().add(16);
        let qs = &block[48..176];
        let da = act.d[b];
        let q8 = act.q.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
        let bsums = &act.bsums[b * 16..(b + 1) * 16];

        let mut sum_min = 0i32;
        for i in 0..8 {
            let (_, m) = q4_k_scale_min(i, &scales);
            sum_min += m as i32 * (bsums[2 * i] as i32 + bsums[2 * i + 1] as i32);
        }
        let mut isum = 0i32;

        let mut q_off = 0usize;
        let mut base = 0usize;
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _ in 0..4 {
            let (sc1, _) = q4_k_scale_min(is, &scales);
            let (sc2, _) = q4_k_scale_min(is + 1, &scales);
            let mut isum1 = vdupq_n_s32(0);
            let mut isum2 = vdupq_n_s32(0);
            let u1_vec = vdupq_n_u8(u1);
            let u2_vec = vdupq_n_u8(u2);
            for g in 0..2 {
                let packed = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let qh16 = vld1q_u8(qh.add(g * 16));
                let lo_nib = vandq_u8(packed, low_mask);
                let hi_nib = vshrq_n_u8(packed, 4);
                let hi_bit1 = vandq_u8(vtstq_u8(qh16, u1_vec), sixteen);
                let hi_bit2 = vandq_u8(vtstq_u8(qh16, u2_vec), sixteen);
                let lo = vreinterpretq_s8_u8(vorrq_u8(lo_nib, hi_bit1));
                let hi = vreinterpretq_s8_u8(vorrq_u8(hi_nib, hi_bit2));
                let a0 = vld1q_s8(q8.add(base + g * 16));
                let a1 = vld1q_s8(q8.add(base + 32 + g * 16));
                isum1 = neon_sdot(isum1, lo, a0);
                isum2 = neon_sdot(isum2, hi, a1);
            }
            isum += sc1 as i32 * vaddvq_s32(isum1) + sc2 as i32 * vaddvq_s32(isum2);
            q_off += 32;
            base += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        acc = close_q5_k(acc, d * da, dmin * da, isum, sum_min);
    }
    acc
}

/// Q5_K row × up to [`Q5_K_GEMM_NC`] activations (weight blocks loaded once).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q5_k_q8_neon_sdot(row_bytes: &[u8], acts: &[Q8KActivations], out: &mut [f32]) {
    debug_assert_eq!(out.len(), acts.len());
    debug_assert!(acts.len() <= crate::Q5_K_GEMM_NC);
    out.fill(0.0);
    if acts.is_empty() {
        return;
    }
    let low_mask = vdupq_n_u8(0x0F);
    let sixteen = vdupq_n_u8(16);
    let n = acts.len();
    for (b, block) in row_bytes
        .as_chunks::<Q5_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales: [u8; Q4_K_SCALE_BYTES] = block[4..16].try_into().unwrap();
        let qh = block.as_ptr().add(16);
        let qs = &block[48..176];
        let mut mins = [0u8; 8];
        let mut sc_only = [0u8; 8];
        for i in 0..8 {
            let (s, m) = q4_k_scale_min(i, &scales);
            sc_only[i] = s;
            mins[i] = m;
        }
        let (mut isums, mut sum_mins) = ([0i32; 4], [0i32; 4]);
        for j in 0..n {
            let act = &acts[j];
            let bsums = &act.bsums[b * 16..(b + 1) * 16];
            let mut sum_min = 0i32;
            for i in 0..8 {
                sum_min += mins[i] as i32 * (bsums[2 * i] as i32 + bsums[2 * i + 1] as i32);
            }
            sum_mins[j] = sum_min;
        }
        let mut q_off = 0usize;
        let mut base = 0usize;
        let mut is = 0usize;
        let (mut u1, mut u2) = (1u8, 2u8);
        for _ in 0..4 {
            let sc1 = sc_only[is];
            let sc2 = sc_only[is + 1];
            let u1_vec = vdupq_n_u8(u1);
            let u2_vec = vdupq_n_u8(u2);
            // Decode weight quants once per 32-byte group.
            let mut lo_cols = [vreinterpretq_s8_u8(vdupq_n_u8(0)); 2];
            let mut hi_cols = [vreinterpretq_s8_u8(vdupq_n_u8(0)); 2];
            for g in 0..2 {
                let packed = vld1q_u8(qs.as_ptr().add(q_off + g * 16));
                let qh16 = vld1q_u8(qh.add(g * 16));
                let lo_nib = vandq_u8(packed, low_mask);
                let hi_nib = vshrq_n_u8(packed, 4);
                let hi_bit1 = vandq_u8(vtstq_u8(qh16, u1_vec), sixteen);
                let hi_bit2 = vandq_u8(vtstq_u8(qh16, u2_vec), sixteen);
                lo_cols[g] = vreinterpretq_s8_u8(vorrq_u8(lo_nib, hi_bit1));
                hi_cols[g] = vreinterpretq_s8_u8(vorrq_u8(hi_nib, hi_bit2));
            }
            for j in 0..n {
                let q8 = acts[j].q.as_ptr().add(b * Q5_K_BLOCK_ELEMS);
                let mut isum1 = vdupq_n_s32(0);
                let mut isum2 = vdupq_n_s32(0);
                for g in 0..2 {
                    let a0 = vld1q_s8(q8.add(base + g * 16));
                    let a1 = vld1q_s8(q8.add(base + 32 + g * 16));
                    isum1 = neon_sdot(isum1, lo_cols[g], a0);
                    isum2 = neon_sdot(isum2, hi_cols[g], a1);
                }
                isums[j] += sc1 as i32 * vaddvq_s32(isum1) + sc2 as i32 * vaddvq_s32(isum2);
            }
            q_off += 32;
            base += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        for j in 0..n {
            let da = acts[j].d[b];
            out[j] = close_q5_k(out[j], d * da, dmin * da, isums[j], sum_mins[j]);
        }
    }
}

/// Q6_K row × up to [`Q6_K_GEMM_NC`] activations — decode ql/qh once
/// per sub-block, reuse across acts (Phi-4 `ffn_down` Q6_K).
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_q6_k_q8_neon_sdot(
    row_bytes: &[u8],
    acts: &[Q8KActivations],
    close: Q6KClose,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), acts.len());
    debug_assert!(acts.len() <= crate::Q6_K_GEMM_NC);
    out.fill(0.0);
    let n = acts.len();
    if n == 0 {
        return;
    }
    let m4b = vdupq_n_u8(0x0F);
    let mone = vdupq_n_u8(3);
    for (b, block) in row_bytes
        .as_chunks::<Q6_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d_all = f16::from_le_bytes([block[208], block[209]]).to_f32();
        let ql = block.as_ptr();
        let qh = block.as_ptr().add(128);
        let scale = block.as_ptr().add(192) as *const i8;
        let scales = vld1q_s8(scale);
        let q6scales0 = vmovl_s8(vget_low_s8(scales));
        let q6scales1 = vmovl_s8(vget_high_s8(scales));

        let mut isum_mins = [0i32; 4];
        let mut isums = [0i32; 4];
        for j in 0..n {
            let bsums = acts[j].bsums.as_ptr().add(b * 16);
            let q8sums0 = vld1q_s16(bsums);
            let q8sums1 = vld1q_s16(bsums.add(8));
            let prod = vaddq_s32(
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums0), vget_low_s16(q6scales0)),
                    vmull_s16(vget_high_s16(q8sums0), vget_high_s16(q6scales0)),
                ),
                vaddq_s32(
                    vmull_s16(vget_low_s16(q8sums1), vget_low_s16(q6scales1)),
                    vmull_s16(vget_high_s16(q8sums1), vget_high_s16(q6scales1)),
                ),
            );
            isum_mins[j] = vaddvq_s32(prod);
        }

        for half in 0..2usize {
            let q6 = ql.add(half * 64);
            let qhp = qh.add(half * 32);
            let sc = scale.add(half * 8);
            let act_off = half * 128;

            let qh0 = vld1q_u8(qhp);
            let qh1 = vld1q_u8(qhp.add(16));
            let q6_0 = vld1q_u8(q6);
            let q6_1 = vld1q_u8(q6.add(16));
            let q6_2 = vld1q_u8(q6.add(32));
            let q6_3 = vld1q_u8(q6.add(48));

            let h0 = vshlq_n_u8(vandq_u8(mone, qh0), 4);
            let h1 = vshlq_n_u8(vandq_u8(mone, qh1), 4);
            let mut shifted = vshrq_n_u8(qh0, 2);
            let h2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 2);
            let h3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            let wb0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_0, m4b), h0));
            let wb1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_1, m4b), h1));
            let wb2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_2, m4b), h2));
            let wb3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_3, m4b), h3));
            let sc0 = *sc.add(0) as i32;
            let sc1 = *sc.add(1) as i32;
            let sc2 = *sc.add(2) as i32;
            let sc3 = *sc.add(3) as i32;
            let z = vdupq_n_s32(0);
            for j in 0..n {
                let q8p = acts[j].q.as_ptr().add(b * Q6_K_BLOCK_ELEMS + act_off);
                isums[j] += vaddvq_s32(neon_sdot(z, wb0, vld1q_s8(q8p))) * sc0
                    + vaddvq_s32(neon_sdot(z, wb1, vld1q_s8(q8p.add(16)))) * sc1
                    + vaddvq_s32(neon_sdot(z, wb2, vld1q_s8(q8p.add(32)))) * sc2
                    + vaddvq_s32(neon_sdot(z, wb3, vld1q_s8(q8p.add(48)))) * sc3;
            }

            shifted = vshrq_n_u8(qh0, 4);
            let h0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 4);
            let h1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh0, 6);
            let h2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 6);
            let h3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            let wb0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_0, 4), h0));
            let wb1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_1, 4), h1));
            let wb2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_2, 4), h2));
            let wb3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_3, 4), h3));
            let sc0 = *sc.add(4) as i32;
            let sc1 = *sc.add(5) as i32;
            let sc2 = *sc.add(6) as i32;
            let sc3 = *sc.add(7) as i32;
            for j in 0..n {
                let q8p = acts[j].q.as_ptr().add(b * Q6_K_BLOCK_ELEMS + act_off + 64);
                isums[j] += vaddvq_s32(neon_sdot(z, wb0, vld1q_s8(q8p))) * sc0
                    + vaddvq_s32(neon_sdot(z, wb1, vld1q_s8(q8p.add(16)))) * sc1
                    + vaddvq_s32(neon_sdot(z, wb2, vld1q_s8(q8p.add(32)))) * sc2
                    + vaddvq_s32(neon_sdot(z, wb3, vld1q_s8(q8p.add(48)))) * sc3;
            }
        }
        for j in 0..n {
            let isum = isums[j] - 32 * isum_mins[j];
            out[j] = close_q6_k(out[j], d_all * acts[j].d[b], isum, close);
        }
    }
}

/// NEON Q6_K × Q8_K with SDOT (llama.cpp `ggml_vec_dot_q6_K_q8_K` ARM).
/// Quants are assembled as unsigned 0..63 then corrected with
/// `isum - 32 * sum(scale * bsums)` — same as ggml's NEON path.
#[target_feature(enable = "neon,dotprod")]
pub unsafe fn dot_q6_k_q8_neon_sdot(row_bytes: &[u8], act: &Q8KActivations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q6_K_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q6_K_BLOCK_BYTES, act.n_blocks());
    let m4b = vdupq_n_u8(0x0F);
    let mone = vdupq_n_u8(3);
    let mut acc = 0f32;
    for (b, block) in row_bytes
        .as_chunks::<Q6_K_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let d_all = f16::from_le_bytes([block[208], block[209]]).to_f32();
        let da = act.d[b];
        let ql = block.as_ptr();
        let qh = block.as_ptr().add(128);
        let scale = block.as_ptr().add(192) as *const i8;
        let q8 = act.q.as_ptr().add(b * Q6_K_BLOCK_ELEMS);
        let bsums = act.bsums.as_ptr().add(b * 16);

        let scales = vld1q_s8(scale);
        let q6scales0 = vmovl_s8(vget_low_s8(scales));
        let q6scales1 = vmovl_s8(vget_high_s8(scales));
        let q8sums0 = vld1q_s16(bsums);
        let q8sums1 = vld1q_s16(bsums.add(8));
        let prod = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums0), vget_low_s16(q6scales0)),
                vmull_s16(vget_high_s16(q8sums0), vget_high_s16(q6scales0)),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(q8sums1), vget_low_s16(q6scales1)),
                vmull_s16(vget_high_s16(q8sums1), vget_high_s16(q6scales1)),
            ),
        );
        let isum_mins = vaddvq_s32(prod);
        let mut isum = 0i32;
        let mut q6 = ql;
        let mut qhp = qh;
        let mut q8p = q8;
        let mut sc = scale;
        for _ in 0..2 {
            let qh0 = vld1q_u8(qhp);
            let qh1 = vld1q_u8(qhp.add(16));
            qhp = qhp.add(32);
            let q6_0 = vld1q_u8(q6);
            let q6_1 = vld1q_u8(q6.add(16));
            let q6_2 = vld1q_u8(q6.add(32));
            let q6_3 = vld1q_u8(q6.add(48));
            q6 = q6.add(64);
            let q8_0 = vld1q_s8(q8p);
            let q8_1 = vld1q_s8(q8p.add(16));
            let q8_2 = vld1q_s8(q8p.add(32));
            let q8_3 = vld1q_s8(q8p.add(48));
            q8p = q8p.add(64);

            let h0 = vshlq_n_u8(vandq_u8(mone, qh0), 4);
            let h1 = vshlq_n_u8(vandq_u8(mone, qh1), 4);
            let mut shifted = vshrq_n_u8(qh0, 2);
            let h2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 2);
            let h3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);

            let b0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_0, m4b), h0));
            let b1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_1, m4b), h1));
            let b2 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_2, m4b), h2));
            let b3 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q6_3, m4b), h3));
            let z = vdupq_n_s32(0);
            isum += vaddvq_s32(neon_sdot(z, b0, q8_0)) * (*sc.add(0) as i32)
                + vaddvq_s32(neon_sdot(z, b1, q8_1)) * (*sc.add(1) as i32)
                + vaddvq_s32(neon_sdot(z, b2, q8_2)) * (*sc.add(2) as i32)
                + vaddvq_s32(neon_sdot(z, b3, q8_3)) * (*sc.add(3) as i32);
            sc = sc.add(4);

            let q8_0 = vld1q_s8(q8p);
            let q8_1 = vld1q_s8(q8p.add(16));
            let q8_2 = vld1q_s8(q8p.add(32));
            let q8_3 = vld1q_s8(q8p.add(48));
            q8p = q8p.add(64);
            shifted = vshrq_n_u8(qh0, 4);
            let h0 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 4);
            let h1 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh0, 6);
            let h2 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            shifted = vshrq_n_u8(qh1, 6);
            let h3 = vshlq_n_u8(vandq_u8(mone, shifted), 4);
            let b0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_0, 4), h0));
            let b1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_1, 4), h1));
            let b2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_2, 4), h2));
            let b3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q6_3, 4), h3));
            isum += vaddvq_s32(neon_sdot(z, b0, q8_0)) * (*sc.add(0) as i32)
                + vaddvq_s32(neon_sdot(z, b1, q8_1)) * (*sc.add(1) as i32)
                + vaddvq_s32(neon_sdot(z, b2, q8_2)) * (*sc.add(2) as i32)
                + vaddvq_s32(neon_sdot(z, b3, q8_3)) * (*sc.add(3) as i32);
            sc = sc.add(4);
        }
        acc = close_q6_k(acc, d_all * da, isum - 32 * isum_mins, Q6KClose::Fused);
    }
    acc
}
