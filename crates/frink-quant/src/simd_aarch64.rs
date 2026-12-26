//! The NEON kernels. Each is tested against its scalar twin.

use super::{
    e8m0_scale, q3_k_unpack_scales, q4_k_scale_min, q5_fifth_bits, Q8Activations, Q8KActivations,
    IQ4_NL_BLOCK_BYTES, IQ4_NL_BLOCK_ELEMS, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, MXFP4_GROUP_SIZE,
    Q2_K_BLOCK_BYTES, Q2_K_SCALE_BYTES, Q3_K_BLOCK_BYTES, Q3_K_SCALE_BYTES, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_ELEMS, Q4_1_BLOCK_BYTES, Q4_1_BLOCK_ELEMS, Q4_K_BLOCK_BYTES, Q4_K_BLOCK_ELEMS,
    Q4_K_SCALE_BYTES, Q5_0_BLOCK_BYTES, Q5_0_BLOCK_ELEMS, Q5_1_BLOCK_BYTES, Q5_1_BLOCK_ELEMS,
    Q5_K_BLOCK_BYTES, Q5_K_BLOCK_ELEMS, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMS, Q8_1_BLOCK_BYTES, Q8_1_BLOCK_ELEMS,
};
use crate::kquant_vec_dot::{close_q4_k, close_q5_k, close_q6_k, Q6KClose};
use half::f16;
use std::arch::aarch64::*;

mod int_dot;
mod kquant;
mod low_bit;
pub use int_dot::*;
pub use kquant::*;
pub use low_bit::*;

/// NEON fused Q8_0 dot product. Each 32-element block is processed
/// as two 16-wide loads, each widened int8 -> int16 -> int32 (via
/// `vmovl_s8` then `vmovl_s16`, splitting low/high halves with
/// `vget_low`/`vget_high` at each step since NEON widening
/// instructions only operate on 64-bit half-registers), converted
/// to f32, and fused-multiply-accumulated against the matching
/// activation values with `vfmaq_f32`, then horizontally summed
/// with `vaddvq_f32` (an aarch64-only reduction intrinsic) and
/// scaled by the block's shared f16 scale. Safety: caller must have
/// already checked `is_aarch64_feature_detected!("neon")`; the
/// function itself additionally asserts the buffer lengths line up,
/// same as the scalar path.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q8_0_f32_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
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
