//! frink-quant: dequantization kernels for the block-quantized tensor
//! formats used by GGUF files (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K).
//!
//! These block layouts are a public, widely documented convention
//! (originated in ggml). The functions here are independent
//! implementations written against that public layout description, not
//! copied from any other project's source. Q4_K and Q6_K in particular
//! are the dominant real-world GGUF quantization formats (most
//! published checkpoints ship as Q4_K_M or similar K-quant mixes, not
//! the legacy Q4_0/Q8_0 formats). These are checked against independent
//! Python cross-validation, following the same discipline as
//! `frink-models`'
//! GGUF-roundtrip tests.

#![warn(clippy::undocumented_unsafe_blocks)]

mod act_quant;
pub use act_quant::{
    quantize_activations_q8, quantize_activations_q8_k, Q8Activations, Q8KActivations,
};
pub mod encode;
pub use encode::q4_0::{encode_block_q4_0, encode_row_q4_0};
pub use encode::q4_k::{encode_block_q4_k, encode_row_q4_k};
pub use encode::q5_k::{encode_block_q5_k, encode_row_q5_k};
pub use encode::q6_k::{encode_block_q6_k, encode_row_q6_k, probe_q6_k_group};
pub use encode::{encode_block_q8_0, encode_row_q8_0};

pub mod iq4_xs_q8;
/// ggml's one- and two-bit formats, `Q1_0`, `Q2_0` and `TQ2_0`.
pub mod low_bit;
pub mod nvfp4;
/// The base-3 trit formats, ggml's `TQ1_0` and PrismML's `PTQ1_0`.
pub mod ternary;
pub mod tie_order;
pub use iq4_xs_q8::{dot_iq4_xs_q8_k, dot_iq4_xs_q8_k_scalar};
pub mod fingerprint;
pub mod iq_q8k;
pub use iq_q8k::{
    dot_iq1_m_q8_k, dot_iq1_m_q8_k_scalar, dot_iq1_s_q8_k, dot_iq1_s_q8_k_scalar, dot_iq2_s_q8_k,
    dot_iq2_s_q8_k_scalar, dot_iq2_xs_q8_k, dot_iq2_xs_q8_k_scalar, dot_iq2_xxs_q8_k,
    dot_iq2_xxs_q8_k_scalar, dot_iq3_s_q8_k, dot_iq3_s_q8_k_scalar, dot_iq3_xxs_q8_k,
    dot_iq3_xxs_q8_k_scalar, dot_tq1_0_q8_k, dot_tq1_0_q8_k_scalar, dot_tq2_0_q8_k,
    dot_tq2_0_q8_k_scalar,
};
pub mod ggml_q8_0_mul_mat;
#[cfg(test)]
mod ggml_vectors;
pub mod ggml_x86_q8_0;
pub use ggml_x86_q8_0::dot_q8_0_q8_avx2_order;
pub mod legacy_q8;
pub use legacy_q8::{
    dot_iq4_nl_q8, dot_iq4_nl_q8_repacked, dot_iq4_nl_q8_scalar, dot_mxfp4_q8,
    dot_mxfp4_q8_repacked, dot_mxfp4_q8_scalar, dot_q5_0_q8, dot_q5_0_q8_scalar, q8_lut_repacked,
};
pub mod kquant_vec_dot;
pub use kquant_vec_dot::{
    dot_q4_k_q8_scalar, dot_q5_k_q8_scalar, dot_q6_k_q8_scalar, q4_k_q8_batch_dot, Q6KClose,
};
pub mod q4_1_q8_1;
pub mod q5_1_q8_1;
pub use q5_1_q8_1::dot_q5_1_q8;
pub mod q8_1_x86_order;
pub use q4_1_q8_1::{
    dot_q4_1_q8, dot_q4_1_q8_1_pair_form, dot_q4_1_q8_1_scalar, q4_1_q8_1_batch_dot,
};
pub mod q2_q3_k_q8;
pub use q2_q3_k_q8::{dot_q2_k_q8_k, dot_q2_k_q8_k_scalar, dot_q3_k_q8_k, dot_q3_k_q8_k_scalar};
pub mod iq_tables;
/// ggml-produced golden vectors for the IQ2_XS/IQ2_S/IQ3_S/IQ1_M
/// kernels. Test-only: a ~60 KB data blob has no business in a release
/// build, and nothing outside the tests reads it.
#[cfg(test)]
mod iq_tier_goldens;
pub mod repack;

pub use repack::{
    gemm_q4_0x4_group, gemm_q4_0x4_group_x4, gemm_q4_0x4_group_x4_on, gemm_q4_kx8_group,
    gemm_q4_kx8_group_x4, gemm_q4_kx8_group_x4_on, gemm_q5_kx8_group, gemm_q5_kx8_group_x4,
    gemm_q5_kx8_group_x4_on, gemm_q6_kx8_group, gemm_q6_kx8_group_x4, gemm_q6_kx8_group_x4_on,
    gemm_q8_0x4_group, gemm_q8_0x4_group_x4, gemm_q8_0x4_group_x4_on, gemv_q4_0x4_group,
    gemv_q4_kx8_group, gemv_q4_kx8_group_x4_on, gemv_q4_kx8_q8_k, gemv_q5_kx8_group,
    gemv_q5_kx8_group_x4_on, gemv_q5_kx8_q8_k, gemv_q6_kx8_group, gemv_q6_kx8_group_x4_on,
    gemv_q6_kx8_q8_k, gemv_q8_0x4_group, gemv_q8_0x4_q8_0, interleaved_gemm_is_accelerated,
    make_block_q4_0x4, make_block_q4_kx8, make_block_q5_kx8, make_block_q6_kx8, make_block_q8_0x4,
    pack_q4_0_matrix_x4, pack_q4_k_matrix_x8, pack_q5_k_matrix_x8, pack_q6_k_matrix_x8,
    pack_q8_0_matrix_x4, preferred_interleave, prepare_q8_acts_x4, prepare_q8_k_acts_x4,
    q4_0x4_gemm_uses_acts_x4, q4_0x4_interleave, q4_kx8_gemm_uses_acts_x4, q4_kx8_interleave,
    q5_kx8_gemm_uses_acts_x4, q5_kx8_interleave, q6_kx8_gemm_uses_acts_x4, q6_kx8_interleave,
    q8_0x4_gemm_uses_acts_x4, q8_0x4_groups, q8_0x4_interleave, x4_gemm_serves_matvec, AccelX4,
    Q8ActsX4, Q8KActsX4, Q4_0X4_BLOCK_BYTES, Q4_0X4_GEMM_NC, Q4_0X4_INTERLEAVE, Q4_0X4_NROWS,
    Q4_KX8_BLOCK_BYTES, Q4_KX8_GEMM_NC, Q4_KX8_NROWS, Q5_KX8_BLOCK_BYTES, Q5_KX8_GEMM_NC,
    Q5_KX8_NROWS, Q6_KX8_BLOCK_BYTES, Q6_KX8_GEMM_NC, Q6_KX8_NROWS, Q8K_ACTS_X4_NC,
    Q8_0X4_BLOCK_BYTES, Q8_0X4_GEMM_NC, Q8_0X4_INTERLEAVE, Q8_0X4_NROWS,
};

use half::f16;

/// Q8_0: 32 int8 values sharing one f16 scale. 34 bytes per block.
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_0_BLOCK_ELEMS: usize = 32;

/// Q4_0: 32 packed 4-bit values (16 bytes) sharing one f16 scale. 18 bytes per block.
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const Q4_0_BLOCK_ELEMS: usize = 32;

/// Q4_1: like Q4_0 but asymmetric -- an f16 scale `d` *and* an f16 min
/// `m` (value = `q*d + m`, no `-8` bias), 32 packed 4-bit values.
/// Layout: d(2) + m(2) + qs(16) = 20 bytes. Verified against real
/// `ggml-common.h`/`ggml-quants.c` source, not guessed.
pub const Q4_1_BLOCK_BYTES: usize = 20;
pub const Q4_1_BLOCK_ELEMS: usize = 32;

/// Q5_0: like Q4_0 (single f16 scale `d`, symmetric `-16` bias) but
/// each element gets a 5th bit from a 4-byte `qh` bitplane. Layout:
/// d(2) + qh(4) + qs(16) = 22 bytes.
pub const Q5_0_BLOCK_BYTES: usize = 22;
pub const Q5_0_BLOCK_ELEMS: usize = 32;

/// Q5_1: Q5_0's 5th-bit scheme combined with Q4_1's asymmetric `d`+`m`
/// (no bias subtraction). Layout: d(2) + m(2) + qh(4) + qs(16) = 24
/// bytes.
pub const Q5_1_BLOCK_BYTES: usize = 24;
pub const Q5_1_BLOCK_ELEMS: usize = 32;

/// Q8_1: like Q8_0 (32 signed 8-bit values, one f16 scale `d`) plus an
/// extra f16 field `s` that upstream ggml uses only as a precomputed
/// per-block sum for its own fused SIMD dot-product kernels -- not
/// needed for correct dequantization, since `y = qs*d` is unaffected
/// by it. Layout: d(2) + s(2) + qs(32) = 36 bytes.
pub const Q8_1_BLOCK_BYTES: usize = 36;
pub const Q8_1_BLOCK_ELEMS: usize = 32;

/// The randomized Hadamard rotation the 4-bit KV wire applies to K
/// before quantizing it.
pub mod kv_rotation;

/// Metal `FRINK_CTK=q4` KV block: 32 elems → f16 scale + 16 nibble bytes.
pub const Q4_KV_GROUP: usize = 32;
pub const Q4_KV_BLOCK_BYTES: usize = 18;

/// Metal `FRINK_CTK=fp8` KV block: 32 elems → f16 scale + 32 E4M3-ish bytes.
/// Codes are absmax-scaled int8 in [-127,127] (portable stand-in for E4M3).
pub const FP8_KV_GROUP: usize = 32;
pub const FP8_KV_BLOCK_BYTES: usize = 34;

/// Pack f32 into Metal 4-bit KV blocks (no rotation).
pub fn pack_q4_kv_blocks(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % Q4_KV_GROUP, 0);
    let n_blocks = x.len() / Q4_KV_GROUP;
    let mut out = vec![0u8; n_blocks * Q4_KV_BLOCK_BYTES];
    for b in 0..n_blocks {
        let chunk = &x[b * Q4_KV_GROUP..(b + 1) * Q4_KV_GROUP];
        let amax = chunk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let bits = f16::from_f32(scale).to_le_bytes();
        let dst = &mut out[b * Q4_KV_BLOCK_BYTES..(b + 1) * Q4_KV_BLOCK_BYTES];
        dst[0] = bits[0];
        dst[1] = bits[1];
        for i in 0..16 {
            let q0 = (chunk[i * 2] * inv).round().clamp(-8.0, 7.0) as i8;
            let q1 = (chunk[i * 2 + 1] * inv).round().clamp(-8.0, 7.0) as i8;
            dst[2 + i] = ((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4);
        }
    }
    out
}

/// Unpack [`pack_q4_kv_blocks`].
pub fn unpack_q4_kv_blocks(bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    if !bytes.len().is_multiple_of(Q4_KV_BLOCK_BYTES) {
        return Err(QuantError::Misaligned(bytes.len(), Q4_KV_BLOCK_BYTES));
    }
    let n_blocks = bytes.len() / Q4_KV_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * Q4_KV_GROUP);
    for b in 0..n_blocks {
        let block = &bytes[b * Q4_KV_BLOCK_BYTES..(b + 1) * Q4_KV_BLOCK_BYTES];
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        for i in 0..16 {
            let byte = block[2 + i];
            let q0 = ((byte & 0x0f) as i8) << 4 >> 4;
            let q1 = ((byte >> 4) as i8) << 4 >> 4;
            out.push(q0 as f32 * scale);
            out.push(q1 as f32 * scale);
        }
    }
    Ok(out)
}

/// Pack f32 into Metal fp8-style KV blocks (scaled int8, Q8_0-compatible layout).
pub fn pack_fp8_kv_blocks(x: &[f32]) -> Vec<u8> {
    // Same wire layout as Q8_0 — reuse for host upload/download.
    quantize_q8_0(x)
}

/// Unpack [`pack_fp8_kv_blocks`].
pub fn unpack_fp8_kv_blocks(bytes: &[u8]) -> Result<Vec<f32>, QuantError> {
    dequant_q8_0(bytes)
}

/// Q4_K: a 256-element super-block, split into 8 32-element sub-blocks,
/// each with its own 6-bit scale and 6-bit min (packed into 12 bytes),
/// plus one shared f16 scale-of-scales `d` and scale-of-mins `dmin`.
/// Layout: d(2) + dmin(2) + scales(12) + qs(128) = 144 bytes.
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q4_K_BLOCK_ELEMS: usize = 256;
const Q4_K_SCALE_BYTES: usize = 12;

/// Q5_K: the same 8-sub-blocks-of-32 / 6-bit-scale-and-min layout as
/// Q4_K (same 12-byte packed scales, same unpacking), but each element
/// gets a 5th bit from a separate 32-byte `qh` bitplane (one bit per
/// element, 256 bits total) instead of Q4_K's plain 4-bit nibble.
/// Layout: d(2) + dmin(2) + scales(12) + qh(32) + qs(128) = 176 bytes.
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q5_K_BLOCK_ELEMS: usize = 256;

/// Q6_K: a 256-element super-block, split into 16 16-element sub-blocks
/// each with its own signed 8-bit scale, plus one shared f16
/// super-block scale `d`. Layout: ql(128) + qh(64) + scales(16) + d(2)
/// = 210 bytes.
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q6_K_BLOCK_ELEMS: usize = 256;

/// Q2_K: a 256-element super-block, 16 sub-blocks of 16, each with its
/// own 4-bit scale and 4-bit min packed one byte per sub-block (not
/// Q4_K's cross-byte 6-bit packing -- a real, verified difference, not
/// assumed), plus one shared f16 super-block scale `d` and f16
/// super-block min-scale `dmin`. Layout: scales(16) + qs(64) + d(2) +
/// dmin(2) = 84 bytes -- note `d`/`dmin` come *after* `scales`/`qs`,
/// the opposite field order from every other K-quant format here,
/// verified directly against real `ggml-common.h`/`ggml-quants.c`
/// source (`block_q2_K`, `dequantize_row_q2_K`).
pub const Q2_K_BLOCK_BYTES: usize = 84;
pub const Q2_K_BLOCK_ELEMS: usize = 256;
const Q2_K_SCALE_BYTES: usize = 16;

/// Q3_K: a 256-element super-block, 16 sub-blocks of 16, each with its
/// own signed 6-bit scale (packed via a byte-wise interleaving scheme
/// across 12 bytes, verified against `dequantize_row_q3_K`'s real
/// `aux[]` unpacking -- see `q3_k_unpack_scales`'s doc comment), a
/// 3-bit value per element (2 low bits from `qs`, 1 high bit from
/// `hmask`, centered by `-4` when the high bit is *clear*), scaled by
/// one shared f16 `d`. Layout: hmask(32) + qs(64) + scales(12) + d(2)
/// = 110 bytes.
pub const Q3_K_BLOCK_BYTES: usize = 110;
pub const Q3_K_BLOCK_ELEMS: usize = 256;
const Q3_K_SCALE_BYTES: usize = 12;

#[derive(Debug, thiserror::Error)]
pub enum QuantError {
    #[error("buffer length {0} is not a multiple of the block size {1}")]
    Misaligned(usize, usize),
    #[error("MXFP4 packed buffer is {0} bytes but scales buffer implies {1} bytes ({1} = scales.len() * MXFP4_GROUP_SIZE / 2)")]
    Mxfp4RowMismatch(usize, usize),
}

mod int_dot;
mod iq4_mxfp4_f32;
mod iq_f32;
mod kquant_f32;
mod legacy_f32;
mod low_k_f32;
pub use int_dot::*;
pub use iq4_mxfp4_f32::*;
pub use iq_f32::*;
pub use kquant_f32::*;
pub use legacy_f32::*;
pub use low_k_f32::*;

#[cfg(target_arch = "x86_64")]
mod simd_x86;

/// ARM NEON kernels, mirroring `simd_x86`'s structure and math exactly
/// (same block layouts, same bias/scale handling) but using NEON's
/// 128-bit vectors: 16 int8 lanes per load instead of AVX2's 32-lane
/// (4x8) processing, widened in two steps (int8 -> int16 -> int32) via
/// `vmovl_*` rather than AVX2's single-step `_mm256_cvtepi8_epi32`,
/// since NEON has no direct int8-to-int32 widen instruction. NEON is
/// part of the aarch64 baseline ISA (unlike AVX2 on x86_64, which is
/// optional), so `is_aarch64_feature_detected!` is expected to always
/// return true on real aarch64 hardware -- kept for the same "detect,
/// don't assume" discipline the AVX2 dispatch uses, and so this
/// degrades gracefully if ever compiled for a hypothetical NEON-less
/// aarch64 target.
#[cfg(target_arch = "aarch64")]
mod simd_aarch64;

#[cfg(test)]
mod tests;

/// Panics unless `x` has an element for each one `row` encodes.
///
/// The SIMD dots load `x` through raw pointers, as far as the row goes.
/// The safe functions over them call this first, in release too.
#[inline]
pub(crate) fn assert_covers(row: &[u8], block_bytes: usize, block_elems: usize, x: &[f32]) {
    let needed = row.len() / block_bytes * block_elems;
    assert!(
        x.len() >= needed,
        "{} elements of x for a row of {needed}",
        x.len()
    );
}
