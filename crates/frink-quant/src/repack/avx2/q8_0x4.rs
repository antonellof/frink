use crate::repack::common::*;
use crate::repack::q8_0x4::*;
use crate::Q8_0_BLOCK_ELEMS;
use std::arch::x86_64::*;

use super::{bcast8, f16x_to_f32};

/// AVX2 GEMM: one `block_q8_0x4` row-group (4 rows) against a quad of up
/// to four Q8_0 activations, each output in ggml's x86 order
/// ([`crate::ggml_x86_q8_0`]). Bit for bit its scalar twin
/// [`crate::repack::q8_0x4::gemm_q8_0x4_acts_x4_avx2_order`].
///
/// # Lane mapping
///
/// llama.cpp has **no** x86 Q8_0 repack (`arch/x86/repack.cpp` repacks
/// Q8_0 nowhere), so the cell to reproduce is `ggml_vec_dot_q8_0_q8_0`'s
/// AVX2 body, which `tinyBLAS_Q0_AVX` matches for a batch: per block,
/// eight `i32` lanes of four consecutive products each, fused as f32
/// into an eight-lane accumulator with `d_w * d_a`, closed by `hsum`.
/// The signed dot is ggml's idiom for AVX2 without VNNI:
///
/// ```text
/// ax = _mm256_sign_epi8(x, x);   // |weight|, an unsigned operand
/// sy = _mm256_sign_epi8(y, x);   // activation, signed by the weight
/// madd(maddubs(ax, sy), ones)
/// ```
///
/// The interleaved layout puts one row's 8-byte run per 8 bytes, so one
/// 32-byte load of run `k` covers all four rows and [`bcast8`] puts one
/// activation's run opposite them; `madd` then leaves `i32` lanes `2t`,
/// `2t+1` holding row `t`'s products `8k..8k+3` and `8k+4..8k+7`, which
/// are ggml's lanes `2k` and `2k+1` of that row. A 4x4 transpose of the
/// four runs' 64-bit pairs gives each row its eight lanes in order.
///
/// # Why `-128` cannot reach the sign trick
///
/// `_mm256_sign_epi8(y, x)` negates `y` where `x` is negative, and
/// negating `-128` wraps to itself. Both sides here are ggml-shaped int8:
/// [`crate::quantize_activations_q8`] clamps to `+-127` and
/// [`crate::prepare_q8_acts_x4`] `debug_assert`s that the quad it hands
/// over holds no `-128`, so the negated operand is always in range. The
/// magnitude operand may be `-128` and is fine: `|-128|` reads back as
/// unsigned `128`, and `128 * 127 * 2 = 32512` still fits `i16`.
///
/// # Safety
/// The caller checked `avx2` and `fma`; `packed` holds `n_cols / 32`
/// interleaved blocks and `tile` the same number per activation.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemm_q8_0x4_q8_0_avx2(
    packed: &[u8],
    tile: &Q8ActsX4,
    n_cols: usize,
    out: &mut [f32],
) {
    let nb = n_cols / Q8_0_BLOCK_ELEMS;
    let na = tile.na;
    assert!(packed.len() >= nb * Q8_0X4_BLOCK_BYTES);
    assert!(tile.qs.len() >= nb * Q8_0_BLOCK_ELEMS * 4 && tile.d.len() >= nb * 4);
    assert!(na <= Q8K_ACTS_X4_NC && out.len() >= Q8_0X4_NROWS * na);
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[_mm256_setzero_ps(); Q8_0X4_NROWS]; Q8K_ACTS_X4_NC];

    for l in 0..nb {
        // SAFETY: block `l` and its activations are in range (asserted).
        let blk = packed.as_ptr().add(l * Q8_0X4_BLOCK_BYTES);
        let dw = f16x_to_f32(blk, Q8_0X4_NROWS);
        let qs = blk.add(8);
        let acts = tile.qs.as_ptr().add(l * Q8_0_BLOCK_ELEMS * 4);

        for a in 0..na {
            let mut r = [_mm256_setzero_si256(); Q8_0_BLOCK_ELEMS / 8];
            for (k, rk) in r.iter_mut().enumerate() {
                let w = _mm256_loadu_si256(qs.add(k * 32) as *const __m256i);
                // Canonical element `e = k * 8 + i` lives at run `k`,
                // quad row `a`, lane `i`.
                let av = bcast8(acts.add(k * 32 + a * 8));
                let ax = _mm256_sign_epi8(w, w);
                let sy = _mm256_sign_epi8(av, w);
                *rk = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
            }
            // `r[k]` as four 64-bit pairs, one per row; row `t` wants
            // `[r0.t, r1.t, r2.t, r3.t]`.
            let t0 = _mm256_unpacklo_epi64(r[0], r[1]);
            let t1 = _mm256_unpackhi_epi64(r[0], r[1]);
            let t2 = _mm256_unpacklo_epi64(r[2], r[3]);
            let t3 = _mm256_unpackhi_epi64(r[2], r[3]);
            let rows = [
                _mm256_permute2x128_si256(t0, t2, 0x20),
                _mm256_permute2x128_si256(t1, t3, 0x20),
                _mm256_permute2x128_si256(t0, t2, 0x31),
                _mm256_permute2x128_si256(t1, t3, 0x31),
            ];
            let da = tile.d[l * 4 + a];
            for (j, row) in rows.into_iter().enumerate() {
                acc[a][j] = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw[j] * da),
                    _mm256_cvtepi32_ps(row),
                    acc[a][j],
                );
            }
        }
    }

    for a in 0..na {
        for j in 0..Q8_0X4_NROWS {
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc[a][j]);
            out[j * na + a] = crate::ggml_x86_q8_0::hsum8(lanes);
        }
    }
}
