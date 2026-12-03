//! The Q4_0 encoder: ggml's `quantize_row_q4_0_ref`
//! (`ggml/src/ggml-quants.c:110` at the pin, `ee467158`) and, with an
//! importance matrix, `quantize_row_q4_0_impl` (`:2080`), byte for byte.
//!
//! `frink quantize` writes Q4_0 for two reasons: `--type q4_0`, and the
//! unused `attn_k` / `attn_v` of a shared-KV layer (Gemma 3n, Gemma 4),
//! which `llama-quantize` writes as Q4_0 under every target (#768).
//!
//! A block is 32 weights: an f16 scale `d` and 32 4-bit codes, the
//! first 16 weights in the low nibbles and the last 16 in the high
//! ones. Without an imatrix the scale is not a least-squares fit:
//!
//! * `max` is the SIGNED value of the largest magnitude, the first one
//!   on a tie (`amax < |v|`, strict). `d = max / -8`, a divide, so the
//!   code for `max` itself is 0 and the opposite extreme rounds to 16,
//!   which the `MIN(15, ...)` clamp takes back to 15.
//! * Each weight is scaled by the reciprocal `id = 1/d` and coded as
//!   `(int8_t)(x*id + 8.5f)`: a truncation of `x*id + 8.5`, which is
//!   round-half-up of `x*id`, not `nearest_int`'s half-to-even. Two
//!   separate C statements, so no build contracts `x*id + 8.5` into one
//!   fused multiply-add, and this file does not either.
//! * An all-zero block stores `d = -0.0` (`0.0 / -8`) and every code 8.
//!
//! With an imatrix (`quantize_q4_0` with `quant_weights`), each block is
//! [`make_qx_quants`] with `nmax = 8` over the weights
//! `qw[j] * sqrt(sigma2 + x[j]^2)`, `sigma2` the row's mean square. Those
//! two sums follow the same contraction rule as the K-quant imatrix
//! weights in [`super::fit`] (`mul_add`), and the fit is the one
//! transcription the K-quants use, not a second copy.

use half::f16;

use super::fit::make_qx_quants;
use crate::{Q4_0_BLOCK_BYTES, Q4_0_BLOCK_ELEMS};

/// `nmax` for the imatrix fit: codes `-8..=7`, stored `+8`.
const NMAX: i32 = 8;

/// `rmse_type` `quantize_row_q4_0_impl` passes; with a weight array the
/// weight is the array's, so this only selects the search.
const RMSE_TYPE: i32 = 1;

/// `MIN(15, (int8_t)(x + 8.5f))` for one scaled weight. Rust's `as i8`
/// truncates toward zero like the C cast and saturates where the C is
/// undefined; `|x| <= 8` plus an ulp for every finite block, so the
/// argument stays in `[0.5, 16.5]` and the two agree. NaN is 0 in both
/// (arm64's `fcvtzs`).
#[inline]
fn code(x: f32) -> u8 {
    ((x + 8.5) as i8).min(15) as u8
}

/// Encodes one Q4_0 block and appends its [`Q4_0_BLOCK_BYTES`] bytes.
pub fn encode_block_q4_0(block: &[f32; Q4_0_BLOCK_ELEMS], out: &mut Vec<u8>) {
    let mut amax = 0f32;
    let mut max = 0f32;
    for &v in block {
        // Strict: the FIRST weight of the largest magnitude sets the
        // sign of `d`.
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    let half = Q4_0_BLOCK_ELEMS / 2;
    for j in 0..half {
        let lo = code(block[j] * id);
        let hi = code(block[half + j] * id);
        out.push(lo | (hi << 4));
    }
}

/// One block through `quantize_row_q4_0_impl`'s imatrix fit.
fn encode_block_q4_0_weighted(
    block: &[f32; Q4_0_BLOCK_ELEMS],
    qw: &[f32; Q4_0_BLOCK_ELEMS],
    sigma2: f32,
    out: &mut Vec<u8>,
) {
    let mut weight = [0f32; Q4_0_BLOCK_ELEMS];
    for ((w, &q), &x) in weight.iter_mut().zip(qw).zip(block) {
        // `qw[j] * sqrtf(sigma2 + xb[j]*xb[j])`, the sum contracted.
        *w = q * x.mul_add(x, sigma2).sqrt();
    }
    let mut l = [0i8; Q4_0_BLOCK_ELEMS];
    let d = make_qx_quants(block, &mut l, NMAX, RMSE_TYPE, Some(&weight));
    out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
    let half = Q4_0_BLOCK_ELEMS / 2;
    for j in 0..half {
        // `L[j] | (L[j+16] << 4)`: both in `0..=15`.
        out.push(l[j] as u8 | ((l[half + j] as u8) << 4));
    }
}

/// Encodes one row into Q4_0 blocks, appending to `out`. `qw` is the
/// row's importance weights, one per column, or `None`.
///
/// `None` when the row is not a whole number of blocks or `qw` is not
/// one weight per column: ggml asserts the first, and its Q4_0 has no
/// smaller type to fall back to, so a ragged row is a refusal, never a
/// padded block.
pub fn encode_row_q4_0(src: &[f32], qw: Option<&[f32]>, out: &mut Vec<u8>) -> Option<()> {
    let (blocks, rest) = src.as_chunks::<Q4_0_BLOCK_ELEMS>();
    if !rest.is_empty() {
        return None;
    }
    out.reserve(blocks.len() * Q4_0_BLOCK_BYTES);
    let Some(qw) = qw else {
        for block in blocks {
            encode_block_q4_0(block, out);
        }
        return Some(());
    };
    if qw.len() != src.len() {
        return None;
    }
    let (qw_blocks, _) = qw.as_chunks::<Q4_0_BLOCK_ELEMS>();
    // `sum_x2 += x[j]*x[j]` over the whole row, contracted.
    let sum_x2 = src.iter().fold(0f32, |s, &x| x.mul_add(x, s));
    let sigma2 = sum_x2 / src.len() as f32;
    for (block, q) in blocks.iter().zip(qw_blocks) {
        encode_block_q4_0_weighted(block, q, sigma2, out);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dequant_q4_0;

    /// The xorshift stream the Q8_0 golden uses, with a seed, so the C
    /// harness below builds the same input.
    fn sample(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    /// Four blocks that each pin one branch of the reference:
    ///
    /// 0. the largest magnitude is negative, so `d > 0`;
    /// 1. `+0.4` and `-0.4` tie and the first (`+0.4`) sets the sign;
    /// 2. all zero: `d = -0.0` and every code 8;
    /// 3. `-0.32` then `+0.32`: the second codes to 16 and the clamp
    ///    takes it to 15.
    fn crafted() -> Vec<f32> {
        let mut c = vec![0f32; 128];
        for i in 0..32 {
            c[i] = 0.01 * (i as f32 - 10.0);
            c[32 + i] = 0.003 * (i % 7) as f32;
            c[96 + i] = 0.02 * (i as f32 - 16.0);
        }
        c[5] = -0.5;
        c[32 + 3] = 0.4;
        c[32 + 20] = -0.4;
        c[96 + 31] = 0.32;
        c
    }

    /// The imatrix input: two rows of 64 and one weight per column.
    fn weighted_input() -> (Vec<f32>, Vec<f32>) {
        let x = sample(128, 0x9e37_79b9);
        let qw = (0..64).map(|i| 0.25 + ((i * 37) % 11) as f32).collect();
        (x, qw)
    }

    // The goldens are the pin's own encoder: a C harness linked against
    // `libggml-base` built at `ee467158` (release, `GGML_NATIVE=OFF`)
    // calls `quantize_row_q4_0_ref` on `sample(128, 0x12345678)` and on
    // `crafted()`, and `quantize_q4_0(y, dst, 2, 64, qw)` on
    // `weighted_input()`, the entry `ggml_quantize_chunk` takes for
    // `llama-quantize --imatrix`.

    const NOISE_GOLDEN: [u8; 4 * Q4_0_BLOCK_BYTES] = [
        0xcc, 0xaf, 0x38, 0x1f, 0x1c, 0xc8, 0xd9, 0x1e, 0xe7, 0x34, 0x03, 0x1c, 0x59, 0x4b, 0x10,
        0xbd, 0xf7, 0x00, 0xd9, 0xaf, 0x94, 0xf3, 0x77, 0x46, 0xd8, 0x93, 0x82, 0x38, 0x8a, 0x42,
        0xe9, 0x9c, 0x0d, 0x5e, 0x4d, 0xfe, 0xe4, 0xaf, 0x37, 0x49, 0xc9, 0x77, 0x9e, 0xb8, 0x22,
        0xb7, 0xe6, 0x18, 0xe1, 0xf7, 0x98, 0x87, 0xb7, 0x0f, 0xd5, 0x2f, 0x9c, 0xda, 0xa5, 0x8d,
        0x4d, 0x11, 0xd3, 0xde, 0x95, 0xba, 0x14, 0xd4, 0xe5, 0x60, 0xd4, 0xf9,
    ];

    const CRAFTED_GOLDEN: [u8; 4 * Q4_0_BLOCK_BYTES] = [
        0x00, 0x2c, 0x96, 0x97, 0x97, 0x97, 0xa7, 0xa0, 0xa7, 0xa8, 0xa8, 0xa8, 0xb8, 0xb8, 0xb8,
        0xb8, 0xb9, 0xb9, 0x66, 0xaa, 0x88, 0x88, 0x88, 0x80, 0xf8, 0x88, 0x88, 0x88, 0x88, 0x88,
        0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x00, 0x80, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88,
        0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x1f, 0x29, 0x80, 0x91, 0x91, 0xa2,
        0xa2, 0xb3, 0xb3, 0xc4, 0xc4, 0xd5, 0xd5, 0xe6, 0xe6, 0xf7, 0xf7, 0xf8,
    ];

    const IMATRIX_GOLDEN: [u8; 4 * Q4_0_BLOCK_BYTES] = [
        0x3f, 0x30, 0x15, 0x7e, 0x18, 0xf1, 0x8e, 0xaf, 0x8b, 0x1f, 0xba, 0x3b, 0xd2, 0x5f, 0xf7,
        0xf5, 0xb1, 0x84, 0x75, 0xb0, 0x85, 0x32, 0x61, 0xab, 0xee, 0xba, 0x45, 0x87, 0x2e, 0x99,
        0xed, 0x78, 0x94, 0x62, 0x72, 0x51, 0xcc, 0x2f, 0x93, 0x5c, 0x79, 0x6b, 0xb5, 0xfc, 0x4b,
        0x6f, 0x38, 0x96, 0xaf, 0xa2, 0x4b, 0x6b, 0x78, 0x0b, 0x6a, 0xb0, 0xef, 0xd4, 0x67, 0xaa,
        0x5e, 0xea, 0x2d, 0x75, 0x7d, 0xe3, 0x4e, 0x61, 0x24, 0xf8, 0x34, 0x48,
    ];

    #[test]
    fn q4_0_matches_ggml_quantize_row_q4_0_ref() {
        let mut got = Vec::new();
        encode_row_q4_0(&sample(128, 0x1234_5678), None, &mut got).unwrap();
        assert_eq!(got, NOISE_GOLDEN);
    }

    #[test]
    fn the_sign_tie_zero_and_clamp_branches_match_ggml() {
        let mut got = Vec::new();
        encode_row_q4_0(&crafted(), None, &mut got).unwrap();
        for (b, (g, w)) in got
            .chunks(Q4_0_BLOCK_BYTES)
            .zip(CRAFTED_GOLDEN.chunks(Q4_0_BLOCK_BYTES))
            .enumerate()
        {
            assert_eq!(g, w, "crafted block {b}");
        }
    }

    /// The imatrix path, row by row as `quantize_q4_0` walks it: each
    /// row's `sigma2` is its own.
    #[test]
    fn q4_0_with_an_imatrix_matches_ggml_quantize_q4_0() {
        let (x, qw) = weighted_input();
        let mut got = Vec::new();
        for row in x.chunks(64) {
            encode_row_q4_0(row, Some(&qw), &mut got).unwrap();
        }
        assert_eq!(got, IMATRIX_GOLDEN);
    }

    /// A real-weight-shaped row (f16-rounded gaussian, sigma 0.02) whose
    /// block 2 is a near tie in the imatrix fit, so it pins the
    /// contraction rule. Found by running 4096 such rows through both
    /// builds (`quantize_q4_0` with `qw` below): 0 of 32768 blocks differ
    /// from Homebrew's `ggml` 0.29.0 bottle, and 34 differ from the pin
    /// built locally (Apple clang 21, release), which vectorizes
    /// `sum_x2 += x*x` and `make_qx_quants`' `sumlx`/`suml2` and rounds
    /// their products. With those products rounded here, the count
    /// flips to 0 against the pin and 34 against the bottle. This file
    /// follows the bottle, as [`super::fit`] does (#750). The row pins
    /// `make_qx_quants`' `mul_add`s (red with them removed); it does not
    /// pin the `sum_x2` or `sigma2 + x*x` sites. Those two follow the
    /// disassembly: the bottle fuses both, the local release build only
    /// the second.
    const TIE_ROW_F16_BITS: [u16; 256] = [
        0xa01b, 0x976c, 0x25b2, 0x1ccd, 0xa842, 0x1d37, 0xa4be, 0xa05b, 0x239b, 0x1988, 0x1054,
        0x2632, 0x1756, 0x1866, 0x185d, 0x263f, 0x2542, 0x1f15, 0x1a58, 0x1ac9, 0x2683, 0x98fb,
        0x2904, 0xa478, 0x1be0, 0x246f, 0x16a8, 0xa614, 0x2038, 0x2398, 0x25e6, 0xa509, 0xa27b,
        0x9c72, 0x2630, 0x1f0c, 0xa29e, 0xa518, 0x1e59, 0xa6e6, 0x20fc, 0x2847, 0x2342, 0x218a,
        0x922a, 0x2966, 0x0f26, 0x1cfb, 0x24aa, 0xa0e1, 0x252f, 0x260b, 0x1c73, 0x2a37, 0x28bd,
        0x27a0, 0x9ec9, 0xa791, 0x29bd, 0x28e4, 0x2359, 0x2101, 0x21b7, 0x98da, 0x2262, 0x2758,
        0xa93c, 0x9f60, 0xa5cb, 0x9866, 0x9b62, 0x9b4a, 0x1c3b, 0xa534, 0xa5da, 0xa0e5, 0x2200,
        0x1d60, 0xa44c, 0x24c2, 0x1bf6, 0xa593, 0x1b89, 0x2012, 0x1a1d, 0x1d02, 0xa3f0, 0xa2ca,
        0x1ebf, 0xa299, 0x2778, 0x0a0d, 0x28b4, 0xa355, 0x9b2c, 0x247f, 0x1e5f, 0xa0b6, 0x9e1a,
        0x9dbc, 0xa771, 0x2732, 0xa58c, 0xa9a0, 0x2815, 0x142e, 0x291e, 0x9fe2, 0x9c85, 0x1d81,
        0x1e04, 0x1ffc, 0xa1a7, 0x215e, 0x92d9, 0x19cd, 0xa426, 0xa851, 0x2352, 0xa4f8, 0x1702,
        0xa2de, 0xa2b7, 0x261f, 0xa013, 0x9dfa, 0x2531, 0xa092, 0x20a5, 0x1836, 0x2067, 0x25c9,
        0xa888, 0xa18f, 0x9c8c, 0x21ad, 0x98e9, 0xa7a1, 0xa182, 0xa9bf, 0x25b9, 0x212d, 0x9dae,
        0x9df8, 0xa872, 0x1d5c, 0x227c, 0x21dd, 0x9fd6, 0x20a5, 0x2267, 0x24dc, 0x1b49, 0x1bfa,
        0x2c3c, 0x1c09, 0xa368, 0x2165, 0xa4f3, 0x1822, 0xa59a, 0x2092, 0x23a8, 0x2239, 0x272e,
        0x2802, 0x9f72, 0x2259, 0x9adb, 0x1d30, 0x2380, 0xa90b, 0x13d5, 0xa584, 0x2420, 0x94a4,
        0x1e97, 0x2319, 0x1531, 0xa0e8, 0xa483, 0xa70b, 0xa6c6, 0x2314, 0x2c46, 0x9d05, 0x9c43,
        0x1ebb, 0x1dc6, 0xa090, 0x2618, 0x26f7, 0x29d2, 0x9f07, 0x288b, 0xa423, 0xa463, 0x1c52,
        0x1de5, 0xa74d, 0xa093, 0xa21d, 0xa253, 0x9ae5, 0x1e8c, 0x21e6, 0x2451, 0x0234, 0xa941,
        0xa46b, 0x1838, 0x2063, 0xa918, 0xa109, 0x9e38, 0xa485, 0xa480, 0xa450, 0xa4bb, 0xa824,
        0x2851, 0x968d, 0x1f79, 0x1a6e, 0x21f8, 0x9ab2, 0x2340, 0x28a9, 0x9003, 0x9ca1, 0xa64f,
        0x1f9d, 0x2c54, 0x280d, 0x21a8, 0x215e, 0xa947, 0xa8ce, 0x257a, 0x9564, 0x2907, 0x27bc,
        0x274b, 0xa604, 0x9952, 0x168e, 0xa48d, 0xa6f3, 0xaae0, 0xa850, 0x23d2, 0x25ab, 0xa915,
        0x2025, 0xa1ca, 0x205f,
    ];
    const TIE_ROW_BOTTLE: [u8; 144] = [
        0xe0, 0x9c, 0x4a, 0x78, 0x73, 0x77, 0x3f, 0x97, 0x0c, 0xca, 0x75, 0x47, 0x88, 0xd3, 0x68,
        0x58, 0x38, 0xc3, 0x65, 0x9e, 0x5a, 0xa9, 0x54, 0x47, 0x7a, 0x0b, 0x27, 0x3c, 0x96, 0xd3,
        0x16, 0x26, 0x68, 0x61, 0x68, 0x87, 0x1c, 0x1d, 0x9a, 0x4e, 0x90, 0xa7, 0x93, 0x98, 0x57,
        0x57, 0x99, 0x54, 0xe3, 0x86, 0xfa, 0x59, 0x75, 0xcc, 0xb4, 0x1d, 0x69, 0xa6, 0x87, 0x97,
        0x53, 0x2d, 0xb4, 0x50, 0x8e, 0x68, 0x6f, 0xc7, 0x77, 0x79, 0xc9, 0x69, 0xd4, 0xa0, 0xc7,
        0x78, 0x77, 0x76, 0x9c, 0x79, 0x78, 0x67, 0x88, 0x8b, 0x19, 0x8d, 0xa6, 0x77, 0xa9, 0x89,
        0x39, 0xa0, 0x7b, 0x67, 0x86, 0x97, 0xa5, 0xb4, 0xb9, 0x66, 0x08, 0x97, 0x96, 0x7d, 0x78,
        0x9b, 0x56, 0x58, 0xe2, 0x9d, 0xf0, 0xb9, 0x82, 0x7b, 0xfb, 0xa7, 0x97, 0xbd, 0xba, 0xba,
        0xba, 0xe9, 0x27, 0x86, 0x75, 0x78, 0x49, 0xa0, 0x37, 0x48, 0x56, 0xb4, 0x88, 0x89, 0xab,
        0xb7, 0xe0, 0xc4, 0x67, 0x57, 0xdd, 0x7c, 0x95, 0x78,
    ];
    const TIE_BLOCK_PIN_RELEASE: [u8; Q4_0_BLOCK_BYTES] = [
        0x1a, 0x1d, 0x9b, 0x4e, 0x90, 0xa7, 0x93, 0x98, 0x57, 0x57, 0x99, 0x54, 0xe3, 0x86, 0xfa,
        0x59, 0x75, 0xcc,
    ];

    fn tie_row_weights() -> Vec<f32> {
        (0..256)
            .map(|i| 0.05 + 0.2 * ((i * 29) % 17) as f32)
            .collect()
    }

    #[test]
    fn the_imatrix_fit_contracts_where_the_bottle_does() {
        let x: Vec<f32> = TIE_ROW_F16_BITS
            .iter()
            .map(|&b| f16::from_bits(b).to_f32())
            .collect();
        let mut got = Vec::new();
        encode_row_q4_0(&x, Some(&tie_row_weights()), &mut got).unwrap();
        assert_eq!(got, TIE_ROW_BOTTLE);
        // And the row tells the two rules apart.
        assert_ne!(&got[36..54], &TIE_BLOCK_PIN_RELEASE[..]);
    }

    #[test]
    fn a_ragged_row_or_a_short_imatrix_is_refused() {
        let mut out = Vec::new();
        assert!(encode_row_q4_0(&[0.5; 33], None, &mut out).is_none());
        assert!(encode_row_q4_0(&[0.5; 32], Some(&[1.0; 31]), &mut out).is_none());
        assert!(out.is_empty());
    }

    /// Round trip through this crate's reader. The step is `|d|`;
    /// round-half-up costs at most `|d|/2`, the f16 scale `2^-11`
    /// relative times `|q - 8| <= 8`, and the clamp moves the opposite
    /// extreme by at most one step.
    #[test]
    fn dequantizing_what_this_encodes_lands_within_a_step() {
        let x = sample(8 * Q4_0_BLOCK_ELEMS, 0x0bad_cafe);
        let mut bytes = Vec::new();
        encode_row_q4_0(&x, None, &mut bytes).unwrap();
        let back = dequant_q4_0(&bytes).unwrap();
        for (chunk, got) in x.chunks(32).zip(back.chunks(32)) {
            let amax = chunk.iter().fold(0f32, |a, &b| a.max(b.abs()));
            let step = amax / 8.0;
            let bound = step * (1.0 + 8.0 * 2f32.powi(-11));
            for (&want, &have) in chunk.iter().zip(got) {
                assert!((want - have).abs() <= bound, "{want} -> {have}");
            }
        }
    }
}
