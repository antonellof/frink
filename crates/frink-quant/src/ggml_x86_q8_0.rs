//! A Q8_0 row against Q8_0 activations in the order ggml's x86 AVX2
//! build adds it, as scalar arithmetic: the twin every AVX2 Q8_0 kernel
//! here is held to, bit for bit.
//!
//! On x86 the pin repacks no Q8_0 weight (`ggml_repack_get_optimal_repack_type`
//! offers `q8_0_4x4` and `q8_0_4x8` to NEON only), so a Q8_0 matmul is
//! `ggml_vec_dot_q8_0_q8_0` for a decode token (`arch/x86/quants.c`)
//! and `tinyBLAS_Q0_AVX` for a batch `llamafile_sgemm` takes
//! (`llamafile/sgemm.cpp`). Both close a cell the same way:
//!
//! - each block's 32 products fold into eight `i32` lanes,
//!   `_mm256_madd_epi16(maddubs(|w|, sign(a, w)), 1)`: lane `l` is the
//!   exact sum of products `4l..4l+3`;
//! - the lanes, as f32, are fused into an eight-lane f32 accumulator
//!   with the block's `d_w * d_a` (one f32 product);
//! - the accumulator closes with `hsum_float_8` / `hsum`: high half plus
//!   low half, then `movehl` and `movehdup`.
//!
//! Summing a block's 32 products to one integer first, or scaling the
//! sum outside the fused add, rounds differently (#759: the
//! `inkling2_loop_metal_tiny` fixture decoded WRONG on x86 with it).

use crate::{Q8Activations, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use half::f16;

/// `hsum_float_8` (`arch/x86/quants.c`) and `tinyBLAS`'s `hsum`
/// (`sgemm.cpp`): high half plus low half, then `movehl`, then
/// `movehdup`.
pub fn hsum8(c: [f32; 8]) -> f32 {
    let t = [c[4] + c[0], c[5] + c[1], c[6] + c[2], c[7] + c[3]];
    (t[0] + t[2]) + (t[1] + t[3])
}

/// The eight lane sums of one block: lane `l` is `Σ w[e]·a[e]` over
/// `e` in `4l..4l+3`, exact in `i32`.
pub fn block_lanes(w: &[i8], a: impl Fn(usize) -> i8) -> [i32; 8] {
    std::array::from_fn(|l| {
        (4 * l..4 * l + 4)
            .map(|e| i32::from(w[e]) * i32::from(a(e)))
            .sum()
    })
}

/// Fuses one block's lanes into the accumulator with scale `d`
/// (`_mm256_fmadd_ps(d, q, acc)`).
pub fn fuse_block(acc: &mut [f32; 8], d: f32, lanes: [i32; 8]) {
    for (c, s) in acc.iter_mut().zip(lanes) {
        *c = d.mul_add(s as f32, *c);
    }
}

/// `ggml_vec_dot_q8_0_q8_0` on x86 AVX2 + FMA: the scalar twin of
/// [`crate::dot_q8_0_q8`]'s AVX2 kernel.
pub fn dot_q8_0_q8_avx2_order(row_bytes: &[u8], act: &Q8Activations) -> f32 {
    debug_assert_eq!(row_bytes.len() % Q8_0_BLOCK_BYTES, 0);
    debug_assert_eq!(row_bytes.len() / Q8_0_BLOCK_BYTES, act.n_blocks());
    let mut acc = [0f32; 8];
    for (b, block) in row_bytes
        .as_chunks::<Q8_0_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let dw = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let w: Vec<i8> = block[2..].iter().map(|&q| q as i8).collect();
        let base = b * Q8_0_BLOCK_ELEMS;
        let lanes = block_lanes(&w, |e| act.q[base + e]);
        fuse_block(&mut acc, dw * act.d[b], lanes);
    }
    hsum8(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dot_q8_0_q8_scalar, quantize_activations_q8};

    fn row(n_blocks: usize, seed: i32) -> Vec<u8> {
        let mut w = Vec::new();
        for b in 0..n_blocks {
            let d = f16::from_f32(0.013 + (b as f32 + seed as f32) * 0.0031);
            w.extend_from_slice(&d.to_le_bytes());
            for i in 0..Q8_0_BLOCK_ELEMS as i32 {
                w.push(((i * 37 + b as i32 * 11 + seed) % 255 - 127) as i8 as u8);
            }
        }
        w
    }

    /// The twin is the eight-lane order: lane `l` takes products
    /// `4l..4l+3` of every block, fused with that block's scale, closed by
    /// `hsum`. Spelled out here once more, and told apart from the generic
    /// order (one integer sum a block, scaled outside the add), or the
    /// order would pin nothing.
    #[test]
    fn the_x86_dot_is_eight_fused_lanes_closed_by_hsum() {
        let n_blocks = 7;
        let mut differs = false;
        for seed in 0..32 {
            let w = row(n_blocks, seed);
            let x: Vec<f32> = (0..n_blocks * Q8_0_BLOCK_ELEMS)
                .map(|i| ((i as f32 + seed as f32) * 0.173).sin() * 3.1)
                .collect();
            let act = quantize_activations_q8(&x);
            let mut lanes = [0f32; 8];
            for b in 0..n_blocks {
                let blk = &w[b * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * act.d[b];
                for (l, lane) in lanes.iter_mut().enumerate() {
                    let s: i32 = (0..4)
                        .map(|i| {
                            let e = 4 * l + i;
                            i32::from(blk[2 + e] as i8) * i32::from(act.q[b * 32 + e])
                        })
                        .sum();
                    *lane = d.mul_add(s as f32, *lane);
                }
            }
            let t = [
                lanes[4] + lanes[0],
                lanes[5] + lanes[1],
                lanes[6] + lanes[2],
                lanes[7] + lanes[3],
            ];
            let want = (t[0] + t[2]) + (t[1] + t[3]);
            let got = dot_q8_0_q8_avx2_order(&w, &act);
            assert_eq!(got.to_bits(), want.to_bits(), "seed {seed}");
            differs |= got.to_bits() != dot_q8_0_q8_scalar(&w, &act).to_bits();
        }
        assert!(
            differs,
            "the x86 order must round apart from the generic one"
        );
    }
}
