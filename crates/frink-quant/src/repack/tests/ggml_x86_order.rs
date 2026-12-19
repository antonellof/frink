//! Q4_K's AVX2 `8x8` kernel against ggml's: a scalar twin of
//! `ggml_gemv_q4_K_8x8_q8_K` and `ggml_gemm_q4_K_8x8_q8_K`
//! (`arch/x86/repack.cpp`), held to libggml's own answers on every host,
//! and the kernel held to the same answers where AVX2 is (#895).
//!
//! The two ggml bodies compute the same integers and differ in where f32
//! starts: the GEMM fuses `d * isum` and `dmin * minsum` after each pair
//! of sub-blocks, the GEMV once a super-block. Both end in
//! `acc - acc_min`. `ggml_mul_mat` gives the GEMM whole quads of columns
//! and the GEMV the rest; `ggml_mul_mat_id` gives the GEMV everything.

use crate::ggml_vectors::{cases, Case, X86_AVX2};
use crate::repack::common::{decode_scales_mins, f16_from_bytes};
use crate::repack::*;
use crate::{quantize_activations_q8_k, Q8KActivations, Q4_K_BLOCK_ELEMS};

/// One row group against one activation.
fn twin(packed: &[u8], act: &Q8KActivations, gemm: bool) -> [f32; Q4_KX8_NROWS] {
    let (mut acc, mut acc_min) = ([0f32; 8], [0f32; 8]);
    for (l, blk) in packed
        .as_chunks::<Q4_KX8_BLOCK_BYTES>()
        .0
        .iter()
        .enumerate()
    {
        let q8 = &act.q[l * Q4_K_BLOCK_ELEMS..];
        let bsums = &act.bsums[l * 16..];
        for (r, (acc, acc_min)) in acc.iter_mut().zip(&mut acc_min).enumerate() {
            let d = f16_from_bytes(&blk[2 * r..]) * act.d[l];
            let dmin = f16_from_bytes(&blk[16 + 2 * r..]) * act.d[l];
            let (mut isum, mut minsum) = (0i32, 0i32);
            for sb in 0..8 {
                let (mut scales, mut mins) = ([0u8; 8], [0u8; 8]);
                decode_scales_mins(&blk[32 + 12 * sb..], &mut scales, &mut mins);
                for i in 0..32 {
                    // Sub-blocks 2p and 2p + 1 are the two nibbles of the
                    // same 32 bytes, eight of each row at a time.
                    let byte = blk[128 + (sb / 2 * 4 + i / 8) * 64 + r * 8 + i % 8];
                    let code = if sb % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    isum += scales[r] as i32 * code as i32 * q8[32 * sb + i] as i32;
                }
                minsum += mins[r] as i32 * (bsums[2 * sb] as i32 + bsums[2 * sb + 1] as i32);
                if sb == 7 || (gemm && sb % 2 == 1) {
                    *acc = (isum as f32).mul_add(d, *acc);
                    *acc_min = (minsum as f32).mul_add(dmin, *acc_min);
                    (isum, minsum) = (0, 0);
                }
            }
        }
    }
    std::array::from_fn(|r| acc[r] - acc_min[r])
}

/// The cases the pin repacks, with their packing and activations.
fn repacked() -> Vec<(Case, Vec<u8>, Vec<Q8KActivations>)> {
    let picked: Vec<_> = cases(X86_AVX2)
        .into_iter()
        .filter(|c| c.kind == "q4_K" && c.rows.is_multiple_of(Q4_KX8_NROWS))
        .map(|c| {
            let packed = pack_q4_k_matrix_x8(&c.weight, c.rows, c.cols, 8);
            let acts = (0..c.n)
                .map(|a| quantize_activations_q8_k(c.act(a)))
                .collect();
            (c, packed, acts)
        })
        .collect();
    assert_eq!(picked.len(), 3, "decode, a batch, a routed batch");
    picked
}

/// Whether ggml gives activation `a` of this case to the GEMM.
fn in_a_quad(c: &Case, a: usize) -> bool {
    !c.routed && a < c.n / 4 * 4
}

#[test]
fn the_twin_is_libggmls_8x8_answer_bit_for_bit() {
    let mut apart = false;
    for (c, packed, acts) in repacked() {
        for (a, act) in acts.iter().enumerate() {
            let got = twin(&packed, act, in_a_quad(&c, a)).map(f32::to_bits);
            assert_eq!(got, c.out[a * c.rows..][..c.rows], "{c}: act {a}");
            apart |= twin(&packed, act, !in_a_quad(&c, a)).map(f32::to_bits) != got;
        }
    }
    assert!(apart, "no activation separates the GEMM from the GEMV");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn the_avx2_kernel_is_libggmls_8x8_answer_bit_for_bit() {
    if AccelX4::detect() != AccelX4::Avx2 {
        return;
    }
    for (c, packed, acts) in repacked() {
        for (t, quad) in acts.chunks(Q4_KX8_GEMM_NC).enumerate() {
            let tile = prepare_q8_k_acts_x4(quad, c.cols);
            let mut out = vec![0f32; c.rows * quad.len()];
            if c.routed {
                gemv_q4_kx8_group_x4_on(&packed, 0, &tile, c.cols, AccelX4::Avx2, &mut out);
            } else {
                gemm_q4_kx8_group_x4(&packed, 0, &tile, c.cols, 8, &mut out);
            }
            for (i, v) in out.iter().enumerate() {
                let (r, a) = (i / quad.len(), t * Q4_KX8_GEMM_NC + i % quad.len());
                assert_eq!(v.to_bits(), c.out[a * c.rows + r], "{c}: row {r} act {a}");
            }
        }
        // The one-activation GEMV entry point is the same order.
        for (a, act) in acts.iter().enumerate().filter(|(a, _)| !in_a_quad(&c, *a)) {
            let mut out = [0f32; Q4_KX8_NROWS];
            gemv_q4_kx8_group(&packed, 0, act, c.cols, 8, &mut out);
            assert_eq!(out.map(f32::to_bits), c.out[a * c.rows..][..c.rows], "{c}");
        }
    }
}
