use super::*;
use crate::repack::*;
use crate::{dot_q6_k_q8_scalar, quantize_activations_q8_k, Q6_K_BLOCK_BYTES, Q6_K_BLOCK_ELEMS};

#[test]
fn q6_kx8_gemm_x4_portable_is_bit_exact_vs_scalar_gemv() {
    let n_blocks = 2;
    let cols = n_blocks * Q6_K_BLOCK_ELEMS;
    let rows = Q6_KX8_NROWS;
    let mut matrix = Vec::new();
    for r in 0..rows {
        matrix.extend_from_slice(&synth_q6_k_row(n_blocks, (r * 3 + 2) as u8));
    }
    let packed = pack_q6_k_matrix_x8(&matrix, rows, cols, 8);

    for na in 1..=Q8K_ACTS_X4_NC {
        let acts = synth_q8_k_acts(na, cols);
        let tile = prepare_q8_k_acts_x4(&acts, cols);
        let mut got = vec![0f32; Q6_KX8_NROWS * na];
        gemm_q6_kx8_acts_x4_scalar_8(&packed, &tile, cols, &mut got);

        for (j, act) in acts.iter().enumerate() {
            let mut want = [0f32; Q6_KX8_NROWS];
            gemv_q6_kx8_q8_k_scalar(&packed, act, cols, 1, 8, &mut want);
            for r in 0..Q6_KX8_NROWS {
                assert_eq!(
                    got[r * na + j].to_bits(),
                    want[r].to_bits(),
                    "row {r} act {j} na {na}: x4 {} vs GEMV {}",
                    got[r * na + j],
                    want[r]
                );
            }
        }
    }
}

/// Q6_K twin of the test above.
#[test]
#[cfg(target_arch = "aarch64")]
fn q6_kx8_interleave8_neon_matches_references_when_available() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let n_blocks = 2;
    let cols = n_blocks * Q6_K_BLOCK_ELEMS;
    let n_groups = 2;
    let rows = n_groups * Q6_KX8_NROWS;
    let mut matrix = Vec::new();
    for r in 0..rows {
        matrix.extend_from_slice(&synth_q6_k_row(n_blocks, (r * 9 + 4) as u8));
    }
    let packed = pack_q6_k_matrix_x8(&matrix, rows, cols, 8);

    let acts = synth_q8_k_acts(4, cols);
    for act in &acts {
        let mut got = vec![0f32; rows];
        gemv_q6_kx8_q8_k(&packed, act, cols, n_groups, 8, &mut got);
        let mut want = vec![0f32; rows];
        gemv_q6_kx8_q8_k_scalar(&packed, act, cols, n_groups, 8, &mut want);
        for r in 0..rows {
            let err = (got[r] - want[r]).abs();
            // Tolerance, not bit equality: the int8 dots are exact in
            // i32, but the two paths fold the per-sub-block f32
            // scales in a different order, so the f32 accumulation
            // rounds differently. Measured on an M2 Pro (the first
            // i8mm host this ever ran on): 63 of 64 outputs agree to
            // <= 6.3e-6 relative, one to 2.6e-5. 5e-5 keeps a margin
            // over that while still being orders of magnitude
            // tighter than any indexing error, which moves a result
            // by the size of the data. Cross-checked end to end:
            // greedy CPU generation with these kernels is
            // token-identical to `FRINK_CPU_INT_DOT=0`.
            assert!(
                err / want[r].abs().max(1.0) < 5e-5 || err < 1e-3,
                "gemv row {r}: NEON 8x8 {} vs scalar {}",
                got[r],
                want[r]
            );
        }
    }

    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    for na in 1..=Q8K_ACTS_X4_NC {
        let acts = synth_q8_k_acts(na, cols);
        let tile = prepare_q8_k_acts_x4(&acts, cols);
        for group in 0..n_groups {
            let mut x4_out = vec![0f32; Q6_KX8_NROWS * na];
            gemm_q6_kx8_group_x4(&packed, group, &tile, cols, 8, &mut x4_out);

            let mut group_out = vec![0f32; Q6_KX8_NROWS * na];
            gemm_q6_kx8_group(&packed, group, &acts, cols, 8, &mut group_out);
            assert_eq!(
                x4_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                group_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "x4 entry diverged from the compat entry, group {group} na {na}"
            );

            let nb = cols / Q6_K_BLOCK_ELEMS;
            let slice = &packed[group * nb * Q6_KX8_BLOCK_BYTES..][..nb * Q6_KX8_BLOCK_BYTES];
            let mut want = vec![0f32; Q6_KX8_NROWS * na];
            gemm_q6_kx8_acts_x4_scalar_8(slice, &tile, cols, &mut want);
            for (got, want) in x4_out.iter().zip(want.iter()) {
                let err = (got - want).abs();
                // Same 5e-5 as the GEMV check above, for the same
                // reason: i8mm folds the f32 scales in a different
                // order than the portable path, and the worst
                // deviation measured on an i8mm host is 2.6e-5.
                assert!(
                    err / want.abs().max(1.0) < 5e-5 || err < 1e-3,
                    "group {group} na {na}: i8mm GEMM {got} vs portable {want}"
                );
            }
        }
    }
}

#[test]
fn q6_kx8_pack_and_gemv_matches_scalar_row_dots() {
    let n_blocks = 3;
    let cols = n_blocks * Q6_K_BLOCK_ELEMS;
    let rows = 2 * Q6_KX8_NROWS;
    let mut matrix = Vec::new();
    for r in 0..rows {
        matrix.extend_from_slice(&synth_q6_k_row(n_blocks, (r * 5 + 1) as u8));
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.017 - 0.8).cos() * 1.8)
        .collect();
    let act = quantize_activations_q8_k(&x);
    let row_bytes = n_blocks * Q6_K_BLOCK_BYTES;
    let mut reference = vec![0f32; rows];
    for r in 0..rows {
        reference[r] = dot_q6_k_q8_scalar(&matrix[r * row_bytes..(r + 1) * row_bytes], &act);
    }
    for interleave in [4usize, 8] {
        let packed = pack_q6_k_matrix_x8(&matrix, rows, cols, interleave);
        let n_groups = rows / Q6_KX8_NROWS;
        let mut out = vec![0f32; rows];
        gemv_q6_kx8_q8_k(&packed, &act, cols, n_groups, interleave, &mut out);
        for r in 0..rows {
            let err = (out[r] - reference[r]).abs();
            let scale = reference[r].abs().max(1.0);
            assert!(
                err / scale < 1e-4 || err < 1e-3,
                "interleave={interleave} row {r}: got {} want {} err={err}",
                out[r],
                reference[r]
            );
        }
    }
}

/// `Σ |d·da·sc·q·q8|` over a canonical Q6_K row against a Q8_K
/// activation, in `f64`: the sum of the magnitudes of every product the
/// row's dot adds up, whatever order a kernel adds them in. A float
/// summation's rounding error is bounded by a multiple of this, not of
/// the result, which can be far smaller after cancellation.
///
/// Decoded straight from the canonical layout (ggml's
/// `dequantize_row_q6_K`), not through any kernel under test.
fn q6_k_abs_terms(row: &[u8], act: &Q8KActivations) -> f64 {
    let mut total = 0f64;
    for (b, block) in row.as_chunks::<Q6_K_BLOCK_BYTES>().0.iter().enumerate() {
        let (ql, qh, sc) = (&block[0..128], &block[128..192], &block[192..208]);
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32() as f64;
        let q8 = &act.q[b * Q6_K_BLOCK_ELEMS..][..Q6_K_BLOCK_ELEMS];
        let mut sum = 0i64;
        for (i, &a) in q8.iter().enumerate() {
            // Element `i` sits in half `i / 128`, quarter `(i % 128) / 32`
            // of it, position `l = i % 32`: low nibble of `ql[l]` or
            // `ql[l + 32]` for quarters 0 and 1, high nibble for 2 and 3,
            // and two bits of `qh[l]` at shift `2 · quarter`.
            let (half, quarter, l) = (i / 128, (i % 128) / 32, i % 32);
            let lo = ql[half * 64 + l + 32 * (quarter & 1)];
            let lo = if quarter < 2 { lo & 0x0F } else { lo >> 4 };
            let hi = (qh[half * 32 + l] >> (2 * quarter)) & 3;
            let q = ((hi << 4) | lo) as i64 - 32;
            let scale = sc[half * 8 + quarter * 2 + l / 16] as i8 as i64;
            sum += (scale * q * a as i64).abs();
        }
        total += d.abs() * (act.d[b] as f64).abs() * sum as f64;
    }
    total
}

/// The Kx8 GEMM is ggml's generic `ggml_gemm_q6_K_NxM_q8_K_generic_impl`,
/// and the two invariants it has are the ones asserted, for both packed
/// layouts on every host.
///
/// **Bit-equal to the generic GEMV run once per activation.** ggml's
/// generic GEMM and GEMV add the same `f32` terms
/// `(sumi_l·scale_l + sumi_h·scale_h)·d·da` into the same accumulator in
/// the same `(block, k)` order; only the activation loop differs. Eight
/// activations is more than the i8mm entry takes, so this GEMM runs that
/// path on every CPU, and so does `gemv_q6_kx8_q8_k_scalar`.
///
/// **Within a derived bound of the per-block integer dot.**
/// `dot_q6_k_q8_scalar` sums each block in `i32` and adds one term per
/// block, so it rounds in different places, and the bound has to come
/// from where. With `u = 2^-24`, `γ(n) = n·u / (1 - n·u)` and `S` the
/// magnitude sum of [`q6_k_abs_terms`]:
///
/// - the GEMM's terms are exact integers below `2^24` (`|sumi| ≤ 8·32·127`,
///   `|scale| ≤ 128`, two of them) times `d` times `da`, two roundings
///   each, summed by `N = nb·256 / (2·blocklen)` additions: at most
///   `γ(N + 2)·S` from the exact sum;
/// - the dot converts each block's `i32` (one rounding: it can pass
///   `2^24`), multiplies by `d·da` (two more) and sums `nb` of them: at
///   most `γ(nb + 3)·S`.
///
/// So `|gemm - dot| ≤ (γ(N + 2) + γ(nb + 3))·S`, about `4.2e-6·S` at
/// interleave 4. The bound is relative to `S`, not to the result, and that
/// is what the old check got wrong (#733): it allowed `1e-4` of the result
/// and only ran the host's interleave. Without AVX2 or NEON that is 4, and
/// one output there cancels to `-12.76` from terms whose magnitudes sum to
/// `S = 2.2e5`; its error, `2.4e-3`, failed `1e-4` of `12.76` while using
/// 0.26% of what `f32` allows. The worst output over both layouts uses
/// 0.6%. An indexing or layout error moves a result by a visible fraction
/// of `S`, hundreds of times this bound.
#[test]
fn q6_kx8_gemm_matches_the_gemv_run_once_per_activation() {
    const {
        assert!(
            Q6_KX8_GEMM_NC > Q8K_ACTS_X4_NC,
            "a full GEMM chunk must miss the i8mm entry so it runs the generic path"
        )
    };
    let n_blocks = 2;
    let cols = n_blocks * Q6_K_BLOCK_ELEMS;
    let rows = 2 * Q6_KX8_NROWS;
    let mut matrix = Vec::new();
    for r in 0..rows {
        matrix.extend_from_slice(&synth_q6_k_row(n_blocks, (r * 3 + 2) as u8));
    }
    let acts: Vec<_> = (0..Q6_KX8_GEMM_NC)
        .map(|j| {
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i + j * 11) as f32) * 0.015 - 0.7).sin() * 2.0)
                .collect();
            quantize_activations_q8_k(&x)
        })
        .collect();
    let row_bytes = n_blocks * Q6_K_BLOCK_BYTES;
    let gamma = |n: usize| {
        let nu = n as f64 * f64::from(f32::EPSILON) / 2.0;
        nu / (1.0 - nu)
    };
    for interleave in [4usize, 8] {
        let packed = pack_q6_k_matrix_x8(&matrix, rows, cols, interleave);
        let n_terms = n_blocks * Q6_K_BLOCK_ELEMS / (2 * interleave);
        let rel = gamma(n_terms + 2) + gamma(n_blocks + 3);
        for group in 0..rows / Q6_KX8_NROWS {
            let mut gemm_out = vec![0f32; Q6_KX8_NROWS * acts.len()];
            gemm_q6_kx8_group(&packed, group, &acts, cols, interleave, &mut gemm_out);
            let nb_bytes = n_blocks * Q6_KX8_BLOCK_BYTES;
            let slice = &packed[group * nb_bytes..][..nb_bytes];
            for (j, act) in acts.iter().enumerate() {
                let mut gemv_out = [0f32; Q6_KX8_NROWS];
                gemv_q6_kx8_q8_k_scalar(slice, act, cols, 1, interleave, &mut gemv_out);
                for r in 0..Q6_KX8_NROWS {
                    let got = gemm_out[r * acts.len() + j];
                    assert_eq!(
                        got.to_bits(),
                        gemv_out[r].to_bits(),
                        "interleave {interleave} group {group} row {r} act {j}: \
                         gemm {got} vs generic gemv {}",
                        gemv_out[r]
                    );
                    let row_idx = group * Q6_KX8_NROWS + r;
                    let row = &matrix[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                    let dot = dot_q6_k_q8_scalar(row, act);
                    let bound = rel * q6_k_abs_terms(row, act);
                    let err = (got as f64 - dot as f64).abs();
                    assert!(
                        err <= bound,
                        "interleave {interleave} group {group} row {r} act {j}: \
                         gemm {got} vs dot {dot}, error {err:e} over the bound {bound:e}"
                    );
                }
            }
        }
    }
}
