use super::*;

/// A launch that is its whole batch.
pub(super) fn whole_batch(tokens: usize, experts: usize) -> crate::few_row::IdOp {
    crate::few_row::IdOp { tokens, experts }
}

pub(super) fn real_q8_0_test_matrix(rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.037).sin()).collect();
    let mut weights = Vec::new();
    let mut expected = Vec::new();
    for r in 0..rows {
        let row_vals: Vec<f32> = (0..cols)
            .map(|i| ((r * 7 + i) as f32 * 0.013).cos())
            .collect();
        let q = frink_quant::quantize_q8_0(&row_vals);
        expected.push(frink_quant::dot_q8_0_f32_scalar(&q, &x));
        weights.extend_from_slice(&q);
    }
    (weights, x, expected)
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q8_0_matvec_matches_cpu_reference() {
    let rows = 8;
    let cols = 256;
    let row_bytes = (cols / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;
    let (weights, x, expected) = real_q8_0_test_matrix(rows, cols);

    let result = launch_q8_0_matvec(&weights, &x, rows, row_bytes).expect("kernel launch");

    assert_eq!(result.len(), expected.len());
    for (i, (a, b)) in result.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-2,
            "row {i}: gpu={a} cpu={b} (diff too large)"
        );
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_iq4_xs_matvec_matches_cpu_reference() {
    // No IQ4_XS quantizer exists in `frink_quant` (encode is
    // llama.cpp-side); any bit pattern is a valid block, so build
    // deterministic pseudo-random blocks (finite small `d`) and
    // compare against the fused CPU dot. rows=6 exercises the
    // n_rows guard (not a multiple of rows_per_tg=4); 2 blocks/row
    // exercises the odd/even block split across lane groups.
    let rows = 6;
    let cols = 512;
    let blocks_per_row = cols / frink_quant::IQ4_XS_BLOCK_ELEMS;
    let row_bytes = blocks_per_row * frink_quant::IQ4_XS_BLOCK_BYTES;

    let mut state = 0x1234_5678u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let mut weights = vec![0u8; rows * row_bytes];
    for b in weights.iter_mut() {
        *b = next();
    }
    for r in 0..rows {
        for ib in 0..blocks_per_row {
            let off = r * row_bytes + ib * frink_quant::IQ4_XS_BLOCK_BYTES;
            let d = half::f16::from_f32(0.01 + 0.002 * (r * blocks_per_row + ib) as f32);
            weights[off..off + 2].copy_from_slice(&d.to_le_bytes());
        }
    }

    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).sin()).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| frink_quant::dot_iq4_xs_f32(&weights[r * row_bytes..(r + 1) * row_bytes], &x))
        .collect();

    let result = launch_iq4_xs_matvec(&weights, &x, rows, row_bytes).expect("kernel launch");

    assert_eq!(result.len(), expected.len());
    for (i, (a, b)) in result.iter().zip(expected.iter()).enumerate() {
        let tol = 1e-3 * b.abs().max(1.0);
        assert!((a - b).abs() < tol, "row {i}: gpu={a} cpu={b} tol={tol}");
    }
}

/// `MATVEC_KINDS` and `matvec_launch_meta` agree: every listed kind
/// has a row, and every kind the meta answers for is listed (the
/// meta is a `match`, so the second half is the first half plus the
/// kinds the CPU side knows).
#[test]
fn every_matvec_kind_is_listed_and_every_listed_kind_has_a_row() {
    for kind in MATVEC_KINDS {
        let (_, fn_name, _, _, rows_per_tg) =
            matvec_launch_meta(kind).expect("listed kind has a meta row");
        assert_eq!(
            rows_per_threadgroup(fn_name),
            rows_per_tg,
            "{kind}: {fn_name} resolves to the fallback geometry"
        );
    }
    // Every kind the CPU side names for Metal is in the list
    // (`frink-core`'s gpu_backend test holds the other direction
    // through `metal_matvec_launch`); the cheap check here is that
    // the GEMM table's kinds all have a matvec.
    for kind in [
        "Q8_0", "Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "PTQ1_0", "Q2_K", "Q3_K",
        "IQ4_NL", "MXFP4",
    ] {
        assert!(mul_mm_sg_meta(kind).is_some(), "{kind} has no GEMM row");
        assert!(
            MATVEC_KINDS.contains(&kind),
            "{kind} has a GEMM and no matvec"
        );
    }
}

/// The PTQ1_0 matvec against `frink_quant::ternary`'s scalar dot on
/// a ternary row the quantizer packed: rows=6 exercises the row
/// guard (NR=4 rows a threadgroup; the second group's last two row
/// pointers clamp onto row 5 and are never written), 5 blocks/row
/// leaves lanes idle.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_ptq1_0_matvec_matches_cpu_reference() {
    use frink_quant::ternary::{dot_trits_f32, quantize_trits, PTQ1_0};
    let rows = 6;
    let cols = 640;
    let row_bytes = cols / 128 * 28;
    let mut seed = 5u32;
    let mut weights = Vec::with_capacity(rows * row_bytes);
    let mut rows_f32 = Vec::new();
    for _ in 0..rows {
        let w: Vec<f32> = (0..cols)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match (seed >> 24) % 3 {
                    0 => -0.5,
                    1 => 0.0,
                    _ => 0.5,
                }
            })
            .collect();
        weights.extend(quantize_trits(&w, PTQ1_0));
        rows_f32.push(w);
    }
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).sin()).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| dot_trits_f32(&weights[r * row_bytes..(r + 1) * row_bytes], PTQ1_0, &x))
        .collect();
    let result = launch_ptq1_0_matvec(&weights, &x, rows, row_bytes).expect("kernel launch");
    assert_eq!(result.len(), expected.len());
    for (i, (a, b)) in result.iter().zip(expected.iter()).enumerate() {
        let tol = 1e-3 * b.abs().max(1.0);
        assert!((a - b).abs() < tol, "row {i}: gpu={a} cpu={b} tol={tol}");
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn probe_finds_a_real_device_name() {
    let name = probe().expect("this dev machine has a real Metal GPU");
    assert!(!name.is_empty());
}

/// Build a Q5_0 block from 32 explicit 0..31 codes, in ggml's
/// on-disk layout.
///
/// Hand-built rather than quantized, because `frink-quant` has
/// `dequant_q5_0` and no `quantize_q5_0` — and because a test that
/// round-trips through frink's own quantizer could not catch a
/// kernel that mirrors that quantizer's mistake. These codes are
/// chosen to put the fifth bit on both sides of the split: the low
/// half reads bit `j` of `qh`, the high half reads bit `j + 16`, and
/// a kernel that confuses the two passes any test whose codes are
/// all under 16.
fn q5_0_block(d: f32, codes: [u8; 32]) -> Vec<u8> {
    let mut block = Vec::with_capacity(22);
    block.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
    let mut qh: u32 = 0;
    for (j, &c) in codes.iter().enumerate() {
        assert!(c < 32, "Q5_0 codes are 5-bit");
        if c & 0x10 != 0 {
            qh |= 1 << j;
        }
    }
    block.extend_from_slice(&qh.to_le_bytes());
    for j in 0..16 {
        block.push((codes[j] & 0x0F) | ((codes[j + 16] & 0x0F) << 4));
    }
    block
}

/// The Q5_0 matvec, against `frink_quant::dequant_q5_0` as the
/// reference.
///
/// Q5_0 had a Metal GEMM but no matvec, so a Q5_0 checkpoint ran
/// prefill on the GPU and every decode step on the CPU — the half of
/// the run that dominates an interactive session. This is the test
/// that lets the kernel be trusted.
///
/// Shapes deliberately include a row count that is not a multiple of
/// the 8 rows a threadgroup covers (so the tail is clamped at the
/// write) and a block count that is not a multiple of the 32-lane
/// stride (so some lanes contribute nothing).
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn q5_0_matvec_matches_the_reference_dequantizer() {
    for (rows, blocks_per_row) in [(8usize, 32usize), (5, 3), (1, 1), (17, 40)] {
        let cols = blocks_per_row * 32;
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.041).sin()).collect();

        let mut weights: Vec<u8> = Vec::new();
        let mut expected = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row_bytes: Vec<u8> = Vec::new();
            for b in 0..blocks_per_row {
                let d = 0.05 + 0.01 * ((r + b) % 7) as f32;
                let codes: [u8; 32] =
                    std::array::from_fn(|i| ((r * 13 + b * 5 + i * 3) % 32) as u8);
                row_bytes.extend_from_slice(&q5_0_block(d, codes));
            }
            let dequantized = frink_quant::dequant_q5_0(&row_bytes).expect("reference dequant");
            assert_eq!(dequantized.len(), cols);
            let acc: f64 = dequantized
                .iter()
                .zip(x.iter())
                .map(|(w, xv)| (w * xv) as f64)
                .sum();
            expected.push(acc as f32);
            weights.extend_from_slice(&row_bytes);
        }

        let got = launch_matvec(
            Q5_0_MATVEC_KERNEL_SRC,
            "q5_0_matvec",
            22,
            32,
            &weights,
            &x,
            rows,
            blocks_per_row * 22,
        )
        .expect("kernel launch");

        assert_eq!(got.len(), rows, "rows={rows} blocks={blocks_per_row}");
        for (i, (g, w)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                "row {i} of {rows} (blocks={blocks_per_row}): got {g}, reference {w}"
            );
        }
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn f32_matvec_matches_cpu_reference() {
    // Shapes that exercise the simdgroup port's edges: an odd row
    // count (the last threadgroup's second row is clamped and must be
    // dropped at the write), a column count that is neither a multiple
    // of the 32-lane simdgroup nor of 128 (so `nsg` clamps and the
    // strided loop leaves a ragged tail), a router-shaped case, and a
    // single row.
    for (rows, cols) in [(64usize, 2048usize), (7, 200), (1, 33), (2, 4096)] {
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.037).sin()).collect();
        let mut weights_f32 = Vec::with_capacity(rows * cols);
        let mut expected = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut acc = 0.0f64;
            for (i, xv) in x.iter().enumerate() {
                let w = ((r * 7 + i) as f32 * 0.013).cos();
                weights_f32.push(w);
                acc += (w * xv) as f64;
            }
            expected.push(acc as f32);
        }
        let weights: Vec<u8> = weights_f32.iter().flat_map(|w| w.to_le_bytes()).collect();

        let got = launch_matvec(
            F32_MATVEC_KERNEL_SRC,
            "f32_matvec",
            4,
            1,
            &weights,
            &x,
            rows,
            cols * 4,
        )
        .expect("kernel launch");

        assert_eq!(got.len(), rows, "rows={rows} cols={cols}");
        for (i, (g, w)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                "rows={rows} cols={cols} row {i}: got {g}, want {w}"
            );
        }
    }
}

/// Below 32 columns a row is summed in order, its products fused, as
/// kernel_mul_mv_f32_f32_short does: to the bit, which a sum over the lanes of
/// a simdgroup is not.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn a_narrow_row_is_summed_in_order() {
    for (rows, cols) in [(33usize, 3usize), (20, 31)] {
        let x = crate::bind::testing::noise(cols, 1, 2.0);
        let w = crate::bind::testing::noise(rows * cols, 2, 2.0);
        let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (kernel, name) = (F32_MATVEC_KERNEL_SRC, "f32_matvec");
        let got = launch_matvec(kernel, name, 4, 1, &bytes, &x, rows, cols * 4).expect("a launch");
        let by = |fused: bool| -> Vec<f32> {
            let row = |w: &[f32]| {
                w.iter().zip(&x).fold(0.0f32, |sum, (w, x)| match fused {
                    true => w.mul_add(*x, sum),
                    false => sum + w * x,
                })
            };
            w.chunks_exact(cols).map(row).collect()
        };
        assert_ne!(by(true), by(false), "{cols} columns tell nothing");
        assert_eq!(got, by(true), "{rows} rows of {cols}");
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_0_matvec_matches_cpu_reference() {
    // Real, non-trivial Q4_0 rows built directly (no `quantize_q4_0`
    // producer exists in `frink_quant` -- Q4_0 is load-only in this
    // codebase, same convention `frink-cuda`'s Q4_0 test uses).
    // Built `blocks_per_row` blocks per row (not a single hard-coded
    // block regardless of `cols`) -- an earlier version of the
    // equivalent CUDA test got this wrong and only caught it via a
    // real out-of-bounds panic on real GPU hardware; built correctly
    // here from the start given that documented lesson.
    let rows = 4;
    let cols = 64;
    let blocks_per_row = cols / frink_quant::Q4_0_BLOCK_ELEMS;
    let row_bytes = blocks_per_row * frink_quant::Q4_0_BLOCK_BYTES;

    let mut weights = Vec::new();
    for r in 0..rows {
        for b in 0..blocks_per_row {
            weights.extend_from_slice(
                &half::f16::from_f32(0.05 + (r * blocks_per_row + b) as f32 * 0.01).to_le_bytes(),
            );
            for i in 0..16u8 {
                let lo = (i + r as u8 + b as u8) % 16;
                let hi = (15 - i + r as u8 + b as u8) % 16;
                weights.push(lo | (hi << 4));
            }
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.09).sin()).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| {
            let row_slice = &weights[r * row_bytes..(r + 1) * row_bytes];
            frink_quant::dot_q4_0_f32_scalar(row_slice, &x)
        })
        .collect();

    let result = launch_q4_0_matvec(&weights, &x, rows, row_bytes).expect("kernel launch");
    assert_eq!(result.len(), expected.len());
    for (i, (got, want)) in result.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-2,
            "row {i}: GPU={got} CPU reference={want}"
        );
    }
}
