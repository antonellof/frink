use super::*;

/// Pseudo-random blocks whose leading `half` scales are forced to a
/// realistic magnitude, for the formats that keep `d` (and optionally
/// `dmin`) at the front of the block: Q8_0, Q4_0, Q5_K, IQ4_XS. Same
/// reasoning as [`realistic_q4_k_matrix`] — random scale halves decode
/// to values the format never produces and overflow the GEMM's `half`
/// tiles to NaN, so the test would be exercising a regime that cannot
/// occur rather than the indexing that can actually be wrong.
fn realistic_blocks(
    rows: usize,
    blocks_per_row: usize,
    block_bytes: usize,
    seed: u32,
    d: f32,
    dmin: Option<f32>,
) -> Vec<u8> {
    let row_bytes = blocks_per_row * block_bytes;
    let mut weights = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        let mut row = pseudo_bytes(r as u32 + seed, row_bytes);
        for b in 0..blocks_per_row {
            let base = b * block_bytes;
            let dv = half::f16::from_f32(d * (1.0 + 0.1 * ((r + b) % 5) as f32));
            row[base..base + 2].copy_from_slice(&dv.to_le_bytes());
            if let Some(m) = dmin {
                let mv = half::f16::from_f32(m * (1.0 + 0.1 * ((r + b) % 3) as f32));
                row[base + 2..base + 4].copy_from_slice(&mv.to_le_bytes());
            }
        }
        weights.extend_from_slice(&row);
    }
    weights
}

/// Shared body for "the new simdgroup GEMM agrees with the matvec it
/// replaces", parameterized by format. Shapes deliberately include
/// ones that are not multiples of the 64x32 tile so the partial-tile
/// store path is exercised: a kernel that only handles whole tiles
/// corrupts the edges of a real prompt silently.
#[allow(clippy::too_many_arguments)]
fn assert_mul_mm_sg_matches_matvec(
    label: &str,
    block_elems: usize,
    block_bytes: usize,
    seed: u32,
    d: f32,
    dmin: Option<f32>,
    matvec: impl Fn(&[u8], &[f32], usize, usize) -> Result<Vec<f32>, MetalError>,
    gemm: impl Fn(&[u8], &[f32], usize, usize, usize) -> Result<Vec<f32>, MetalError>,
) {
    for &(rows, cols, batch_size) in &[
        // Exact tile grids take the `_a` (bc_out=false) pipeline, which
        // compiles the ragged-edge staging arm out and drops the
        // threadgroup allocation to 6144 -- so these two shapes are the
        // only coverage that kernel gets. 128x64 gives it more than one
        // tile in both dims, where a wrong epilogue guard would show.
        (64usize, 512usize, 32usize), // exactly one tile
        (128, 512, 64),               // exact grid, 2x2 tiles
        (9, 512, 7),                  // smaller than a tile in both dims
        (70, 768, 33),                // one full tile plus a ragged edge
    ] {
        let blocks_per_row = cols / block_elems;
        let row_bytes = blocks_per_row * block_bytes;
        let weights = realistic_blocks(rows, blocks_per_row, block_bytes, seed, d, dmin);

        let mut x_batch = Vec::with_capacity(batch_size * cols);
        let mut expected = Vec::with_capacity(batch_size * rows);
        for b in 0..batch_size {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i + b * 23) as f32 * 0.027).sin())
                .collect();
            let y = matvec(&weights, &x, rows, row_bytes).expect("matvec");
            expected.extend_from_slice(&y);
            x_batch.extend_from_slice(&x);
        }

        let got = gemm(&weights, &x_batch, rows, row_bytes, batch_size).expect("mul_mm_sg");
        assert_eq!(
            got.len(),
            expected.len(),
            "{label} {rows}x{cols}x{batch_size}"
        );
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 1e-3 * scale.max(1.0);
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label} {rows}x{cols}x{batch_size} idx {i}: gemm={a} matvec={b} (tol {tol})"
            );
        }
    }
}

/// Q8_0 is a 32-element format, so it runs the shared GEMM body with
/// `NL = 2` — the path where `il` never advances and every iteration
/// steps a whole block. That is exactly the arithmetic this test
/// exists to pin down.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q8_0_mul_mm_sg_matches_the_matvec_it_replaces() {
    assert_mul_mm_sg_matches_matvec(
        "q8_0",
        32,
        34,
        11,
        0.01,
        None,
        launch_q8_0_matvec,
        launch_q8_0_mul_mm_sg,
    );
}

/// Q4_0: the other `NL = 2` format, and the one whose dequant packs
/// two values per byte, so a wrong nibble mask shows up here.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_0_mul_mm_sg_matches_the_matvec_it_replaces() {
    assert_mul_mm_sg_matches_matvec(
        "q4_0",
        32,
        18,
        13,
        0.02,
        None,
        launch_q4_0_matvec,
        launch_q4_0_mul_mm_sg,
    );
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q5_k_mul_mm_sg_matches_the_matvec_it_replaces() {
    assert_mul_mm_sg_matches_matvec(
        "q5_k",
        256,
        176,
        17,
        0.008,
        Some(0.003),
        launch_q5_k_matvec,
        launch_q5_k_mul_mm_sg,
    );
}

/// IQ4_XS reads its values from the IQ4 codebook rather than an affine
/// dequant, so this is the first codebook format on the batched path.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_iq4_xs_mul_mm_sg_matches_the_matvec_it_replaces() {
    assert_mul_mm_sg_matches_matvec(
        "iq4_xs",
        256,
        136,
        19,
        0.0002,
        None,
        launch_iq4_xs_matvec,
        launch_iq4_xs_mul_mm_sg,
    );
}

/// PTQ1_0's GEMM against its matvec (which the test above pins to
/// the scalar reference). `realistic_blocks` writes the scale at
/// byte 0 and PTQ1_0 keeps it at the END of the block, so the
/// fixture is a real `quantize_trits` row rather than pseudo-bytes;
/// the 128-element block makes NL = 8, the widest the shared body
/// runs, and the il = 5, 6 (16-weight stage) and il = 7 (8-weight
/// stage) arms of `ptq1_0_dequant_16` are reached only here.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_ptq1_0_mul_mm_sg_matches_the_matvec_it_replaces() {
    use frink_quant::ternary::{quantize_trits, PTQ1_0};
    for &(rows, cols, batch_size) in &[
        (64usize, 512usize, 32usize),
        (128, 512, 64),
        (9, 512, 7),
        (70, 768, 33),
    ] {
        let row_bytes = cols / 128 * 28;
        let mut seed = 5u32 + rows as u32;
        let mut weights = Vec::with_capacity(rows * row_bytes);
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
        }
        let mut x_batch = Vec::with_capacity(batch_size * cols);
        let mut expected = Vec::with_capacity(batch_size * rows);
        for b in 0..batch_size {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i + b * 23) as f32 * 0.027).sin())
                .collect();
            expected.extend(launch_ptq1_0_matvec(&weights, &x, rows, row_bytes).expect("matvec"));
            x_batch.extend_from_slice(&x);
        }
        let got = launch_ptq1_0_mul_mm_sg(&weights, &x_batch, rows, row_bytes, batch_size)
            .expect("mul_mm_sg");
        assert_eq!(got.len(), expected.len());
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 1e-3 * scale.max(1.0);
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "ptq1_0 {rows}x{cols}x{batch_size} idx {i}: gemm={a} matvec={b} (tol {tol})"
            );
        }
    }
}

/// GEMM throughput at Bonsai's FFN shapes and a prefill batch, in
/// TFLOP/s, printed rather than asserted: run with `--nocapture`.
///
/// The question it answers is whether the PTQ1_0 GEMM is slow or
/// the shared simdgroup body is: Q4_K runs the SAME body with a
/// different dequant functor, so the two numbers side by side say
/// which. An M2 Pro peaks near 6.8 TFLOP/s in f32.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn gemm_throughput_probe() {
    let batch = 128usize;
    for &(rows, cols) in &[(17408usize, 5120usize), (5120usize, 17408usize)] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (i as f32 * 0.001).sin())
            .collect();
        let flops = 2.0 * rows as f64 * cols as f64 * batch as f64;

        let ptq_row_bytes = cols / 128 * 28;
        let ptq = pseudo_bytes(3, rows * ptq_row_bytes);
        launch_ptq1_0_mul_mm_sg(&ptq, &x, rows, ptq_row_bytes, batch).expect("warm");
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            launch_ptq1_0_mul_mm_sg(&ptq, &x, rows, ptq_row_bytes, batch).expect("ptq");
        }
        let ptq_s = t.elapsed().as_secs_f64() / n as f64;

        let q4k_row_bytes = cols / 256 * 144;
        let q4k = realistic_blocks(rows, cols / 256, 144, 5, 0.01, Some(0.003));
        launch_q4_k_mul_mm_sg(&q4k, &x, rows, q4k_row_bytes, batch).expect("warm");
        let t = std::time::Instant::now();
        for _ in 0..n {
            launch_q4_k_mul_mm_sg(&q4k, &x, rows, q4k_row_bytes, batch).expect("q4k");
        }
        let q4k_s = t.elapsed().as_secs_f64() / n as f64;

        eprintln!(
            "{rows}x{cols} b{batch}: PTQ1_0 {:.2} ms ({:.2} TFLOP/s) | Q4_K {:.2} ms ({:.2} TFLOP/s)",
            ptq_s * 1e3,
            flops / ptq_s / 1e12,
            q4k_s * 1e3,
            flops / q4k_s / 1e12,
        );
    }
}

/// Achieved weight bandwidth of the PTQ1_0 matvec on Bonsai's two
/// FFN shapes, printed, not asserted: run with `--nocapture`.
///
/// # What this measures, and what it does not
///
/// Wall time around `launch_*`, which is a command buffer's worth
/// of HOST cost -- an output allocation, an activation upload, a
/// commit and a wait -- plus the kernel. On the small shapes that
/// host cost is most of the number: the `64x512` row is almost
/// entirely it, which is why it is measured FIRST and subtracted
/// from the rest as `net`.
///
/// Even net, this is one matvec in isolation and the production
/// path reads 65 GB/s on the same matrices where this reads 21. So
/// the ONLY sound use of these numbers is comparing one variant of
/// the kernel against another in the same run. Three kernel
/// hypotheses were aimed at the raw figure before that was
/// understood (`1ebda4fc:docs/plans/gdn-resident-state.md`), which is the
/// reason for this comment.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn ptq1_0_matvec_bandwidth_probe() {
    // The fixed per-launch cost, measured in THIS run on a shape
    // whose kernel is negligible, so the rows below can be reported
    // net of it.
    let mut fixed = 0.0f64;
    for &(rows, cols) in &[
        (64usize, 512usize),
        (17408usize, 5120usize),
        (5120usize, 17408usize),
        (248320usize, 5120usize),
    ] {
        let row_bytes = cols / 128 * 28;
        let weights = pseudo_bytes(3, rows * row_bytes);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.01).sin()).collect();
        launch_ptq1_0_matvec(&weights, &x, rows, row_bytes).expect("warm");
        let n = 20;
        let t = std::time::Instant::now();
        for _ in 0..n {
            launch_ptq1_0_matvec(&weights, &x, rows, row_bytes).expect("kernel");
        }
        let per = t.elapsed().as_secs_f64() / n as f64;
        let q4_row_bytes = cols / 32 * 18;
        let q4 = pseudo_bytes(4, rows * q4_row_bytes);
        launch_q4_0_matvec(&q4, &x, rows, q4_row_bytes).expect("warm");
        let t = std::time::Instant::now();
        for _ in 0..n {
            launch_q4_0_matvec(&q4, &x, rows, q4_row_bytes).expect("kernel");
        }
        let per_q4 = t.elapsed().as_secs_f64() / n as f64;
        if rows == 64 {
            // The smallest shape IS the per-launch cost.
            fixed = per.min(per_q4);
            eprintln!(
                "ptq1_0 per-launch host cost: {:.3} ms (subtracted below)",
                fixed * 1e3
            );
            continue;
        }
        let net = (per - fixed).max(1e-9);
        let net_q4 = (per_q4 - fixed).max(1e-9);
        eprintln!(
            "ptq1_0 {rows}x{cols}: {:.3} ms raw, {:.3} net, {:.1} GB/s | q4_0: {:.3} raw, \
             {:.3} net, {:.1} GB/s",
            per * 1e3,
            net * 1e3,
            (rows * row_bytes) as f64 / net / 1e9,
            per_q4 * 1e3,
            net_q4 * 1e3,
            (rows * q4_row_bytes) as f64 / net_q4 / 1e9
        );
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_0_mul_mm_matches_cpu_matvec() {
    // Q4_0 mul_mm vs N× matvec. Finite f16 scales (same construction as
    // `launch_q4_0_matvec_matches_cpu_reference`) — raw pseudo_bytes can
    // decode to NaN halves and only exercise NaN==NaN agreement.
    let rows = 67;
    let cols = 320; // 10 Q4_0 blocks/row
    let batch_size = 9;
    let blocks_per_row = cols / frink_quant::Q4_0_BLOCK_ELEMS;
    let row_bytes = blocks_per_row * frink_quant::Q4_0_BLOCK_BYTES;

    let mut weights = Vec::with_capacity(rows * row_bytes);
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

    let mut x_batch = Vec::with_capacity(batch_size * cols);
    let mut expected = Vec::with_capacity(batch_size * rows);
    for b in 0..batch_size {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i + b * 23) as f32 * 0.027).sin())
            .collect();
        let y = launch_q4_0_matvec(&weights, &x, rows, row_bytes).expect("matvec");
        expected.extend_from_slice(&y);
        x_batch.extend_from_slice(&x);
    }

    let got = launch_q4_0_mul_mm(&weights, &x_batch, rows, row_bytes, batch_size).expect("mul_mm");
    assert_eq!(got.len(), expected.len());
    for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert_close_relative(*a, *b, i);
    }
}
