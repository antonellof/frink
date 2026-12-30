use super::*;

/// Deterministic pseudo-random byte generator for building real,
/// non-trivial K-quant block bytes -- no `quantize_qX_k` producer
/// exists in `frink_quant` (these formats are load-only), the same
/// convention `frink-cuda`'s equivalent tests use.
pub(super) fn pseudo_bytes(seed: u32, len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        })
        .collect()
}

/// GPU-vs-CPU agreement check for the K-quant kernels, using a
/// *relative* error bound rather than a fixed absolute one -- same
/// reasoning and same tolerance as `frink-cuda::gpu::tests::assert_close_relative`:
/// these kernels apply each block's scale/min *inside* a per-element
/// `acc += (d1 * q - min1) * x[i]` accumulation (hundreds of float
/// multiply-adds per row), so GPU-vs-CPU results can differ by
/// float-rounding-order alone (Metal's default fast-math mode may
/// contract `a*b+c` into a single-rounding fused multiply-add the
/// same way NVRTC does; plain Rust `f32` arithmetic does not
/// auto-contract). Also treats NaN==NaN as agreement, for the same
/// reason the CUDA-side helper does: pseudo-random block bytes can
/// happen to decode as a NaN/Inf `half` scale, and two backends that
/// both produce NaN from the same degenerate input have actually
/// agreed, even though IEEE754 NaN comparisons are always false.
pub(super) fn assert_close_relative(got: f32, want: f32, row: usize) {
    if want.is_nan() {
        assert!(
            got.is_nan(),
            "row {row}: CPU reference is NaN but GPU={got} is not"
        );
        return;
    }
    let tol = 1e-4 * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol,
        "row {row}: GPU={got} CPU reference={want} (relative tolerance {tol})"
    );
}

/// Builds `rows` real (non-zero, non-trivial) blocks of `block_bytes`
/// each for a K-quant format, and the matching `expected` output via
/// `scalar_dot` (`frink_quant::dot_q{4,5,6}_k_f32_scalar` --
/// independently verified elsewhere in this workspace), so the
/// ignored GPU tests below check real numerical agreement with that
/// trusted CPU reference, not just "the launch didn't error."
fn real_k_quant_test_matrix(
    rows: usize,
    cols: usize,
    block_bytes: usize,
    scalar_dot: impl Fn(&[u8], &[f32]) -> f32,
) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let n_blocks_per_row = cols / 256;
    let row_bytes = n_blocks_per_row * block_bytes;
    let mut weights = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        weights.extend(pseudo_bytes(r as u32 + 1, row_bytes));
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.021).sin()).collect();
    let expected: Vec<f32> = (0..rows)
        .map(|r| scalar_dot(&weights[r * row_bytes..(r + 1) * row_bytes], &x))
        .collect();
    (weights, x, expected)
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_k_matvec_matches_cpu_reference() {
    // 5 rows exercises the multi-row TG (NR=4) plus a partial last group.
    let rows = 5;
    let cols = 512; // 2 Q4_K super-blocks per row
    let (weights, x, expected) = real_k_quant_test_matrix(
        rows,
        cols,
        frink_quant::Q4_K_BLOCK_BYTES,
        frink_quant::dot_q4_k_f32_scalar,
    );

    let result = launch_q4_k_matvec(&weights, &x, rows, frink_quant::Q4_K_BLOCK_BYTES * 2)
        .expect("kernel launch");
    assert_eq!(result.len(), expected.len());
    for (i, (got, want)) in result.iter().zip(expected.iter()).enumerate() {
        assert_close_relative(*got, *want, i);
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q5_k_matvec_matches_cpu_reference() {
    // 5 rows exercises NSG=2 (2 rows/TG) plus a partial last group.
    let rows = 5;
    let cols = 512; // 2 Q5_K super-blocks per row
    let (weights, x, expected) = real_k_quant_test_matrix(
        rows,
        cols,
        frink_quant::Q5_K_BLOCK_BYTES,
        frink_quant::dot_q5_k_f32_scalar,
    );

    let result = launch_q5_k_matvec(&weights, &x, rows, frink_quant::Q5_K_BLOCK_BYTES * 2)
        .expect("kernel launch");
    assert_eq!(result.len(), expected.len());
    for (i, (got, want)) in result.iter().zip(expected.iter()).enumerate() {
        assert_close_relative(*got, *want, i);
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q6_k_matvec_matches_cpu_reference() {
    let rows = 5; // multi-row TG (NR=4) + partial last group
    let cols = 512; // 2 Q6_K super-blocks per row
    let (weights, x, expected) = real_k_quant_test_matrix(
        rows,
        cols,
        frink_quant::Q6_K_BLOCK_BYTES,
        frink_quant::dot_q6_k_f32_scalar,
    );

    let result = launch_q6_k_matvec(&weights, &x, rows, frink_quant::Q6_K_BLOCK_BYTES * 2)
        .expect("kernel launch");
    assert_eq!(result.len(), expected.len());
    for (i, (got, want)) in result.iter().zip(expected.iter()).enumerate() {
        assert_close_relative(*got, *want, i);
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_matvec_batch_matches_sequential_launches() {
    // Multi-x batch (distinct from rows_per_tg multi-row): N
    // activations share one weight matrix / one CB wait.
    let rows = 8;
    let cols = 256;
    let batch_size = 4;
    let row_bytes = (cols / frink_quant::Q8_0_BLOCK_ELEMS) * frink_quant::Q8_0_BLOCK_BYTES;
    let (weights, _x0, _) = real_q8_0_test_matrix(rows, cols);

    let mut x_batch = Vec::with_capacity(batch_size * cols);
    let mut expected = Vec::with_capacity(batch_size * rows);
    for b in 0..batch_size {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i + b * 17) as f32 * 0.041).sin())
            .collect();
        let y = launch_q8_0_matvec(&weights, &x, rows, row_bytes).expect("single launch");
        expected.extend_from_slice(&y);
        x_batch.extend_from_slice(&x);
    }

    let (src, fn_name, block_bytes, block_elems, rows_per_tg) =
        matvec_launch_meta("Q8_0").expect("Q8_0 meta");
    let launch = MatvecLaunch {
        kernel_src: src,
        fn_name,
        block_bytes,
        block_elems,
        weights: &weights,
        rows,
        row_bytes,
        rows_per_tg,
        scale: None,
    };
    let got = launch_matvec_batch(&launch, &x_batch, batch_size).expect("batch launch");
    assert_eq!(got.len(), expected.len());
    for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-2,
            "elem {i}: batch={a} sequential={b} (diff too large)"
        );
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_k_mul_mm_matches_cpu_matvec() {
    // Q4_K mul_mm vs N× matvec: same dequant identity, so the batched
    // path must reproduce each per-activation matvec.
    let rows = 9;
    let cols = 512; // 2 Q4_K blocks/row
    let batch_size = 7;
    let row_bytes = (cols / 256) * frink_quant::Q4_K_BLOCK_BYTES;
    let (weights, _x0, _) = real_k_quant_test_matrix(
        rows,
        cols,
        frink_quant::Q4_K_BLOCK_BYTES,
        frink_quant::dot_q4_k_f32_scalar,
    );

    let mut x_batch = Vec::with_capacity(batch_size * cols);
    let mut expected = Vec::with_capacity(batch_size * rows);
    for b in 0..batch_size {
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i + b * 23) as f32 * 0.027).sin())
            .collect();
        let y = launch_q4_k_matvec(&weights, &x, rows, row_bytes).expect("matvec");
        expected.extend_from_slice(&y);
        x_batch.extend_from_slice(&x);
    }

    let got = launch_q4_k_mul_mm(&weights, &x_batch, rows, row_bytes, batch_size).expect("mul_mm");
    assert_eq!(got.len(), expected.len());
    for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert_close_relative(*a, *b, i);
    }
}

/// Q6_K counterpart of [`realistic_q4_k_matrix`]: the block's `d` half
/// (bytes 208..210) is forced to a realistic magnitude so the value
/// range matches what the format actually produces. Left random, it
/// dotted to -2.4e8 and overflowed the GEMM's half tiles to NaN.
fn realistic_q6_k_matrix(rows: usize, cols: usize) -> Vec<u8> {
    let n_blocks_per_row = cols / 256;
    let row_bytes = n_blocks_per_row * frink_quant::Q6_K_BLOCK_BYTES;
    let mut weights = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        let mut row = pseudo_bytes(r as u32 + 7, row_bytes);
        for b in 0..n_blocks_per_row {
            let d_off = b * frink_quant::Q6_K_BLOCK_BYTES + 208;
            let d = half::f16::from_f32(0.0015 + 0.0004 * ((r + b) % 4) as f32);
            row[d_off..d_off + 2].copy_from_slice(&d.to_le_bytes());
        }
        weights.extend_from_slice(&row);
    }
    weights
}

/// Q6_K twin of the Q4_K GEMM check. Same reasoning: shapes chosen to
/// include ones that are not multiples of the 64x32 tile.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q6_k_mul_mm_sg_matches_the_matvec_it_replaces() {
    for &(rows, cols, batch_size) in &[(64usize, 512usize, 32usize), (9, 512, 7), (70, 768, 33)] {
        let row_bytes = (cols / 256) * frink_quant::Q6_K_BLOCK_BYTES;
        let weights = realistic_q6_k_matrix(rows, cols);

        let mut x_batch = Vec::with_capacity(batch_size * cols);
        let mut expected = Vec::with_capacity(batch_size * rows);
        for b in 0..batch_size {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i + b * 23) as f32 * 0.027).sin())
                .collect();
            let y = launch_q6_k_matvec(&weights, &x, rows, row_bytes).expect("matvec");
            expected.extend_from_slice(&y);
            x_batch.extend_from_slice(&x);
        }

        let got = launch_q6_k_mul_mm_sg(&weights, &x_batch, rows, row_bytes, batch_size)
            .expect("simdgroup q6_k mul_mm");
        assert_eq!(got.len(), expected.len(), "{rows}x{cols}x{batch_size}");
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 1e-3 * scale.max(1.0);
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{rows}x{cols}x{batch_size} idx {i}: gemm={a} matvec={b} (tol {tol})"
            );
        }
    }
}

/// Q4_K blocks whose scale halves are realistic in magnitude.
///
/// `real_k_quant_test_matrix` fills every byte pseudo-randomly, which
/// lets `d`/`dmin` decode to enormous f16 values (one row dotted to
/// 1.5e8). An f32 matvec absorbs that; the simdgroup GEMM stages its
/// weight tile in `half` and overflows to NaN. Real Q4_K weights are
/// O(0.1), so the fixture was testing a regime the format never
/// produces. Quant nibbles and the packed 6-bit scale bytes stay
/// pseudo-random -- that is the part worth exercising.
fn realistic_q4_k_matrix(rows: usize, cols: usize) -> Vec<u8> {
    let n_blocks_per_row = cols / 256;
    let row_bytes = n_blocks_per_row * frink_quant::Q4_K_BLOCK_BYTES;
    let mut weights = Vec::with_capacity(rows * row_bytes);
    for r in 0..rows {
        let mut row = pseudo_bytes(r as u32 + 1, row_bytes);
        for b in 0..n_blocks_per_row {
            let base = b * frink_quant::Q4_K_BLOCK_BYTES;
            let d = half::f16::from_f32(0.008 + 0.001 * ((r + b) % 5) as f32);
            let dmin = half::f16::from_f32(0.003 + 0.0005 * ((r + b) % 3) as f32);
            row[base..base + 2].copy_from_slice(&d.to_le_bytes());
            row[base + 2..base + 4].copy_from_slice(&dmin.to_le_bytes());
        }
        weights.extend_from_slice(&row);
    }
    weights
}

/// The simdgroup GEMM must agree with the matvec it replaces. This is
/// the assertion the previous simdgroup attempt could not make -- its
/// dequant did not match, so it was left returning `Err`.
///
/// Dimensions are deliberately *not* multiples of the 64x32 tile, so
/// the partial-tile store path is exercised too; a kernel that only
/// handles whole tiles silently corrupts the edges of a real prompt.
/// The exact-tile pipeline may only be picked when *both* dst dims tile
/// exactly: it has no ragged-edge store path, so choosing it for a
/// ragged shape writes past the matrix. Pure selection logic, no GPU.
#[test]
fn mul_mm_sg_variant_picks_the_small_threadgroup_only_on_exact_tiles() {
    assert_eq!(
        mul_mm_sg_variant_for(false, "q4_k_mul_mm_sg", 2048, 512),
        ("q4_k_mul_mm_sg_a", MUL_MM_SG_SMEM_ALIGNED)
    );
    assert_eq!(
        mul_mm_sg_variant_for(false, "q4_k_mul_mm_sg_f16", 8192, 64),
        ("q4_k_mul_mm_sg_f16_a", MUL_MM_SG_SMEM_ALIGNED)
    );
    // Ragged in exactly one dim is still ragged.
    for (rows, batch) in [(2048usize, 513usize), (2050, 512), (70, 33), (0, 0)] {
        let (name, smem) = mul_mm_sg_variant_for(false, "q4_k_mul_mm_sg", rows, batch);
        if rows.is_multiple_of(64) && batch.is_multiple_of(32) {
            continue;
        }
        assert_eq!(name, "q4_k_mul_mm_sg", "{rows}x{batch}");
        assert_eq!(smem, MUL_MM_SG_SMEM_BC, "{rows}x{batch}");
    }
    // A kernel with no `_a` sibling must fall back, not be renamed.
    assert_eq!(
        mul_mm_sg_variant_for(false, "q4_k_mul_mm_id", 2048, 512),
        ("q4_k_mul_mm_id", MUL_MM_SG_SMEM_BC)
    );
}

/// The tensor arm has one body for both pipelines (its store clips
/// the edge tile), so it never picks `_a` and always asks for the
/// half A tile alone.
#[test]
fn the_tensor_arm_keeps_the_name_and_asks_for_the_a_tile_only() {
    for (rows, batch) in [(2048usize, 512usize), (2050, 513), (70, 33)] {
        assert_eq!(
            mul_mm_sg_variant_for(true, "q4_k_mul_mm_sg", rows, batch),
            ("q4_k_mul_mm_sg", crate::tensor_mm::SMEM),
            "{rows}x{batch}"
        );
    }
}

#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn launch_q4_k_mul_mm_sg_matches_the_matvec_it_replaces() {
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
        let row_bytes = (cols / 256) * frink_quant::Q4_K_BLOCK_BYTES;
        let weights = realistic_q4_k_matrix(rows, cols);

        let mut x_batch = Vec::with_capacity(batch_size * cols);
        let mut expected = Vec::with_capacity(batch_size * rows);
        for b in 0..batch_size {
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i + b * 23) as f32 * 0.027).sin())
                .collect();
            let y = launch_q4_k_matvec(&weights, &x, rows, row_bytes).expect("matvec");
            expected.extend_from_slice(&y);
            x_batch.extend_from_slice(&x);
        }

        let got = launch_q4_k_mul_mm_sg(&weights, &x_batch, rows, row_bytes, batch_size)
            .expect("simdgroup mul_mm");
        assert_eq!(got.len(), expected.len(), "{rows}x{cols}x{batch_size}");

        // Tolerance is absolute and scaled to the magnitude of the
        // data, not relative per element. The GEMM stages its tiles in
        // `half`, so its error tracks the size of the terms being
        // summed -- not the size of the result, which can cancel to
        // near zero. Measured on this fixture: max |expected| 447,
        // worst absolute deviation 0.081, i.e. 1.8e-4 of scale. A
        // per-element relative check flags those cancelled entries at
        // 950% while a genuine indexing bug -- which moves results by
        // order-of-magnitude the data itself -- would sail past it.
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 1e-3 * scale.max(1.0);
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{rows}x{cols}x{batch_size} idx {i}: gemm={a} matvec={b} (tol {tol})"
            );
        }
    }
}
