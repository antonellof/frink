//! Rows that are not whole K steps of the GEMM: ggml-metal's `bc_inp`.
//! The same rows padded with zeros to a whole step are the reference, bit
//! for bit, so no tile's rounding needs a tolerance.

use super::*;
use crate::bind::testing::{buf, noise, read, run};
use crate::by_head::{encode_by_head, HeadSlots, HeadsMetal};

/// `v`'s rows of `cols` with zeros up to the next whole step.
fn padded(v: &[f32], cols: usize) -> (Vec<f32>, usize) {
    let wide = cols.next_multiple_of(32);
    let mut out = Vec::new();
    for row in v.chunks_exact(cols) {
        out.extend_from_slice(row);
        out.resize(out.len() + wide - cols, 0.0);
    }
    (out, wide)
}

fn halves(v: &[f32]) -> Vec<half::f16> {
    v.iter().map(|&v| half::f16::from_f32(v)).collect()
}

fn upper_halves(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// `x` with NaNs behind its last row: the weights' own zeros hide a finite
/// value read there.
fn guarded(x: &[f32]) -> Vec<f32> {
    [x, &[f32::NAN; 32]].concat()
}

fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert!(want.iter().any(|v| *v != 0.0), "{what}: nothing to compare");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}, cell {i}: {g} for {w}");
    }
}

/// Every entry that reads f32, half or bf16 rows, over f32 and over half
/// activations. 77 rows by 40 has an edge both ways; 64 by 128 is whole
/// tiles with and without tensor units, which is the entry without one.
///
/// Sabotage: in `RowEnd`, make `ragged` false; every width goes red.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn the_end_of_a_row_is_multiplied_as_zeros() {
    for (cols, rows, batch) in [(33, 77, 40), (47, 77, 40), (48, 64, 128), (100, 77, 130)] {
        let w = noise(rows * cols, 31, 1.0);
        let x = noise(batch * cols, 32, 1.0);
        for (fn_name, elem, half_x) in [
            ("f32_mul_mm_sg", 4, false),
            ("f32_bf16_mul_mm_sg", 4, false),
            ("bf16_mul_mm_sg", 2, false),
            ("f32_mul_mm_sg", 4, true),
            ("f16_mul_mm_sg", 2, true),
        ] {
            let product = |w: &[f32], x: &[f32], cols: usize| {
                let bytes = match fn_name {
                    "bf16_mul_mm_sg" => upper_halves(w),
                    "f16_mul_mm_sg" => crate::host_copy::bytes_of(&halves(w)).to_vec(),
                    _ => crate::host_copy::bytes_of(w).to_vec(),
                };
                let l = MulMmSgLaunch {
                    weights: &bytes,
                    rows,
                    row_bytes: cols * elem,
                    fn_name,
                    block_bytes: elem,
                    block_elems: 1,
                    scale: None,
                };
                let mut out = None;
                run(|enc, dev| {
                    let bound = resident_weight_buffer(dev, &bytes).unwrap();
                    let to = buf(dev, &vec![f32::NAN; rows * batch]);
                    if half_x {
                        let x = crate::host_copy::upload(dev, &halves(&guarded(x))).unwrap();
                        encode_mul_mm_sg_f16(enc, dev, &l, &bound, &x, &to, batch).unwrap();
                    } else {
                        let x = buf(dev, &guarded(x));
                        encode_gemm_tiles(enc, dev, &l, &bound, &x, &to, batch).unwrap();
                    }
                    out = Some(to);
                });
                read(&out.unwrap(), rows * batch)
            };
            let ((pw, wide), (px, _)) = (padded(&w, cols), padded(&x, cols));
            same_bits(
                &product(&w, &x, cols),
                &product(&pw, &px, wide),
                &format!("{fn_name} {cols} wide, half activations {half_x}"),
            );
        }
    }
}

/// The same through the id kernels, with a matrix a head.
///
/// Sabotage: in `mul_mm_id_impl`, read the activations whole; red.
#[test]
#[ignore = "needs a real Metal-capable GPU; run manually with --ignored on Apple Silicon"]
fn the_end_of_an_experts_row_is_multiplied_as_zeros() {
    let (heads, rows, n) = (3usize, 70usize, 40usize);
    for kind in ["F32", "BF16"] {
        if kind == "BF16" && !crate::tensor_mm::has_bfloat() {
            continue;
        }
        for cols in [33usize, 47, 100] {
            assert!(crate::few_row::plane_takes_gemm(kind, cols, n));
            let w = noise(heads * rows * cols, 33, 1.0);
            let x = noise(n * heads * cols, 34, 1.0);
            let product = |w: &[f32], x: &[f32]| {
                let bytes = crate::host_copy::bytes_of(w);
                let plane = HeadsMetal {
                    weights: bytes,
                    kind,
                    heads,
                    rows,
                    scales: None,
                };
                let cells = n * heads * rows;
                let mut out = None;
                run(|enc, dev| {
                    let bound = resident_weight_buffer(dev, bytes).unwrap();
                    let words = |len: usize| buf(dev, &vec![0.0; len]);
                    let (ids, lists) = (words(n * heads), words(n * heads));
                    let tiles = words(mm_id_tpe_words(n * heads, heads));
                    let slots = HeadSlots {
                        ids: &ids,
                        tiles: &tiles,
                        lists: &lists,
                    };
                    slots.write(n, heads);
                    let (x, to) = (buf(dev, &guarded(x)), buf(dev, &vec![f32::NAN; cells]));
                    encode_by_head(enc, dev, &plane, &bound, [&x, &to], slots, n).unwrap();
                    out = Some(to);
                });
                read(&out.unwrap(), cells)
            };
            let (pw, px) = (padded(&w, cols).0, padded(&x, cols).0);
            same_bits(
                &product(&w, &x),
                &product(&pw, &px),
                &format!("{kind} {cols} wide"),
            );
        }
    }
}
