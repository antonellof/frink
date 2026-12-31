//! A `Bf16` matrix multiplies as ggml's CPU multiplies a BF16 weight
//! (#726): activations rounded to bf16, then `ggml_vec_dot_bf16` or,
//! for a prompt batch on x86, the `tinyBLAS` cell.

use super::WeightMatrix;
use crate::ggml_bf16;
use crate::tensor::Tensor;

const ROWS: usize = 8;
const COLS: usize = 40;

/// Bf16 weights, and activations that are NOT bf16 values, so the
/// rounding has something to do.
fn weights_and_batch(seed: u32, batch: usize) -> (Vec<f32>, Vec<f32>) {
    let w = (0..ROWS * COLS)
        .map(|i| ggml_bf16::round(((i as u32 * 7 + seed) as f32 * 0.37).sin() * 0.8))
        .collect();
    let x = (0..batch * COLS)
        .map(|i| ((i as u32 * 5 + seed) as f32 * 0.23).cos() * 1.3 + 0.001)
        .collect();
    (w, x)
}

/// `GGML_FP32_TO_BF16` element by element: the reference the product's
/// own rounding of the batch is held to.
fn rounded(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| ggml_bf16::round(v)).collect()
}

fn bf16(w: &[f32]) -> WeightMatrix {
    WeightMatrix::Bf16(Tensor::new(w.to_vec(), vec![ROWS, COLS]))
}

/// One token: every row is `ggml_vec_dot_bf16` of the row and the
/// activation rounded to bf16, bit for bit.
#[test]
fn a_bf16_matvec_rounds_the_activation_and_dots_as_ggml() {
    let (w, x) = weights_and_batch(1, 1);
    let got = bf16(&w).apply_cpu(&x);
    let xr = rounded(&x);
    for (r, row) in w.as_chunks::<COLS>().0.iter().enumerate() {
        assert_eq!(
            got[r].to_bits(),
            ggml_bf16::vec_dot(row, &xr).to_bits(),
            "row {r}"
        );
    }
    // The rounding must move some answer, or the test pins nothing
    // about it: the same weights as F32 keep the activation.
    let differs = (0..16).any(|s| {
        let (w, x) = weights_and_batch(s, 1);
        let f32_out = WeightMatrix::F32(Tensor::new(w.clone(), vec![ROWS, COLS])).apply_cpu(&x);
        bf16(&w).apply_cpu(&x) != f32_out
    });
    assert!(differs, "bf16 rounding of the activation changed nothing");
}

/// A batch: `[batch, rows]`, each cell the kernel ggml picks for the
/// shape (`tinyBLAS` from two tokens on x86, `ggml_vec_dot_bf16`
/// otherwise), and a batch of one is the matvec.
#[test]
fn a_bf16_batch_takes_the_kernel_the_shape_selects() {
    let _host = super::HostScope::new();
    for batch in [1, 2, 5] {
        let (w, x) = weights_and_batch(3, batch);
        let m = bf16(&w);
        let got = m.apply_batch(&x, batch);
        let sgemm = ggml_bf16::takes_sgemm(ROWS, batch);
        for b in 0..batch {
            let xr = rounded(&x[b * COLS..(b + 1) * COLS]);
            for (r, row) in w.as_chunks::<COLS>().0.iter().enumerate() {
                assert_eq!(
                    got[b * ROWS + r].to_bits(),
                    ggml_bf16::cell(row, &xr, sgemm).to_bits(),
                    "batch {batch}, token {b}, row {r}"
                );
            }
        }
        if batch == 1 {
            assert_eq!(got, m.apply_cpu(&x));
        }
    }
}

/// A routed expert's batch is `ggml_mul_mat_id`: the type's `vec_dot`
/// for every cell, never `tinyBLAS`.
#[test]
fn a_routed_plain_float_batch_is_vec_dot_for_every_cell() {
    let batch = 4;
    let (w, x) = weights_and_batch(7, batch);
    let got = bf16(&w).apply_batch_routed(&x, batch, None);
    for b in 0..batch {
        let xr = rounded(&x[b * COLS..(b + 1) * COLS]);
        for (r, row) in w.as_chunks::<COLS>().0.iter().enumerate() {
            assert_eq!(
                got[b * ROWS + r].to_bits(),
                ggml_bf16::vec_dot(row, &xr).to_bits(),
                "token {b}, row {r}"
            );
        }
    }
    let f = WeightMatrix::F32(Tensor::new(w.clone(), vec![ROWS, COLS]));
    let got = f.apply_batch_routed(&x, batch, None);
    for (b, x) in x.as_chunks::<COLS>().0.iter().enumerate() {
        for (r, row) in w.as_chunks::<COLS>().0.iter().enumerate() {
            assert_eq!(
                got[b * ROWS + r].to_bits(),
                crate::ggml_f32::vec_dot(row, x).to_bits(),
                "f32 token {b}, row {r}"
            );
        }
    }
}

/// Rows cut out of a `Bf16` matrix stay `Bf16`, and both plain floats
/// lend their rows to a GPU launch.
#[test]
fn plain_float_storage_is_kept_and_lent() {
    let (w, _) = weights_and_batch(0, 1);
    let m = bf16(&w);
    let part = m.plain_float_like(Tensor::new(w[..COLS].to_vec(), vec![1, COLS]));
    assert!(matches!(part, WeightMatrix::Bf16(_)));
    let f = WeightMatrix::F32(Tensor::new(w.clone(), vec![ROWS, COLS]));
    assert!(matches!(
        f.plain_float_like(Tensor::new(w[..COLS].to_vec(), vec![1, COLS])),
        WeightMatrix::F32(_)
    ));
    assert_eq!(m.f32_rows().map(|t| t.data.len()), Some(ROWS * COLS));
    assert_eq!(m.quant_kind(), None);
}
