//! A plain float matrix (F32, BF16, or F16 widened at load) multiplied
//! outside the fused stacks while Metal is on.
//!
//! ggml-metal has one rule for every matrix, and
//! `frink_metal::few_row::mat_path` is that rule here. Above 8 rows it
//! names the GEMM, which rounds both operands to its tile's type: that
//! product runs on the GPU, because its rounding decides near ties
//! (#1181). Every other kernel it can name multiplies in f32 and rounds
//! nothing, so the host computes the same product without a command
//! buffer. A BF16 matrix is no exception there: only ggml's CPU rounds
//! its activations to bf16.
//!
//! F16 weights arrive as F32. The GEMM's half tile holds them exactly,
//! as `kernel_mul_mm_f16_f32`'s does, and the short batches ggml runs
//! through other kernels for F16 than for F32 are f32 products in both.

use super::WeightMatrix;
use crate::tensor::Tensor;

impl WeightMatrix {
    /// `[batch, rows]` of a plain float matrix as ggml-metal computes
    /// it, or `None` for any other storage.
    pub(super) fn plain_metal_batch(&self, x_batch: &[f32], batch: usize) -> Option<Vec<f32>> {
        let t = self.f32_rows()?;
        let bf16 = matches!(self, WeightMatrix::Bf16(_));
        match frink_metal::gpu::launch_plain_gemm(&t.data, t.rows(), t.cols(), bf16, x_batch, batch)
        {
            Ok(Some(out)) => return Some(out),
            Ok(None) => {}
            Err(e) => eprintln!("frink: Metal f32 GEMM failed, the host multiplies: {e}"),
        }
        Some(f32_product(t, x_batch, batch))
    }
}

/// The product in f32 on the host, nothing rounded, each row the same in
/// every batch.
pub(super) fn f32_product(t: &Tensor, x_batch: &[f32], batch: usize) -> Vec<f32> {
    let xt = Tensor::new(x_batch.to_vec(), vec![batch, t.cols()]);
    crate::matmul::matmul_f32_for_metal(&xt, t).data
}
