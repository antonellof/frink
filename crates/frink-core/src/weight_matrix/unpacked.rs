//! The product of a weight ggml does not repack.
//!
//! The `CPU_REPACK` buffer serves `GGML_OP_MUL_MAT` for a 2D weight only
//! (`repack.cpp`, `extra_buffer_type::supports_op`), so a 3D one, such as
//! DeepSeek-V4's `attn_output_a` with a block per head group, runs the
//! generic `ggml_compute_forward_mul_mat`: `llamafile_sgemm` where it
//! takes the shape, the type's `vec_dot` where it does not. The integer
//! sums are those of the interleaved kernels [`WeightMatrix::apply`]
//! runs; the f32 order is not, and a later int8 activation can turn its
//! last bit into a whole step.

use frink_quant::ggml_q8_0_mul_mat;

use super::{cpu_int_dot_enabled, q8k_row_dot, scaled, Q8KRowDot, WeightMatrix};
use crate::{ggml_bf16, ggml_f32, QuantKind};

/// The `vec_dot` of a K-quant that [`WeightMatrix::apply`] interleaves,
/// and of every other Q8_K kind.
fn q8k_vec_dot(kind: QuantKind, rows: usize, n: usize) -> Option<Q8KRowDot> {
    match kind {
        QuantKind::Q4K => Some(frink_quant::q4_k_q8_batch_dot(rows, n)),
        QuantKind::Q5K => Some(frink_quant::dot_q5_k_q8),
        QuantKind::Q6K => Some(frink_quant::dot_q6_k_q8),
        k => q8k_row_dot(k),
    }
}

impl WeightMatrix {
    /// One column `x` of `ggml_mul_mat(self, b)`, for a 3D `self` and a
    /// `b` of `n` columns that is a permuted view.
    ///
    /// An F32 `b` meets an F32 weight where it lies, and `sgemm` declines
    /// a view, so that product is `vec_dot` at any width. Every other
    /// type first converts `b` into ggml's work buffer, which is
    /// contiguous, and `sgemm` then takes it from two columns.
    pub fn apply_unpacked(&self, x: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.cols(), "one activation per column");
        match self {
            WeightMatrix::F32(t) => ggml_f32::mul_mat_col(&t.data, t.cols(), x, 1),
            WeightMatrix::Bf16(t) => ggml_bf16::mul_mat_col(&t.data, t.cols(), x, n),
            WeightMatrix::Quantized {
                data,
                rows,
                cols,
                kind,
            } if cpu_int_dot_enabled() => {
                if *kind == QuantKind::Q8_0 && cols.is_multiple_of(32) {
                    return ggml_q8_0_mul_mat::mul_mat_col(data.as_slice(), *cols, x, n);
                }
                match q8k_vec_dot(*kind, *rows, n).filter(|_| cols.is_multiple_of(256)) {
                    Some(dot) => {
                        let act = frink_quant::quantize_activations_q8_k(x);
                        let row_bytes = self.block_bytes_per_row(*kind, *cols);
                        let mut out = vec![0f32; *rows];
                        Self::row_dots(&mut out, data.as_slice(), row_bytes, &act, dot);
                        out
                    }
                    None => self.apply_cpu(x),
                }
            }
            WeightMatrix::Scaled { base, scale } => {
                scaled::scale_owned(base.apply_unpacked(x, n), *scale)
            }
            _ => self.apply_cpu(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;
    use crate::weight_matrix::tests::ForceIntDot;
    use crate::weight_matrix::WeightBytes;

    const ROWS: usize = 8;

    fn wave(n: usize, step: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * step).sin() * 1.7).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    fn quantized(kind: QuantKind, cols: usize, encode: fn(&[f32], &mut Vec<u8>)) -> WeightMatrix {
        let mut data = Vec::new();
        for row in wave(ROWS * cols, 0.37).chunks_exact(cols) {
            encode(row, &mut data);
        }
        WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows: ROWS,
            cols,
            kind,
        }
    }

    /// Each storage takes the cell ggml's generic product takes for its
    /// width, and for Q8_0 that is not what [`WeightMatrix::apply`] runs:
    /// the repacked order in its place was KL 0.06 on a 99-token
    /// `deepseek41` Q8_0 prompt, through one int8 step.
    #[test]
    fn a_weight_ggml_does_not_repack_takes_the_generic_cell() {
        let _int_dot = ForceIntDot::new(true);
        let cols = 256;
        let q8 = quantized(QuantKind::Q8_0, cols, |row, out| {
            frink_quant::encode::encode_row_q8_0(row, out).expect("whole blocks");
        });
        let WeightMatrix::Quantized { data, .. } = &q8 else {
            unreachable!()
        };
        let mut not_repacked = false;
        for seed in 1..16 {
            let x = wave(cols, 0.11 * seed as f32);
            let act = frink_quant::quantize_activations_q8(&x);
            for n in [1, 2, 93] {
                let want: Vec<f32> = data
                    .as_slice()
                    .chunks_exact(cols / 32 * 34)
                    .map(|row| ggml_q8_0_mul_mat::cell(row, &act, n >= 2))
                    .collect();
                let got = q8.apply_unpacked(&x, n);
                assert_eq!(bits(&got), bits(&want), "{n} columns");
                not_repacked |= cfg!(target_arch = "aarch64") && got != q8.apply_cpu(&x);
            }
        }
        // x86 repacks no Q8_0 weight.
        assert_eq!(not_repacked, cfg!(target_arch = "aarch64"));
    }

    /// A permuted F32 view never reaches `sgemm`; a BF16 weight's
    /// activations are converted into a contiguous buffer, and do where
    /// `sgemm` has the type (x86).
    #[test]
    fn only_a_converted_batch_reaches_sgemm() {
        let cols = 256;
        let (mut f32_apart, mut bf16_apart) = (false, false);
        for seed in 1..16 {
            let w = wave(ROWS * cols, 0.37 * seed as f32);
            let x = wave(cols, 0.11 * seed as f32);
            let one = ggml_f32::mul_mat_col(&w, cols, &x, 1);
            f32_apart |= one != ggml_f32::mul_mat_col(&w, cols, &x, 93);
            let t = WeightMatrix::F32(Tensor::new(w.clone(), vec![ROWS, cols]));
            assert_eq!(bits(&t.apply_unpacked(&x, 93)), bits(&one));

            let w = ggml_bf16::round_all(&w).to_vec();
            let one = ggml_bf16::mul_mat_col(&w, cols, &x, 1);
            let many = ggml_bf16::mul_mat_col(&w, cols, &x, 93);
            bf16_apart |= one != many;
            let t = WeightMatrix::Bf16(Tensor::new(w, vec![ROWS, cols]));
            assert_eq!(bits(&t.apply_unpacked(&x, 1)), bits(&one));
            assert_eq!(bits(&t.apply_unpacked(&x, 93)), bits(&many));
        }
        assert_eq!(f32_apart, ggml_f32::has_sgemm(), "the two F32 cells");
        assert_eq!(bf16_apart, cfg!(target_arch = "x86_64"));
    }
}
