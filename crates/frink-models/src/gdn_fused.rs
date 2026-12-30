//! The two fused projections a `qwen35` delta-net layer may carry in
//! place of its pairs (#705).
//!
//! The converter at llama.cpp `752103e9` merges two pairs of
//! projections that read the same input (`conversion/qwen.py`,
//! `_SHARED_INPUT_MERGES`), by default and on the linear-attention
//! layers only:
//!
//! - `blk.N.attn_qkv_gate.weight`, `[attn_qkv | attn_gate]` by row,
//!   `{n_embd, 2 key_dim + 2 value_dim}` (`qwen35.cpp:93`);
//! - `blk.N.ssm_beta_alpha.weight`, `[ssm_beta | ssm_alpha]` by row,
//!   `{n_embd, 2 n_v_heads}` (`qwen35.cpp:101`).
//!
//! `qwen35.cpp` creates each fused tensor first and falls back to its
//! pair when the file has none (`:93-105`); the two choices are
//! independent. The graph runs ONE matmul over the fused weight and
//! takes the halves as views of its output (`build_qkvz`, `:258-277`;
//! `:403-410`). A row of a projection is its own dot product, so the
//! views are exactly the products of the row ranges: the loader cuts
//! the fused weight by row into the matrices [`crate::gdn::Gdn`]
//! already holds, and every body (host, Metal decode, Metal prefill)
//! runs the pair it always ran. A quantized weight is cut without a
//! copy (`slice_quantized_rows`, a sub-range of the same mapping).
//!
//! `qwen35` and, since `752103e9`, `qwen35moe` read them, in the same
//! layout (`qwen35moe.cpp:92-105`, `build_qkvz` `:265-285`,
//! `:405-424`), and `qwen4exp` (`qwen4exp.cpp`, `create_merged`).
//! `qwen3next.cpp` creates the pairs alone, so a file of
//! it carrying a fused tensor does not load upstream, and is refused
//! here by name.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::gdn::{BetaAlpha, GdnHparams};
use crate::loader::{load_weight_matrix, slice_quantized_rows, LoadError};

/// Architectures whose graph creates the fused tensors
/// (`grep -l LLM_TENSOR_ATTN_QKV_GATE src/models/*.cpp` over the
/// delta-net graphs at `752103e9`).
pub const FUSED_ARCHITECTURES: &[&str] = &["qwen35", "qwen35moe", "qwen4exp"];

/// `blk.N.attn_qkv_gate.weight`'s suffix.
pub const QKV_GATE: &str = "attn_qkv_gate.weight";
/// `blk.N.ssm_beta_alpha.weight`'s suffix.
pub const BETA_ALPHA: &str = "ssm_beta_alpha.weight";

/// What a layer's file holds in place of a pair, each independently
/// `None` when it holds the pair instead.
pub struct FusedProjections {
    /// `(attn_qkv, attn_gate)` cut from `attn_qkv_gate`.
    pub qkv_z: Option<(WeightMatrix, WeightMatrix)>,
    /// `ssm_beta` and `ssm_alpha` cut from `ssm_beta_alpha`.
    pub beta_alpha: Option<BetaAlpha>,
}

impl FusedProjections {
    /// Reads layer `layer`'s fused tensors, if any, checking each
    /// against `qwen35.cpp:93,101`'s shape. Refuses one on an
    /// architecture whose graph never creates it.
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        layer: usize,
        h: GdnHparams,
        hidden_dim: usize,
    ) -> Result<Self, LoadError> {
        let name = |t: &str| format!("blk.{layer}.{t}");
        let present = |t: &str| file.find_tensor(&name(t)).is_some();
        if !FUSED_ARCHITECTURES.contains(&arch) {
            if let Some(t) = [QKV_GATE, BETA_ALPHA].into_iter().find(|t| present(t)) {
                return Err(LoadError::UnsupportedFeature(
                    name(t),
                    format!(
                        "`{arch}`'s graph creates only the separate projections at the \
                         llama.cpp pin (the fused form is `qwen35.cpp:93,101`'s); the file \
                         does not load upstream"
                    ),
                ));
            }
            return Ok(Self {
                qkv_z: None,
                beta_alpha: None,
            });
        }
        let fused = |t: &str, halves: [usize; 2]| -> Result<Option<[WeightMatrix; 2]>, LoadError> {
            if !present(t) {
                return Ok(None);
            }
            let m = load_weight_matrix(file, &name(t))?;
            let rows = halves[0] + halves[1];
            if m.rows() != rows || m.cols() != hidden_dim {
                return Err(LoadError::UnsupportedFeature(
                    name(t),
                    format!(
                        "{}x{}; qwen35.cpp:93-101 sizes it {rows}x{hidden_dim}",
                        m.rows(),
                        m.cols()
                    ),
                ));
            }
            let cut = |start, n| {
                split_rows(&m, start, n).ok_or_else(|| {
                    LoadError::UnsupportedFeature(
                        name(t),
                        "neither f32 nor a quantized kind: its rows cannot be split".to_string(),
                    )
                })
            };
            Ok(Some([cut(0, halves[0])?, cut(halves[0], halves[1])?]))
        };
        let qkv_z = fused(QKV_GATE, [h.conv_dim(), h.value_dim()])?.map(|[qkv, z]| (qkv, z));
        let beta_alpha = fused(BETA_ALPHA, [h.n_v_heads, h.n_v_heads])?
            .map(|[beta, alpha]| BetaAlpha { beta, alpha });
        Ok(Self { qkv_z, beta_alpha })
    }
}

/// Rows `start..start + n` of `m` as a matrix of their own: a
/// quantized weight as a sub-range of its bytes (zero-copy when
/// mapped), an f32 one copied. Anything else is `None`.
fn split_rows(m: &WeightMatrix, start: usize, n: usize) -> Option<WeightMatrix> {
    if let Some(part) = slice_quantized_rows(m, start, n) {
        return Some(part);
    }
    let t = m.f32_rows()?;
    let cols = t.shape[1];
    let data = t.data.get(start * cols..(start + n) * cols)?.to_vec();
    Some(m.plain_float_like(frink_core::Tensor::new(data, vec![n, cols])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::weight_matrix::{QuantKind, WeightBytes};

    fn f32_matrix(rows: usize, cols: usize) -> WeightMatrix {
        let data = (0..rows * cols).map(|i| i as f32 * 0.5 - 3.0).collect();
        WeightMatrix::F32(frink_core::Tensor::new(data, vec![rows, cols]))
    }

    /// The cut halves compute exactly the fused product's two views
    /// (`qwen35.cpp:258-277`): the first `n0` outputs, then the rest.
    #[test]
    fn the_halves_are_the_fused_product_s_views() {
        let (n0, n1, cols) = (5, 3, 4);
        let fused = f32_matrix(n0 + n1, cols);
        let x: Vec<f32> = (0..cols).map(|i| 1.0 - i as f32 * 0.25).collect();
        let whole = fused.apply_cpu(&x);
        let a = split_rows(&fused, 0, n0).unwrap();
        let b = split_rows(&fused, n0, n1).unwrap();
        assert_eq!((a.rows(), b.rows()), (n0, n1));
        assert_eq!(a.apply_cpu(&x), whole[..n0]);
        assert_eq!(b.apply_cpu(&x), whole[n0..]);
        assert!(split_rows(&fused, n0, n1 + 1).is_none(), "past the end");
    }

    /// A quantized weight is cut by byte range, row bytes intact.
    #[test]
    fn a_quantized_weight_is_cut_by_row_bytes() {
        let (rows, cols) = (4, 32);
        let row_bytes = 34; // one Q8_0 block of 32
        let bytes: Vec<u8> = (0..rows * row_bytes).map(|i| i as u8).collect();
        let m = WeightMatrix::Quantized {
            data: WeightBytes::Owned(bytes.clone()),
            rows,
            cols,
            kind: QuantKind::Q8_0,
        };
        let WeightMatrix::Quantized { data, rows: n, .. } = split_rows(&m, 1, 3).unwrap() else {
            panic!("stays quantized");
        };
        assert_eq!(n, 3);
        assert_eq!(data.as_slice(), &bytes[row_bytes..]);
    }
}
