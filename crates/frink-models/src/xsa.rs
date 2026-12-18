//! EXCLUSIVE SELF-ATTENTION (XSA): each head's output loses its
//! component along the token's own value.
//!
//! `src/models/limite.cpp:190-204` at the pin, on a layer carrying
//! `blk.N.attn_xsa_alpha.weight` (`{n_head}`, `TENSOR_NOT_REQUIRED`,
//! `:60`):
//!
//! ```text
//! y    = attention output, [head_dim, n_group, n_head_kv, n_tokens]
//! vn   = ggml_l2_norm(Vcur, xsa_eps)          // :195, the layer's V, value embedding added
//! proj = ggml_sum_rows(y * vn)                // per head: <y_h, vn_kv(h)>
//! proj = proj * alpha                         // alpha[h], h = kv * n_group + g
//! y    = y - vn * proj
//! ```
//!
//! After the attention and before the per-head gate and `wo`
//! (`:207-216`). `xsa_eps` is `{arch}.attention.xsa_epsilon`, optional,
//! default 0 (`:10`); `ggml_l2_norm` asserts it is not negative
//! (`ggml.c`), which `crate::models::limite` refuses at load.
//!
//! # Where it lives
//!
//! `Decoder::attn_branch_rows`, the one tail between the attention and
//! `wo` that every host body takes, which is handed the layer's V rows
//! for it. The fused views refuse a layer that carries an alpha.

use frink_gguf::TensorSource;

use crate::loader::{load_f32_vec_optional, LoadError};

/// One layer's exclusive self-attention.
#[derive(Debug, Clone, PartialEq)]
pub struct Xsa {
    /// `attn_xsa_alpha`, one per query head.
    pub alpha: Vec<f32>,
    /// `{arch}.attention.xsa_epsilon`, the `ggml_l2_norm` floor.
    pub eps: f32,
}

impl Xsa {
    /// Layer `l`'s alpha where the graph reads one (`lines`,
    /// `TensorFacts::xsa`); `None` elsewhere, so the tensor is refused
    /// as unread there.
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        lines: Option<&str>,
        l: usize,
        n_heads: usize,
    ) -> Result<Option<Self>, LoadError> {
        let Some(lines) = lines else {
            return Ok(None);
        };
        let name = format!("blk.{l}.attn_xsa_alpha.weight");
        let Some(alpha) = load_f32_vec_optional(file, &name)? else {
            return Ok(None);
        };
        if alpha.len() != n_heads {
            return Err(LoadError::UnsupportedFeature(
                arch.to_string(),
                format!(
                    "`{name}` has {} entries; {lines} creates it {{n_head}} ({n_heads})",
                    alpha.len()
                ),
            ));
        }
        let eps = file
            .metadata(&format!("{arch}.attention.xsa_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(0.0);
        Ok(Some(Self { alpha, eps }))
    }

    /// `y -= vn * (alpha * <y, vn>)` for every head of `rows` rows:
    /// `attn_out` is `[rows][n_heads * head_dim]`, `v` the layer's
    /// `[rows][n_kv_heads * head_dim]` (query head `h` reads KV head
    /// `h / n_group`).
    pub fn apply(&self, attn_out: &mut [f32], v: &[f32], rows: usize, head_dim: usize) {
        let n_heads = self.alpha.len();
        debug_assert_eq!(attn_out.len(), rows * n_heads * head_dim);
        let n_kv_heads = v.len() / (rows * head_dim);
        let n_group = n_heads / n_kv_heads;
        let mut prods = vec![0f32; head_dim];
        for (y_row, v_row) in attn_out
            .chunks_mut(n_heads * head_dim)
            .zip(v.chunks(n_kv_heads * head_dim))
        {
            for (kv, v_head) in v_row.chunks(head_dim).enumerate() {
                let mut vn = v_head.to_vec();
                frink_core::gdn::l2_normalize(&mut vn, self.eps);
                for g in 0..n_group {
                    let h = kv * n_group + g;
                    let y = &mut y_row[h * head_dim..(h + 1) * head_dim];
                    // `ggml_mul` then `ggml_sum_rows`: each product
                    // rounded, the row summed as `ggml_vec_sum_f32`.
                    for ((p, a), b) in prods.iter_mut().zip(y.iter()).zip(&vn) {
                        *p = a * b;
                    }
                    let proj = frink_core::ggml_f32::vec_sum(&prods) * self.alpha[h];
                    for (y, n) in y.iter_mut().zip(&vn) {
                        *y -= n * proj;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Against the formula, with two query heads per KV head and alphas
    /// that differ per head: an alpha indexed by the KV head, a V that is
    /// not normalised, or the projection added rather than subtracted
    /// each answers otherwise. At alpha 1 the head ends orthogonal to its
    /// own V.
    #[test]
    fn each_head_loses_its_alpha_scaled_projection_on_its_own_value() {
        let head_dim = 3;
        let v = [3.0f32, 0.0, 4.0, 0.0, 2.0, 0.0];
        let y0 = [
            1.0f32, 2.0, 3.0, -1.0, 0.5, 2.0, 4.0, -3.0, 1.0, 0.0, 1.0, 1.0,
        ];
        let xsa = Xsa {
            alpha: vec![1.0, 0.5, -0.25, 2.0],
            eps: 1e-6,
        };
        let mut y = y0;
        xsa.apply(&mut y, &v, 1, head_dim);
        for h in 0..4 {
            let kv = h / 2;
            let raw = &v[kv * 3..kv * 3 + 3];
            let len = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
            let vn: Vec<f32> = raw.iter().map(|x| x / len).collect();
            let yh = &y0[h * 3..h * 3 + 3];
            let dot: f32 = yh.iter().zip(&vn).map(|(a, b)| a * b).sum();
            for i in 0..3 {
                let want = yh[i] - vn[i] * dot * xsa.alpha[h];
                assert!((y[h * 3 + i] - want).abs() < 1e-5, "head {h}");
            }
        }
        let dot0: f32 = y[..3]
            .iter()
            .zip([0.6f32, 0.0, 0.8])
            .map(|(a, b)| a * b)
            .sum();
        assert!(dot0.abs() < 1e-5, "alpha 1 leaves nothing along V: {dot0}");
    }
}
