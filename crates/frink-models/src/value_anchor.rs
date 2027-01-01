//! Values mixed from layer 0's: every later layer gates its own V and adds
//! layer 0's V of the same token, each K/V head a mix of layer 0's heads.
//!
//! `src/models/quark.cpp:125-151,186-190` at the pin:
//!
//! ```text
//! v0   = layer 0's V                                    // before anything touches it
//! z    = W_z x / sqrtf(n_embd)                          // x: the layer's normed input
//! gate = 2 * sigmoid(z[..n_kv])
//! mix  = tanh(z[n_kv..]) + lambda                       // {n_kv, n_kv_0}
//! V[g] = gate[g] * V[g] + sum_h mix[g, h] * v0[h]
//! ```
//!
//! `v0` is the step's own: a row of it belongs to the token the row of V
//! does, so it is no state and nothing keeps it between steps. Layer 0
//! leaves its rows in the step's `ValueInputRows` and the other layers read
//! them there, in the one place every host body takes V from
//! (`crate::value_experts::project_v_rows`); a batch, its pieces and single
//! tokens therefore see the same row.
//!
//! One graph of the pin's creates the two tensors, stated by
//! `crate::models::quark` (`TensorFacts::value_anchor`).

use std::sync::{Arc, OnceLock};

use frink_core::ggml_f32::mul_mat_dot;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::loader::{load_f32_vec, load_weight_matrix, LoadError};
use crate::ModelConfig;

/// A layer's part in the mix.
pub enum ValueAnchor {
    /// Layer 0, whose values the others read.
    Source,
    /// Any later layer.
    Mix(AnchorMix),
}

/// A later layer's weights.
pub struct AnchorMix {
    /// `blk.N.attn_value_res_z.weight`, `{n_embd, n_kv * (1 + n_kv_0)}`:
    /// the gate's logits, then the mix's, K/V head by K/V head.
    pub z: WeightMatrix,
    /// `blk.N.attn_value_res_lambda.weight`, `{n_kv_0, n_kv}`.
    pub lambda: Arc<[f32]>,
    /// Layer 0's K/V head count.
    pub n_kv_0: usize,
}

impl ValueAnchor {
    /// Layer `l`'s part, `None` for a graph that has no such mix (`lines`,
    /// `TensorFacts::value_anchor`).
    pub fn load(
        file: &impl TensorSource,
        lines: Option<&str>,
        l: usize,
        config: &ModelConfig,
    ) -> Result<Option<Self>, LoadError> {
        let Some(lines) = lines else {
            return Ok(None);
        };
        if l == 0 {
            return Ok(Some(ValueAnchor::Source));
        }
        let heads = |il| config.layer_shape(il).attention.n_kv_heads();
        let (n_kv, n_kv_0) = (heads(l), heads(0));
        let name = format!("blk.{l}.attn_value_res_z.weight");
        let z = load_weight_matrix(file, &name)?;
        let want = (n_kv * (1 + n_kv_0), config.hidden_dim);
        if (z.rows(), z.cols()) != want {
            return Err(LoadError::UnsupportedFeature(
                name,
                format!(
                    "{}x{}; {lines} size it {}x{}",
                    z.rows(),
                    z.cols(),
                    want.0,
                    want.1
                ),
            ));
        }
        let name = format!("blk.{l}.attn_value_res_lambda.weight");
        let lambda = load_f32_vec(file, &name)?;
        if lambda.len() != n_kv * n_kv_0 {
            return Err(LoadError::UnsupportedFeature(
                name,
                format!("{} entries; {lines} size it {n_kv}x{n_kv_0}", lambda.len()),
            ));
        }
        let lambda = lambda.into();
        Ok(Some(ValueAnchor::Mix(AnchorMix { z, lambda, n_kv_0 })))
    }

    /// Turns the layer's `rows` rows of V into the ones it attends over.
    /// `x` holds its normed input rows, `anchor` is the step's place for
    /// layer 0's.
    pub(crate) fn apply(
        &self,
        x: &[f32],
        v: &mut [f32],
        rows: usize,
        anchor: Option<&OnceLock<Vec<f32>>>,
    ) {
        let anchor = anchor.expect("a host body passes the step's `ValueInputRows`");
        match self {
            ValueAnchor::Source => anchor.set(v.to_vec()).expect("layer 0 runs once in a step"),
            ValueAnchor::Mix(m) => {
                let v0 = anchor.get().expect("layer 0 runs before the others");
                m.apply(x, v, rows, v0);
            }
        }
    }
}

#[cfg(feature = "metal")]
impl ValueAnchor {
    /// The layer's part as a device launch takes it, its one product by
    /// `launch`.
    pub(crate) fn metal<'a, P>(
        &'a self,
        launch: impl FnOnce(&'a WeightMatrix) -> Option<P>,
    ) -> Option<frink_metal::value_anchor::ValueAnchorMetal<'a, P>> {
        use frink_metal::value_anchor::{AnchorMixMetal, ValueAnchorMetal};
        Some(match self {
            ValueAnchor::Source => ValueAnchorMetal::Source,
            ValueAnchor::Mix(m) => ValueAnchorMetal::Mix(AnchorMixMetal {
                z: launch(&m.z)?,
                lambda: &m.lambda,
                n_kv_0: m.n_kv_0,
            }),
        })
    }
}

impl AnchorMix {
    fn apply(&self, x: &[f32], v: &mut [f32], rows: usize, v0: &[f32]) {
        let n_kv_0 = self.n_kv_0;
        let n_kv = self.lambda.len() / n_kv_0;
        let head_dim = v0.len() / rows / n_kv_0;
        assert_eq!(v.len(), rows * n_kv * head_dim, "one head width (:21-26)");
        let mut z = if rows == 1 {
            self.z.apply(x)
        } else {
            self.z.apply_batch(x, rows)
        };
        let scale = 1.0 / (self.z.cols() as f32).sqrt();
        z.iter_mut().for_each(|z| *z *= scale);
        // `ggml_mul_mat(v0_t, mix)`: `{n_kv_0, head_dim}` by `{n_kv_0, n_kv}`.
        let dot = mul_mat_dot(head_dim, n_kv, n_kv_0);
        let mut channel = vec![0.0f32; n_kv_0];
        let mut mix = vec![0.0f32; n_kv_0];
        for ((v, v0), z) in v
            .chunks_exact_mut(n_kv * head_dim)
            .zip(v0.chunks_exact(n_kv_0 * head_dim))
            .zip(z.chunks_exact(n_kv * (1 + n_kv_0)))
        {
            let (gates, logits) = z.split_at(n_kv);
            for (g, v) in v.chunks_exact_mut(head_dim).enumerate() {
                let gate = 1.0 / (1.0 + (-gates[g]).exp()) * 2.0;
                for (h, m) in mix.iter_mut().enumerate() {
                    let at = g * n_kv_0 + h;
                    *m = logits[at].tanh() + self.lambda[at];
                }
                for (c, v) in v.iter_mut().enumerate() {
                    for (h, a) in channel.iter_mut().enumerate() {
                        *a = v0[h * head_dim + c];
                    }
                    *v = *v * gate + dot(&channel, &mix);
                }
            }
        }
    }
}

impl crate::decoder::AttnWeights {
    /// True when V is more than `v_proj` of the layer's normed input: it
    /// reads the embedding rows (`crate::value_residual`) or layer 0's
    /// values ([`ValueAnchor`]). No launch that projects Q, K and V together
    /// may make such a layer's V.
    pub(crate) fn v_reads_more_than_its_input(&self) -> bool {
        self.value_residual.is_some() || self.value_anchor.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::tensor::Tensor;

    /// Two heads over layer 0's three, two tokens: each token reads its own
    /// row of layer 0's, each head its own gate and its own row of the mix.
    #[test]
    fn each_head_gates_its_own_values_and_mixes_layer_0s_of_the_same_token() {
        let (n_kv, n_kv_0, hd, n_embd) = (2usize, 3usize, 2usize, 4usize);
        let w = |r: usize, c: usize| ((r * 7 + c * 3) as f32 * 0.61).sin() * 2.0;
        let outputs = n_kv * (1 + n_kv_0);
        let z: Vec<f32> = (0..outputs * n_embd)
            .map(|i| w(i / n_embd, i % n_embd))
            .collect();
        let lambda: Vec<f32> = (0..n_kv * n_kv_0).map(|i| i as f32 * 0.3 - 0.7).collect();
        let m = ValueAnchor::Mix(AnchorMix {
            z: WeightMatrix::F32(Tensor::new(z, vec![outputs, n_embd])),
            lambda: lambda.clone().into(),
            n_kv_0,
        });
        let x: Vec<f32> = (0..2 * n_embd).map(|i| (i as f32 * 1.3).cos()).collect();
        let v0: Vec<f32> = (0..2 * n_kv_0 * hd).map(|i| i as f32 - 4.5).collect();
        let v: Vec<f32> = (0..2 * n_kv * hd).map(|i| (i as f32).sqrt()).collect();

        let cell = OnceLock::new();
        let mut first = v0.clone();
        ValueAnchor::Source.apply(&x, &mut first, 2, Some(&cell));
        assert_eq!(first, v0, "layer 0 keeps its values");
        let mut got = v.clone();
        m.apply(&x, &mut got, 2, Some(&cell));

        for t in 0..2 {
            let logit = |o: usize| -> f32 {
                (0..n_embd)
                    .map(|c| w(o, c) * x[t * n_embd + c])
                    .sum::<f32>()
                    / 2.0
            };
            for g in 0..n_kv {
                let gate = 2.0 / (1.0 + (-logit(g)).exp());
                for c in 0..hd {
                    let at = (t * n_kv + g) * hd + c;
                    let mixed: f32 = (0..n_kv_0)
                        .map(|h| {
                            let k = g * n_kv_0 + h;
                            (logit(n_kv + k).tanh() + lambda[k]) * v0[(t * n_kv_0 + h) * hd + c]
                        })
                        .sum();
                    let want = gate * v[at] + mixed;
                    assert!((got[at] - want).abs() < 1e-4, "token {t} head {g}: {want}");
                }
            }
        }
    }
}
