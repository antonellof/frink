//! A norm on each routed expert's output, with a weight per expert, and
//! a norm on the shared expert's: `ergo`'s two FFN norms.
//!
//! `build_moe_ffn` takes a `post_exp_norm` and runs it on every selected
//! expert's output BEFORE the router weight multiplies it. For every
//! graph but one that is one `{n_embd}` weight first, then a weightless
//! RMS (`muse-spark`, `crate::moe_latent`). For `ergo` the tensor is
//! `{n_embd, n_expert}`, a row per expert, and the order is the other
//! way round (`llama-graph.cpp:2802-2816` at the pin):
//!
//! ```text
//! norm_w = get_rows(ffn_post_exp_norm, selected_experts)   // row e for expert e
//! out_e  = rms_norm(expert_e(x), f_norm_rms_eps) * norm_w  // then * router weight
//! ```
//!
//! and the shared expert's output is normed on its own before the two
//! are summed (`ergo.cpp:164-173`):
//!
//! ```text
//! shexp = rms_norm(shexp(x)) * ffn_post_shexp_norm
//! ffn   = moe + shexp
//! ```
//!
//! [`ExpertNorms`] holds both weights of one routed layer
//! (`MoeWeights::expert_norms`). [`ExpertNorms::routed`] and
//! [`ExpertNorms::shared`] are the only places they are applied, and the
//! two host MoE bodies (`Decoder::combine_ffn_outputs_for_position`,
//! `Decoder::moe_ffn_batch` with `Decoder::accumulate_shared_experts_batch`)
//! call them, so the row body and the bucketed body cannot spell the
//! norms differently. Every device launch that runs the experts sums
//! their outputs inside the kernel, with no norm between, so
//! `MoeWeights::experts_need_host` keeps such a layer on the host
//! bodies.

use frink_core::matmul::rms_norm;
use frink_gguf::TensorSource;

use crate::loader::LoadError;

/// `ffn_post_exp_norm` and `ffn_post_shexp_norm` of one routed layer.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertNorms {
    /// `blk.N.ffn_post_exp_norm.weight`, `{n_embd, n_expert}`: expert
    /// `e`'s weight is the `e`-th run of `hidden_dim` values.
    pub per_expert: Vec<f32>,
    /// `blk.N.ffn_post_shexp_norm.weight`, `{n_embd}`.
    pub shared: Vec<f32>,
    pub hidden_dim: usize,
    /// `f_norm_rms_eps`, both sites (`ergo.cpp:161,170`).
    pub eps: f32,
}

impl ExpertNorms {
    /// Layer `l`'s two weights, both REQUIRED (`ergo.cpp:68,72`, flag
    /// 0) and checked against the shapes `create_tensor` checks.
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        l: usize,
        hidden_dim: usize,
        n_experts: usize,
        eps: f32,
    ) -> Result<Self, LoadError> {
        let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
        let load = |suffix: &str, want: &[u64]| -> Result<Vec<f32>, LoadError> {
            let name = format!("blk.{l}.{suffix}.weight");
            let Some(info) = file.find_tensor(&name) else {
                return Err(refuse(format!(
                    "`{name}` is absent; ergo.cpp:68,72 create it as REQUIRED"
                )));
            };
            if info.shape != want {
                return Err(refuse(format!(
                    "`{name}` has shape {:?}; ergo.cpp:68,72 create it as {want:?}",
                    info.shape
                )));
            }
            crate::loader::load_f32_vec(file, &name)
        };
        Ok(Self {
            per_expert: load("ffn_post_exp_norm", &[hidden_dim as u64, n_experts as u64])?,
            shared: load("ffn_post_shexp_norm", &[hidden_dim as u64])?,
            hidden_dim,
            eps,
        })
    }

    /// Expert `eid`'s output rows, in place: RMS, then the expert's own
    /// weight, before its router weight.
    pub fn routed(&self, eid: usize, out: &mut [f32]) {
        let w = &self.per_expert[eid * self.hidden_dim..(eid + 1) * self.hidden_dim];
        norm_rows(out, w, self.eps);
    }

    /// The shared expert's output rows, in place: RMS, then
    /// `ffn_post_shexp_norm`.
    pub fn shared(&self, out: &mut [f32]) {
        norm_rows(out, &self.shared, self.eps);
    }
}

fn norm_rows(out: &mut [f32], w: &[f32], eps: f32) {
    for row in out.chunks_mut(w.len()) {
        let normed = rms_norm(row, w, eps);
        row.copy_from_slice(&normed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn layer(per_expert: &[f32], shared: &[f32]) -> StubSource {
        StubSource::default()
            .with_f32_tensor(
                "blk.2.ffn_post_exp_norm.weight",
                &[2, (per_expert.len() / 2) as u64],
                per_expert,
            )
            .with_f32_tensor("blk.2.ffn_post_shexp_norm.weight", &[2], shared)
    }

    /// Each expert takes its OWN row, after the RMS: the row of another
    /// expert, or the weight before the norm (muse-spark's order), would
    /// give other numbers here.
    #[test]
    fn each_expert_is_normed_then_weighted_by_its_own_row() {
        let n = ExpertNorms::load(
            &layer(&[1.0, 1.0, 2.0, -3.0], &[0.5, 4.0]),
            "ergo",
            2,
            2,
            2,
            0.0,
        )
        .expect("loads");
        // rms([3, 4]) = sqrt(12.5).
        let r = 12.5f32.sqrt();
        let mut out = vec![3.0f32, 4.0];
        n.routed(1, &mut out);
        assert_eq!(out, vec![3.0 / r * 2.0, 4.0 / r * -3.0]);
        let mut out = vec![3.0f32, 4.0, 3.0, 4.0];
        n.shared(&mut out);
        assert_eq!(
            out,
            vec![3.0 / r * 0.5, 4.0 / r * 4.0, 3.0 / r * 0.5, 4.0 / r * 4.0]
        );
    }

    /// Both are REQUIRED at `create_tensor`'s shapes.
    #[test]
    fn a_missing_or_misshapen_norm_is_refused_by_name() {
        let err = ExpertNorms::load(&layer(&[1.0; 6], &[1.0, 1.0]), "ergo", 2, 2, 2, 1e-5)
            .expect_err("three experts' rows, two experts");
        assert!(
            format!("{err}").contains("ffn_post_exp_norm.weight` has shape [2, 3]"),
            "{err}"
        );
        let only = StubSource::default().with_f32_tensor(
            "blk.2.ffn_post_exp_norm.weight",
            &[2, 2],
            &[1.0; 4],
        );
        let err = ExpertNorms::load(&only, "ergo", 2, 2, 2, 1e-5).expect_err("no shared norm");
        assert!(
            format!("{err}").contains("ffn_post_shexp_norm.weight` is absent"),
            "{err}"
        );
    }
}
