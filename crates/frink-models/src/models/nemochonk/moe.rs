//! The feed-forward (`nemochonk.cpp:265-280,303-325`): a squared ReLU
//! under a `tanh` bound, dense or as routed experts in a latent width
//! beside one shared expert.
//!
//! The two branches of the experts read different things. The shared
//! expert takes the FFN's own read of the streams. The router and the
//! latent projection take the shortcut, the streams as they were before
//! this layer's mixer wrote.

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{route_top_k_biased, GatingFunction, RoutingDecision};

use super::{NemochonkHparams, ACT};
use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;
use crate::routed_batch;

/// An ungated FFN: `build_ffn` with no gate.
pub struct UpDown {
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

impl UpDown {
    pub fn matrices(&self) -> [(&WeightMatrix, &'static str); 2] {
        [(&self.up, "ffn_up"), (&self.down, "ffn_down")]
    }

    pub fn forward(&self, x: &[f32], n: usize) -> Vec<f32> {
        let up = mul_mat(&self.up, x, n);
        // The activation reads `up` alone.
        mul_mat(&self.down, &ACT.apply(&up, &up), n)
    }
}

/// One layer's experts.
pub struct LatentMoe {
    /// The router, the routed experts and the selection bias.
    pub routed: MoeWeights,
    /// `expert_used_count` of this layer.
    pub used: usize,
    pub latent_down: WeightMatrix,
    pub latent_up: WeightMatrix,
    /// On the experts' weighted sum, before `latent_up`.
    pub routed_norm: Vec<f32>,
    pub shared: UpDown,
}

impl LatentMoe {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.routed.router, "ffn_gate_inp"),
            (&self.latent_down, "ffn_latent_down"),
            (&self.latent_up, "ffn_latent_up"),
        ];
        m.extend(self.shared.matrices());
        m
    }

    /// `n` tokens: `x` the FFN's read, `shortcut` the earlier one.
    pub fn forward(
        &self,
        hp: &NemochonkHparams,
        x: &[f32],
        shortcut: &[f32],
        n: usize,
    ) -> Vec<f32> {
        let routes: Vec<RoutingDecision> = mul_mat(&self.routed.router, shortcut, n)
            .chunks_exact(hp.n_expert)
            .map(|logits| {
                route_top_k_biased(
                    logits,
                    self.routed.exp_probs_bias.as_deref(),
                    hp.selection,
                    self.used,
                    GatingFunction::Sigmoid,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                )
            })
            .collect();
        let latent = mul_mat(&self.latent_down, shortcut, n);
        let sum = routed_batch::run(&self.routed, ACT, &routes, &latent, hp.latent);
        let normed: Vec<f32> = sum
            .chunks_exact(hp.latent)
            .flat_map(|row| rms_norm(row, &self.routed_norm, hp.rms_eps))
            .collect();
        let mut out = self.shared.forward(x, n);
        for (o, r) in out.iter_mut().zip(mul_mat(&self.latent_up, &normed, n)) {
            *o += r;
        }
        out
    }
}
