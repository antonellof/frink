//! The feed-forward (`nemochonk.cpp:265-280,303-325`): a squared ReLU
//! under a `tanh` bound, dense or as routed experts in a latent width
//! beside one shared expert.
//!
//! The two branches of the experts read different things. The shared
//! expert takes the FFN's own read of the streams. The router and the
//! latent projection take the shortcut, the streams as they were before
//! this layer's mixer wrote.

use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{route_top_k_biased, GatingFunction, RoutingDecision};

use super::{NemochonkHparams, ACT};
use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;
use crate::routed_batch::Latent;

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
    pub latent: Latent,
    pub shared: UpDown,
}

impl LatentMoe {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![(&self.routed.router, "ffn_gate_inp")];
        m.extend(self.latent.matrices());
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
                    frink_moe::RankedOn::this_run(),
                )
            })
            .collect();
        let sum = self.latent.run(&self.routed, ACT, &routes, shortcut);
        let mut out = self.shared.forward(x, n);
        out.iter_mut().zip(&sum).for_each(|(o, r)| *o += r);
        out
    }
}
