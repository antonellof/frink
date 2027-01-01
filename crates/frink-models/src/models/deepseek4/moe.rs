//! The feed-forward (`deepseek4.cpp:1258-1298`): routed experts through
//! `build_moe_ffn`, plus one always-on shared expert. GLM-5.3-Flash's
//! ([`crate::models::glm5_next`]) is the same with a sigmoid router, and
//! [`crate::mla_dsa`]'s with whatever its header says.
//!
//! The routed experts live in the generic decoder's [`MoeWeights`], so a
//! layer is resident or streamed through the same store, and which one
//! decides only where the bytes come from.

use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{
    route_hash, route_top_k_grouped_biased, ExpertWeights, GatingFunction, GluAct, RoutingDecision,
    SelectionRule, WeightNorm,
};

use super::graph::mul_mat;
use crate::decoder::MoeWeights;
use crate::routed_batch::{self, Latent};

/// Who picks a token's experts.
pub enum Selection {
    /// The router's top-k, biased by `exp_probs_b`
    /// (`MoeWeights::exp_probs_bias`).
    Scored,
    /// `ffn_gate_tid2eid`: `[n_vocab, n_expert_used]` expert ids.
    ByToken(Vec<u32>),
}

/// How the router's scores choose and weigh a token's experts.
#[derive(Clone, Copy, Debug)]
pub struct Routing {
    pub n_expert_used: usize,
    pub gating: GatingFunction,
    pub weight_norm: WeightNorm,
    /// `expert_weights_scale`.
    pub scale: f32,
    /// `expert_group_count` and `expert_group_used_count`; one group is no
    /// filter.
    pub groups: (usize, usize),
}

/// One layer's feed-forward.
pub struct Moe {
    pub routed: MoeWeights,
    pub selection: Selection,
    pub routing: Routing,
    pub expert_act: GluAct,
    pub shared_act: GluAct,
    /// Where the routed experts have a width of their own. The router and the
    /// shared expert read the model's.
    pub latent: Option<Latent>,
}

/// A layer's feed-forward, where a file's first layers route nothing.
pub enum Ffn {
    /// One of the first `leading_dense_block_count` layers.
    Dense(Box<ExpertWeights>, GluAct),
    Routed(Box<Moe>),
}

/// `build_ffn` with a parallel gate: a gated linear unit over `n` tokens.
pub(crate) fn glu(w: &ExpertWeights, act: GluAct, x: &[f32], n: usize) -> Vec<f32> {
    let (up, gate) = (mul_mat(&w.up, x, n), mul_mat(&w.gate, x, n));
    mul_mat(&w.down, &act.apply(&gate, &up), n)
}

impl Moe {
    fn route(&self, token: usize, logits: &[f32]) -> RoutingDecision {
        let Routing {
            n_expert_used: k,
            gating,
            weight_norm,
            scale,
            groups,
        } = self.routing;
        match &self.selection {
            Selection::Scored => route_top_k_grouped_biased(
                logits,
                self.routed.exp_probs_bias.as_deref(),
                SelectionRule::BiasAfterGating,
                groups.0,
                groups.1,
                k,
                gating,
                weight_norm,
                scale,
                frink_moe::RankedOn::this_run(),
            ),
            Selection::ByToken(table) => {
                let ids: Vec<usize> = table[token * k..(token + 1) * k]
                    .iter()
                    .map(|&e| e as usize)
                    .collect();
                route_hash(&ids, logits, weight_norm, scale)
            }
        }
    }

    /// `tokens.len()` tokens, `x` their normed hidden states.
    pub fn forward(&self, tokens: &[usize], x: &[f32]) -> Vec<f32> {
        let router = &self.routed.router;
        let (n, d) = (tokens.len(), router.cols());
        let routes: Vec<RoutingDecision> = mul_mat(router, x, n)
            .chunks_exact(router.rows())
            .zip(tokens)
            .map(|(logits, &t)| self.route(t, logits))
            .collect();
        let mut out = vec![0f32; n * d];
        for shared in &self.routed.shared_experts {
            out = glu(shared, self.shared_act, x, n);
        }
        // `ggml_add(moe_out, ffn_shexp)`.
        let (routed, act) = (&self.routed, self.expert_act);
        let sum = match &self.latent {
            None => routed_batch::run(routed, act, &routes, x, d),
            Some(latent) => latent.run(routed, act, &routes, x),
        };
        out.iter_mut().zip(&sum).for_each(|(o, s)| *o += s);
        out
    }
}

impl Ffn {
    /// `tokens.len()` tokens, `x` their normed hidden states.
    pub fn forward(&self, tokens: &[usize], x: &[f32]) -> Vec<f32> {
        match self {
            Ffn::Dense(w, act) => glu(w, *act, x, tokens.len()),
            Ffn::Routed(m) => m.forward(tokens, x),
        }
    }

    pub fn routed(&self) -> Option<&MoeWeights> {
        match self {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => Some(&m.routed),
        }
    }

    pub fn routed_mut(&mut self) -> Option<&mut MoeWeights> {
        match self {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => Some(&mut m.routed),
        }
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let (glus, router) = match self {
            Ffn::Dense(w, _) => (std::slice::from_ref(&**w), None),
            Ffn::Routed(m) => (&m.routed.shared_experts[..], Some(&m.routed.router)),
        };
        let glus = glus.iter().flat_map(|w| {
            [
                (&w.gate, "ffn_gate"),
                (&w.up, "ffn_up"),
                (&w.down, "ffn_down"),
            ]
        });
        let latent = match self {
            Ffn::Dense(..) => None,
            Ffn::Routed(m) => m.latent.as_ref(),
        };
        let mut all: Vec<_> = router.map(|r| (r, "ffn_gate_inp")).into_iter().collect();
        all.extend(latent.iter().flat_map(|l| l.matrices()));
        all.extend(glus);
        all
    }
}
