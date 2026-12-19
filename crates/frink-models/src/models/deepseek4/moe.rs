//! The feed-forward (`deepseek4.cpp:1262-1310`): routed experts through
//! `build_moe_ffn`, plus one always-on shared expert.
//!
//! The routed experts live in the generic decoder's [`MoeWeights`], so a
//! layer is resident or streamed through the same store, and which one
//! decides only where the bytes come from.

use frink_moe::{
    route_hash, route_top_k_biased, GatingFunction, GluAct, RoutingDecision, SelectionRule,
};

use super::graph::mul_mat;
use super::Deepseek4Hparams;
use crate::decoder::MoeWeights;
use crate::routed_batch;

/// Who picks a token's experts.
pub enum Selection {
    /// The router's top-k, biased by `exp_probs_b`
    /// (`MoeWeights::exp_probs_bias`).
    Scored,
    /// `ffn_gate_tid2eid`: `[n_vocab, n_expert_used]` expert ids.
    ByToken(Vec<u32>),
}

/// One layer's feed-forward.
pub struct Moe {
    pub routed: MoeWeights,
    pub selection: Selection,
    pub expert_act: GluAct,
    pub shared_act: GluAct,
}

impl Moe {
    fn route(&self, hp: &Deepseek4Hparams, token: usize, logits: &[f32]) -> RoutingDecision {
        let k = hp.n_expert_used;
        match &self.selection {
            Selection::Scored => route_top_k_biased(
                logits,
                self.routed.exp_probs_bias.as_deref(),
                SelectionRule::BiasAfterGating,
                k,
                GatingFunction::SqrtSoftplus,
                hp.expert_weights_norm,
                hp.expert_weights_scale,
            ),
            Selection::ByToken(table) => {
                let ids: Vec<usize> = table[token * k..(token + 1) * k]
                    .iter()
                    .map(|&e| e as usize)
                    .collect();
                route_hash(
                    &ids,
                    logits,
                    hp.expert_weights_norm,
                    hp.expert_weights_scale,
                )
            }
        }
    }

    /// `tokens.len()` tokens, `x` their normed hidden states.
    pub fn forward(&self, hp: &Deepseek4Hparams, tokens: &[usize], x: &[f32]) -> Vec<f32> {
        let (n, d) = (tokens.len(), hp.n_embd);
        let routes: Vec<RoutingDecision> = mul_mat(&self.routed.router, x, n)
            .chunks_exact(hp.n_expert)
            .zip(tokens)
            .map(|(logits, &t)| self.route(hp, t, logits))
            .collect();
        let mut out = vec![0f32; n * d];
        for shared in &self.routed.shared_experts {
            let gate = mul_mat(&shared.gate, x, n);
            let up = mul_mat(&shared.up, x, n);
            out = mul_mat(&shared.down, &self.shared_act.apply(&gate, &up), n);
        }
        // `ggml_add(moe_out, ffn_shexp)`.
        let sum = routed_batch::run(&self.routed, self.expert_act, &routes, x, d);
        out.iter_mut().zip(&sum).for_each(|(o, s)| *o += s);
        out
    }
}
