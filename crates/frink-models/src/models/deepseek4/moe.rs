//! The feed-forward (`deepseek4.cpp:1262-1310`): routed experts through
//! `build_moe_ffn`, plus one always-on shared expert.
//!
//! The routed experts live in the generic decoder's [`MoeWeights`], so a
//! layer is resident or streamed through the same store, and which one
//! decides only where the bytes come from.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use frink_moe::{
    route_hash, route_top_k_biased, ExpertWeights, GatingFunction, GluAct, RoutingDecision,
    SelectionRule,
};

use super::graph::mul_mat;
use super::Deepseek4Hparams;
use crate::decoder::MoeWeights;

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
        // Who runs each expert: `(token, rank in the token's selection)`.
        let mut users: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (t, r) in routes.iter().enumerate() {
            for (rank, &e) in r.expert_ids.iter().enumerate() {
                users.entry(e).or_default().push((t, rank));
                self.routed.activation_counts[e].fetch_add(1, Ordering::Relaxed);
            }
        }
        // A whole ubatch can touch every expert of the layer; a lease of
        // one token's worth at a time is all a small store can pin.
        let ids: Vec<usize> = users.keys().copied().collect();
        let k = hp.n_expert_used;
        let first = &ids[..k.min(ids.len())];
        let prefetch = self.routed.prefetch_experts(first);
        let mut out = vec![0f32; n * d];
        for shared in &self.routed.shared_experts {
            let gate = mul_mat(&shared.gate, x, n);
            let up = mul_mat(&shared.up, x, n);
            out = mul_mat(&shared.down, &self.shared_act.apply(&gate, &up), n);
        }
        let mut each = vec![0f32; n * k * d];
        for lot in ids.chunks(k) {
            self.routed.with_experts(lot, |experts| {
                for (e, weights) in lot.iter().zip(experts) {
                    self.run_expert(weights, &users[e], x, k, d, &mut each);
                }
            });
        }
        drop(prefetch);
        // `ggml_add(moe_out, ffn_shexp)`, the routed sum in selection
        // order first.
        for ((out, each), route) in out
            .chunks_exact_mut(d)
            .zip(each.chunks_exact(k * d))
            .zip(&routes)
        {
            let mut sum = vec![0f32; d];
            for (rank, (y, w)) in each.chunks_exact(d).zip(&route.weights).enumerate() {
                for (s, y) in sum.iter_mut().zip(y) {
                    *s = if rank == 0 { y * w } else { *s + y * w };
                }
            }
            out.iter_mut().zip(&sum).for_each(|(o, s)| *o += s);
        }
        out
    }

    /// One expert over the tokens that chose it (`ggml_mul_mat_id`),
    /// each answer put at `[token, rank]`.
    fn run_expert(
        &self,
        e: &ExpertWeights,
        users: &[(usize, usize)],
        x: &[f32],
        k: usize,
        d: usize,
        each: &mut [f32],
    ) {
        let n = users.len();
        let xs: Vec<f32> = users
            .iter()
            .flat_map(|&(t, _)| &x[t * d..(t + 1) * d])
            .copied()
            .collect();
        let gate = e.gate.apply_batch_routed(&xs, n, None);
        let up = e.up.apply_batch_routed(&xs, n, None);
        let mid = self.expert_act.apply(&gate, &up);
        let y = e.down.apply_batch_routed(&mid, n, None);
        for (&(t, rank), y) in users.iter().zip(y.chunks_exact(d)) {
            each[(t * k + rank) * d..][..d].copy_from_slice(y);
        }
    }
}
