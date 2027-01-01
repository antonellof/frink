//! The experts (`metis16.cpp:321-356`): routed ones and a shared one, all in
//! a latent width.
//!
//! ```text
//! z      = D x
//! logits = R [z | features] + b
//! chosen = the best of logits + exp_probs_b, in that order
//! w      = softmax(logits[chosen])                   // without the bias
//! out    = U (sum_i w_i expert_i(z) + shared(z))
//! summary = sum_i w_i identity[chosen_i]
//! entropy, confidence: of softmax(logits), over every expert
//! ```

use std::sync::Arc;

use frink_core::ggml_f32::{mul_mat_dot, soft_max, vec_sum};
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::selection::{Ranked, RankedOn, TieOrder};
use frink_moe::{GluAct, RoutingDecision};

use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;
use crate::routed_batch::{self, Latent};

/// One layer's experts and what picks them.
pub struct FeatureMoe {
    /// The experts, with `ffn_gate_inp` for their router and `exp_probs_b`.
    pub routed: MoeWeights,
    /// `ffn_gate_inp.bias`.
    pub router_b: Arc<[f32]>,
    pub used: usize,
    pub latent: Latent,
    /// `ffn_{gate,up,down}_shexp`.
    pub shared: [WeightMatrix; 3],
    /// `ffn_exp_embd`, `[n_expert][n_route]`.
    pub identity: Arc<[f32]>,
}

/// What the experts leave for the router's history and the memory, a row a
/// token.
pub struct Routed {
    /// `[n_tokens][n_route]`.
    pub summary: Vec<f32>,
    pub entropy: Vec<f32>,
    pub confidence: Vec<f32>,
}

/// The experts of a token with these logits, and their weights.
pub(super) fn pick(logits: &[f32], bias: &[f32], used: usize, ties: TieOrder) -> RoutingDecision {
    let scores: Vec<f32> = logits.iter().zip(bias).map(|(l, b)| l + b).collect();
    let expert_ids = ties.top_k(&scores, used);
    let mut weights: Vec<f32> = expert_ids.iter().map(|&e| logits[e]).collect();
    soft_max(&mut weights, 1.0);
    RoutingDecision {
        expert_ids,
        weights,
    }
}

/// The entropy of `softmax(logits)` and its largest term.
pub(super) fn certainty(logits: &[f32]) -> (f32, f32) {
    let mut probs = logits.to_vec();
    soft_max(&mut probs, 1.0);
    let terms: Vec<f32> = probs
        .iter()
        .map(|&p| p * p.clamp(1.0e-9, 1.0).ln())
        .collect();
    let most = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (-vec_sum(&terms), most)
}

impl FeatureMoe {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![(&self.routed.router, "ffn_gate_inp")];
        m.extend(self.latent.matrices());
        let roles = ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"];
        m.extend(self.shared.iter().zip(roles));
        m
    }

    /// `n` tokens, `x` their normed rows and `features` the router's.
    pub fn forward(&self, x: &[f32], features: &[f32], n: usize) -> (Vec<f32>, Routed) {
        let z = mul_mat(&self.latent.down, x, n);
        let width = self.latent.down.rows();
        let n_route = features.len() / n;
        let seen: Vec<f32> = z
            .chunks_exact(width)
            .zip(features.chunks_exact(n_route))
            .flat_map(|(z, f)| z.iter().chain(f))
            .copied()
            .collect();
        let bias = self.routed.exp_probs_bias.as_deref();
        let bias = bias.expect("the loader requires it");
        // The ids bypass `build_moe_ffn`'s own selection, the one ggml-metal
        // fuses.
        let ties = RankedOn::this_run().ties(Ranked::Other, bias.len());
        let mut routes = Vec::with_capacity(n);
        let mut left = Routed {
            summary: Vec::with_capacity(features.len()),
            entropy: Vec::with_capacity(n),
            confidence: Vec::with_capacity(n),
        };
        for logits in mul_mat(&self.routed.router, &seen, n).chunks_exact_mut(bias.len()) {
            logits
                .iter_mut()
                .zip(self.router_b.iter())
                .for_each(|(l, b)| *l += b);
            let route = pick(logits, bias, self.used, ties);
            self.summarize(&route, n_route, &mut left.summary);
            let (entropy, confidence) = certainty(logits);
            left.entropy.push(entropy);
            left.confidence.push(confidence);
            routes.push(route);
        }
        let mut sum = routed_batch::run(&self.routed, GluAct::Swiglu, &routes, &z, width);
        let [gate, up, down] = &self.shared;
        let mid = GluAct::Swiglu.apply(&mul_mat(gate, &z, n), &mul_mat(up, &z, n));
        let shared = mul_mat(down, &mid, n);
        sum.iter_mut().zip(&shared).for_each(|(a, b)| *a += b);
        (mul_mat(&self.latent.up, &sum, n), left)
    }

    /// `ggml_mul_mat` of the chosen experts' vectors, side by side, and their
    /// weights.
    fn summarize(&self, route: &RoutingDecision, n_route: usize, out: &mut Vec<f32>) {
        let k = route.expert_ids.len();
        let dot = mul_mat_dot(n_route, 1, k);
        let mut row = vec![0f32; k];
        for c in 0..n_route {
            for (r, &e) in row.iter_mut().zip(&route.expert_ids) {
                *r = self.identity[e * n_route + c];
            }
            out.push(dot(&row, &route.weights));
        }
    }
}
