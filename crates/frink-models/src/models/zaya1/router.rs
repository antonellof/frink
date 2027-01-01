//! `build_router_moe` (`zaya1.cpp:240-283`): a network that picks one expert
//! a token, or none.
//!
//! ```text
//! r      = W x + b + r of the layer before * eda      // handed on as it is
//! h      = gelu(F1 norm(r) + b1);  h = gelu(F2 h + b2)
//! p      = softmax(O h)                               // E experts, then skip
//! s      = p + exp_probs_b                            // all E + 1
//! expert = the best of s[..E]
//! out    = expert(x) * p[expert],  0 where s[E] is above s[expert]
//! ```

use std::sync::Arc;

use frink_core::erf::gelu_erf;
use frink_core::ggml_f32::soft_max;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::selection::{Ranked, RankedOn, TieOrder};
use frink_moe::{GluAct, RoutingDecision};

use super::graph::norm_rows;
use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;
use crate::routed_batch;

/// A matrix and the bias that follows it.
pub struct Affine {
    pub w: WeightMatrix,
    pub b: Arc<[f32]>,
}

impl Affine {
    fn rows(&self, x: &[f32]) -> Vec<f32> {
        let mut y = mul_mat(&self.w, x, x.len() / self.w.cols());
        for row in y.chunks_exact_mut(self.b.len()) {
            row.iter_mut().zip(&*self.b).for_each(|(y, b)| *y += b);
        }
        y
    }
}

/// One layer's experts and what picks them.
pub struct RoutedMoe {
    /// `ffn_gate_inp`.
    pub down: Affine,
    /// `ffn_router_eda`, `None` on the first layer, which has no layer
    /// before it.
    pub eda: Option<Arc<[f32]>>,
    pub norm: Arc<[f32]>,
    pub fc1: Affine,
    pub fc2: Affine,
    /// The experts, with `ffn_router_out` for their router and the E + 1
    /// entries of `exp_probs_b`.
    pub routed: MoeWeights,
}

/// The expert that runs for a token with the gated scores `probs`, or
/// `None` where the class after the experts is strictly above the best of
/// them (`ggml_step`, `:262`). `bias` is added to every class.
pub(super) fn pick(probs: &[f32], bias: &[f32], ties: TieOrder) -> Option<usize> {
    let scores: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
    let (skip, experts) = scores.split_last().expect("E + 1 classes");
    let best = ties.top_k(experts, 1)[0];
    // A NaN is no step up, so its expert runs and the NaN shows.
    let skipped = skip - experts[best] > 0.0;
    (!skipped).then_some(best)
}

impl RoutedMoe {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.down.w, "ffn_gate_inp"),
            (&self.fc1.w, "ffn_router_fc1"),
            (&self.fc2.w, "ffn_router_fc2"),
            (&self.routed.router, "ffn_router_out"),
        ]
    }

    /// Every token's probability of every class, `state` the router's rows
    /// of the layer before on the way in and this one's on the way out.
    pub(super) fn probabilities(
        &self,
        x: &[f32],
        state: &mut Option<Vec<f32>>,
        eps: f32,
    ) -> Vec<f32> {
        let mut r = self.down.rows(x);
        if let (Some(before), Some(eda)) = (&state, &self.eda) {
            for (r, s) in r
                .chunks_exact_mut(eda.len())
                .zip(before.chunks_exact(eda.len()))
            {
                for ((r, s), e) in r.iter_mut().zip(s).zip(&**eda) {
                    *r += s * e;
                }
            }
        }
        let gelu = |mut x: Vec<f32>| {
            x.iter_mut().for_each(|x| *x = gelu_erf(*x));
            x
        };
        let h = gelu(self.fc1.rows(&norm_rows(&r, &self.norm, eps)));
        let h = gelu(self.fc2.rows(&h));
        *state = Some(r);
        let out = &self.routed.router;
        let mut probs = mul_mat(out, &h, h.len() / out.cols());
        for row in probs.chunks_exact_mut(out.rows()) {
            soft_max(row, 1.0);
        }
        probs
    }

    /// `x` the tokens' normed rows; zeros for a token that skips.
    pub fn forward(&self, x: &[f32], state: &mut Option<Vec<f32>>, eps: f32) -> Vec<f32> {
        let d = self.down.w.cols();
        let classes = self.routed.router.rows();
        let bias = self.routed.exp_probs_bias.as_deref();
        let bias = bias.expect("the loader requires it");
        // ggml-metal fuses `build_moe_ffn`'s own selection alone.
        let ties = RankedOn::this_run().ties(Ranked::Other, classes - 1);
        // The skipped product is never computed: times 0 it adds nothing.
        let (mut kept, mut routes, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        let probs = self.probabilities(x, state, eps);
        for (t, probs) in probs.chunks_exact(classes).enumerate() {
            let Some(expert) = pick(probs, bias, ties) else {
                continue;
            };
            kept.push(t);
            inputs.extend_from_slice(&x[t * d..(t + 1) * d]);
            routes.push(RoutingDecision {
                expert_ids: vec![expert],
                weights: vec![probs[expert]],
            });
        }
        let ran = routed_batch::run(&self.routed, GluAct::Swiglu, &routes, &inputs, d);
        let mut out = vec![0.0; x.len()];
        for (t, row) in kept.into_iter().zip(ran.chunks_exact(d)) {
            out[t * d..(t + 1) * d].copy_from_slice(row);
        }
        out
    }
}
