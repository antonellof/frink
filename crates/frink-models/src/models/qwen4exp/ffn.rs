//! The feed-forward (`build_layer_ffn`): routed experts beside a shared
//! one with a gate of its own, as Qwen3-Next's, or a dense SwiGLU in a
//! file without experts.

use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{
    route_top_k_biased, ExpertWeights, GatingFunction, GluAct, RoutingDecision, SelectionRule,
};

use super::Qwen4expHparams;
use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;
use crate::routed_batch;
use crate::shared_gate::SharedExpertGate;

pub enum Ffn {
    Dense(Box<ExpertWeights>),
    Routed(Box<Routed>),
}

pub struct Routed {
    pub routed: MoeWeights,
    pub shared: ExpertWeights,
    pub shared_gate: SharedExpertGate,
}

/// `build_ffn` with `LLM_FFN_SILU` and `LLM_FFN_PAR`.
fn swiglu(w: &ExpertWeights, x: &[f32], n: usize) -> Vec<f32> {
    let (up, gate) = (mul_mat(&w.up, x, n), mul_mat(&w.gate, x, n));
    mul_mat(&w.down, &GluAct::Swiglu.apply(&gate, &up), n)
}

impl Ffn {
    pub fn routed(&self) -> Option<&MoeWeights> {
        match self {
            Ffn::Dense(_) => None,
            Ffn::Routed(m) => Some(&m.routed),
        }
    }

    pub fn routed_mut(&mut self) -> Option<&mut MoeWeights> {
        match self {
            Ffn::Dense(_) => None,
            Ffn::Routed(m) => Some(&mut m.routed),
        }
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let (w, mut m) = match self {
            Ffn::Dense(w) => (&**w, Vec::new()),
            Ffn::Routed(m) => (&m.shared, vec![(&m.routed.router, "ffn_gate_inp")]),
        };
        m.extend([
            (&w.gate, "ffn_gate"),
            (&w.up, "ffn_up"),
            (&w.down, "ffn_down"),
        ]);
        m
    }

    /// `n` tokens, `x` their reduced streams.
    pub fn forward(&self, hp: &Qwen4expHparams, x: &[f32], n: usize) -> Vec<f32> {
        let m = match self {
            Ffn::Dense(w) => return swiglu(w, x, n),
            Ffn::Routed(m) => m,
        };
        let routes: Vec<RoutingDecision> = mul_mat(&m.routed.router, x, n)
            .chunks_exact(hp.n_expert)
            .map(|logits| {
                route_top_k_biased(
                    logits,
                    None,
                    SelectionRule::BiasAfterGating,
                    hp.n_expert_used,
                    GatingFunction::Softmax,
                    true,
                    1.0,
                )
            })
            .collect();
        let mut out = routed_batch::run(&m.routed, GluAct::Swiglu, &routes, x, hp.n_embd);
        let shared = swiglu(&m.shared, x, n);
        for ((out, shared), x) in out
            .chunks_exact_mut(hp.n_embd)
            .zip(shared.chunks_exact(hp.n_embd))
            .zip(x.chunks_exact(hp.n_embd))
        {
            let gate = m.shared_gate.scale(x);
            out.iter_mut().zip(shared).for_each(|(o, s)| *o += s * gate);
        }
        out
    }
}
