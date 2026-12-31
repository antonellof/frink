//! The parts of a T5 layer that the encoder and the decoder share.

use frink_core::attention::AttnGraph;
use frink_core::matmul::{relu, rms_norm};
use frink_core::weight_matrix::WeightMatrix;

use super::position::RelativeBias;
use crate::bert_encoder::BertFfn;
use crate::cross_attention::{product, Projections};

/// `x + y`, into `x`.
pub(super) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

pub(super) fn norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    x.chunks_exact(weight.len())
        .flat_map(|row| rms_norm(row, weight, eps))
        .collect()
}

/// Self-attention with a relative position bias, which it takes from the
/// stack's first layer where the layer has none of its own.
pub struct SelfAttention {
    pub norm: Vec<f32>,
    pub proj: Projections,
    pub bias: Option<RelativeBias>,
}

/// ReLU, or with a gate (Flan-T5) a gated GELU, `t5.cpp:275-284`.
pub struct FeedForward {
    pub norm: Vec<f32>,
    pub up: WeightMatrix,
    pub gate: Option<WeightMatrix>,
    pub down: WeightMatrix,
}

impl FeedForward {
    /// `x` with the feed-forward's answer added.
    pub(super) fn residual(&self, x: &mut [f32], n: usize, eps: f32) {
        let cur = norm_rows(x, &self.norm, eps);
        let mut up = product(&self.up, &cur, n);
        let hidden = match &self.gate {
            Some(gate) => {
                let gate = product(gate, &cur, n);
                BertFfn::GegluPar.activate(up, Some(&gate), self.up.rows())
            }
            None => {
                up.iter_mut().for_each(|v| *v = relu(*v));
                up
            }
        };
        add(x, &product(&self.down, &hidden, n));
    }

    pub(super) fn matrices(&self) -> impl Iterator<Item = &WeightMatrix> {
        [&self.up, &self.down].into_iter().chain(&self.gate)
    }
}

/// The graph of a self-attention, which has a dense bias and so never runs
/// flash attention.
pub(super) fn biased_graph(n_tokens: usize) -> AttnGraph {
    AttnGraph::MulMat {
        n_tokens,
        first_cell: 0,
        packed_q: false,
    }
}
