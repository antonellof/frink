//! The k-pool indexer (`build_kpool_select`): which positions a token of a
//! latent-attention layer reads.
//!
//! A finished block has one key: channel by channel, the sum of its
//! positions' index keys weighted by a softmax over the block of a learned
//! gate plus a bias for the place in the block. A token's score of a block
//! is the lightning indexer's, with weights of the token's own.

use std::sync::Arc;

use frink_core::matmul::layer_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::Glm5NextHparams;
use crate::models::deepseek4::compress::gated_sum;
use crate::models::deepseek4::graph::mul_mat;
use crate::pooled_index::{Choice, PooledIndex};

/// One layer's `indexer.*` and `indexer_compressor_*`.
pub struct Indexer {
    /// `indexer.attn_q_b`, `[heads * dim, q_lora]`.
    pub q_b: WeightMatrix,
    /// `indexer.attn_k`, `[dim, n_embd]`.
    pub k: WeightMatrix,
    /// `indexer.k_norm`: a LayerNorm's weight and bias.
    pub k_norm: Arc<[f32]>,
    pub k_norm_bias: Arc<[f32]>,
    /// `indexer.proj`, `[heads, n_embd]`: a token's weight of each head.
    pub proj: WeightMatrix,
    /// `indexer_compressor_gate`, `[dim, n_embd]`.
    pub gate: WeightMatrix,
    /// `indexer_compressor_ape`, `[kpool][dim]`.
    pub ape: Arc<[f32]>,
}

/// The key of one block from its members' `[key | gate]` rows
/// (`:907-931`).
fn pooled(members: &[f32], ape: &[f32], dim: usize) -> Vec<f32> {
    let gates = members.chunks_exact(dim).skip(1).step_by(2);
    let scores: Vec<f32> = gates.flatten().zip(ape).map(|(g, a)| g + a).collect();
    let keys: Vec<f32> = members
        .chunks_exact(dim)
        .step_by(2)
        .flatten()
        .copied()
        .collect();
    let starts: Vec<usize> = (0..scores.len()).step_by(dim).collect();
    gated_sum(&keys, &scores, &starts, dim)
}

impl Indexer {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.q_b, "indexer.attn_q_b"),
            (&self.k, "indexer.attn_k"),
            (&self.proj, "indexer.proj"),
            (&self.gate, "indexer_compressor_gate"),
        ]
    }

    /// Caches the keys of the tokens at `start..start + n`, `x` their
    /// input to the layer and `qr` their query latents, and returns the
    /// positions each reads, ascending.
    pub(super) fn select(
        &self,
        hp: &Glm5NextHparams,
        cache: &mut PooledIndex,
        x: &[f32],
        qr: &[f32],
        n: usize,
        start: usize,
    ) -> Vec<Vec<usize>> {
        let ix = hp.index;
        let (dim, width) = (ix.head_dim, ix.heads * ix.head_dim);
        let keys = mul_mat(&self.k, x, n);
        let gates = mul_mat(&self.gate, x, n);
        let mut rows = Vec::with_capacity(2 * keys.len());
        for (key, gate) in keys.chunks_exact(dim).zip(gates.chunks_exact(dim)) {
            rows.extend(layer_norm(
                key,
                &self.k_norm,
                &self.k_norm_bias,
                hp.norm_eps,
            ));
            rows.extend_from_slice(gate);
        }
        cache.push(ix.block, &rows, 2 * dim, start, |members, _| {
            pooled(members, &self.ape, dim)
        });
        let choice = Choice {
            block: ix.block,
            kept: ix.kept,
        };
        let queries = choice.is_cut(start + n).then(|| {
            let scale = 1.0 / (width as f32).sqrt();
            let mut weights = mul_mat(&self.proj, x, n);
            weights.iter_mut().for_each(|w| *w *= scale);
            (mul_mat(&self.q_b, qr, n), weights)
        });
        (0..n)
            .map(|i| {
                choice.positions(cache, start + i + 1, || {
                    let (q, w) = queries.as_ref().expect("scored whenever a choice is cut");
                    let heads = i * ix.heads..(i + 1) * ix.heads;
                    (&q[i * width..(i + 1) * width], &w[heads])
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every channel has a softmax of its own over the block, of the gate
    /// plus the place's bias, and the values are the keys.
    #[test]
    fn a_blocks_key_weighs_its_members_channel_by_channel() {
        // Two members of `[key | gate]`, two channels.
        let members = [1.0, 10.0, 0.0, 0.0, 3.0, 20.0, 0.0, 2f32.ln()];
        let flat = pooled(&members, &[0.0; 4], 2);
        assert!((flat[0] - 2.0).abs() < 1e-6, "{flat:?}");
        assert!((flat[1] - 50.0 / 3.0).abs() < 1e-5, "{flat:?}");
        // The bias is the place's: it moves channel 0 to member 1 alone.
        let placed = pooled(&members, &[0.0, 0.0, 3f32.ln(), 0.0], 2);
        assert!((placed[0] - 2.5).abs() < 1e-6, "{placed:?}");
        assert_eq!(placed[1], flat[1]);
    }
}
