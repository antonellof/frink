//! The lightning indexer: which positions a token of a latent-attention
//! layer reads. A key stands for a position, or for a block of them
//! ([`BlockPool`], `glm5-next.cpp`'s `build_kpool_select`).
//!
//! A finished block has one key: channel by channel, the sum of its
//! positions' index keys weighted by a softmax over the block of a learned
//! gate plus a bias for the place in the block. Or of what a matrix makes of
//! those keys, and the sum is normed ([`Projected`], `hy-v4-flash.cpp`'s
//! `build_pool_select`).

use std::sync::Arc;

use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::{layer_norm, rms_norm};
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;

use super::gain::HeadGain;
use super::HeadRope;
use crate::models::deepseek4::compress::gated_sum;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::inkling2::graph::f32_mul_mat;
use crate::pooled_index::{Choice, Own, PooledIndex};
use frink_quant::tie_order::Columns;

/// What makes one key of the positions of a block.
pub struct BlockPool {
    /// `indexer.kpool`: the positions of a block.
    pub block: usize,
    /// `indexer_compressor_gate`, `[dim, n_embd]` of the layer's input, or
    /// `[dim, dim]` of the normed keys.
    pub gate: WeightMatrix,
    /// `indexer_compressor_ape`, `[kpool][dim]`.
    pub ape: Arc<[f32]>,
    /// `None`: the values are the index keys, turned position by position.
    pub projected: Option<Projected>,
}

/// A pool of a projection of its members' keys. The key it makes is normed,
/// then turned at the block's first position; it is not cached, so it stays
/// f32 whatever the cache's type; and a token never scores its own block.
pub struct Projected {
    /// `indexer_compressor_value`, `[dim, dim]`.
    pub value: WeightMatrix,
    /// `indexer_compressor_norm`, an RMS norm's weight.
    pub norm: Arc<[f32]>,
}

impl BlockPool {
    fn own(&self) -> Own {
        match self.projected {
            None => Own::Scored,
            Some(_) => Own::Read,
        }
    }

    /// `glm5-next` counts the finished blocks, `hy_v4_flash`, whose pools
    /// are projected, those its cache has room for.
    pub(super) fn columns(&self) -> Columns {
        match self.projected {
            None => Columns::Pools,
            Some(_) => Columns::CellPools,
        }
    }
}

/// A LayerNorm's weight and bias.
pub type ScaleAndBias = (Arc<[f32]>, Arc<[f32]>);

/// One layer's `indexer.*` and `indexer_compressor_*`.
pub struct Indexer {
    pub heads: usize,
    /// How many of the keys it scores a token keeps.
    pub kept: usize,
    /// `indexer.attn_q_b`, `[heads * dim, q_lora]`, or of the layer's input.
    pub q_b: WeightMatrix,
    /// `indexer.q_norm`: a LayerNorm's weight and bias, of the layer's input,
    /// where the queries are made of that and not of the query latent.
    pub q_norm: Option<ScaleAndBias>,
    /// `indexer.ssmax`, on the queries before they are rotated.
    pub gain: Option<HeadGain>,
    /// `indexer.attn_k`, `[dim, n_embd]`.
    pub k: WeightMatrix,
    /// `indexer.k_norm`: a LayerNorm's weight and bias, or without a bias
    /// an RMS norm's weight.
    pub k_norm: Arc<[f32]>,
    pub k_norm_bias: Option<Arc<[f32]>>,
    /// `f_norm_eps`, of `q_norm` too, and of [`Projected::norm`].
    pub k_norm_eps: f32,
    /// `indexer.proj`, `[heads, n_embd]`: a token's weight of each head.
    pub proj: WeightMatrix,
    /// On the channels of a key and of a query head from `rope_from` on.
    pub rope: Option<HeadRope>,
    pub rope_from: usize,
    /// [`hadamard`], which a key and a query head are multiplied by last.
    /// It leaves their product alone and decides how a key rounds in the
    /// cache.
    pub rotation: Option<WeightMatrix>,
    /// `None`: a key a position.
    pub pool: Option<BlockPool>,
}

/// One layer's cached index keys.
pub(crate) enum IndexKeys {
    Positions(KvBuf),
    Blocks(PooledIndex),
}

/// `ggml_gen_hadamard` (`llama-kv-cache.cpp:29-65`) for `n`, a power of
/// two.
pub fn hadamard(n: usize) -> WeightMatrix {
    assert!(n.is_power_of_two(), "{n}");
    let one = 1.0 / (n as f32).sqrt();
    let cell = |i: usize| match ((i / n) & (i % n)).count_ones() % 2 {
        0 => one,
        _ => -one,
    };
    WeightMatrix::F32(Tensor::new((0..n * n).map(cell).collect(), vec![n, n]))
}

/// The key of one block from its members' `[key | gate]` rows
/// (`glm5-next.cpp:907-931`), or their `[value | gate]` ones.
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
    /// A key's width, and a query head's.
    pub fn dim(&self) -> usize {
        self.k_norm.len()
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.q_b, "indexer.attn_q_b"),
            (&self.k, "indexer.attn_k"),
            (&self.proj, "indexer.proj"),
        ];
        m.extend(self.rotation.iter().map(|h| (h, "indexer rotation")));
        let pool = self.pool.iter();
        m.extend(pool.clone().map(|p| (&p.gate, "indexer_compressor_gate")));
        let projected = pool.filter_map(|p| p.projected.as_ref());
        m.extend(projected.map(|p| (&p.value, "indexer_compressor_value")));
        m
    }

    pub(crate) fn new_keys(&self, dtype: KvDtype) -> IndexKeys {
        let blocks = match &self.pool {
            None => return IndexKeys::Positions(KvBuf::new(dtype)),
            Some(pool) if pool.projected.is_some() => KvDtype::F32,
            Some(_) => dtype,
        };
        IndexKeys::Blocks(PooledIndex::new(dtype, blocks))
    }

    /// The rows `x`, `each` a token from `start` on, as the scores read
    /// them.
    fn turned(&self, mut x: Vec<f32>, each: usize, start: usize) -> Vec<f32> {
        let dim = self.dim();
        if let Some(rope) = &self.rope {
            for (i, row) in x.chunks_exact_mut(dim).enumerate() {
                rope.turn(&mut row[self.rope_from..][..rope.n_rot], start + i / each);
            }
        }
        match &self.rotation {
            None => x,
            Some(h) => {
                let rows = x.chunks_exact(dim);
                rows.flat_map(|row| f32_mul_mat(h, row, each)).collect()
            }
        }
    }

    /// Caches the keys of the tokens at `start..start + n`, `x` their
    /// input to the layer.
    fn push(&self, cache: &mut IndexKeys, x: &[f32], n: usize, start: usize) {
        let dim = self.dim();
        let normed = |key| match &self.k_norm_bias {
            Some(bias) => layer_norm(key, &self.k_norm, bias, self.k_norm_eps),
            None => rms_norm(key, &self.k_norm, self.k_norm_eps),
        };
        let keys = mul_mat(&self.k, x, n);
        let keys: Vec<f32> = keys.chunks_exact(dim).flat_map(normed).collect();
        match (cache, &self.pool) {
            (IndexKeys::Positions(rows), None) => {
                rows.extend_from_f32(&self.turned(keys, 1, start));
            }
            (IndexKeys::Blocks(blocks), Some(pool)) => {
                let (values, gates) = match &pool.projected {
                    None => (self.turned(keys, 1, start), mul_mat(&pool.gate, x, n)),
                    Some(p) => (mul_mat(&p.value, &keys, n), mul_mat(&pool.gate, &keys, n)),
                };
                let rows: Vec<f32> = values
                    .chunks_exact(dim)
                    .zip(gates.chunks_exact(dim))
                    .flat_map(|(value, gate)| [value, gate].concat())
                    .collect();
                blocks.push(pool.block, &rows, 2 * dim, start, |members, first| {
                    let key = pooled(members, &pool.ape, dim);
                    match &pool.projected {
                        None => key,
                        Some(p) => self.turned(rms_norm(&key, &p.norm, self.k_norm_eps), 1, first),
                    }
                });
            }
            _ => unreachable!("new_keys builds each indexer's own kind"),
        }
    }

    /// Caches the keys of the tokens at `start..start + n`, `x` their
    /// input to the layer and `qr` what their queries are made of where
    /// `q_norm` does not say otherwise, and returns the
    /// positions each reads, ascending.
    pub(crate) fn select(
        &self,
        cache: &mut IndexKeys,
        x: &[f32],
        qr: &[f32],
        n: usize,
        start: usize,
    ) -> Vec<Vec<usize>> {
        self.push(cache, x, n, start);
        let (block, own, keys) = match (&*cache, &self.pool) {
            (IndexKeys::Blocks(blocks), Some(pool)) => (pool.block, pool.own(), blocks.keys()),
            (IndexKeys::Positions(rows), _) => (1, Own::Scored, rows),
            _ => unreachable!("new_keys builds each indexer's own kind"),
        };
        let kept = self.kept;
        let columns = self.pool.as_ref().map_or(Columns::Cells, |p| p.columns());
        let choice = Choice {
            block,
            kept,
            own,
            columns,
        };
        let width = self.heads * self.dim();
        let queries = choice.is_cut(start + n).then(|| {
            let scale = 1.0 / (width as f32).sqrt();
            let mut weights = mul_mat(&self.proj, x, n);
            weights.iter_mut().for_each(|w| *w *= scale);
            let normed = self.q_norm.as_ref().map(|(w, b)| -> Vec<f32> {
                let rows = x.chunks_exact(w.len());
                rows.flat_map(|r| layer_norm(r, w, b, self.k_norm_eps))
                    .collect()
            });
            let mut q = mul_mat(&self.q_b, normed.as_deref().unwrap_or(qr), n);
            if let Some(gain) = &self.gain {
                gain.apply(&mut q, self.dim(), start);
            }
            (self.turned(q, self.heads, start), weights)
        });
        (0..n)
            .map(|i| {
                choice.positions(keys, start + i + 1, start + n, || {
                    let (q, w) = queries.as_ref().expect("scored whenever a choice is cut");
                    let heads = i * self.heads..(i + 1) * self.heads;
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

    /// The matrix is the one frink's fast transform multiplies by.
    #[test]
    fn the_rotation_is_the_walsh_hadamard_transform() {
        let n = 64;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut fast = x.clone();
        frink_core::kv_q8::fwht_rows(&mut fast, n);
        for (a, b) in hadamard(n).apply(&x).iter().zip(&fast) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }
}
