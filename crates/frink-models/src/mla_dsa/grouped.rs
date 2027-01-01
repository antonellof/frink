//! Grouped-query attention whose K/V heads each choose the blocks of the
//! history that they read: MiniMax-M3's (`minimax-m3.cpp`,
//! `llama-kv-cache-msa.cpp`), the third kind of [`super::mixer::Mixer`].
//!
//! A position has one index key, and each K/V head a query of its own. A
//! block scores the best product of that query with a key of its positions
//! that the token sees, so the block a token is in has a score before it is
//! finished. The last `local` blocks are read whatever they score, and count
//! towards the `kept` ones.
//!
//! llama.cpp chooses under flash attention only. Without it every layer reads
//! every position, and no index key is made.

use std::sync::Arc;

use frink_core::attention::ggml_fa::tiled::{
    causal_gqa_attention_prefill_tiled, causal_gqa_attention_prefill_tiled_chosen_by_group,
    takes_tiled,
};
use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::ggml_f32::mul_mat_dot;
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::selection::descending;

use super::HeadRope;
use crate::models::deepseek4::graph::mul_mat;

/// What the tensors of one layer do not say.
#[derive(Debug, Clone)]
pub struct GroupedShape {
    pub n_head: usize,
    pub n_head_kv: usize,
    /// A head's width, of Q, K and V.
    pub head_dim: usize,
    /// Of every norm in the layer.
    pub rms_eps: f32,
    /// On the first channels of a head, and of an index key.
    pub rope: HeadRope,
}

/// How many blocks a K/V head keeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockRule {
    /// `attention.indexer.block_size`, in positions.
    pub block: usize,
    /// `attention.indexer.top_k`, in blocks.
    pub kept: usize,
    /// `attention.indexer.local_blocks`, at most `kept`.
    pub local: usize,
}

/// One layer's `indexer.*`.
pub struct BlockIndexer {
    pub rule: BlockRule,
    /// `indexer.q_proj`, a query for each K/V head.
    pub q: WeightMatrix,
    /// `indexer.k_proj`.
    pub k: WeightMatrix,
    pub q_norm: Arc<[f32]>,
    pub k_norm: Arc<[f32]>,
}

/// One layer's tensors.
pub struct GroupedAttn {
    pub shape: GroupedShape,
    pub q: WeightMatrix,
    pub k: WeightMatrix,
    pub v: WeightMatrix,
    pub wo: WeightMatrix,
    /// One head wide, and the same for all of them.
    pub q_norm: Arc<[f32]>,
    pub k_norm: Arc<[f32]>,
    /// `None` reads every position.
    pub indexer: Option<BlockIndexer>,
}

/// One layer's K, V and index keys.
pub struct GroupedCache {
    k: KvBuf,
    v: KvBuf,
    index: KvBuf,
}

/// The cells ggml's window over the cache is padded to
/// (`llama_kv_cache_msa_context::get_n_pos`).
const CELLS: usize = 256;

impl BlockRule {
    /// The blocks kept of `scores`, one for each block that the token sees,
    /// in the order ggml's CPU gives them: the best first, but for the first
    /// two, which `ggml_compute_forward_top_k_f32` swaps. Blocks that tie go
    /// by their place, which ggml leaves to the C++ library (ADR 0009).
    pub fn choose(self, scores: &[f32]) -> Vec<usize> {
        let first_local = scores.len().saturating_sub(self.local);
        let biased = |b: usize| match b >= first_local {
            true => scores[b] + 1e30,
            false => scores[b],
        };
        let mut blocks: Vec<usize> = (0..scores.len()).collect();
        blocks.sort_by(|&a, &b| descending(biased(a), biased(b)));
        blocks.truncate(self.kept);
        if blocks.len() > 1 {
            blocks.swap(0, 1);
        }
        blocks
    }
}

impl GroupedAttn {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.q, "attn_q"),
            (&self.k, "attn_k"),
            (&self.v, "attn_v"),
            (&self.wo, "attn_output"),
        ];
        let index = self.indexer.iter();
        m.extend(index.flat_map(|ix| [(&ix.q, "indexer.q_proj"), (&ix.k, "indexer.k_proj")]));
        m
    }

    pub fn new_cache(&self, dtype: KvDtype) -> GroupedCache {
        let [k, v, index] = [(); 3].map(|()| KvBuf::new(dtype));
        GroupedCache { k, v, index }
    }

    /// Heads `x`, `each` a token from `start` on, normed and turned.
    fn heads(&self, x: &[f32], norm: &[f32], each: usize, start: usize) -> Vec<f32> {
        let rope = &self.shape.rope;
        let rows = x.chunks_exact(norm.len()).enumerate();
        rows.flat_map(|(i, row)| {
            let mut head = rms_norm(row, norm, self.shape.rms_eps);
            rope.turn(&mut head[..rope.n_rot], start + i / each);
            head
        })
        .collect()
    }

    /// The answer to the `n` tokens from `start` on, `x` their normed input.
    pub fn forward(
        &self,
        cache: &mut GroupedCache,
        x: &[f32],
        n: usize,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let GroupedShape {
            n_head, n_head_kv, ..
        } = self.shape;
        let q = self.heads(&mul_mat(&self.q, x, n), &self.q_norm, n_head, start);
        let k = self.heads(&mul_mat(&self.k, x, n), &self.k_norm, n_head_kv, start);
        cache.k.extend_from_f32(&k);
        cache.v.extend_from_f32(&mul_mat(&self.v, x, n));
        let out = match &self.indexer {
            Some(ix) if graph == AttnGraph::Flash => {
                let kept = self.select(ix, &mut cache.index, x, n, start);
                match n {
                    1 => self.gathered(cache, &q, ix.rule.block, &kept),
                    _ => self.masked(cache, &q, ix.rule.block, &kept, start),
                }
            }
            _ => self.dense(cache, &q, n, start, graph),
        };
        mul_mat(&self.wo, &out, n)
    }

    /// Caches the index keys of a batch and returns the blocks that each
    /// K/V head of each token reads, `[n][n_head_kv]`.
    fn select(
        &self,
        ix: &BlockIndexer,
        index: &mut KvBuf,
        x: &[f32],
        n: usize,
        start: usize,
    ) -> Vec<Vec<usize>> {
        let (each, dim) = (self.shape.n_head_kv, ix.k_norm.len());
        index.extend_from_f32(&self.heads(&mul_mat(&ix.k, x, n), &ix.k_norm, 1, start));
        let queries = self.heads(&mul_mat(&ix.q, x, n), &ix.q_norm, each, start);
        let keys = index.view().to_f32_cow();
        let cells = (start + n).next_multiple_of(CELLS);
        let cells = cells.next_multiple_of(ix.rule.block);
        let dot = mul_mat_dot(cells, n * each, dim);
        let mut kept = vec![Vec::new(); n * each];
        frink_core::par::chunks_mut(&mut kept, 1, 1, |i, kept| {
            let (q, seen) = (&queries[i * dim..(i + 1) * dim], start + i / each + 1);
            let blocks = keys[..seen * dim].chunks(ix.rule.block * dim);
            let best = |block: &[f32]| {
                let scores = block.chunks_exact(dim).map(|k| dot(k, q));
                scores.fold(f32::NEG_INFINITY, f32::max)
            };
            kept[0] = ix.rule.choose(&blocks.map(best).collect::<Vec<_>>());
        });
        kept
    }

    fn score(&self) -> Score {
        Score::per_head_width(None)
    }

    /// One token: the rows of its blocks side by side in the order they were
    /// chosen, which is the order they are summed in.
    fn gathered(
        &self,
        cache: &GroupedCache,
        q: &[f32],
        block: usize,
        kept: &[Vec<usize>],
    ) -> Vec<f32> {
        let (each, hd) = (self.shape.n_head_kv, self.shape.head_dim);
        let seen = cache.k.len() / (each * hd);
        let one = |(g, (q, kept)): (usize, (&[f32], &Vec<usize>))| {
            let [mut k, mut v] = [(); 2].map(|()| KvBuf::new(cache.k.dtype()));
            for p in kept
                .iter()
                .flat_map(|b| b * block..seen.min((b + 1) * block))
            {
                let row = (p * each + g) * hd..(p * each + g + 1) * hd;
                k.extend_from_rows(cache.k.view().slice(row.clone()));
                v.extend_from_rows(cache.v.view().slice(row));
            }
            let (heads, rows) = (q.len() / hd, k.len() / hd);
            causal_gqa_attention_biased(
                q,
                k.view(),
                v.view(),
                heads,
                1,
                hd,
                rows,
                None,
                self.score(),
                &vec![0.0; heads * rows],
                None,
                AttnGraph::FlashAsStored,
            )
        };
        let groups = q.chunks_exact(q.len() / each).zip(kept).enumerate();
        groups.flat_map(one).collect()
    }

    /// Several tokens: the whole history under a mask for each K/V head.
    fn masked(
        &self,
        cache: &GroupedCache,
        q: &[f32],
        block: usize,
        kept: &[Vec<usize>],
        start: usize,
    ) -> Vec<f32> {
        let GroupedShape {
            n_head,
            n_head_kv: each,
            head_dim: hd,
            ..
        } = self.shape;
        let n = kept.len() / each;
        if takes_tiled(n, hd) {
            let total = start + n;
            let mut held = vec![false; each * n * total];
            for (i, kept) in kept.iter().enumerate() {
                let row = &mut held[((i % each) * n + i / each) * total..][..total];
                for b in kept {
                    row[b * block..total.min((b + 1) * block)].fill(true);
                }
            }
            return causal_gqa_attention_prefill_tiled_chosen_by_group(
                q,
                &cache.k.view().to_f32_cow(),
                &cache.v.view().to_f32_cow(),
                n_head,
                each,
                hd,
                n,
                start,
                self.score(),
                &held,
            );
        }
        let one = |(i, (q, kept)): (usize, (&[f32], &[Vec<usize>]))| {
            let seen = start + i + 1;
            let mut mask = Vec::with_capacity(n_head * seen);
            for kept in kept {
                let cells = (0..seen).map(|p| match kept.contains(&(p / block)) {
                    true => 0.0,
                    false => f32::NEG_INFINITY,
                });
                mask.extend(cells.collect::<Vec<_>>().repeat(n_head / each));
            }
            self.row(cache, q, seen, &mask, AttnGraph::FlashAsStored)
        };
        let tokens = q.chunks_exact(n_head * hd).zip(kept.chunks_exact(each));
        tokens.enumerate().flat_map(one).collect()
    }

    /// One token over the `seen` positions that `mask`, a row a query head,
    /// leaves it.
    fn row(
        &self,
        cache: &GroupedCache,
        q: &[f32],
        seen: usize,
        mask: &[f32],
        graph: AttnGraph,
    ) -> Vec<f32> {
        let GroupedShape {
            n_head,
            n_head_kv,
            head_dim,
            ..
        } = self.shape;
        let rows = 0..seen * n_head_kv * head_dim;
        causal_gqa_attention_biased(
            q,
            cache.k.view().slice(rows.clone()),
            cache.v.view().slice(rows),
            n_head,
            n_head_kv,
            head_dim,
            seen,
            None,
            self.score(),
            mask,
            None,
            graph,
        )
    }

    /// Every position, through the graph every other model has.
    fn dense(
        &self,
        cache: &GroupedCache,
        q: &[f32],
        n: usize,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let GroupedShape {
            n_head,
            n_head_kv,
            head_dim: hd,
            ..
        } = self.shape;
        if graph == AttnGraph::Flash && takes_tiled(n, hd) {
            return causal_gqa_attention_prefill_tiled(
                q,
                &cache.k.view().to_f32_cow_read_as(KvDtype::F16),
                &cache.v.view().to_f32_cow_read_as(KvDtype::F16),
                n_head,
                n_head_kv,
                hd,
                hd,
                n,
                start,
                self.score(),
                None,
                None,
            );
        }
        let tokens = q.chunks_exact(n_head * hd).enumerate();
        tokens
            .flat_map(|(i, q)| {
                let seen = start + i + 1;
                self.row(cache, q, seen, &vec![0.0; n_head * seen], graph)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "grouped_tests.rs"]
mod tests;
