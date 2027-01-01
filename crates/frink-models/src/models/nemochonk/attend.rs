//! The attention (`build_mqa` and `build_indexer_mask`,
//! `nemochonk.cpp:295-350`): many query heads over one K and V head, no
//! position encoding, and a lightning indexer that keeps
//! `indexer.top_k` of the positions so far.
//!
//! The indexer's keys are cached at every position, from the first.
//! Upstream starts masking once the cells a graph sees (the used ones
//! rounded up to 256) pass `top_k`; a cell the causal mask hides scores
//! `-inf`, so until a token has more than `top_k` visible positions it
//! keeps them all, and where that padding ends does not show.

use frink_core::attention::ggml_fa::tiled::{
    causal_gqa_attention_prefill_tiled_chosen, takes_tiled,
};
use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::weight_matrix::WeightMatrix;

use super::NemochonkHparams;
use crate::models::deepseek4::graph::mul_mat;
use crate::sparse_index;
use frink_moe::RankedOn;
use frink_quant::tie_order::Columns;

/// `build_norm(x, w, b, LLM_NORM)`: ggml's LayerNorm, then the weight,
/// then the bias.
pub struct LayerNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl LayerNorm {
    /// Every row of `x`.
    fn rows(&self, x: &[f32], eps: f32) -> Vec<f32> {
        x.chunks_exact(self.weight.len())
            .flat_map(|row| {
                let mut y = frink_core::ggml_f32::norm(row, eps);
                for ((y, w), b) in y.iter_mut().zip(&self.weight).zip(&self.bias) {
                    *y = *y * w + b;
                }
                y
            })
            .collect()
    }
}

/// The sparse indexer's tensors.
pub struct Indexer {
    pub q_norm: LayerNorm,
    pub k_norm: LayerNorm,
    /// `indexer.attn_q_b`.
    pub wq: WeightMatrix,
    /// `indexer.attn_k`.
    pub wk: WeightMatrix,
    /// `indexer.proj`: one weight per head.
    pub proj: WeightMatrix,
}

/// One attention layer's tensors.
pub struct Attention {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub indexer: Indexer,
}

/// One layer's K, V and indexer keys, a row per position.
pub struct LayerCache {
    k: KvBuf,
    v: KvBuf,
    index: KvBuf,
}

impl LayerCache {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            k: KvBuf::new(dtype),
            v: KvBuf::new(dtype),
            index: KvBuf::new(dtype),
        }
    }
}

impl Attention {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.wq, "attn_q"),
            (&self.wk, "attn_k"),
            (&self.wv, "attn_v"),
            (&self.wo, "attn_output"),
            (&self.indexer.wq, "indexer.attn_q_b"),
            (&self.indexer.wk, "indexer.attn_k"),
            (&self.indexer.proj, "indexer.proj"),
        ]
    }

    /// The tokens at `start..start + n`, `x` their normed reads of the
    /// streams.
    pub fn forward(
        &self,
        hp: &NemochonkHparams,
        cache: &mut LayerCache,
        x: &[f32],
        n: usize,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let (nh, hd) = (hp.n_head, hp.head_dim);
        let q = mul_mat(&self.wq, x, n);
        cache.k.extend_from_f32(&mul_mat(&self.wk, x, n));
        cache.v.extend_from_f32(&mul_mat(&self.wv, x, n));
        let held = self.kept(hp, &mut cache.index, x, n, start);
        let total = start + n;

        let tiled = graph == AttnGraph::Flash && takes_tiled(n, hd);
        let out = if tiled {
            causal_gqa_attention_prefill_tiled_chosen(
                &q,
                &cache.k.view().to_f32_cow_read_as(KvDtype::F16),
                &cache.v.view().to_f32_cow_read_as(KvDtype::F16),
                nh,
                1,
                hd,
                n,
                start,
                Score::per_head_width(None),
                &held,
            )
        } else {
            let mut out = Vec::with_capacity(n * nh * hd);
            for (i, (q, held)) in q
                .chunks_exact(nh * hd)
                .zip(held.chunks_exact(total))
                .enumerate()
            {
                let seen = start + i + 1;
                let mask: Vec<f32> = held[..seen]
                    .iter()
                    .map(|&h| if h { 0.0 } else { f32::NEG_INFINITY })
                    .collect();
                out.extend(causal_gqa_attention_biased(
                    q,
                    cache.k.view().slice(0..seen * hd),
                    cache.v.view().slice(0..seen * hd),
                    nh,
                    1,
                    hd,
                    seen,
                    None,
                    Score::per_head_width(None),
                    &mask.repeat(nh),
                    None,
                    graph,
                ));
            }
            out
        };
        mul_mat(&self.wo, &out, n)
    }

    /// Caches the batch's indexer keys, and says which of the
    /// `start + n` positions each token attends to: `[n][start + n]`.
    fn kept(
        &self,
        hp: &NemochonkHparams,
        keys: &mut KvBuf,
        x: &[f32],
        n: usize,
        start: usize,
    ) -> Vec<bool> {
        let ix = &self.indexer;
        let (dim, heads, top_k) = (hp.index_head_dim, hp.index_heads, hp.index_top_k);
        keys.extend_from_f32(&ix.k_norm.rows(&mul_mat(&ix.wk, x, n), hp.norm_eps));
        let total = start + n;
        let mut held = vec![false; n * total];
        if total <= top_k {
            for (i, row) in held.chunks_exact_mut(total).enumerate() {
                row[..start + i + 1].fill(true);
            }
            return held;
        }
        let width = dim * heads;
        let q = mul_mat(&ix.wq, &ix.q_norm.rows(x, hp.norm_eps), n);
        let scale = 1.0 / (width as f32).sqrt();
        let mut weights = mul_mat(&ix.proj, x, n);
        weights.iter_mut().for_each(|w| *w *= scale);
        let columns = Columns::Cells.count(start + n, 1);
        for (i, row) in held.chunks_exact_mut(total).enumerate() {
            let seen = start + i + 1;
            if seen <= top_k {
                row[..seen].fill(true);
                continue;
            }
            let scores = sparse_index::scores(
                &q[i * width..(i + 1) * width],
                &weights[i * heads..(i + 1) * heads],
                keys,
                seen,
            );
            for p in sparse_index::top(&scores, top_k, columns, RankedOn::this_run()) {
                row[p] = true;
            }
        }
        held
    }
}
