//! The full-attention layers (`build_layer_attn`, `build_attn_qsa`):
//! grouped-query attention whose query projection also holds an output
//! gate, `[q | gate]` head by head, over every position so far or over the
//! ones the indexer keeps ([`super::index`]).

use std::sync::Arc;

use frink_core::attention::ggml_fa::tiled::{causal_gqa_attention_prefill_tiled, takes_tiled};
use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::index::{IndexCache, Indexer};
use super::{Qwen4expHparams, Rope};
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::sigmoid;

impl Rope {
    /// Turns one head's row at `pos`.
    pub fn apply(&self, row: &mut [f32], pos: usize) {
        use frink_core::attention::{apply_rope, apply_rope_with_freq_factors};
        let row = &mut row[..self.n_rot];
        match &self.divisors {
            Some(d) => apply_rope_with_freq_factors(row, pos, self.theta, d),
            None => apply_rope(row, pos, self.theta),
        }
    }
}

/// One full-attention layer's tensors.
pub struct Attention {
    /// `attn_q`, `[n_head][q | gate]`.
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub q_norm: Arc<[f32]>,
    pub k_norm: Arc<[f32]>,
    /// `None` where the layer's compress ratio is 0: it reads everything.
    pub indexer: Option<Indexer>,
}

/// One layer's K, V and block keys.
pub struct LayerCache {
    k: KvBuf,
    v: KvBuf,
    index: IndexCache,
}

impl LayerCache {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            k: KvBuf::new(dtype),
            v: KvBuf::new(dtype),
            index: IndexCache::new(dtype),
        }
    }
}

impl Attention {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.wq, "attn_q"),
            (&self.wk, "attn_k"),
            (&self.wv, "attn_v"),
            (&self.wo, "attn_output"),
        ];
        m.extend(self.indexer.iter().flat_map(Indexer::matrices));
        m
    }

    /// Leaves the first `len` positions of `cache`.
    pub fn truncate(&self, hp: &Qwen4expHparams, cache: &mut LayerCache, len: usize) {
        let row = hp.n_head_kv * hp.head_dim;
        cache.k.truncate(len * row);
        cache.v.truncate(len * row);
        if let Some(ix) = &self.indexer {
            ix.truncate(&mut cache.index, len);
        }
    }

    /// The tokens at `start..start + n`, `x` their reduced streams.
    pub fn forward(
        &self,
        hp: &Qwen4expHparams,
        cache: &mut LayerCache,
        x: &[f32],
        n: usize,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let kept = self
            .indexer
            .as_ref()
            .map(|ix| ix.select(hp, &mut cache.index, x, n, start));
        let heads = |rows: &[f32], stride: usize, norm: &[f32], per_token: usize| -> Vec<f32> {
            let rows = rows.chunks_exact(stride).enumerate();
            rows.flat_map(|(i, row)| {
                let mut head = rms_norm(&row[..hd], norm, hp.rms_eps);
                hp.rope.apply(&mut head, start + i / per_token);
                head
            })
            .collect()
        };
        let q_and_gate = mul_mat(&self.wq, x, n);
        let q = heads(&q_and_gate, 2 * hd, &self.q_norm, nh);
        let k = heads(&mul_mat(&self.wk, x, n), hd, &self.k_norm, nkv);
        cache.k.extend_from_f32(&k);
        cache.v.extend_from_f32(&mul_mat(&self.wv, x, n));

        let mut out = self.attend(hp, cache, &q, n, start, kept.as_deref(), graph);
        for (out, row) in out
            .chunks_exact_mut(hd)
            .zip(q_and_gate.chunks_exact(2 * hd))
        {
            out.iter_mut()
                .zip(&row[hd..])
                .for_each(|(o, &g)| *o *= sigmoid(g));
        }
        mul_mat(&self.wo, &out, n)
    }

    /// The kernel each case takes upstream: the tiled one for a prompt
    /// over every position under flash attention, and one query at a time
    /// otherwise. A choice is handed to flash attention as lists of cells,
    /// one per eight tokens at most, which is too few for the tiled one.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        hp: &Qwen4expHparams,
        cache: &LayerCache,
        q: &[f32],
        n: usize,
        start: usize,
        kept: Option<&[Vec<usize>]>,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        if kept.is_none() && graph == AttnGraph::Flash && takes_tiled(n, hd) {
            return causal_gqa_attention_prefill_tiled(
                q,
                &cache.k.view().to_f32_cow_read_as(KvDtype::F16),
                &cache.v.view().to_f32_cow_read_as(KvDtype::F16),
                nh,
                nkv,
                hd,
                hd,
                n,
                start,
                Score::per_head_width(None),
                None,
                None,
            );
        }
        let mut out = Vec::with_capacity(q.len());
        for (i, q) in q.chunks_exact(nh * hd).enumerate() {
            let seen = start + i + 1;
            let mask = match kept {
                None => vec![0.0; seen],
                Some(kept) => {
                    let mut mask = vec![f32::NEG_INFINITY; seen];
                    kept[i].iter().for_each(|&p| mask[p] = 0.0);
                    mask
                }
            };
            out.extend(causal_gqa_attention_biased(
                q,
                cache.k.view().slice(0..seen * nkv * hd),
                cache.v.view().slice(0..seen * nkv * hd),
                nh,
                nkv,
                hd,
                seen,
                None,
                &mask.repeat(nh),
                None,
                graph,
            ));
        }
        out
    }
}
