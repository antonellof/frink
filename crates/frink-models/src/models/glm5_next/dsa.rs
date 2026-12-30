//! The latent-attention layers (`build_dsa_layer`): each position is
//! cached as one normed latent, which is both K and V. A query is taken
//! into the latent's space head by head (`attn_k_b`), attends there over
//! the positions the indexer keeps, and what it reads is taken back out
//! (`attn_v_b`). Nothing is rotated.

use std::sync::Arc;

use frink_core::attention::ggml_fa::tiled::{
    causal_gqa_attention_prefill_tiled_chosen, takes_tiled,
};
use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::index::Indexer;
use super::Glm5NextHparams;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::inkling2::graph::f32_mul_mat;
use crate::pooled_index::{mask, PooledIndex};

/// One latent-attention layer's tensors.
pub struct Dsa {
    pub q_a: WeightMatrix,
    pub q_a_norm: Arc<[f32]>,
    pub q_b: WeightMatrix,
    /// `attn_kv_a_mqa`.
    pub kv_a: WeightMatrix,
    pub kv_a_norm: Arc<[f32]>,
    /// `attn_k_b`, a `[kv_lora, k_head_dim]` matrix a head.
    pub k_b: Vec<WeightMatrix>,
    /// `attn_v_b`, a `[v_head_dim, kv_lora]` matrix a head.
    pub v_b: Vec<WeightMatrix>,
    pub wo: WeightMatrix,
    /// `None` reads what the last layer with one kept.
    pub indexer: Option<Indexer>,
}

/// One layer's latents and block keys.
pub struct LayerCache {
    latent: KvBuf,
    index: PooledIndex,
}

impl LayerCache {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            latent: KvBuf::new(dtype),
            index: PooledIndex::new(dtype),
        }
    }
}

/// The tokens at `start..start + n`, `x` their normed inputs.
pub(super) struct Batch<'a> {
    pub x: &'a [f32],
    pub n: usize,
    pub start: usize,
    pub graph: AttnGraph,
}

/// `ggml_mul_mat(w, x)` for a 3D `w`, a matrix a head, and `x` the rows
/// `[n][heads][cols]`. `packed` says the tokens of a head lie together
/// where ggml meets them, so that an F32 product may take `sgemm`.
fn by_head(w: &[WeightMatrix], x: &[f32], n: usize, packed: bool) -> Vec<f32> {
    let cols = w[0].cols();
    x.chunks_exact(cols)
        .zip(w.iter().cycle())
        .flat_map(|(row, w)| match w.scale_parts().0 {
            WeightMatrix::F32(_) if packed => f32_mul_mat(w, row, n),
            _ => w.apply_unpacked(row, n),
        })
        .collect()
}

/// The query heads `q`, `[tokens][n_head][kv_lora]`, over the latents each
/// token keeps. A choice reaches ggml as an ordinary mask here (not as
/// Qwen4's list of cells), so flash attention runs its tiled kernel for as
/// many tokens as it does without one.
fn attend(
    q: &[f32],
    latent: &KvBuf,
    n_head: usize,
    score: Score,
    kept: &[Vec<usize>],
    start: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    let n = kept.len();
    let width = q.len() / (n * n_head);
    if graph == AttnGraph::Flash && takes_tiled(n, width) {
        let total = start + n;
        let mut held = vec![false; n * total];
        for (row, kept) in held.chunks_exact_mut(total).zip(kept) {
            kept.iter().for_each(|&p| row[p] = true);
        }
        let latents = latent.view().to_f32_cow_read_as(KvDtype::F16);
        return causal_gqa_attention_prefill_tiled_chosen(
            q, &latents, &latents, n_head, 1, width, n, start, score, &held,
        );
    }
    let mut out = Vec::with_capacity(q.len());
    for (i, (q, kept)) in q.chunks_exact(n_head * width).zip(kept).enumerate() {
        let seen = start + i + 1;
        let latents = latent.view().slice(0..seen * width);
        out.extend(causal_gqa_attention_biased(
            q,
            latents,
            latents,
            n_head,
            1,
            width,
            seen,
            None,
            score,
            &mask(kept, seen).repeat(n_head),
            None,
            graph.with_packed_q(),
        ));
    }
    out
}

impl Dsa {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.q_a, "attn_q_a"),
            (&self.q_b, "attn_q_b"),
            (&self.kv_a, "attn_kv_a_mqa"),
            (&self.wo, "attn_output"),
        ];
        m.extend(self.k_b.iter().map(|w| (w, "attn_k_b")));
        m.extend(self.v_b.iter().map(|w| (w, "attn_v_b")));
        m.extend(self.indexer.iter().flat_map(Indexer::matrices));
        m
    }

    /// `kept` holds the positions each token of the batch reads: written
    /// here by a layer with an indexer, read by one without.
    pub(super) fn forward(
        &self,
        hp: &Glm5NextHparams,
        cache: &mut LayerCache,
        kept: &mut Vec<Vec<usize>>,
        Batch { x, n, start, graph }: Batch<'_>,
    ) -> Vec<f32> {
        let mla = hp.mla;
        let normed = |w: &WeightMatrix, norm: &[f32]| -> Vec<f32> {
            mul_mat(w, x, n)
                .chunks_exact(norm.len())
                .flat_map(|r| rms_norm(r, norm, hp.rms_eps))
                .collect()
        };
        let qr = normed(&self.q_a, &self.q_a_norm);
        let q = by_head(&self.k_b, &mul_mat(&self.q_b, &qr, n), n, false);
        cache
            .latent
            .extend_from_f32(&normed(&self.kv_a, &self.kv_a_norm));
        if let Some(ix) = &self.indexer {
            *kept = ix.select(hp, &mut cache.index, x, &qr, n, start);
        }

        let score = Score::scaled(1.0 / (mla.k_head_dim as f32).sqrt(), None);
        let out = attend(&q, &cache.latent, hp.n_head, score, kept, start, graph);
        // Flash attention leaves the heads of a token together, the plain
        // graph the tokens of a head.
        let packed = graph != AttnGraph::Flash;
        mul_mat(&self.wo, &by_head(&self.v_b, &out, n, packed), n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// From 64 tokens ggml's flash attention sums in tiles, one token
    /// fewer and it goes query by query. The two round apart, which Q8_0
    /// weights turned into another token on x86 (#1100).
    #[test]
    fn a_batch_of_64_takes_the_tiled_kernel() {
        let (heads, width, start) = (2, 16, 20);
        let wave =
            |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let score = Score::scaled(0.3, None);
        for n in [63, 64] {
            let latent = KvBuf::from_f32(KvDtype::F16, &wave((start + n) * width, 0.71));
            let q = wave(n * heads * width, 0.37);
            // Every token leaves out a block of its own.
            let kept: Vec<Vec<usize>> = (0..n)
                .map(|i| (0..=start + i).filter(|p| p / 4 != i % 5).collect())
                .collect();
            let batch = attend(&q, &latent, heads, score, &kept, start, AttnGraph::Flash);
            let one_by_one: Vec<f32> = (0..n)
                .flat_map(|i| {
                    let q = &q[i * heads * width..(i + 1) * heads * width];
                    let kept = &kept[i..=i];
                    attend(q, &latent, heads, score, kept, start + i, AttnGraph::Flash)
                })
                .collect();
            assert_eq!(batch != one_by_one, n == 64, "{n} tokens");
            for (a, b) in batch.iter().zip(&one_by_one) {
                assert!((a - b).abs() < 1e-5, "{n} tokens: {a} {b}");
            }
        }
    }
}
