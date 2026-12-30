//! The latent-attention layers (`build_dsa_layer`): each position is
//! cached as one normed latent, which is both K and V. A query is taken
//! into the latent's space head by head (`attn_k_b`), attends there over
//! the positions the indexer keeps, and what it reads is taken back out
//! (`attn_v_b`). Nothing is rotated.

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
    pub q_a_norm: Vec<f32>,
    pub q_b: WeightMatrix,
    /// `attn_kv_a_mqa`.
    pub kv_a: WeightMatrix,
    pub kv_a_norm: Vec<f32>,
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
        .flat_map(|(row, w)| match w {
            WeightMatrix::F32(_) if packed => f32_mul_mat(w, row, n),
            _ => w.apply_unpacked(row, n),
        })
        .collect()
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

        let (nh, width) = (hp.n_head, mla.kv_lora);
        let score = Score::scaled(1.0 / (mla.k_head_dim as f32).sqrt(), None);
        let mut out = Vec::with_capacity(q.len());
        for (i, (q, kept)) in q.chunks_exact(nh * width).zip(kept.iter()).enumerate() {
            let seen = start + i + 1;
            let latents = cache.latent.view().slice(0..seen * width);
            out.extend(causal_gqa_attention_biased(
                q,
                latents,
                latents,
                nh,
                1,
                width,
                seen,
                None,
                score,
                &mask(kept, seen).repeat(nh),
                None,
                graph.with_packed_q(),
            ));
        }
        // Flash attention leaves the heads of a token together, the plain
        // graph the tokens of a head.
        let packed = graph != AttnGraph::Flash;
        mul_mat(&self.wo, &by_head(&self.v_b, &out, n, packed), n)
    }
}
