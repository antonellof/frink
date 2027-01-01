//! Attention of a decoder over what an encoder wrote: `build_attn` with
//! `build_attn_inp_cross` (`llama-graph.cpp:4284-4345` at the pin). Q
//! comes from the decoder's stream, K and V from the encoder's rows,
//! every token sees every row, and nothing is rotated. T5 is its user;
//! a speech decoder's cross-attention is the same one with its own scale.
//!
//! Upstream computes K and V again for every ubatch, from the same rows
//! with the same products. Here [`CrossAttention::memory`] does it once.

use frink_core::attention::ggml_fa::bidirectional::{bidirectional_attention, EncoderMask};
use frink_core::attention::{causal_gqa_attention_biased, AttnGraph, Score};
use frink_core::weight_matrix::WeightMatrix;

/// The four projections of an attention without biases.
pub struct Projections {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
}

impl Projections {
    pub fn matrices(&self) -> [&WeightMatrix; 4] {
        [&self.wq, &self.wk, &self.wv, &self.wo]
    }
}

/// `build_lora_mm(w, x)` for `n` rows, on the selected backend.
pub(crate) fn product(w: &WeightMatrix, x: &[f32], n: usize) -> Vec<f32> {
    match n {
        1 => w.apply(x),
        _ => w.apply_batch(x, n),
    }
}

/// The heads of an attention and what multiplies its scores.
#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub kq_scale: f32,
}

/// K and V of an encoder's rows, for one layer.
pub struct EncoderMemory {
    k: Vec<f32>,
    v: Vec<f32>,
    n: usize,
}

pub struct CrossAttention {
    pub proj: Projections,
}

impl CrossAttention {
    /// `rows` holds the encoder's `n` rows.
    pub fn memory(&self, rows: &[f32], n: usize) -> EncoderMemory {
        EncoderMemory {
            k: product(&self.proj.wk, rows, n),
            v: product(&self.proj.wv, rows, n),
            n,
        }
    }

    /// `n` tokens of the decoder's stream, normed, over `memory`.
    pub fn forward(
        &self,
        heads: Heads,
        memory: &EncoderMemory,
        x: &[f32],
        n: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let q = product(&self.proj.wq, x, n);
        let out = match graph {
            AttnGraph::Flash | AttnGraph::FlashAsStored => bidirectional_attention(
                &q,
                &memory.k,
                &memory.v,
                (heads.n_head, heads.n_head_kv),
                heads.head_dim,
                (n, memory.n),
                heads.kq_scale,
                EncoderMask::None,
            ),
            AttnGraph::MulMat { .. } => {
                let open = vec![0.0; heads.n_head * memory.n];
                q.chunks_exact(heads.n_head * heads.head_dim)
                    .flat_map(|q| {
                        biased_row(heads, q, &memory.k, &memory.v, memory.n, &open, graph)
                    })
                    .collect()
            }
        };
        product(&self.proj.wo, &out, n)
    }
}

/// One query over `n_keys` keys, `bias` (`[n_head, n_keys]`) added to its
/// scaled scores, in ggml's graph without flash attention: the one
/// `build_attn_mha` takes for a dense bias, whatever `-fa` says
/// (`llama-graph.cpp:3288`).
pub(crate) fn biased_row(
    heads: Heads,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_keys: usize,
    bias: &[f32],
    graph: AttnGraph,
) -> Vec<f32> {
    causal_gqa_attention_biased(
        q,
        k,
        v,
        heads.n_head,
        heads.n_head_kv,
        heads.head_dim,
        n_keys,
        None,
        Score::scaled(heads.kq_scale, None),
        bias,
        None,
        graph,
    )
}
