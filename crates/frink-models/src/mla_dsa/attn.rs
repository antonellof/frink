//! The attention over cached latents (`build_attn` over
//! `llm_graph_input_attn_k_dsa`, `llama-graph.cpp:4007-4095`).

use std::sync::Arc;

use frink_core::attention::{
    causal_latent_attention, causal_latent_attention_tiled, AttnGraph, LatentRows, Score,
};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::index::{IndexKeys, Indexer};
use super::HeadRope;
use crate::gdn::sigmoid;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::inkling2::graph::f32_mul_mat;
use crate::pooled_index::mask;

/// What the tensors of one layer do not say.
#[derive(Debug, Clone)]
pub struct LatentShape {
    pub n_head: usize,
    /// On the raw dot of a query head and a row.
    pub kq_scale: f32,
    /// Of the two latents' norms.
    pub rms_eps: f32,
    /// The last channels of a query head and of a row.
    pub rope: Option<HeadRope>,
    /// The positions a token reads, its own among them, where a window
    /// chooses them and not an indexer (`LLAMA_SWA_TYPE_STANDARD`).
    pub window: Option<usize>,
}

/// One layer's tensors.
pub struct LatentAttn {
    pub shape: LatentShape,
    pub q_a: WeightMatrix,
    pub q_a_norm: Arc<[f32]>,
    pub q_b: WeightMatrix,
    /// `attn_kv_a_mqa`: the latent, then the channels that are rotated.
    pub kv_a: WeightMatrix,
    pub kv_a_norm: Arc<[f32]>,
    /// `attn_k_b`, a matrix a head from its channels that are not rotated
    /// to a latent.
    pub k_b: Vec<WeightMatrix>,
    /// `attn_v_b`, a matrix a head from a latent to its value.
    pub v_b: Vec<WeightMatrix>,
    pub wo: WeightMatrix,
    /// `attn_k_norm`: an RMS norm of a row's last channels before they are
    /// rotated.
    pub rope_norm: Option<Arc<[f32]>>,
    /// `attn_gate`: a sigmoid a head, of the layer's input, on what the
    /// head answers.
    pub gate: Option<WeightMatrix>,
    /// `None` reads what the last layer with one kept.
    pub indexer: Option<Indexer>,
}

/// One layer's rows and index keys.
pub struct LayerCache {
    latent: KvBuf,
    /// On a layer with an indexer.
    index: Option<IndexKeys>,
}

/// The tokens at `start..start + n`, `x` their normed inputs.
pub struct Batch<'a> {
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

/// The query heads `q`, `[tokens][n_head][of.width]`, over the rows each
/// token keeps. A choice reaches ggml as an ordinary mask here (not as
/// Qwen4's list of cells), so flash attention runs its tiled kernel for as
/// many tokens as it does without one.
fn attend(
    q: &[f32],
    latent: &KvBuf,
    of: LatentRows,
    score: Score,
    kept: &[Vec<usize>],
    start: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    let n = kept.len();
    let heads = q.len() / n;
    if graph == AttnGraph::Flash {
        let latents = || {
            let rows = latent.view().to_f32_cow_read_as(KvDtype::F16);
            rows.into_owned()
        };
        let held = || {
            let total = start + n;
            let mut held = vec![false; n * total];
            for (row, kept) in held.chunks_exact_mut(total).zip(kept) {
                kept.iter().for_each(|&p| row[p] = true);
            }
            held
        };
        let n_head = heads / of.width;
        let tiled = causal_latent_attention_tiled(q, latents, of, n_head, start, score, held);
        if let Some(out) = tiled {
            return out;
        }
    }
    let one = |(i, (q, kept)): (usize, (&[f32], &Vec<usize>))| {
        let seen = start + i + 1;
        let rows = latent.view().slice(0..seen * of.width);
        causal_latent_attention(q, rows, of, score, &mask(kept, seen), graph)
    };
    q.chunks_exact(heads)
        .zip(kept)
        .enumerate()
        .flat_map(one)
        .collect()
}

impl LatentAttn {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![
            (&self.q_a, "attn_q_a"),
            (&self.q_b, "attn_q_b"),
            (&self.kv_a, "attn_kv_a_mqa"),
            (&self.wo, "attn_output"),
        ];
        m.extend(self.gate.iter().map(|w| (w, "attn_gate")));
        m.extend(self.k_b.iter().map(|w| (w, "attn_k_b")));
        m.extend(self.v_b.iter().map(|w| (w, "attn_v_b")));
        m.extend(self.indexer.iter().flat_map(Indexer::matrices));
        m
    }

    pub fn new_cache(&self, dtype: KvDtype) -> LayerCache {
        LayerCache {
            latent: KvBuf::new(dtype),
            index: self.indexer.as_ref().map(|ix| ix.new_keys(dtype)),
        }
    }

    /// The widths of a cached row.
    pub fn rows(&self) -> LatentRows {
        LatentRows {
            width: self.kv_a.rows(),
            value: self.kv_a_norm.len(),
        }
    }

    /// The query heads in the latent's space, `[n][n_head][width]`: what
    /// `attn_k_b` makes of a head's first channels, and its last ones
    /// rotated.
    fn queries(&self, qr: &[f32], n: usize, start: usize) -> Vec<f32> {
        let q = mul_mat(&self.q_b, qr, n);
        let Some(rope) = &self.shape.rope else {
            return by_head(&self.k_b, &q, n, false);
        };
        let still = self.k_b[0].cols();
        let head = still + rope.n_rot;
        let unrotated: Vec<f32> = q
            .chunks_exact(head)
            .flat_map(|h| &h[..still])
            .copied()
            .collect();
        let of = self.rows();
        let mut out = Vec::with_capacity(q.len() / head * of.width);
        for (i, (absorbed, head)) in by_head(&self.k_b, &unrotated, n, false)
            .chunks_exact(of.value)
            .zip(q.chunks_exact(head))
            .enumerate()
        {
            out.extend_from_slice(absorbed);
            let turned = out.len();
            out.extend_from_slice(&head[still..]);
            rope.turn(&mut out[turned..], start + i / self.shape.n_head);
        }
        out
    }

    /// `kept` holds the positions each token of the batch reads: written
    /// here by a layer with an indexer, read by one without, and left alone
    /// by one with a window.
    pub fn forward(
        &self,
        cache: &mut LayerCache,
        kept: &mut Vec<Vec<usize>>,
        Batch { x, n, start, graph }: Batch<'_>,
    ) -> Vec<f32> {
        let LatentShape {
            kq_scale,
            rms_eps,
            ref rope,
            window,
            ..
        } = self.shape;
        let qr: Vec<f32> = mul_mat(&self.q_a, x, n)
            .chunks_exact(self.q_a_norm.len())
            .flat_map(|r| rms_norm(r, &self.q_a_norm, rms_eps))
            .collect();
        if let (Some(ix), Some(keys)) = (&self.indexer, &mut cache.index) {
            *kept = ix.select(keys, x, &qr, n, start);
        }
        let q = self.queries(&qr, n, start);
        let of = self.rows();
        for (i, row) in mul_mat(&self.kv_a, x, n)
            .chunks_exact_mut(of.width)
            .enumerate()
        {
            let (latent, turned) = row.split_at_mut(of.value);
            latent.copy_from_slice(&rms_norm(latent, &self.kv_a_norm, rms_eps));
            if let Some(gamma) = &self.rope_norm {
                turned.copy_from_slice(&rms_norm(turned, gamma, rms_eps));
            }
            if let Some(rope) = rope {
                rope.turn(turned, start + i);
            }
            cache.latent.extend_from_f32(row);
        }

        // The two parts of a rotated head are joined token by token, so the
        // plain graph's product meets the tokens of a head apart.
        let read_with = match rope {
            None => graph.with_packed_q(),
            Some(_) => graph,
        };
        let score = Score::scaled(kq_scale, None);
        let in_window = window.map(|w| {
            let tokens = start..start + n;
            tokens
                .map(|p| ((p + 1).saturating_sub(w)..=p).collect())
                .collect::<Vec<_>>()
        });
        let kept = in_window.as_ref().unwrap_or(kept);
        let out = attend(&q, &cache.latent, of, score, kept, start, read_with);
        // Flash attention leaves the heads of a token together, the plain
        // graph the tokens of a head.
        let packed = graph != AttnGraph::Flash;
        let mut v = by_head(&self.v_b, &out, n, packed);
        if let Some(gate) = &self.gate {
            let heads = v.chunks_exact_mut(self.v_b[0].rows());
            for (head, g) in heads.zip(mul_mat(gate, x, n)) {
                let open = sigmoid(g);
                head.iter_mut().for_each(|v| *v *= open);
            }
        }
        mul_mat(&self.wo, &v, n)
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
        let (heads, start) = (2, 20);
        let wave =
            |n: usize, f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin()).collect() };
        let score = Score::scaled(0.3, None);
        for (width, value) in [(16, 16), (20, 16)] {
            let of = LatentRows { width, value };
            for n in [63, 64] {
                let latent = KvBuf::from_f32(KvDtype::F16, &wave((start + n) * width, 0.71));
                let q = wave(n * heads * width, 0.37);
                // Every token leaves out a block of its own.
                let kept: Vec<Vec<usize>> = (0..n)
                    .map(|i| (0..=start + i).filter(|p| p / 4 != i % 5).collect())
                    .collect();
                let batch = attend(&q, &latent, of, score, &kept, start, AttnGraph::Flash);
                let one_by_one: Vec<f32> = (0..n)
                    .flat_map(|i| {
                        let q = &q[i * heads * width..(i + 1) * heads * width];
                        let kept = &kept[i..=i];
                        attend(q, &latent, of, score, kept, start + i, AttnGraph::Flash)
                    })
                    .collect();
                assert_eq!(batch.len(), n * heads * value);
                assert_eq!(batch != one_by_one, n == 64, "{n} tokens");
                for (a, b) in batch.iter().zip(&one_by_one) {
                    assert!((a - b).abs() < 1e-5, "{n} tokens: {a} {b}");
                }
            }
        }
    }
}
