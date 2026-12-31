//! The attention over cached latents (`build_attn` over
//! `llm_graph_input_attn_k_dsa`, `llama-graph.cpp:4007-4095`).

use std::sync::Arc;

use frink_core::attention::{
    causal_latent_attention, causal_latent_attention_tiled, takes_tiled, AttnGraph, LatentRows,
    Score,
};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::gain::HeadGain;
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
    /// The channels of a row, and of a query, that stay 0 after the latent:
    /// on a layer that rotates nothing in a model whose others do
    /// (`mistral-large4.cpp:247-252`).
    pub blank: usize,
    /// The last channels of a query head and of a row that meet as they are:
    /// neither under `attn_k_b` nor rotated (`kimi-linear.cpp:425-445`).
    pub unturned: usize,
    /// The earlier layer whose rows this one reads, having none of its own.
    pub rows_from: Option<usize>,
}

impl LatentShape {
    /// The channels of a head, and of a row after the latent, that
    /// `attn_k_b` does not read.
    pub fn tail(&self) -> usize {
        self.unturned + self.rope.as_ref().map_or(0, |r| r.n_rot)
    }
}

/// `attn_q_a` and its RMS norm: the query latent.
pub struct QueryLatent {
    pub a: WeightMatrix,
    pub norm: Arc<[f32]>,
}

/// What makes a layer's rows.
pub struct RowMaker {
    /// `attn_kv_a_mqa`: the latent, then the channels that are rotated or
    /// left as they are.
    pub kv_a: WeightMatrix,
    pub kv_a_norm: Arc<[f32]>,
    /// `attn_k_norm`: an RMS norm of a row's last channels before they are
    /// rotated.
    pub rope_norm: Option<Arc<[f32]>>,
}

/// One layer's tensors.
pub struct LatentAttn {
    pub shape: LatentShape,
    /// `None` makes the queries of the layer's input.
    pub q_a: Option<QueryLatent>,
    /// `attn_q_b`, or `attn_q` without a query latent.
    pub q: WeightMatrix,
    /// `attn_ssmax`, on the queries as they meet the rows.
    pub gain: Option<HeadGain>,
    /// `None` where `shape.rows_from` names a layer.
    pub rows: Option<RowMaker>,
    /// `attn_k_b`, a matrix a head from its channels that are not rotated
    /// to a latent.
    pub k_b: Vec<WeightMatrix>,
    /// `attn_v_b`, a matrix a head from a latent to its value.
    pub v_b: Vec<WeightMatrix>,
    pub wo: WeightMatrix,
    /// `attn_gate`: a sigmoid of the layer's input on what the heads answer,
    /// one a head or one a channel.
    pub gate: Option<WeightMatrix>,
    /// `attn_sinks`: for each head the score of a row whose value is 0.
    pub sinks: Option<Arc<[f32]>>,
    /// `None` reads what the last layer with one kept, or all there is.
    pub indexer: Option<Indexer>,
}

/// The positions each token of a batch reads, shared by the layers that
/// read alike.
pub type Choice = Arc<Vec<Vec<usize>>>;

/// Whose rows a layer reads.
pub enum Reads<'a> {
    /// Those it stores.
    Own,
    /// Those of the layer that `shape.rows_from` names.
    Of(&'a LayerCache),
    /// On a layer's second pass, under one softmax: what it stored on its
    /// `first`, as chosen then, and the last `window` it stores now. A
    /// position in both counts twice, with a row of each.
    Again {
        first: &'a LayerCache,
        window: usize,
    },
}

/// One layer's rows and index keys.
pub struct LayerCache {
    latent: KvBuf,
    /// On a layer with an indexer.
    index: Option<IndexKeys>,
}

impl LayerCache {
    /// Of a layer that chooses nothing.
    pub fn rows_only(dtype: KvDtype) -> Self {
        Self {
            latent: KvBuf::new(dtype),
            index: None,
        }
    }
}

/// The last `window` positions up to each of the `n` from `start` on.
fn in_window(window: usize, start: usize, n: usize) -> Vec<Vec<usize>> {
    let tokens = start..start + n;
    tokens
        .map(|p| ((p + 1).saturating_sub(window)..=p).collect())
        .collect()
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

/// `rows` of `of.value` channels, each followed by zeros up to `of.width`.
fn with_blanks(rows: &[f32], of: LatentRows) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() / of.value * of.width);
    for row in rows.chunks_exact(of.value) {
        out.extend_from_slice(row);
        out.resize(out.len() + of.width - of.value, 0.0);
    }
    out
}

/// The query heads `q`, `[tokens][n_head][of.width]`, over the rows each
/// token keeps. A choice reaches ggml as an ordinary mask here (not as
/// Qwen4's list of cells), so flash attention runs its tiled kernel for as
/// many tokens as it does without one.
fn attend(
    q: &[f32],
    latent: &KvBuf,
    of: LatentRows,
    (score, sinks): (Score, Option<&[f32]>),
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
        let tiled =
            causal_latent_attention_tiled(q, latents, of, n_head, start, score, sinks, held);
        if let Some(out) = tiled {
            return out;
        }
    }
    let one = |(i, (q, kept)): (usize, (&[f32], &Vec<usize>))| {
        let seen = start + i + 1;
        let rows = latent.view().slice(0..seen * of.width);
        causal_latent_attention(q, rows, of, score, &mask(kept, seen), sinks, graph)
    };
    q.chunks_exact(heads)
        .zip(kept)
        .enumerate()
        .flat_map(one)
        .collect()
}

/// ggml's `n_kv` is a multiple of it (`llama_kv_cache::get_n_kv`).
const CELLS: usize = 256;

/// [`attend`] over two stores at once: the rows of the `first` that a token
/// keeps, then those of the `second`.
///
/// ggml joins the caches, each as long as its `n_kv`, and masks (`:541-552`).
/// Its one-query flash kernel passes over a masked row, so there the rows
/// read are all that is put side by side. The others sum in tiles and lanes
/// that a row's place decides, and get the join, without the blocks of the
/// second store that no token of the batch reads.
fn attend_both(
    q: &[f32],
    [first, second]: [(&KvBuf, &[Vec<usize>]); 2],
    of: LatentRows,
    (score, sinks): (Score, Option<&[f32]>),
    start: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    let (n, w) = (first.1.len(), of.width);
    let heads = q.len() / n;
    let tokens = || q.chunks_exact(heads).zip(first.1.iter().zip(second.1));
    let tiled = graph == AttnGraph::Flash && takes_tiled(n, of.value);
    if graph == AttnGraph::Flash && !tiled {
        let one = |(q, (kept, near)): (&[f32], (&Vec<usize>, &Vec<usize>))| {
            let mut rows = KvBuf::with_capacity(first.0.dtype(), (kept.len() + near.len()) * w);
            for (store, kept) in [(first.0, kept), (second.0, near)] {
                for &p in kept {
                    rows.extend_from_rows(store.view().slice(p * w..(p + 1) * w));
                }
            }
            let mask = vec![0.0; kept.len() + near.len()];
            causal_latent_attention(q, rows.view(), of, score, &mask, sinks, graph)
        };
        return tokens().flat_map(one).collect();
    }
    let total = start + n;
    let split = total.next_multiple_of(CELLS);
    let near_from = second.1[0][0] / CELLS * CELLS;
    let n_kv = split + (total - near_from).next_multiple_of(CELLS);
    let mut rows = KvBuf::with_capacity(first.0.dtype(), n_kv * w);
    rows.extend_from_rows(first.0.view().slice(0..total * w));
    rows.extend_zeros((split - total) * w);
    rows.extend_from_rows(second.0.view().slice(near_from * w..total * w));
    rows.extend_zeros(n_kv * w - rows.len());
    let cells = |kept: &[usize], near: &[usize]| {
        let near = near.iter().map(|p| split + p - near_from);
        kept.iter().copied().chain(near).collect::<Vec<_>>()
    };
    if tiled {
        let mut held = vec![false; n * n_kv];
        for (row, (_, (kept, near))) in held.chunks_exact_mut(n_kv).zip(tokens()) {
            cells(kept, near).iter().for_each(|&c| row[c] = true);
        }
        let latents = || rows.view().to_f32_cow_read_as(KvDtype::F16).into_owned();
        let (n_head, held) = (heads / w, || held);
        let out = causal_latent_attention_tiled(q, latents, of, n_head, start, score, sinks, held);
        return out.expect("a batch the tiled kernel takes");
    }
    let one = |(q, (kept, near)): (&[f32], (&Vec<usize>, &Vec<usize>))| {
        let mask = mask(&cells(kept, near), n_kv);
        causal_latent_attention(q, rows.view(), of, score, &mask, sinks, graph)
    };
    tokens().flat_map(one).collect()
}

impl LatentAttn {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut m = vec![(&self.q, "attn_q"), (&self.wo, "attn_output")];
        m.extend(self.q_a.iter().map(|q| (&q.a, "attn_q_a")));
        m.extend(self.rows.iter().map(|r| (&r.kv_a, "attn_kv_a_mqa")));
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
    pub fn row(&self) -> LatentRows {
        let value = self.k_b[0].rows();
        LatentRows {
            width: value + self.shape.tail() + self.shape.blank,
            value,
        }
    }

    /// The query heads as they meet the rows, `[n][n_head][width]`.
    fn queries(&self, qr: &[f32], n: usize, start: usize) -> Vec<f32> {
        let mut q = self.unscaled_queries(qr, n, start);
        if let Some(gain) = &self.gain {
            gain.apply(&mut q, self.row().width, start);
        }
        q
    }

    /// What `attn_k_b` makes of a head's first channels, and its last ones
    /// rotated, as they are or blank.
    fn unscaled_queries(&self, qr: &[f32], n: usize, start: usize) -> Vec<f32> {
        let q = mul_mat(&self.q, qr, n);
        let of = self.row();
        let tail = self.shape.tail();
        if tail == 0 {
            let absorbed = by_head(&self.k_b, &q, n, false);
            return match self.shape.blank {
                0 => absorbed,
                _ => with_blanks(&absorbed, of),
            };
        }
        let still = self.k_b[0].cols();
        let head = still + tail;
        let unrotated: Vec<f32> = q
            .chunks_exact(head)
            .flat_map(|h| &h[..still])
            .copied()
            .collect();
        let mut out = Vec::with_capacity(q.len() / head * of.width);
        for (i, (absorbed, head)) in by_head(&self.k_b, &unrotated, n, false)
            .chunks_exact(of.value)
            .zip(q.chunks_exact(head))
            .enumerate()
        {
            out.extend_from_slice(absorbed);
            let turned = out.len();
            out.extend_from_slice(&head[still..]);
            if let Some(rope) = &self.shape.rope {
                rope.turn(&mut out[turned..], start + i / self.shape.n_head);
            }
        }
        out
    }

    /// `kept` holds the positions each token of the batch reads: written
    /// here by a layer with an indexer, or by the batch's first without one
    /// when nothing is chosen yet; read by the others without one, and left
    /// alone by one with a window. On a second pass it holds what the first read,
    /// and no indexer runs.
    pub fn forward(
        &self,
        cache: &mut LayerCache,
        reads: Reads<'_>,
        kept: &mut Choice,
        Batch { x, n, start, graph }: Batch<'_>,
    ) -> Vec<f32> {
        let LatentShape {
            kq_scale,
            rms_eps,
            ref rope,
            window,
            blank,
            ..
        } = self.shape;
        let latent = self.q_a.as_ref().map(|q| -> Vec<f32> {
            let rows = mul_mat(&q.a, x, n);
            let rows = rows.chunks_exact(q.norm.len());
            rows.flat_map(|r| rms_norm(r, &q.norm, rms_eps)).collect()
        });
        let qr = latent.as_deref().unwrap_or(x);
        // A second pass has no keys.
        if let (Some(ix), Some(keys)) = (&self.indexer, &mut cache.index) {
            *kept = Arc::new(ix.select(keys, x, qr, n, start));
        }
        if kept.is_empty() && window.is_none() {
            *kept = Arc::new(in_window(usize::MAX, start, n));
        }
        let q = self.queries(qr, n, start);
        let of = self.row();
        if let Some(make) = &self.rows {
            let mut made = mul_mat(&make.kv_a, x, n);
            for (i, row) in made.chunks_exact_mut(of.width - blank).enumerate() {
                let (latent, turned) = row.split_at_mut(of.value);
                latent.copy_from_slice(&rms_norm(latent, &make.kv_a_norm, rms_eps));
                if let Some(gamma) = &make.rope_norm {
                    turned.copy_from_slice(&rms_norm(turned, gamma, rms_eps));
                }
                if let Some(rope) = rope {
                    rope.turn(turned, start + i);
                }
            }
            if blank > 0 {
                made = with_blanks(&made, of);
            }
            cache.latent.extend_from_f32(&made);
        }
        // The two parts of a head with a tail are joined token by token, so the
        // plain graph's product meets the tokens of a head apart.
        let read_with = match self.shape.tail() {
            0 if blank == 0 => graph.with_packed_q(),
            _ => graph,
        };
        let score = (Score::scaled(kq_scale, None), self.sinks.as_deref());
        let out = match reads {
            Reads::Again { first, window } => {
                let near = in_window(window, start, n);
                let stores = [(&first.latent, &***kept), (&cache.latent, &*near)];
                attend_both(&q, stores, of, score, start, read_with)
            }
            Reads::Own | Reads::Of(_) => {
                let source = match reads {
                    Reads::Of(source) => source,
                    _ => cache,
                };
                let near = window.map(|w| in_window(w, start, n));
                let kept = near.as_ref().unwrap_or(kept);
                attend(&q, &source.latent, of, score, kept, start, read_with)
            }
        };
        // Flash attention leaves the heads of a token together, the plain
        // graph the tokens of a head.
        let packed = graph != AttnGraph::Flash;
        let mut v = by_head(&self.v_b, &out, n, packed);
        if let Some(gate) = &self.gate {
            let gated = v.chunks_exact_mut(self.wo.cols() / gate.rows());
            for (channels, g) in gated.zip(mul_mat(gate, x, n)) {
                let open = sigmoid(g);
                channels.iter_mut().for_each(|v| *v *= open);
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
        // One sink above every score of its head, one below.
        let sinks = [9.0, -2.0];
        let cases = [(16, 16, None), (20, 16, None), (20, 16, Some(&sinks[..]))];
        for (width, value, sinks) in cases {
            let score = (Score::scaled(0.3, None), sinks);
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
