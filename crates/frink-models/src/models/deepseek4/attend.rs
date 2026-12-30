//! The attention (`build_attention_impl`, `deepseek4.cpp:859-1200`;
//! `build_attention41`, `deepseek41.cpp`): one K row per token, shared
//! as V, over a raw sliding window and compressed blocks of the history
//! ([`History`]).
//!
//! | `compress_ratios[il]` | keys a token attends to |
//! |---|---|
//! | 0 | the last `sliding_window` raw rows |
//! | 128 (HCA) | those, and every complete block |
//! | 4 (CSA); 2 and 1 in `deepseek41` | those, and the `indexer.top_k` blocks the lightning indexer scores highest |

use std::sync::Arc;

use frink_core::attention::ggml_fa::tiled::{attend_cells, takes_tiled};
use frink_core::attention::{
    apply_rope_interleaved, apply_rope_interleaved_back, apply_rope_interleaved_yarn,
    causal_gqa_attention_biased, AttnGraph, Score, Yarn,
};
use frink_core::kv_q8::fwht_rows;
use frink_core::matmul::{rms_norm, rms_scale};
use frink_core::par;
use frink_core::weight_matrix::WeightMatrix;

use super::cache::LayerCache;
use super::compress::{Compressor, CompressorState};
use super::graph::mul_mat;
use super::select::{Indexer, Selections};
use super::Deepseek4Hparams;
use crate::sparse_index;

/// A rotation of the trailing `n_rot` channels (`ggml_rope_set_offset`),
/// interleaved pairs.
#[derive(Clone, Debug)]
pub struct Rope {
    pub n_rot: usize,
    pub freq_base: f32,
    pub yarn: Option<Yarn>,
}

impl Rope {
    pub fn apply(&self, row: &mut [f32], pos: usize) {
        let at = row.len() - self.n_rot;
        let (row, base) = (&mut row[at..], self.freq_base);
        match &self.yarn {
            None => apply_rope_interleaved(row, pos, base),
            Some(y) => apply_rope_interleaved_yarn(row, pos, base, y, false),
        }
    }

    /// `ggml_rope_ext_back`.
    pub fn undo(&self, row: &mut [f32], pos: usize) {
        let at = row.len() - self.n_rot;
        let (row, base) = (&mut row[at..], self.freq_base);
        match &self.yarn {
            None => apply_rope_interleaved_back(row, pos, base),
            Some(y) => apply_rope_interleaved_yarn(row, pos, base, y, true),
        }
    }
}

/// What makes the indexer's key of a block, on the layer that holds the
/// block.
pub enum IndexKeys {
    /// `deepseek4`: a second compressor, over the same tokens.
    Compressed(Compressor),
    /// `deepseek41`: `indexer.attn_k` over the pooled block before its
    /// rotation, then `indexer.k_norm`.
    Projected { k: WeightMatrix, norm: Vec<f32> },
}

/// One layer's attention tensors.
pub struct Attention {
    pub q_a: WeightMatrix,
    pub q_a_norm: Arc<[f32]>,
    pub q_b: WeightMatrix,
    pub kv: WeightMatrix,
    pub kv_norm: Arc<[f32]>,
    pub sinks: Arc<[f32]>,
    /// `attn_output_a`, one block per head group.
    pub o_a: Vec<WeightMatrix>,
    pub o_b: WeightMatrix,
    /// On a layer that holds compressed rows.
    pub compressor: Option<Compressor>,
    /// With it, where an indexer reads those rows.
    pub index_keys: Option<IndexKeys>,
    /// On a layer that chooses blocks itself.
    pub indexer: Option<Indexer>,
}

/// The tokens of one ubatch: `n` normed hidden states, the first at
/// `start_pos`.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    pub cur: &'a [f32],
    pub n: usize,
    pub start_pos: usize,
    pub graph: AttnGraph,
}

/// Feeds the batch's hidden states to `c` and returns the blocks they
/// complete, pooled and normed, each with its first token's position.
fn compress(
    c: &Compressor,
    state: &mut CompressorState,
    batch: &Batch<'_>,
    rms_eps: f32,
) -> Vec<(usize, Vec<f32>)> {
    let kv = mul_mat(&c.kv, batch.cur, batch.n);
    let score = match &c.gate {
        Some(gate) => mul_mat(gate, batch.cur, batch.n),
        None => vec![0.0; kv.len()],
    };
    c.push(state, batch.start_pos, &kv, &score, rms_eps)
}

/// The index key of each pooled block, before its rotation:
/// `indexer.attn_k`, then `indexer.k_norm`. Upstream's latent is
/// `[n_embd_head, 1, n_blocks]`, a column of its own per block, so however
/// many a batch completes ggml multiplies them one at a time.
fn project_keys(
    k: &WeightMatrix,
    norm: &[f32],
    blocks: &[(usize, Vec<f32>)],
    rms_eps: f32,
) -> Vec<(usize, Vec<f32>)> {
    blocks
        .iter()
        .map(|(pos, latent)| (*pos, rms_norm(&mul_mat(k, latent, 1), norm, rms_eps)))
        .collect()
}

impl Attention {
    /// Stores the blocks `batch` completes, and their index keys.
    fn store_blocks(
        &self,
        hp: &Deepseek4Hparams,
        rope: &Rope,
        cache: &mut LayerCache,
        batch: &Batch<'_>,
    ) {
        let eps = hp.rms_eps;
        let (Some(c), Some(state), Some(rows)) =
            (&self.compressor, &mut cache.state, &mut cache.compressed)
        else {
            return;
        };
        let blocks = compress(c, state, batch, eps);
        let keys = match &self.index_keys {
            None => Vec::new(),
            Some(IndexKeys::Compressed(c)) => {
                let state = cache.index_state.as_mut();
                let state = state.expect("a compressed index key has a compressor state");
                compress(c, state, batch, eps)
            }
            Some(IndexKeys::Projected { k, norm }) => project_keys(k, norm, &blocks, eps),
        };
        for (pos, mut row) in blocks {
            rope.apply(&mut row, pos);
            rows.extend_from_f32(&row);
        }
        if let Some(index) = &mut cache.index {
            for (pos, mut key) in keys {
                self.turn_index_row(hp, rope, &mut key, pos);
                index.extend_from_f32(&key);
            }
        }
    }

    /// An indexer head's rotation, on a key and on a query alike.
    fn turn_index_row(&self, hp: &Deepseek4Hparams, rope: &Rope, row: &mut [f32], pos: usize) {
        rope.apply(row, pos);
        if let Some(block) = hp.index_rotation {
            fwht_rows(row, block);
        }
    }

    /// What `build_attention` returns for each token of `batch` on layer
    /// `il`.
    pub fn forward(
        &self,
        hp: &Deepseek4Hparams,
        il: usize,
        caches: &mut [LayerCache],
        selections: &mut Selections,
        batch: Batch<'_>,
    ) -> Vec<f32> {
        let Batch {
            cur,
            n,
            start_pos,
            graph,
        } = batch;
        let (nh, hd, eps) = (hp.n_head, hp.head_dim, hp.rms_eps);
        let history = hp.history[il].as_ref();
        let rope = match history {
            Some(_) => &hp.rope_compressed,
            None => &hp.rope_raw,
        };
        let qr: Vec<f32> = mul_mat(&self.q_a, cur, n)
            .chunks_exact(self.q_a_norm.len())
            .flat_map(|r| rms_norm(r, &self.q_a_norm, eps))
            .collect();
        let mut q = mul_mat(&self.q_b, &qr, n);
        par::chunks_mut(&mut q, nh * hd, 1, |i, heads| {
            for head in heads.chunks_exact_mut(hd) {
                if hp.query_heads_normed {
                    let s = rms_scale(head, eps);
                    head.iter_mut().for_each(|v| *v *= s);
                }
                rope.apply(head, start_pos + i);
            }
        });
        for (i, row) in mul_mat(&self.kv, cur, n).chunks_exact(hd).enumerate() {
            let mut row = rms_norm(row, &self.kv_norm, eps);
            rope.apply(&mut row, start_pos + i);
            caches[il].raw.push(start_pos + i, &row);
        }
        self.store_blocks(hp, rope, &mut caches[il], &batch);
        if let (Some(ix), Some(h)) = (&self.indexer, history) {
            let width = hp.index_heads * hp.index_head_dim;
            let mut iq = mul_mat(&ix.q_b, &qr, n);
            par::chunks_mut(&mut iq, width, 1, |i, heads| {
                for head in heads.chunks_exact_mut(hp.index_head_dim) {
                    self.turn_index_row(hp, rope, head, start_pos + i);
                }
            });
            let scale = 1.0 / (width as f32).sqrt();
            let mut w = mul_mat(&ix.proj, cur, n);
            w.iter_mut().for_each(|v| *v *= scale);
            let rows = caches[h.rows]
                .index
                .as_ref()
                .expect("the layer an indexer reads holds index keys");
            let scored: Vec<Vec<f32>> = iq
                .chunks_exact(width)
                .zip(w.chunks_exact(hp.index_heads))
                .enumerate()
                .map(|(i, (q, w))| {
                    sparse_index::scores(q, w, rows, h.geometry.visible(start_pos + i))
                })
                .collect();
            selections.choose(il, &scored, hp.index_top_k, hp.candidates.as_ref());
        }

        // From 64 rows on, llama.cpp's flash attention (an f16 cache) is
        // another kernel, and int8 activations carry its last bits into
        // the logits.
        let tiled = graph == AttnGraph::Flash && takes_tiled(n, hd);
        let mut low_rank = Vec::with_capacity(n * self.o_b.cols());
        for i in 0..n {
            let pos = start_pos + i;
            let chosen = history.map_or_else(Vec::new, |h| selections.blocks(h, i, pos));
            let blocks = history.and_then(|h| caches[h.rows].compressed.as_ref());
            let heads = &q[i * nh * hd..(i + 1) * nh * hd];
            let raw = &caches[il].raw;
            let mut out = if tiled {
                let (keys, cells) = raw.keys_in_cells(hd, hp.n_swa, pos, blocks, &chosen);
                attend_cells(heads, &keys, &cells, nh, &self.sinks)
            } else {
                let (keys, held) = raw.keys(hd, hp.n_swa, pos, blocks, &chosen);
                let bias: Vec<f32> = held
                    .iter()
                    .map(|&h| if h { 0.0 } else { f32::NEG_INFINITY })
                    .collect();
                causal_gqa_attention_biased(
                    heads,
                    keys.view(),
                    keys.view(),
                    nh,
                    1,
                    hd,
                    held.len(),
                    None,
                    Score::per_head_width(None),
                    &bias.repeat(nh),
                    Some(&self.sinks),
                    graph,
                )
            };
            for head in out.chunks_exact_mut(hd) {
                rope.undo(head, pos);
            }
            let group = out.len() / self.o_a.len();
            for (a, heads) in self.o_a.iter().zip(out.chunks_exact(group)) {
                // A 3D weight against a permuted view.
                low_rank.extend(a.apply_unpacked(heads, n));
            }
        }
        caches[il].raw.slide(hd, hp.n_swa, start_pos + n);
        mul_mat(&self.o_b, &low_rank, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::attention::YarnScaling;
    use frink_core::tensor::Tensor;

    /// A batch that completes six blocks stores the keys of six batches of
    /// one. As one product of six columns they took ggml's `sgemm` cell,
    /// which upstream's shape never reaches. F32 shows it too, on the
    /// hosts whose ggml build has an F32 `sgemm`.
    #[test]
    fn a_blocks_index_key_does_not_depend_on_its_neighbours() {
        let (cols, rows, n) = (256, 8, 6);
        let wave = |len: usize, step: f32| -> Vec<f32> {
            (0..len).map(|i| (i as f32 * step).sin() * 1.7).collect()
        };
        let norm = vec![1.0; rows];
        let mut cells_apart = false;
        for seed in 1..8 {
            let w = wave(rows * cols, 0.37 * seed as f32);
            let k = WeightMatrix::F32(Tensor::new(w, vec![rows, cols]));
            let latent = wave(n * cols, 0.11 * seed as f32);
            let blocks: Vec<(usize, Vec<f32>)> = latent
                .chunks_exact(cols)
                .enumerate()
                .map(|(i, b)| (2 * i, b.to_vec()))
                .collect();
            let one_by_one: Vec<_> = blocks
                .chunks(1)
                .flat_map(|b| project_keys(&k, &norm, b, 1e-6))
                .collect();
            assert_eq!(project_keys(&k, &norm, &blocks, 1e-6), one_by_one);
            let singly: Vec<f32> = blocks.iter().flat_map(|b| mul_mat(&k, &b.1, 1)).collect();
            cells_apart |= mul_mat(&k, &latent, n) != singly;
        }
        assert_eq!(
            cells_apart,
            frink_core::ggml_f32::takes_sgemm(rows, n, cols),
            "the two products tell apart where ggml has two"
        );
    }

    #[test]
    fn undo_is_the_inverse_rotation_of_the_trailing_channels_only() {
        let cancelled = 1.0 / (1.0 + 0.1 * 4f32.ln());
        let yarn = Yarn::new(YarnScaling::new(4.0, 64), 4, 500.0, cancelled);
        for yarn in [None, Some(yarn)] {
            let rope = Rope {
                n_rot: 4,
                freq_base: 500.0,
                yarn,
            };
            let row: Vec<f32> = (0..6).map(|i| i as f32 - 2.5).collect();
            let mut r = row.clone();
            rope.apply(&mut r, 7);
            assert_eq!(r[..2], row[..2]);
            assert_ne!(r[2..], row[2..]);
            rope.undo(&mut r, 7);
            for (a, b) in r.iter().zip(&row) {
                assert!((a - b).abs() < 1e-5);
            }
        }
    }
}
