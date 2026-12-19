//! The attention (`build_attention_impl`, `deepseek4.cpp:862-1205`):
//! one K row per token, shared as V, over a raw sliding window and the
//! layer's compressed blocks.
//!
//! | `compress_ratios[il]` | keys a token attends to |
//! |---|---|
//! | 0 | the last `sliding_window` raw rows |
//! | 128 (HCA) | those, and every complete block |
//! | 4 (CSA) | those, and the `indexer.top_k` blocks the lightning indexer scores highest |

use frink_core::attention::{
    apply_rope_interleaved, apply_rope_interleaved_back, apply_rope_interleaved_yarn,
    causal_gqa_attention_biased, Yarn,
};
use frink_core::ggml_f32::{contracted, vec_dot};
use frink_core::kv_q8::fwht_rows;
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::{rms_norm, rms_scale};
use frink_core::par;
use frink_core::weight_matrix::WeightMatrix;

use super::compress::{Compressor, CompressorState};
use super::graph::mul_mat;
use super::Deepseek4Hparams;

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

/// The lightning indexer of a CSA layer.
pub struct Indexer {
    /// `indexer.attn_q_b`: the shared low-rank query to its heads.
    pub q_b: WeightMatrix,
    /// `indexer.proj`: one weight per head from the hidden state.
    pub proj: WeightMatrix,
    pub compressor: Compressor,
}

/// One layer's attention tensors.
pub struct Attention {
    pub q_a: WeightMatrix,
    pub q_a_norm: Vec<f32>,
    pub q_b: WeightMatrix,
    pub kv: WeightMatrix,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    /// `attn_output_a`, one block per head group.
    pub o_a: Vec<WeightMatrix>,
    pub o_b: WeightMatrix,
    /// `None` on an uncompressed layer.
    pub compressor: Option<Compressor>,
    /// `Some` on a CSA layer.
    pub indexer: Option<Indexer>,
}

/// The widest lane step of ggml's f32 sums: four AVX registers of eight
/// (NEON's four of four divides it).
const LANES: usize = 32;
/// The widest register of them: AVX2's eight.
const REGISTER: usize = 8;

/// The tokens of one ubatch: `n` normed hidden states, the first at
/// `start_pos`.
#[derive(Clone, Copy)]
pub struct Batch<'a> {
    pub cur: &'a [f32],
    pub n: usize,
    pub start_pos: usize,
}

/// A compressor's state and the rows it has produced.
struct Blocks {
    state: CompressorState,
    rows: KvBuf,
}

impl Blocks {
    fn new(c: &Compressor, dtype: KvDtype) -> Self {
        Self {
            state: CompressorState::new(c),
            rows: KvBuf::new(dtype),
        }
    }

    /// Feeds the batch's hidden states and stores the blocks they
    /// complete, each rotated at its first token's position, then
    /// transformed by `finish`.
    fn push(
        &mut self,
        c: &Compressor,
        batch: &Batch<'_>,
        rope: &Rope,
        rms_eps: f32,
        finish: impl Fn(&mut [f32]),
    ) {
        let kv = mul_mat(&c.kv, batch.cur, batch.n);
        let score = mul_mat(&c.gate, batch.cur, batch.n);
        for (pos, mut row) in c.push(&mut self.state, batch.start_pos, &kv, &score, rms_eps) {
            rope.apply(&mut row, pos);
            finish(&mut row);
            self.rows.extend_from_f32(&row);
        }
    }
}

/// One layer's attention history.
pub struct LayerCache {
    /// The raw rows still inside the window of the next token.
    raw: KvBuf,
    /// The position of `raw`'s first row.
    raw_start: usize,
    compressed: Option<Blocks>,
    index: Option<Blocks>,
}

impl LayerCache {
    pub fn new(attn: &Attention, dtype: KvDtype) -> Self {
        Self {
            raw: KvBuf::new(dtype),
            raw_start: 0,
            compressed: attn.compressor.as_ref().map(|c| Blocks::new(c, dtype)),
            index: attn
                .indexer
                .as_ref()
                .map(|i| Blocks::new(&i.compressor, dtype)),
        }
    }
}

/// The `top_k` highest scores' indices, ascending. A tie keeps the lower
/// block (ADR 0009: `ggml_top_k` leaves the order of ties unspecified).
fn top_blocks(scores: &[f32], top_k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    if top_k < ids.len() {
        if top_k == 0 {
            return Vec::new();
        }
        ids.select_nth_unstable_by(top_k - 1, |&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        ids.truncate(top_k);
        ids.sort_unstable();
    }
    ids
}

impl Indexer {
    /// `ggml_lightning_indexer` for one token over its visible blocks:
    /// per block, the sum over the heads of `max(q . k, 0) * w`.
    fn scores(&self, q: &[f32], weights: &[f32], rows: &KvBuf, visible: usize) -> Vec<f32> {
        const CHUNK: usize = 64;
        let hd = self.compressor.head_dim;
        let mut scores = vec![0f32; visible];
        par::chunks_mut(&mut scores, CHUNK, 1, |c, out| {
            let mut scratch = Vec::new();
            let first = c * CHUNK;
            let range = first * hd..(first + out.len()) * hd;
            let keys = rows.view().read(range, &mut scratch);
            for (s, k) in out.iter_mut().zip(keys.chunks_exact(hd)) {
                *s = q.chunks_exact(hd).zip(weights).fold(0.0, |sum, (q, &w)| {
                    contracted(vec_dot(q, k).max(0.0), w, sum)
                });
            }
        });
        scores
    }
}

impl Attention {
    /// What `build_attention` returns for each token of `batch`.
    pub fn forward(
        &self,
        hp: &Deepseek4Hparams,
        rope: &Rope,
        cache: &mut LayerCache,
        batch: Batch<'_>,
    ) -> Vec<f32> {
        let Batch { cur, n, start_pos } = batch;
        let (nh, hd, eps) = (hp.n_head, hp.head_dim, hp.rms_eps);
        let qr: Vec<f32> = mul_mat(&self.q_a, cur, n)
            .chunks_exact(self.q_a_norm.len())
            .flat_map(|r| rms_norm(r, &self.q_a_norm, eps))
            .collect();
        let mut q = mul_mat(&self.q_b, &qr, n);
        par::chunks_mut(&mut q, nh * hd, 1, |i, heads| {
            for head in heads.chunks_exact_mut(hd) {
                let s = rms_scale(head, eps);
                head.iter_mut().for_each(|v| *v *= s);
                rope.apply(head, start_pos + i);
            }
        });
        for (i, row) in mul_mat(&self.kv, cur, n).chunks_exact(hd).enumerate() {
            let mut row = rms_norm(row, &self.kv_norm, eps);
            rope.apply(&mut row, start_pos + i);
            cache.raw.extend_from_f32(&row);
        }
        if let (Some(c), Some(blocks)) = (&self.compressor, &mut cache.compressed) {
            blocks.push(c, &batch, rope, eps, |_| {});
        }
        let index_q = self.indexer.as_ref().map(|ix| {
            let c = &ix.compressor;
            let blocks = cache
                .index
                .as_mut()
                .expect("a CSA layer has an index cache");
            let rot = hp.index_rotation;
            blocks.push(c, &batch, rope, eps, |r| fwht_rows(r, rot));
            let mut iq = mul_mat(&ix.q_b, &qr, n);
            let width = hp.index_heads * c.head_dim;
            par::chunks_mut(&mut iq, width, 1, |i, heads| {
                for head in heads.chunks_exact_mut(c.head_dim) {
                    rope.apply(head, start_pos + i);
                    fwht_rows(head, rot);
                }
            });
            let scale = 1.0 / (width as f32).sqrt();
            let mut w = mul_mat(&ix.proj, cur, n);
            w.iter_mut().for_each(|v| *v *= scale);
            (ix, iq, w)
        });

        let mut low_rank = Vec::with_capacity(n * self.o_b.cols());
        for i in 0..n {
            let pos = start_pos + i;
            let chosen: Vec<usize> = match (&self.compressor, &index_q) {
                (None, _) => Vec::new(),
                (Some(c), None) => (0..c.geometry.visible(pos)).collect(),
                (Some(c), Some((ix, iq, w))) => {
                    let blocks = cache
                        .index
                        .as_ref()
                        .expect("a CSA layer has an index cache");
                    let width = iq.len() / n;
                    let scores = ix.scores(
                        &iq[i * width..(i + 1) * width],
                        &w[i * hp.index_heads..(i + 1) * hp.index_heads],
                        &blocks.rows,
                        c.geometry.visible(pos),
                    );
                    top_blocks(&scores, hp.index_top_k)
                }
            };
            let (keys, held) = cache.keys(hd, hp.n_swa, pos, &chosen);
            let bias: Vec<f32> = held
                .iter()
                .map(|&h| if h { 0.0 } else { f32::NEG_INFINITY })
                .collect();
            let mut out = causal_gqa_attention_biased(
                &q[i * nh * hd..(i + 1) * nh * hd],
                keys.view(),
                keys.view(),
                nh,
                1,
                hd,
                held.len(),
                None,
                &bias.repeat(nh),
                Some(&self.sinks),
                n,
            );
            for head in out.chunks_exact_mut(hd) {
                rope.undo(head, pos);
            }
            let group = out.len() / self.o_a.len();
            for (a, heads) in self.o_a.iter().zip(out.chunks_exact(group)) {
                // The groups reach `mul_mat` as a permuted view, so ggml
                // multiplies column by column whatever the batch.
                low_rank.extend(mul_mat(a, heads, 1));
            }
        }
        cache.slide(hd, hp.n_swa, start_pos + n);
        mul_mat(&self.o_b, &low_rank, n)
    }
}

impl LayerCache {
    /// The keys of the token at `pos`, the raw window then the chosen
    /// blocks in block order, and which rows hold one.
    ///
    /// libllama attends over whole caches, masked: raw cells, then block
    /// cells. Its flash kernel (an f16 store) walks the cells and skips
    /// the masked ones, so the keys alone, in order, are its answer. Off
    /// flash (f32) it sums in SIMD lanes, and its softmax one register's
    /// worth of cells at a time, so a key must stay in its cell's lane
    /// and share a register only with its cell's neighbours: it takes the
    /// first free row equal to its cell modulo [`LANES`] where both hold,
    /// and the rows between hold nothing.
    fn keys(&self, hd: usize, n_swa: usize, pos: usize, chosen: &[usize]) -> (KvBuf, Vec<bool>) {
        let dtype = self.raw.dtype();
        let oldest = (pos + 1).saturating_sub(n_swa);
        let n_keys = pos + 1 - oldest + chosen.len();
        let mut keys = KvBuf::with_capacity(dtype, n_keys * hd);
        let mut held = Vec::with_capacity(n_keys);
        let mut last = None;
        let mut put = |cell: usize, rows: &KvBuf, row: usize| {
            if dtype == KvDtype::F32 {
                let mut gap = (cell % LANES + LANES - held.len() % LANES) % LANES;
                let shares = held.len() % REGISTER != 0
                    && (held.len() + gap) / REGISTER == held.len() / REGISTER;
                if shares && last != Some(cell / REGISTER) {
                    gap += LANES;
                }
                last = Some(cell / REGISTER);
                keys.extend_zeros(gap * hd);
                held.resize(held.len() + gap, false);
            }
            keys.extend_from_rows(rows.view().slice(row * hd..(row + 1) * hd));
            held.push(true);
        };
        for p in oldest..=pos {
            put(p, &self.raw, p - self.raw_start);
        }
        if let Some(blocks) = &self.compressed {
            // The block cells follow every raw one, from a whole step.
            let first = (pos + 1).next_multiple_of(LANES);
            chosen.iter().for_each(|&b| put(first + b, &blocks.rows, b));
        }
        (keys, held)
    }

    /// Drops the raw rows the token at `next_pos` cannot see.
    fn slide(&mut self, hd: usize, n_swa: usize, next_pos: usize) {
        let oldest = (next_pos + 1).saturating_sub(n_swa);
        if oldest > self.raw_start {
            self.raw.drain_front((oldest - self.raw_start) * hd);
            self.raw_start = oldest;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::attention::YarnScaling;

    #[test]
    fn top_blocks_come_back_in_block_order_and_a_tie_keeps_the_lower() {
        let s = [0.5, 2.0, 0.0, 0.5, 3.0, 0.5];
        assert_eq!(top_blocks(&s, 3), vec![0, 1, 4]);
        assert_eq!(top_blocks(&s, 4), vec![0, 1, 3, 4]);
        assert_eq!(top_blocks(&s, 9), (0..6).collect::<Vec<_>>());
        assert_eq!(top_blocks(&s, 0), Vec::<usize>::new());
    }

    /// The window holds `n_swa` rows, the token's own included
    /// (`p1 - p0 >= n_swa` is masked), and sliding never drops one a
    /// later token still sees.
    #[test]
    fn the_raw_window_is_n_swa_rows_with_the_token_itself() {
        let mut c = LayerCache {
            raw: KvBuf::new(KvDtype::F32),
            raw_start: 0,
            compressed: None,
            index: None,
        };
        for pos in 0..9 {
            c.raw.extend_from_f32(&[pos as f32]);
            let want: Vec<f32> = (pos.max(3) - 3..=pos).map(|p| p as f32).collect();
            let (keys, held) = c.keys(1, 4, pos, &[]);
            let keys = keys.to_f32_vec();
            let kept: Vec<f32> = (0..held.len())
                .filter(|&i| held[i])
                .map(|i| keys[i])
                .collect();
            assert_eq!(kept, want);
            c.slide(1, 4, pos + 1);
            assert!(c.raw.len() <= 3);
        }
    }

    /// An f32 store keeps every key in its cell's lane (raw cells and
    /// block cells both start a lane step); an f16 one packs them.
    #[test]
    fn f32_keys_keep_their_cells_lane_and_f16_keys_are_packed() {
        for dtype in [KvDtype::F32, KvDtype::F16] {
            let rows = |n: usize, from: f32| {
                let v: Vec<f32> = (0..n).map(|i| from + i as f32).collect();
                KvBuf::from_f32(dtype, &v)
            };
            let c = LayerCache {
                raw: rows(3, 100.0),
                raw_start: 40,
                compressed: Some(Blocks {
                    state: CompressorState::empty(),
                    rows: rows(50, 0.0),
                }),
                index: None,
            };
            let (keys, held) = c.keys(1, 3, 42, &[2, 5, 37]);
            let keys = keys.to_f32_vec();
            let at: Vec<(usize, f32)> = (0..held.len())
                .filter(|&i| held[i])
                .map(|i| (i, keys[i]))
                .collect();
            let want = [100.0, 101.0, 102.0, 2.0, 5.0, 37.0];
            assert_eq!(at.iter().map(|a| a.1).collect::<Vec<_>>(), want);
            let rows: Vec<usize> = at.iter().map(|a| a.0).collect();
            if dtype == KvDtype::F32 {
                let lanes: Vec<usize> = rows.iter().map(|r| r % LANES).collect();
                assert_eq!(lanes, [40, 41, 42, 2, 5, 37].map(|c| c % LANES));
            } else {
                assert_eq!(rows, (0..6).collect::<Vec<_>>());
            }
        }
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
