//! The sparse attention's indexer (`build_qsa_sel`, `build_qsa_mask`,
//! QSA): which positions a token of a full-attention layer reads.
//!
//! The sequence is cut into blocks of `compress ratio` positions. A
//! finished block has one key: the mean of its positions' index keys,
//! normed, and rotated to the block's first position. A token scores the
//! blocks finished at or before it, keeps the best, and always reads the
//! positions of the block it is in, unless it finishes it: then the block
//! is one more candidate and may be passed over like any other.

use std::sync::Arc;

use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::{rms_norm, rms_norm_per_head};
use frink_core::weight_matrix::WeightMatrix;

use super::placed::Span;
use super::{Qwen4expHparams, Rope};
use crate::models::deepseek4::graph::mul_mat;
use crate::sparse_index;

/// One layer's `indexer.*`.
pub struct Indexer {
    /// Positions a block holds.
    pub block: usize,
    /// `indexer.q_proj`, `[heads * dim, n_embd]`.
    pub wq: WeightMatrix,
    /// `indexer.k_proj`, `[dim, n_embd]`.
    pub wk: WeightMatrix,
    /// `indexer.q_norm` and `indexer.k_norm`, `[dim]`.
    pub q_norm: Arc<[f32]>,
    pub k_norm: Arc<[f32]>,
}

/// One layer's index keys.
pub struct IndexCache {
    /// A row per position, before pooling. Kept past the block it is in,
    /// as upstream's cache does, so that a sequence can be cut anywhere.
    raw: KvBuf,
    /// A row per finished block.
    blocks: KvBuf,
}

impl IndexCache {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            raw: KvBuf::new(dtype),
            blocks: KvBuf::new(dtype),
        }
    }
}

/// The key of one block from its members' raw keys (`:1086-1101`).
fn pooled(members: &[f32], first: [usize; 4], norm: &[f32], rope: &Rope, eps: f32) -> Vec<f32> {
    let dim = norm.len();
    let mut rows = members.chunks_exact(dim);
    let mut sum = rows.next().expect("a block has members").to_vec();
    for row in rows {
        sum.iter_mut().zip(row).for_each(|(s, v)| *s += v);
    }
    let mean = 1.0 / (members.len() / dim) as f32;
    sum.iter_mut().for_each(|s| *s *= mean);
    let mut key = rms_norm(&sum, norm, eps);
    rope.apply(&mut key, first);
    key
}

impl Indexer {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![(&self.wq, "indexer.q_proj"), (&self.wk, "indexer.k_proj")]
    }

    /// Leaves the keys of the first `len` positions.
    pub fn truncate(&self, cache: &mut IndexCache, len: usize) {
        let dim = self.k_norm.len();
        cache.raw.truncate(len * dim);
        cache.blocks.truncate(len / self.block * dim);
    }

    /// Caches the keys of the rows of `at`, `x` their input to the layer,
    /// and returns the rows each reads, ascending.
    pub fn select(
        &self,
        hp: &Qwen4expHparams,
        cache: &mut IndexCache,
        x: &[f32],
        at: &Span,
    ) -> Vec<Vec<usize>> {
        let (n, start) = (at.len(), at.start);
        let dim = hp.index_head_dim;
        cache.raw.extend_from_f32(&mul_mat(&self.wk, x, n));
        for (block, &placed) in (start / self.block..).zip(&at.blocks) {
            let first = block * self.block;
            let members = cache.raw.view();
            let members = members.slice(first * dim..(first + self.block) * dim);
            let key = pooled(
                &members.to_f32_vec(),
                placed,
                &self.k_norm,
                &hp.rope,
                hp.rms_eps,
            );
            cache.blocks.extend_from_f32(&key);
        }
        let width = dim * hp.index_heads;
        // A token with no more finished blocks than it may keep has no use
        // for its query.
        let scored = (start + n) / self.block > hp.index_blocks;
        let queries = scored.then(|| {
            let q = mul_mat(&self.wq, x, n);
            let mut q = rms_norm_per_head(&q, &self.q_norm, dim, hp.rms_eps);
            for (i, q) in q.chunks_exact_mut(width).enumerate() {
                q.chunks_exact_mut(dim)
                    .for_each(|head| hp.rope.apply(head, at.rows[i]));
            }
            q
        });
        let weights = vec![1.0 / (dim as f32).sqrt(); hp.index_heads];
        (0..n)
            .map(|i| {
                let seen = start + i + 1;
                let finished = seen / self.block;
                if finished <= hp.index_blocks {
                    return (0..seen).collect();
                }
                let q = queries.as_ref().expect("scored whenever a choice is cut");
                let q = &q[i * width..(i + 1) * width];
                let scores = sparse_index::scores(q, &weights, &cache.blocks, finished);
                sparse_index::top(&scores, hp.index_blocks)
                    .into_iter()
                    .flat_map(|b| b * self.block..(b + 1) * self.block)
                    .chain(finished * self.block..seen)
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::placed::Placed;
    use super::super::tests::plain_hparams;
    use super::*;
    use frink_core::Tensor;

    /// An indexer over one-hot inputs: position `p`'s key is column `p` of
    /// `keys`, and every query is `[1, 0]`. Nothing turns: `n_rot` 0.
    fn indexer(keys: &[[f32; 2]]) -> Indexer {
        let n = keys.len();
        let column = |d: usize| keys.iter().map(move |k| k[d]);
        let mat = |data: Vec<f32>| WeightMatrix::F32(Tensor::new(data, vec![2, n]));
        Indexer {
            block: 2,
            wq: mat([vec![1.0; n], vec![0.0; n]].concat()),
            wk: mat(column(0).chain(column(1)).collect()),
            q_norm: vec![1.0; 2].into(),
            k_norm: vec![1.0; 2].into(),
        }
    }

    /// `n` tokens from `start` on, in blocks of two.
    fn text(start: usize, n: usize) -> Span {
        let mut placed = Placed::default();
        placed.tokens(start + n);
        placed.span(start, Some(2))
    }

    fn hparams() -> Qwen4expHparams {
        Qwen4expHparams {
            index_heads: 1,
            index_head_dim: 2,
            index_blocks: 1,
            rope: Rope {
                theta: 1e4,
                n_rot: 0,
                band_stream: [].into(),
            },
            ..plain_hparams()
        }
    }

    /// Blocks of two, one kept. Position 3 finishes the second block and
    /// may lose it at once; position 4 reads its own unfinished block
    /// beside the best finished one.
    #[test]
    fn the_unfinished_block_is_always_read_and_a_finished_one_competes() {
        let hp = hparams();
        let good = [1.0, 0.0];
        let ix = indexer(&[good, good, [0.0, 1.0], [0.0, 1.0], good, good, good]);
        let identity: Vec<f32> = (0..49).map(|i| f32::from(i % 8 == 0)).collect();
        let whole = {
            let mut cache = IndexCache::new(KvDtype::F32);
            ix.select(&hp, &mut cache, &identity, &text(0, 7))
        };
        let want: [&[usize]; 7] = [
            &[0],
            &[0, 1],
            &[0, 1, 2],
            &[0, 1],
            &[0, 1, 4],
            // A tie keeps the earlier block.
            &[0, 1],
            &[0, 1, 6],
        ];
        assert_eq!(whole, want);
        // Batches that end inside a block give the same.
        let mut cache = IndexCache::new(KvDtype::F32);
        let mut cut = ix.select(&hp, &mut cache, &identity[..21], &text(0, 3));
        cut.extend(ix.select(&hp, &mut cache, &identity[21..], &text(3, 4)));
        assert_eq!(cut, want);
        // And so does one cut back into a block it had finished, whose key
        // then comes from other positions.
        let mut cache = IndexCache::new(KvDtype::F32);
        let other = [&identity[..21], &identity[..14]].concat();
        ix.select(&hp, &mut cache, &other, &text(0, 5));
        ix.truncate(&mut cache, 3);
        let again = ix.select(&hp, &mut cache, &identity[21..], &text(3, 4));
        assert_eq!(again, want[3..]);
    }

    /// The members' mean is normed, then turned by the first position.
    #[test]
    fn a_blocks_key_is_rotated_to_its_first_position() {
        let rope = Rope {
            theta: 1e4,
            n_rot: 2,
            band_stream: [0].into(),
        };
        let members = [3.0, 1.0, 1.0, 3.0];
        let mut want = vec![1.0, 1.0];
        rope.apply(&mut want, [6; 4]);
        assert_eq!(pooled(&members, [6; 4], &[1.0, 1.0], &rope, 0.0), want);
        assert_ne!(want, [1.0, 1.0]);
    }
}
