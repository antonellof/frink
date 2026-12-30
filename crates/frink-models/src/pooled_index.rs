//! Attention over the best blocks of the history, each scored by one key
//! pooled from its positions: what Qwen4's block-sparse attention and
//! GLM-5.3-Flash's k-pool indexer share (`llama-memory-hybrid-idx.cpp`,
//! the `kpool_*` functions). How a block's key is made is the caller's.
//!
//! A token scores the blocks finished at or before it, keeps the best, and
//! always reads the positions of the block it is in, unless it finishes
//! it: then the block is one more candidate and may be passed over like
//! any other.

use frink_core::kv_store::{KvBuf, KvDtype};

use crate::sparse_index;

/// One layer's index keys.
pub(crate) struct PooledIndex {
    /// A row per position, before pooling. Kept past the block it is in,
    /// as upstream's cache does, so that a sequence can be cut anywhere.
    raw: KvBuf,
    /// A key per finished block.
    blocks: KvBuf,
}

impl PooledIndex {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            raw: KvBuf::new(dtype),
            blocks: KvBuf::new(dtype),
        }
    }

    /// Caches `rows`, `width` wide, of the tokens from `start` on, and the
    /// key `pool` makes of every block of `block` tokens they finish, from
    /// its rows as the cache's type holds them and its first position.
    /// Where a batch ends inside a block changes nothing.
    pub fn push(
        &mut self,
        block: usize,
        rows: &[f32],
        width: usize,
        start: usize,
        pool: impl Fn(&[f32], usize) -> Vec<f32>,
    ) {
        self.raw.extend_from_f32(rows);
        for b in start / block..(start + rows.len() / width) / block {
            let first = b * block;
            let members = self.raw.view();
            let members = members.slice(first * width..(first + block) * width);
            let key = pool(&members.to_f32_vec(), first);
            self.blocks.extend_from_f32(&key);
        }
    }

    /// A key per finished block.
    pub fn keys(&self) -> &KvBuf {
        &self.blocks
    }

    /// Leaves the first `len` positions and the keys of the blocks they
    /// finish.
    pub fn truncate(&mut self, block: usize, width: usize, len: usize) {
        self.raw.truncate(len * width);
        self.blocks.truncate(len / block * width);
    }
}

/// How many of the finished blocks a token keeps. A block of one is a
/// position with a key of its own (`crate::mla_dsa`).
#[derive(Clone, Copy)]
pub(crate) struct Choice {
    /// Positions a block holds.
    pub block: usize,
    pub kept: usize,
}

impl Choice {
    /// Whether a token that sees `seen` positions, itself among them, has
    /// more finished blocks than it keeps.
    pub fn is_cut(self, seen: usize) -> bool {
        seen / self.block > self.kept
    }

    /// The positions that token reads, ascending, by a key a finished
    /// block. `query` gives its query
    /// heads and a weight a head ([`sparse_index::scores`]), and is asked
    /// only when the choice is cut.
    pub fn positions<'a>(
        self,
        keys: &KvBuf,
        seen: usize,
        query: impl FnOnce() -> (&'a [f32], &'a [f32]),
    ) -> Vec<usize> {
        if !self.is_cut(seen) {
            return (0..seen).collect();
        }
        let (q, weights) = query();
        let finished = seen / self.block;
        let scores = sparse_index::scores(q, weights, keys, finished);
        sparse_index::top(&scores, self.kept)
            .into_iter()
            .flat_map(|b| b * self.block..(b + 1) * self.block)
            .chain(finished * self.block..seen)
            .collect()
    }
}

/// The mask cells of `seen` positions of which only `kept` are read.
pub(crate) fn mask(kept: &[usize], seen: usize) -> Vec<f32> {
    let mut mask = vec![f32::NEG_INFINITY; seen];
    kept.iter().for_each(|&p| mask[p] = 0.0);
    mask
}
