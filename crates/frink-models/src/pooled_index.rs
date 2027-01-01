//! Attention over the best blocks of the history, each scored by one key
//! pooled from its positions: what Qwen4's block-sparse attention and
//! GLM-5.3-Flash's k-pool indexer share (`llama-memory-hybrid-idx.cpp`,
//! the `kpool_*` functions). How a block's key is made is the caller's.
//!
//! A token scores blocks that are finished, keeps the best, and always reads
//! the positions after them. Whether the block it finishes itself is one of
//! those it scores, or is read whatever it scores, is [`Own`].

use frink_core::kv_store::{KvBuf, KvDtype};

use crate::sparse_index;
use frink_moe::RankedOn;
use frink_quant::tie_order::Columns;

/// One layer's index keys.
pub(crate) struct PooledIndex {
    /// A row per position, before pooling. Kept past the block it is in,
    /// as upstream's cache does, so that a sequence can be cut anywhere.
    raw: KvBuf,
    /// A key per finished block.
    blocks: KvBuf,
}

impl PooledIndex {
    /// `rows` is the cache's type. `blocks` is the same where upstream
    /// caches the pooled keys too, and f32 where its graph makes them anew.
    pub fn new(rows: KvDtype, blocks: KvDtype) -> Self {
        Self {
            raw: KvBuf::new(rows),
            blocks: KvBuf::new(blocks),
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

/// What a token does with the block that it finishes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Own {
    /// One more candidate, which may be passed over like any other.
    Scored,
    /// Read like a block that is not finished, and not scored
    /// (`set_input_kpool`, `llama-kv-cache.cpp:2258-2267`).
    Read,
}

/// How many of the finished blocks a token keeps. A block of one is a
/// position with a key of its own (`crate::mla_dsa`).
#[derive(Clone, Copy)]
pub(crate) struct Choice {
    /// Positions a block holds.
    pub block: usize,
    pub kept: usize,
    pub own: Own,
    /// What ggml ranks for it.
    pub columns: Columns,
}

impl Choice {
    /// The blocks scored by a token that sees `seen` positions, itself
    /// among them.
    fn scored(self, seen: usize) -> usize {
        match self.own {
            Own::Scored => seen / self.block,
            Own::Read => (seen - 1) / self.block,
        }
    }

    /// Whether that token scores more blocks than it keeps.
    pub fn is_cut(self, seen: usize) -> bool {
        self.scored(seen) > self.kept
    }

    /// The positions that token reads, ascending, by a key a finished
    /// block, in a batch that ends at `held` positions. `query` gives its query
    /// heads and a weight a head ([`sparse_index::scores`]), and is asked
    /// only when the choice is cut.
    pub fn positions<'a>(
        self,
        keys: &KvBuf,
        seen: usize,
        held: usize,
        query: impl FnOnce() -> (&'a [f32], &'a [f32]),
    ) -> Vec<usize> {
        if !self.is_cut(seen) {
            return (0..seen).collect();
        }
        let (q, weights) = query();
        let scored = self.scored(seen);
        let scores = sparse_index::scores(q, weights, keys, scored);
        let columns = self.columns.count(held, self.block);
        sparse_index::top(&scores, self.kept, columns, RankedOn::this_run())
            .into_iter()
            .flat_map(|b| b * self.block..(b + 1) * self.block)
            .chain(scored * self.block..seen)
            .collect()
    }
}

/// The mask cells of `seen` positions of which only `kept` are read.
pub(crate) fn mask(kept: &[usize], seen: usize) -> Vec<f32> {
    let mut mask = vec![f32::NEG_INFINITY; seen];
    kept.iter().for_each(|&p| mask[p] = 0.0);
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blocks of two, one kept, a key of one channel each. The last block
    /// scores worst: a token that finishes it passes over it where it is
    /// scored, and reads it and the best of the others where it is not.
    #[test]
    fn the_block_a_token_finishes_is_scored_or_read() {
        let mut keys = KvBuf::new(KvDtype::F32);
        keys.extend_from_f32(&[1.0, 3.0, 0.5]);
        let read = |own, seen| {
            let (block, kept) = (2, 1);
            let columns = Columns::Pools;
            Choice {
                block,
                kept,
                own,
                columns,
            }
            .positions(&keys, seen, seen, || (&[1.0], &[1.0]))
        };
        assert_eq!(read(Own::Scored, 6), [2, 3]);
        assert_eq!(read(Own::Read, 6), [2, 3, 4, 5]);
        // Inside a block both read it so far.
        assert_eq!(read(Own::Scored, 5), [2, 3, 4]);
        assert_eq!(read(Own::Read, 5), [2, 3, 4]);
        // Two finished: a choice for one, everything for the other.
        assert_eq!(read(Own::Scored, 4), [2, 3]);
        assert_eq!(read(Own::Read, 4), [0, 1, 2, 3]);
    }
}
