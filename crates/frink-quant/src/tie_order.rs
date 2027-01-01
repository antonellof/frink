//! The order of a router's top-k, equal scores included.
//!
//! Which of two equal scores is taken decides which expert runs, and ggml
//! answers it three ways (#1193, at the pin in `tools/llama_cpp_pin`):
//!
//! - ggml-cpu's argsort is a `std::sort` that compares the scores alone
//!   (`ggml_compute_forward_argsort_f32`), so the C++ library decides, and
//!   two libraries differ. Frink keeps the lowest index there, a rule of
//!   its own (ADR 0009).
//! - ggml-metal's fused router (`kernel_topk_moe_f32`) takes the lowest
//!   index.
//! - Its argsort (`kernel_argsort_f32_i32`), which ranks for a router it
//!   does not fuse, is a bitonic sort, and that leaves equal scores in an
//!   order of its own: [`TieOrder::MetalSort`].
//!
//! `ggml_top_k`, which chooses the blocks or positions an indexer reads, has
//! two kernels there, by how many [`Columns`] it ranks: that argsort up to
//! 128, the lowest index above (#1220).
//!
//! This is the one place that says what each of them is. The host ranks
//! with [`TieOrder::top_k`], and `frink_metal`'s routers take the same
//! value and are tested against it.

use std::cmp::Ordering;

/// The higher score first, for every ranking of scores on the host.
///
/// A NaN of either sign is ahead of them all. It means the model's numbers
/// have left their range, and a generation ends by name once its logits
/// show that (#1205), so the NaN has to reach them: refusing to compare it
/// was a panic, which ends a whole batch, and ranking it last would leave
/// its expert out and answer as if nothing had happened.
pub fn descending(a: f32, b: f32) -> Ordering {
    match b.partial_cmp(&a) {
        Some(order) => order,
        None => b.is_nan().cmp(&a.is_nan()),
    }
}

/// Which of a router's equal scores comes first. It has no default, so
/// whoever ranks names the one it means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TieOrder {
    /// The one with the lowest index.
    LowestIndex,
    /// What `kernel_argsort_f32_i32` leaves first. `threads` is the most a
    /// threadgroup of the GPU has, which bounds the blocks a row is sorted
    /// by (`ggml_metal_op_argsort`).
    MetalSort { threads: usize },
}

impl TieOrder {
    /// The `k` best of `scores`, best first.
    pub fn top_k(self, scores: &[f32], k: usize) -> Vec<usize> {
        let k = k.min(scores.len());
        match self {
            Self::LowestIndex => {
                let mut ids: Vec<usize> = (0..scores.len()).collect();
                ids.sort_unstable_by(|&a, &b| descending(scores[a], scores[b]).then(a.cmp(&b)));
                ids.truncate(k);
                ids
            }
            Self::MetalSort { threads } => {
                metal_top_k(scores, k, sort_block(scores.len(), threads))
            }
        }
    }
}

/// What `ggml_top_k` ranks for an indexer. Its columns are not the scores a
/// token has: those of blocks it does not see are masked, and count for
/// which kernel runs. In the sort they move nothing, since they come last
/// and a stage that finds the others in order swaps none of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Columns {
    /// A key a cell of a cache, or a compressed row: the cells in use,
    /// padded to 256 (`get_n_kv`, and `plan.n_kv` of `llama-kv-cache-dsv4`).
    Cells,
    /// The finished blocks of the sequence, one more, padded to 64
    /// (`kpool_pad`, `llama-memory-hybrid-idx.cpp`).
    Pools,
    /// A block for every one that [`Self::Cells`] has room for, and one for
    /// each sequence of the context (`hy-v4-flash.cpp`'s `n_pool`), which
    /// is one here. More of them matter only where they take the count
    /// past 128.
    CellPools,
    /// Runs of [`Self::Cells`], the last one cut short (`n_blk`,
    /// `deepseek41.cpp`).
    Runs,
}

impl Columns {
    /// How many there are once a batch has brought the cache to `held`
    /// cells, `block` of them a block.
    pub fn count(self, held: usize, block: usize) -> usize {
        let cells = held.max(1).next_multiple_of(256);
        match self {
            Self::Cells => cells,
            Self::Pools => (held / block + 1).next_multiple_of(64),
            Self::CellPools => cells / block + 1,
            Self::Runs => cells.div_ceil(block),
        }
    }
}

impl TieOrder {
    /// `ggml_top_k`'s over `columns` scores on a GPU whose threadgroups
    /// have up to `threads` (`ggml_metal_op_top_k_use_radix`).
    pub fn of_metal_top_k(columns: usize, threads: usize) -> Self {
        match columns {
            0..=128 => Self::MetalSort { threads },
            _ => Self::LowestIndex,
        }
    }
}

/// The elements `ggml_metal_op_argsort` sorts at once of a row of `n`: the
/// power of two that holds it, or the largest the threadgroup has.
pub fn sort_block(n: usize, threads: usize) -> usize {
    let mut block = 1;
    while block < n && 2 * block <= threads {
        block *= 2;
    }
    block
}

/// The blocks sorted one by one, then merged. `kernel_argsort_merge_f32_i32`
/// merges neighbours and takes the left of two equals, so however many
/// passes it makes, of equal heads the earliest block's comes first.
fn metal_top_k(scores: &[f32], k: usize, block: usize) -> Vec<usize> {
    let blocks: Vec<Vec<usize>> = (0..scores.len())
        .step_by(block)
        .map(|first| sorted_block(scores, first, block))
        .collect();
    let mut heads = vec![0; blocks.len()];
    (0..k)
        .map(|_| {
            let best = (0..blocks.len())
                .filter(|&b| heads[b] < blocks[b].len())
                .min_by(|&a, &b| {
                    descending(scores[blocks[a][heads[a]]], scores[blocks[b][heads[b]]])
                })
                .expect("k is at most the scores there are");
            heads[best] += 1;
            blocks[best][heads[best] - 1]
        })
        .collect()
}

/// `kernel_argsort_f32_i32` over the `block` indices from `first`, those
/// past the row behind every score and left out at the end.
fn sorted_block(scores: &[f32], first: usize, block: usize) -> Vec<usize> {
    let n = scores.len();
    let mut ids: Vec<usize> = (first..first + block).collect();
    // Whether `b` must come before `a`.
    let after = |a: usize, b: usize| {
        a >= n || (b < n && descending(scores[a], scores[b]) == Ordering::Greater)
    };
    let mut k = 2;
    while k <= block {
        let mut j = k / 2;
        while j > 0 {
            for low in (0..block).filter(|low| low & j == 0) {
                let high = low | j;
                let swap = if low & k == 0 {
                    after(ids[low], ids[high])
                } else {
                    after(ids[high], ids[low])
                };
                if swap {
                    ids.swap(low, high);
                }
            }
            j /= 2;
        }
        k *= 2;
    }
    ids.retain(|&id| id < n);
    ids
}

#[cfg(test)]
mod tests;
