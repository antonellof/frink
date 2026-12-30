//! What a sequence's history weighs, from the header alone, so that a run
//! can be planned before its weights are read.

use frink_gguf::ShardedGguf;

use super::compress::Geometry;
use super::graph::N_UBATCH;
use super::load::read_hparams;
use super::DEEPSEEK4_ARCH;

/// The rows a store of f16 blocks starts with (`frink_metal::deepseek4`).
const FIRST_BLOCKS: usize = 64;

/// The rows a sliding window that keeps `keep` grows to: those and a
/// ubatch's, in a power of two (`frink_metal`'s `Window`).
fn window_rows(keep: usize) -> usize {
    let first = (2 * keep).next_power_of_two().max(64);
    first.max((keep + N_UBATCH).next_power_of_two())
}

/// A compressor of heads `width` wide: two windows of f32 rows, and an f16
/// row a block.
fn compressed(g: &Geometry, width: usize, positions: usize) -> usize {
    let half = 1 + usize::from(g.overlap);
    let window = window_rows(g.ratio * half - 1) * width * half * 4;
    let blocks = (positions / g.ratio).next_power_of_two().max(FIRST_BLOCKS);
    2 * window + blocks * width * 2
}

/// The most a sequence of `positions` tokens holds on Metal, whose stores
/// grow by doubling. The host's hold no more with an f16 cache. `None` for
/// another architecture, `deepseek41` among them, or a header that does not
/// load.
pub(crate) fn history_bytes(file: &ShardedGguf, positions: usize) -> Option<u64> {
    if file.metadata_str("general.architecture") != Some(DEEPSEEK4_ARCH) {
        return None;
    }
    let hp = read_hparams(file, DEEPSEEK4_ARCH).ok()?.hp;
    let raw = window_rows(hp.n_swa - 1) * hp.head_dim * 2;
    let layer = |history: &Option<super::select::History>| {
        let Some(h) = history else { return raw };
        let rows = compressed(&h.geometry, hp.head_dim, positions);
        let index = h
            .select
            .map_or(0, |_| compressed(&h.geometry, hp.index_head_dim, positions));
        raw + rows + index
    };
    Some(hp.history.iter().map(layer).sum::<usize>() as u64)
}
