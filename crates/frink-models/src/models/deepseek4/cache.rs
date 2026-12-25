//! What one layer remembers of a sequence: the raw rows inside its
//! window, and the compressed blocks it produces.

use frink_core::attention::ggml_fa::tiled::GGML_FA_TILE_KV;
use frink_core::kv_store::{KvBuf, KvDtype};

use super::attend::{Attention, IndexKeys};
use super::compress::CompressorState;

/// The widest lane step of ggml's f32 sums: four AVX registers of eight
/// (NEON's four of four divides it).
const LANES: usize = 32;
// A block cell keeps its lane whether the cells before it fill a step or
// a tile.
const _: () = assert!(GGML_FA_TILE_KV.is_multiple_of(LANES));
/// The widest register of them: AVX2's eight.
const REGISTER: usize = 8;

/// The raw rows still inside the window of the next token, with their
/// positions: they ascend, and a layer that skipped the front of a batch
/// (`deepseek41`'s last ones) has a gap there.
pub struct RawRows {
    pub rows: KvBuf,
    pub at: Vec<usize>,
}

/// One layer's attention history.
pub struct LayerCache {
    pub raw: RawRows,
    /// The blocks this layer produces, if it does.
    pub compressed: Option<KvBuf>,
    /// The half-filled block behind `compressed`.
    pub state: Option<CompressorState>,
    /// The indexer's key of each block.
    pub index: Option<KvBuf>,
    /// The half-filled block behind `index`, where the indexer has a
    /// compressor of its own.
    pub index_state: Option<CompressorState>,
}

impl LayerCache {
    pub fn new(attn: &Attention, dtype: KvDtype) -> Self {
        let rows = || KvBuf::new(dtype);
        Self {
            raw: RawRows {
                rows: rows(),
                at: Vec::new(),
            },
            compressed: attn.compressor.as_ref().map(|_| rows()),
            state: attn.compressor.as_ref().map(CompressorState::new),
            index: attn.index_keys.as_ref().map(|_| rows()),
            index_state: match &attn.index_keys {
                Some(IndexKeys::Compressed(c)) => Some(CompressorState::new(c)),
                Some(IndexKeys::Projected { .. }) | None => None,
            },
        }
    }
}

impl RawRows {
    pub fn push(&mut self, pos: usize, row: &[f32]) {
        self.rows.extend_from_f32(row);
        self.at.push(pos);
    }

    /// The keys of the token at `pos`: the raw window, then the `chosen`
    /// rows of `blocks` in block order, and which rows hold one.
    ///
    /// libllama attends over whole caches, masked: raw cells, then block
    /// cells. Its flash kernel walks the cells and skips the masked ones,
    /// so the keys alone, in order, are its answer, and the gaps an f32
    /// store leaves change nothing. Off flash (always f32 here) it sums
    /// in SIMD lanes, and its softmax one register's
    /// worth of cells at a time, so a key must stay in its cell's lane
    /// and share a register only with its cell's neighbours: it takes the
    /// first free row equal to its cell modulo [`LANES`] where both hold,
    /// and the rows between hold nothing.
    pub fn keys(
        &self,
        hd: usize,
        n_swa: usize,
        pos: usize,
        blocks: Option<&KvBuf>,
        chosen: &[usize],
    ) -> (KvBuf, Vec<bool>) {
        let dtype = self.rows.dtype();
        let n_keys = n_swa.min(pos + 1) + chosen.len();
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
        for (cell, rows, row) in self.cells(n_swa, pos, blocks, chosen) {
            put(cell, rows, row);
        }
        (keys, held)
    }

    /// The same keys as flash attention reads them (f16 values, as f32)
    /// with each one's cell, packed: what ggml's tiled kernel takes.
    pub fn keys_in_cells(
        &self,
        hd: usize,
        n_swa: usize,
        pos: usize,
        blocks: Option<&KvBuf>,
        chosen: &[usize],
    ) -> (Vec<f32>, Vec<usize>) {
        let (mut keys, mut cells) = (Vec::new(), Vec::new());
        for (cell, rows, row) in self.cells(n_swa, pos, blocks, chosen) {
            let key = rows.view().slice(row * hd..(row + 1) * hd);
            keys.extend_from_slice(&key.to_f32_cow_read_as(KvDtype::F16));
            cells.push(cell);
        }
        (keys, cells)
    }

    /// Where the token at `pos` finds its keys: cell, store and row. A raw
    /// row's cell is its position; the block cells follow every raw one,
    /// from a whole lane step and a whole tile.
    fn cells<'a>(
        &'a self,
        n_swa: usize,
        pos: usize,
        blocks: Option<&'a KvBuf>,
        chosen: &'a [usize],
    ) -> impl Iterator<Item = (usize, &'a KvBuf, usize)> {
        let oldest = (pos + 1).saturating_sub(n_swa);
        let raw = self.at.iter().enumerate();
        let raw = raw.filter(move |(_, p)| (oldest..=pos).contains(p));
        let first = (pos + 1).next_multiple_of(GGML_FA_TILE_KV);
        let blocks = blocks.into_iter();
        let blocks = blocks.flat_map(move |rows| chosen.iter().map(move |&b| (first + b, rows, b)));
        raw.map(|(row, &p)| (p, &self.rows, row)).chain(blocks)
    }

    /// Drops the raw rows the token at `next_pos` cannot see.
    pub fn slide(&mut self, hd: usize, n_swa: usize, next_pos: usize) {
        let oldest = (next_pos + 1).saturating_sub(n_swa);
        let gone = self.at.partition_point(|&p| p < oldest);
        self.rows.drain_front(gone * hd);
        self.at.drain(..gone);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept((keys, held): (KvBuf, Vec<bool>)) -> Vec<(usize, f32)> {
        let keys = keys.to_f32_vec();
        (0..held.len())
            .filter(|&i| held[i])
            .map(|i| (i, keys[i]))
            .collect()
    }

    fn values(keys: (KvBuf, Vec<bool>)) -> Vec<f32> {
        kept(keys).into_iter().map(|k| k.1).collect()
    }

    /// The window holds `n_swa` rows, the token's own included
    /// (`p1 - p0 >= n_swa` is masked), and sliding never drops one a
    /// later token still sees.
    #[test]
    fn the_raw_window_is_n_swa_rows_with_the_token_itself() {
        let mut raw = RawRows {
            rows: KvBuf::new(KvDtype::F32),
            at: Vec::new(),
        };
        for pos in 0..9 {
            raw.push(pos, &[pos as f32]);
            let want: Vec<f32> = (pos.max(3) - 3..=pos).map(|p| p as f32).collect();
            assert_eq!(values(raw.keys(1, 4, pos, None, &[])), want);
            raw.slide(1, 4, pos + 1);
            assert!(raw.rows.len() <= 3);
        }
    }

    /// A layer that ran only the end of a batch has no rows for its
    /// front: the window is what there is, by position and not by count.
    #[test]
    fn a_window_over_skipped_tokens_holds_only_the_rows_that_ran() {
        let mut raw = RawRows {
            rows: KvBuf::new(KvDtype::F16),
            at: Vec::new(),
        };
        for pos in [0, 1, 2, 9, 10] {
            raw.push(pos, &[pos as f32]);
        }
        assert_eq!(values(raw.keys(1, 4, 10, None, &[])), [9.0, 10.0]);
        assert_eq!(values(raw.keys(1, 9, 10, None, &[])), [2.0, 9.0, 10.0]);
        raw.slide(1, 4, 11);
        assert_eq!(raw.at, [9, 10]);
        assert_eq!(raw.rows.to_f32_vec(), [9.0, 10.0]);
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
            let raw = RawRows {
                rows: rows(3, 100.0),
                at: vec![40, 41, 42],
            };
            let at = kept(raw.keys(1, 3, 42, Some(&rows(50, 0.0)), &[2, 5, 37]));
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
}
