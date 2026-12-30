//! Block compression of the attention history: every `ratio` tokens
//! become one K row (`build_hca_compressed_kv_from_state`,
//! `build_overlap_compressed_kv_from_state`, `deepseek4.cpp:472-590`),
//! and the state that carries a half-filled block from one batch to the
//! next (`llama_dsv4_comp_state`, `llama-kv-cache-dsv4.cpp`).
//!
//! Upstream's cache also keeps rollback planes, dummy writes and padded
//! cells; those decide where a row is stored, not what it holds.
//!
//! The geometry is data ([`Geometry`]), not two code paths: HCA is
//! `{128, plain}`, CSA and its indexer `{4, overlapped}`, and
//! `deepseek41`'s two `{1, plain}` and `{2, plain}`.

use std::sync::Arc;

use frink_core::ggml_f32;
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

/// How a compressor groups tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Tokens per block.
    pub ratio: usize,
    /// Whether a block also pools the block before it. An overlapped
    /// compressor projects to twice the head: a token's FIRST half is
    /// what it gives the next block, its SECOND half what it gives its
    /// own.
    pub overlap: bool,
}

impl Geometry {
    /// `ratio` tokens to a block, each block alone.
    pub fn plain(ratio: usize) -> Self {
        Self {
            ratio,
            overlap: false,
        }
    }

    /// `deepseek4`'s geometry for a layer's `attention.compress_ratios`
    /// entry: `None` for an uncompressed layer, `Err` for a ratio
    /// upstream throws on (`:143-145`).
    pub fn of_ratio(ratio: u64) -> Result<Option<Self>, u64> {
        match ratio {
            0 => Ok(None),
            4 => Ok(Some(Self {
                ratio: 4,
                overlap: true,
            })),
            128 => Ok(Some(Self::plain(128))),
            other => Err(other),
        }
    }

    /// The compressor projections' width over the head's.
    pub fn width_factor(self) -> usize {
        if self.overlap {
            2
        } else {
            1
        }
    }

    /// The complete blocks a token at `pos` attends to: its own counts
    /// when it is the block's last token.
    pub fn visible(self, pos: usize) -> usize {
        (pos + 1) / self.ratio
    }
}

/// One `*_compressor_{kv,gate,ape,norm}` group.
pub struct Compressor {
    pub geometry: Geometry,
    /// The width of a compressed row: the attention head's, or the
    /// indexer head's.
    pub head_dim: usize,
    pub kv: WeightMatrix,
    /// `None` scores every token 0: `deepseek41` has no gate where a
    /// block is one token.
    pub gate: Option<WeightMatrix>,
    /// `[ratio, width]`: added to the gate by the token's place in its
    /// block. `deepseek41` has none.
    pub ape: Option<Arc<[f32]>>,
    /// `[head_dim]`.
    pub norm: Arc<[f32]>,
}

impl Compressor {
    /// Width of one projected row.
    pub fn width(&self) -> usize {
        self.geometry.width_factor() * self.head_dim
    }

    /// Feeds the projected rows of the tokens at `start_pos..` and
    /// returns the blocks they complete, pooled and normed, each with
    /// its first token's position. `score` is the gate projection
    /// before `ape`.
    ///
    /// Row by row, so where a batch ends inside a block changes nothing.
    pub fn push(
        &self,
        state: &mut CompressorState,
        start_pos: usize,
        kv: &[f32],
        score: &[f32],
        rms_eps: f32,
    ) -> Vec<(usize, Vec<f32>)> {
        let (w, ratio) = (self.width(), self.geometry.ratio);
        let mut done = Vec::new();
        for (i, (kv, score)) in kv.chunks_exact(w).zip(score.chunks_exact(w)).enumerate() {
            let pos = start_pos + i;
            let slot = pos % ratio;
            assert_eq!(slot, state.filled, "a compressor is fed in order");
            state.kv.extend_from_slice(kv);
            match &self.ape {
                Some(ape) => {
                    let ape = &ape[slot * w..(slot + 1) * w];
                    let score = score.iter().zip(ape).map(|(s, a)| s + a);
                    state.score.extend(score);
                }
                None => state.score.extend_from_slice(score),
            }
            state.filled += 1;
            if state.filled == ratio {
                let pooled = self.pool(state);
                done.push((pos + 1 - ratio, rms_norm(&pooled, &self.norm, rms_eps)));
                state.next_block(self.geometry.overlap.then_some(ratio * w));
            }
        }
        done
    }

    /// The channel-wise softmax-gated sum of one block's rows.
    fn pool(&self, state: &CompressorState) -> Vec<f32> {
        let (hd, w, ratio) = (self.head_dim, self.width(), self.geometry.ratio);
        // Row starts: the previous block's first halves, then this one's
        // second halves; or this block's rows alone.
        let starts: Vec<usize> = if self.geometry.overlap {
            (0..ratio)
                .map(|r| r * w)
                .chain((ratio..2 * ratio).map(|r| r * w + hd))
                .collect()
        } else {
            (0..ratio).map(|r| r * w).collect()
        };
        gated_sum(&state.kv, &state.score, &starts, hd)
    }
}

/// Channel by channel, the sum of the `width` values of `rows` at each of
/// `starts`, weighted by the softmax of the same places in `scores`.
pub(in crate::models) fn gated_sum(
    rows: &[f32],
    scores: &[f32],
    starts: &[usize],
    width: usize,
) -> Vec<f32> {
    let mut weights = vec![0f32; starts.len()];
    (0..width)
        .map(|d| {
            for (g, &s) in weights.iter_mut().zip(starts) {
                *g = scores[s + d];
            }
            ggml_f32::soft_max(&mut weights, 1.0);
            for (g, &s) in weights.iter_mut().zip(starts) {
                *g *= rows[s + d];
            }
            ggml_f32::vec_sum(&weights)
        })
        .collect()
}

/// The rows of the block being filled, behind the whole block before it
/// when the geometry overlaps. F32 whatever the cache type, as upstream
/// keeps it.
#[derive(Clone, Debug)]
pub struct CompressorState {
    kv: Vec<f32>,
    score: Vec<f32>,
    /// Tokens in the current block.
    filled: usize,
}

impl CompressorState {
    /// Before the first token. Block 0's missing predecessor is zero
    /// rows that the softmax gives no weight (`dsv4_append_zero_row`).
    pub fn new(c: &Compressor) -> Self {
        let before = if c.geometry.overlap {
            c.geometry.ratio * c.width()
        } else {
            0
        };
        Self::holding(before)
    }

    fn holding(before: usize) -> Self {
        Self {
            kv: vec![0.0; before],
            score: vec![f32::NEG_INFINITY; before],
            filled: 0,
        }
    }

    /// Drops what the next block does not read: everything, or all but
    /// the last `keep` values.
    fn next_block(&mut self, keep: Option<usize>) {
        let cut = self.kv.len() - keep.unwrap_or(0);
        self.kv.drain(..cut);
        self.score.drain(..cut);
        self.filled = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::tensor::Tensor;

    const HD: usize = 2;

    fn compressor(geometry: Geometry) -> Compressor {
        let w = geometry.width_factor() * HD;
        Compressor {
            geometry,
            head_dim: HD,
            kv: WeightMatrix::F32(Tensor::zeros(vec![w, 1])),
            gate: None,
            ape: geometry.overlap.then(|| {
                (0..geometry.ratio * w)
                    .map(|i| (i as f32 * 1.3).sin())
                    .collect()
            }),
            norm: vec![1.0; HD].into(),
        }
    }

    fn rows(n: usize, w: usize, seed: f32) -> Vec<f32> {
        (0..n * w).map(|i| (i as f32 * seed).sin() * 2.0).collect()
    }

    fn run(c: &Compressor, n: usize, batches: &[usize]) -> Vec<(usize, Vec<f32>)> {
        let w = c.width();
        let (kv, score) = (rows(n, w, 0.7), rows(n, w, 1.9));
        let mut state = CompressorState::new(c);
        let (mut at, mut out) = (0, Vec::new());
        for &b in batches {
            let r = at * w..(at + b) * w;
            out.extend(c.push(&mut state, at, &kv[r.clone()], &score[r], 1e-6));
            at += b;
        }
        assert_eq!(at, n);
        out
    }

    /// Where the batches end, inside a block or on its edge, changes
    /// neither the rows nor their positions.
    #[test]
    fn batch_boundaries_do_not_move_a_block() {
        let csa = Geometry::of_ratio(4).expect("served").expect("compressed");
        for geometry in [csa, Geometry::plain(128), Geometry::plain(2)] {
            let c = compressor(geometry);
            // Two blocks and the start of a third.
            let (ratio, more) = (c.geometry.ratio, 3.min(c.geometry.ratio - 1));
            let n = 2 * ratio + more;
            let whole = run(&c, n, &[n]);
            assert_eq!(whole.len(), 2);
            assert_eq!((whole[0].0, whole[1].0), (0, ratio));
            assert_eq!(whole, run(&c, n, &vec![1; n]));
            assert_eq!(whole, run(&c, n, &[more, ratio, ratio]));
        }
    }

    /// Block 1 pools the first halves of block 0's rows and the second
    /// halves of its own; block 0 has no predecessor.
    #[test]
    fn an_overlapped_block_takes_first_halves_from_its_predecessor() {
        let c = compressor(Geometry::of_ratio(4).expect("served").expect("compressed"));
        let w = c.width();
        let base = run(&c, 8, &[8]);
        let changed = |row: usize, half: usize| {
            let (mut kv, score) = (rows(8, w, 0.7), rows(8, w, 1.9));
            kv[row * w + half * HD] += 5.0;
            let mut state = CompressorState::new(&c);
            let got = c.push(&mut state, 0, &kv, &score, 1e-6);
            (got[0] != base[0], got[1] != base[1])
        };
        assert_eq!(changed(1, 0), (false, true), "first half of a block-0 row");
        assert_eq!(changed(1, 1), (true, false), "second half of a block-0 row");
        assert_eq!(
            changed(5, 0),
            (false, false),
            "first half waits for block 2"
        );
        assert_eq!(changed(5, 1), (false, true), "second half of a block-1 row");
    }

    /// `deepseek41`'s ratio 1: a block is its token's row, normed.
    #[test]
    fn a_block_of_one_token_is_that_token() {
        let c = compressor(Geometry::plain(1));
        let kv = rows(3, HD, 0.7);
        let mut state = CompressorState::new(&c);
        let got = c.push(&mut state, 5, &kv, &[0.0; 3 * HD], 1e-6);
        for (i, (pos, row)) in got.iter().enumerate() {
            assert_eq!(*pos, 5 + i);
            assert_eq!(*row, rms_norm(&kv[i * HD..(i + 1) * HD], &c.norm, 1e-6));
        }
        assert_eq!((got.len(), c.geometry.visible(5)), (3, 6));
    }

    #[test]
    fn only_upstreams_ratios_have_a_geometry() {
        assert_eq!(Geometry::of_ratio(0), Ok(None));
        assert_eq!(Geometry::of_ratio(8), Err(8));
        let csa = Geometry::of_ratio(4).expect("served").expect("compressed");
        assert_eq!((csa.visible(2), csa.visible(3), csa.visible(7)), (0, 1, 2));
    }
}
