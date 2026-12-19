//! Which compressed blocks a token attends to: every visible one, or the
//! `indexer.top_k` the lightning indexer scores highest, on the layer's
//! own scores or an earlier layer's.

use frink_core::ggml_f32::{running_sum, vec_dot};
use frink_core::kv_store::KvBuf;
use frink_core::par;
use frink_core::weight_matrix::WeightMatrix;

use super::compress::Geometry;

/// The compressed history one layer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History {
    pub geometry: Geometry,
    /// The layer that produces and holds the rows: this one, or in
    /// `deepseek41` an earlier one.
    pub rows: usize,
    /// The layer whose indexer picks among them, `None` for every
    /// visible block.
    pub select: Option<usize>,
}

/// `attention.indexer.candidate_*` (`deepseek41.cpp:68-85`): the indexer
/// of `source` also ranks runs of `block` rows by their best score, and
/// every later indexer chooses inside the `top_blocks` best of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
    pub source: usize,
    pub top_blocks: usize,
    pub block: usize,
}

impl Candidates {
    /// The runs a token keeps, from its scores over the visible rows. The
    /// run holding the newest row is always kept (`cand_pin`, 1e30 on
    /// top of its score), however few of its rows there are yet.
    fn runs(&self, scores: &[f32]) -> Vec<usize> {
        let mut best: Vec<f32> = scores
            .chunks(self.block)
            .map(|run| run.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        if let Some(newest) = best.last_mut() {
            *newest += 1e30;
        }
        top_blocks(&best, self.top_blocks)
    }

    /// The rows of `runs` among the `visible` ones, ascending.
    fn rows(&self, runs: &[usize], visible: usize) -> Vec<usize> {
        runs.iter()
            .flat_map(|r| r * self.block..((r + 1) * self.block).min(visible))
            .collect()
    }
}

/// The lightning indexer's query side. Its keys are in the cache of the
/// layer that holds the rows.
pub struct Indexer {
    /// `indexer.attn_q_b`: the shared low-rank query to its heads.
    pub q_b: WeightMatrix,
    /// `indexer.proj`: one weight per head from the hidden state.
    pub proj: WeightMatrix,
}

/// What the layers of one ubatch tell the later ones, per token.
pub struct Selections {
    /// `[layer][token]`: the blocks that layer's indexer chose,
    /// ascending.
    chosen: Vec<Vec<Vec<usize>>>,
    /// `[token]`: the candidate source's runs, once it has run.
    runs: Option<Vec<Vec<usize>>>,
}

impl Selections {
    pub fn new(n_layer: usize) -> Self {
        Self {
            chosen: vec![Vec::new(); n_layer],
            runs: None,
        }
    }

    /// Chooses the blocks of every token on layer `il` from its scores
    /// over the blocks it sees.
    pub fn choose(
        &mut self,
        il: usize,
        scores: &[Vec<f32>],
        top_k: usize,
        candidates: Option<&Candidates>,
    ) {
        let inside = candidates.filter(|c| c.source < il).zip(self.runs.as_ref());
        self.chosen[il] = scores
            .iter()
            .enumerate()
            .map(|(i, s)| match inside {
                None => top_blocks(s, top_k),
                Some((c, runs)) => {
                    let rows = c.rows(&runs[i], s.len());
                    let within: Vec<f32> = rows.iter().map(|&r| s[r]).collect();
                    top_blocks(&within, top_k)
                        .into_iter()
                        .map(|at| rows[at])
                        .collect()
                }
            })
            .collect();
        if let Some(c) = candidates.filter(|c| c.source == il) {
            self.runs = Some(scores.iter().map(|s| c.runs(s)).collect());
        }
    }

    /// The blocks token `i` at `pos` attends to.
    pub fn blocks(&self, history: &History, i: usize, pos: usize) -> Vec<usize> {
        match history.select {
            None => (0..history.geometry.visible(pos)).collect(),
            Some(layer) => self.chosen[layer][i].clone(),
        }
    }

    /// Forgets the first `n` tokens of the ubatch.
    pub fn drop_front(&mut self, n: usize) {
        for tokens in self.chosen.iter_mut().chain(&mut self.runs) {
            tokens.drain(..n.min(tokens.len()));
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

/// `ggml_lightning_indexer` for one token over its visible blocks: per
/// block, the sum over the heads of `max(q . k, 0) * w`.
pub fn scores(q: &[f32], weights: &[f32], rows: &KvBuf, visible: usize) -> Vec<f32> {
    const CHUNK: usize = 64;
    let hd = q.len() / weights.len();
    let mut scores = vec![0f32; visible];
    par::chunks_mut(&mut scores, CHUNK, 1, |c, out| {
        let mut scratch = Vec::new();
        let first = c * CHUNK;
        let range = first * hd..(first + out.len()) * hd;
        let keys = rows.view().read(range, &mut scratch);
        for (s, k) in out.iter_mut().zip(keys.chunks_exact(hd)) {
            *s = q.chunks_exact(hd).zip(weights).fold(0.0, |sum, (q, &w)| {
                running_sum(sum, vec_dot(q, k).max(0.0), w)
            });
        }
    });
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_blocks_come_back_in_block_order_and_a_tie_keeps_the_lower() {
        let s = [0.5, 2.0, 0.0, 0.5, 3.0, 0.5];
        assert_eq!(top_blocks(&s, 3), vec![0, 1, 4]);
        assert_eq!(top_blocks(&s, 4), vec![0, 1, 3, 4]);
        assert_eq!(top_blocks(&s, 9), (0..6).collect::<Vec<_>>());
        assert_eq!(top_blocks(&s, 0), Vec::<usize>::new());
    }

    /// The candidate source chooses freely and ranks its runs; a later
    /// layer's best row outside them is not chosen, and the newest run is
    /// kept although its score is the lowest.
    #[test]
    fn a_later_indexer_chooses_inside_the_sources_runs() {
        let c = Candidates {
            source: 1,
            top_blocks: 2,
            block: 2,
        };
        let mut s = Selections::new(3);
        // Runs: {0,1} best 4, {2,3} best 9, {4,5} best 5, {6} newest.
        let source = vec![vec![1.0, 4.0, 9.0, 2.0, 5.0, 3.0, 0.0]];
        s.choose(1, &source, 3, Some(&c));
        assert_eq!(s.chosen[1], [[1, 2, 4]]);
        assert_eq!(s.runs, Some(vec![vec![1, 3]]));
        let later = vec![vec![8.0, 9.0, 1.0, 3.0, 7.0, 6.0, 2.0]];
        s.choose(2, &later, 2, Some(&c));
        assert_eq!(s.chosen[2], [[3, 6]]);
        // Before the source, nothing is restricted.
        s.choose(0, &later, 2, Some(&c));
        assert_eq!(s.chosen[0], [[0, 1]]);
    }

    /// The sum over the heads is fused on arm64 and rounded twice on x86,
    /// as each reference build runs it. It fused on both, which put a
    /// score up to 3 ulp from libllama's on x86: enough to choose another
    /// block where two scores nearly tie.
    #[test]
    fn a_score_sums_its_heads_as_the_reference_build_does() {
        let (heads, hd, blocks) = (4, 8, 6);
        let wave = |n: usize, step: f32| -> Vec<f32> {
            (0..n).map(|i| (i as f32 * step + 0.3).sin()).collect()
        };
        let (q, w, k) = (
            wave(heads * hd, 0.37),
            wave(heads, 0.21),
            wave(blocks * hd, 0.53),
        );
        let mut rows = KvBuf::new(frink_core::kv_store::KvDtype::F32);
        rows.extend_from_f32(&k);
        let by_hand = |step: fn(f32, f32, f32) -> f32| -> Vec<f32> {
            k.chunks_exact(hd)
                .map(|k| {
                    let heads = q.chunks_exact(hd).zip(&w);
                    heads.fold(0.0, |sum, (q, &w)| step(sum, vec_dot(q, k).max(0.0), w))
                })
                .collect()
        };
        let fused = by_hand(|sum, a, b| a.mul_add(b, sum));
        let rounded = by_hand(|sum, a, b| sum + a * b);
        assert_ne!(fused, rounded, "the scores tell the two apart");
        let want = if cfg!(target_arch = "aarch64") {
            fused
        } else {
            rounded
        };
        assert_eq!(scores(&q, &w, &rows, blocks), want);
    }

    #[test]
    fn dropping_the_front_keeps_each_tokens_own_blocks() {
        let mut s = Selections::new(1);
        let c = Candidates {
            source: 0,
            top_blocks: 1,
            block: 1,
        };
        s.choose(0, &[vec![1.0], vec![1.0, 2.0]], 1, Some(&c));
        s.drop_front(1);
        assert_eq!(s.chosen[0], [[1]]);
        assert_eq!(s.runs, Some(vec![vec![1]]));
    }
}
