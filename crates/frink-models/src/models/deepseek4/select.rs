//! Which compressed blocks a token attends to: every visible one, or the
//! `indexer.top_k` the lightning indexer scores highest, on the layer's
//! own scores or an earlier layer's.

use frink_core::weight_matrix::WeightMatrix;

use super::compress::Geometry;
use crate::sparse_index::top;
use frink_moe::RankedOn;
use frink_quant::tie_order::Columns;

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
    /// top of its score), however few of its rows there are yet. `held` are
    /// the rows the ubatch's last token sees.
    fn runs(&self, scores: &[f32], held: usize, on: RankedOn) -> Vec<usize> {
        let mut best: Vec<f32> = scores
            .chunks(self.block)
            .map(|run| run.iter().copied().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        if let Some(newest) = best.last_mut() {
            *newest += 1e30;
        }
        let columns = Columns::Runs.count(held, self.block);
        top(&best, self.top_blocks, columns, on)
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
        let on = RankedOn::this_run();
        let held = scores.iter().map(Vec::len).max().unwrap_or(0);
        let rows_ranked = Columns::Cells.count(held, 1);
        let inside = candidates.filter(|c| c.source < il).zip(self.runs.as_ref());
        self.chosen[il] = scores
            .iter()
            .enumerate()
            .map(|(i, s)| match inside {
                None => top(s, top_k, rows_ranked, on),
                Some((c, runs)) => {
                    let rows = c.rows(&runs[i], s.len());
                    let within: Vec<f32> = rows.iter().map(|&r| s[r]).collect();
                    top(&within, top_k, rows_ranked, on)
                        .into_iter()
                        .map(|at| rows[at])
                        .collect()
                }
            })
            .collect();
        if let Some(c) = candidates.filter(|c| c.source == il) {
            self.runs = Some(scores.iter().map(|s| c.runs(s, held, on)).collect());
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

#[cfg(test)]
mod tests {
    use super::*;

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
