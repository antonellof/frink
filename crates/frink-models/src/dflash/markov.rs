//! DSpark's heads over a DFlash block (`build_dspark_markov_head`,
//! `dspark.cpp:259-498`, and the read-out in
//! `common_speculative_impl_draft_dspark::draft`): a Markov head that
//! biases each position's logits by the token drafted before it, and an
//! optional confidence head that ends a draft early.

use crate::sampling::usable_row::UnusableRow;
use frink_core::weight_matrix::WeightMatrix;

use super::forward::BlockOutput;
use crate::draft_shape::TokenMap;
use crate::sampling::argmax;

/// The low-rank bigram bias `w2 * w1[previous] + b`.
pub(super) struct MarkovHead {
    /// One row of the head's rank per token.
    pub(super) w1: WeightMatrix,
    /// `{rank, drafted vocabulary}`.
    pub(super) w2: WeightMatrix,
    pub(super) bias: Option<Vec<f32>>,
    pub(super) confidence: Option<ConfidenceHead>,
}

/// `sigmoid(w * [hidden; w1[previous]] + b)`: how likely the target is to
/// keep the token drafted at this position.
pub(super) struct ConfidenceHead {
    pub(super) w: WeightMatrix,
    pub(super) b: Option<f32>,
}

impl ConfidenceHead {
    fn at(&self, hidden: &[f32], previous: &[f32]) -> f32 {
        let x = self.w.apply(&[hidden, previous].concat())[0] + self.b.unwrap_or(0.0);
        1.0 / (1.0 + (-x).exp())
    }
}

impl MarkovHead {
    /// The greedy chain over the rows of `out` from `first` on: each
    /// position is biased by the token chosen at the one before it (the
    /// anchor, at `first`), and the chain ends where the confidence is
    /// below `p_min`.
    ///
    /// Returns each drafted token with the biased logit it was chosen on.
    pub(super) fn walk(
        &self,
        out: &BlockOutput,
        first: usize,
        (anchor, anchor_pos): (usize, usize),
        d2t: Option<&TokenMap>,
        p_min: f32,
    ) -> Result<Vec<(usize, f32)>, UnusableRow> {
        let mut drafted = Vec::with_capacity(out.logits.len());
        let mut token = anchor;
        for (logits, hidden) in out.logits.iter().zip(&out.hidden).skip(first) {
            let previous = self.w1.dequant_row(token);
            if let Some(confidence) = self.confidence.as_ref().filter(|_| p_min > 0.0) {
                if confidence.at(hidden, &previous) < p_min {
                    break;
                }
            }
            let mut bias = self.w2.apply(&previous);
            if let Some(b) = &self.bias {
                bias.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
            if let Some(d2t) = d2t {
                bias = d2t.scatter(&bias, logits.len(), 0.0);
            }
            let scores: Vec<f32> = logits.iter().zip(&bias).map(|(l, b)| l + b).collect();
            UnusableRow::check(&scores, anchor_pos + drafted.len(), true)?;
            token = argmax(&scores);
            drafted.push((token, scores[token]));
        }
        Ok(drafted)
    }
}
