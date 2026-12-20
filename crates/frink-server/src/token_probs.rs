//! What a decode loop keeps of the distribution a token was drawn from.
//!
//! A distribution is one `f32` per vocabulary entry, 0.5 MB at 128k
//! entries, and an answer with logprobs used to hold one per token until
//! it was rendered. No wire reports more than [`MOST_REPORTED`]
//! alternatives, so the token's own probability and that many of the
//! likeliest are all a renderer or `best_of` can read.
//!
//! Taken in `sample_step::sample_next`, the one seam both decode loops
//! draw through, so neither can keep a different set.

/// The most alternatives any wire reports per position: chat's
/// `top_logprobs` cap, as upstream's. `/v1/completions` caps at 5.
pub(crate) const MOST_REPORTED: usize = 20;

/// One kept token and the part of its distribution a wire can report.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TokenProbs {
    /// Travels with the numbers so a renderer cannot line the two up
    /// wrongly: the token that ended an answer has no entry, and an index
    /// into the generated ids would then be off by one after it.
    pub(crate) id: usize,
    /// The probability of `id`.
    pub(crate) p: f32,
    /// The likeliest candidates, most likely first and the lower id first
    /// on a tie. One the sampler chain removed has probability zero and
    /// is not a candidate, so it is not here.
    top: Vec<(usize, f32)>,
}

/// One entry per token of the answer.
pub(crate) type PerTokenProbs = Vec<TokenProbs>;

impl TokenProbs {
    /// What to keep of `probs`, the distribution `id` was drawn from.
    pub(crate) fn of(id: usize, probs: &[f32]) -> Self {
        let mut top: Vec<(usize, f32)> = probs
            .iter()
            .enumerate()
            .filter(|(_, p)| **p > 0.0)
            .map(|(i, p)| (i, *p))
            .collect();
        let likelier = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if top.len() > MOST_REPORTED {
            top.select_nth_unstable_by(MOST_REPORTED, likelier);
            top.truncate(MOST_REPORTED);
        }
        top.sort_unstable_by(likelier);
        // The buffer above was sized by the vocabulary, which is what
        // this type exists not to hold.
        top.shrink_to_fit();
        TokenProbs {
            id,
            p: probs.get(id).copied().unwrap_or(0.0),
            top,
        }
    }

    /// The `k` likeliest candidates, most likely first.
    pub(crate) fn top(&self, k: usize) -> &[(usize, f32)] {
        &self.top[..k.min(self.top.len())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kept entries are the ones a sort of the whole distribution
    /// puts first, ties included, and nothing sized by the vocabulary
    /// stays behind.
    #[test]
    fn it_keeps_what_a_full_sort_would_report() {
        // Values repeat, so a tie straddles the cut.
        let probs: Vec<f32> = (0..1000).map(|i| ((i * 7) % 40) as f32 / 1000.0).collect();
        let kept = TokenProbs::of(501, &probs);

        let mut sorted: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        assert_eq!(kept.top(MOST_REPORTED), &sorted[..MOST_REPORTED]);
        assert_eq!(kept.top(3), &sorted[..3]);
        assert_eq!(kept.p, probs[501]);
        assert!(kept.top.capacity() < 100, "{}", kept.top.capacity());
    }

    #[test]
    fn a_removed_candidate_is_not_one_of_the_likeliest() {
        let kept = TokenProbs::of(0, &[0.75, 0.0, 0.25]);
        assert_eq!(kept.top(5), &[(0, 0.75), (2, 0.25)]);
    }
}
