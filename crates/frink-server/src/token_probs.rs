//! What a decode loop keeps of a token's distribution, and which one.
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

/// Which distribution a request has reported for each token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Reports {
    #[default]
    Nothing,
    /// The model's own: the softmax of its logits, before the penalties,
    /// the masks and the chain. llama-server's default
    /// (`get_token_probabilities`, `tools/server/server-common.cpp:1884`).
    Model,
    /// The one the token was drawn from, llama-server's
    /// `post_sampling_probs`.
    AfterSamplers,
}

impl Reports {
    /// What a request that does or does not read the numbers has reported.
    pub(crate) fn wanted(reads: bool, post_sampling: bool) -> Self {
        match (reads, post_sampling) {
            (false, _) => Self::Nothing,
            (true, false) => Self::Model,
            (true, true) => Self::AfterSamplers,
        }
    }
}

/// The softmax over the model's own logits, or zeros when none is finite.
///
/// The total is an f32 that starts from the likeliest token, as
/// llama-server's does after its partial sort. The order is in the
/// answer: over 130k entries a total in the vocabulary's order put every
/// logprob 1.5e-4 from llama-server's, and an exact one 3e-4.
pub(crate) fn softmax(logits: &[f32]) -> Vec<f32> {
    let Some((likeliest, &max)) = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
    else {
        return Vec::new();
    };
    if !max.is_finite() {
        return vec![0.0; logits.len()];
    }
    let mut out: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let mut total = out[likeliest];
    for (i, p) in out.iter().enumerate() {
        if i != likeliest {
            total += p;
        }
    }
    for p in &mut out {
        *p /= total;
    }
    out
}

/// `ln(p)` in f64, so the value survives JSON. A token the samplers were
/// made to take, by a grammar say, can be one the model gave no
/// probability at all: that is `f32::MIN`, as llama-server's `logarithm`
/// has it, since JSON holds no infinity.
pub(crate) fn logprob(p: f32) -> f64 {
    if p == 0.0 {
        f64::from(f32::MIN)
    } else {
        f64::from(p).ln()
    }
}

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
    /// on a tie. One with probability zero is not here: under
    /// [`Reports::AfterSamplers`] that is one the chain removed.
    top: Vec<(usize, f32)>,
}

/// One entry per token of the answer.
pub(crate) type PerTokenProbs = Vec<TokenProbs>;

impl TokenProbs {
    /// What to keep of `probs`, the distribution reported for `id`.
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

    /// One likely token at the end of a vocabulary of unlikely ones. Each
    /// is too small to move an f32 total that already holds the likely
    /// one, and together they are not.
    ///
    /// Sabotage: total in the vocabulary's order; red.
    #[test]
    fn the_softmax_totals_from_the_likeliest_token() {
        let mut logits = vec![-17.0f32; 1 << 17];
        logits.push(0.0);
        assert_eq!(softmax(&logits)[1 << 17], 1.0);
    }

    #[test]
    fn a_removed_candidate_is_not_one_of_the_likeliest() {
        let kept = TokenProbs::of(0, &[0.75, 0.0, 0.25]);
        assert_eq!(kept.top(5), &[(0, 0.75), (2, 0.25)]);
    }
}
