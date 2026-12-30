//! What a layer's router has chosen, counted once and read two ways.
//!
//! The lifetime totals answer "which experts has this run used", for the
//! device placement plan and the divergence report. The expert store
//! ranks eviction by something else: which experts the NEXT tokens will
//! use. A lifetime total answers that badly, since an expert that was hot
//! for a long prompt outranks, for as many tokens again, the ones the
//! text has moved on to, and the store refuses to admit them. So a second
//! count fades: every [`DECAY_TOKENS`] tokens the layer routes, each
//! expert's recent score keeps 7/8 of itself, which halves it in about
//! 83 tokens.
//!
//! One method writes both ([`RoutingCounts::record`]), so they cannot
//! count different selections. The clock is tokens routed, never time:
//! the same tokens give the same scores on any machine, at any speed and
//! however they were batched.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::routing_watch::RoutingWatch;

/// Tokens between two fades. The out-of-core plan's reference engine
/// decays on the same interval; neither number has been measured here.
const DECAY_TOKENS: u64 = 16;

/// What one selection adds to a recent score, large enough that the
/// integer 7/8 keeps its precision over the life of a selection.
const SELECTION: u64 = 1 << 16;

/// Takes an eighth off `score`, rounded up so that it reaches zero. A
/// compare-and-swap, since another sequence may be recording into it.
fn fade(score: &AtomicU64) {
    let mut s = score.load(Ordering::Relaxed);
    while let Err(now) =
        score.compare_exchange_weak(s, s - s.div_ceil(8), Ordering::Relaxed, Ordering::Relaxed)
    {
        s = now;
    }
}

/// One layer's routed selections per expert.
#[derive(Debug)]
pub struct RoutingCounts {
    total: Box<[AtomicU64]>,
    recent: Box<[AtomicU64]>,
    /// Experts one token selects, which turns ids into tokens.
    top_k: usize,
    tokens: AtomicU64,
    /// Who looks on, and what only they had counted.
    pub(crate) watch: RoutingWatch,
}

impl RoutingCounts {
    /// Counts for `n_experts`, of which each token selects `top_k`.
    pub fn new(n_experts: usize, top_k: usize) -> Self {
        let zeros = || (0..n_experts).map(|_| AtomicU64::new(0)).collect();
        RoutingCounts {
            total: zeros(),
            recent: zeros(),
            top_k: top_k.clamp(1, n_experts.max(1)),
            tokens: AtomicU64::new(0),
            watch: RoutingWatch::new(n_experts),
        }
    }

    /// Experts one token selects.
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Experts counted.
    pub fn n_experts(&self) -> usize {
        self.total.len()
    }

    /// Counts the experts one or more tokens selected, token after
    /// token: a device hands back a batch's ids in one list.
    pub fn record(&self, expert_ids: &[usize]) {
        for token in expert_ids.chunks(self.top_k) {
            for &e in token {
                if let (Some(total), Some(recent)) = (self.total.get(e), self.recent.get(e)) {
                    total.fetch_add(1, Ordering::Relaxed);
                    recent.fetch_add(SELECTION, Ordering::Relaxed);
                }
            }
            let routed = self.tokens.fetch_add(1, Ordering::Relaxed) + 1;
            if routed.is_multiple_of(DECAY_TOKENS) {
                self.recent.iter().for_each(fade);
            }
        }
    }

    /// Selections of each expert since load.
    pub fn totals(&self) -> Vec<u64> {
        self.total
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }

    /// Expert `e`'s faded score, comparable across layers of one model;
    /// 0 for an expert that does not exist.
    pub fn recent(&self, e: usize) -> u64 {
        self.recent.get(e).map_or(0, |c| c.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text moves from expert 0 to expert 1. The lifetime totals
    /// still rank 0 first, which kept the store refusing 1; the recent
    /// scores rank 1 first within the same number of tokens as a few
    /// fades, and an expert long unused fades to nothing.
    #[test]
    fn an_expert_the_text_moved_on_from_stops_outranking_the_current_one() {
        let c = RoutingCounts::new(3, 1);
        for _ in 0..1000 {
            c.record(&[0]);
        }
        assert!(c.recent(0) > c.recent(1));
        for _ in 0..100 {
            c.record(&[1]);
        }
        assert_eq!(c.totals(), [1000, 100, 0], "totals never fade");
        assert!(c.recent(1) > c.recent(0), "lifetime hotness still ranks");
        for _ in 0..DECAY_TOKENS * 200 {
            c.record(&[1]);
        }
        assert_eq!(c.recent(0), 0, "an unused expert never fades out");
        assert_eq!(c.recent(9), 0);
    }

    /// The clock is tokens: a batch's ids in one list fade as they do
    /// one token at a time, and top-k ids are one tick, not k.
    #[test]
    fn scores_depend_on_the_tokens_and_not_on_their_batching() {
        let ids: Vec<usize> = (0..200).map(|i| (i * i + i / 7) % 5).collect();
        let one_by_one = RoutingCounts::new(5, 2);
        for token in ids.chunks(2) {
            one_by_one.record(token);
        }
        let batched = RoutingCounts::new(5, 2);
        batched.record(&ids[..66]);
        batched.record(&ids[66..]);
        let scores = |c: &RoutingCounts| (0..5).map(|e| c.recent(e)).collect::<Vec<_>>();
        assert_eq!(scores(&one_by_one), scores(&batched));
        assert_eq!(one_by_one.totals(), batched.totals());

        let ticks = RoutingCounts::new(5, 2);
        for _ in 0..DECAY_TOKENS - 1 {
            ticks.record(&[0, 1]);
        }
        assert_eq!(ticks.recent(0), (DECAY_TOKENS - 1) * SELECTION);
        ticks.record(&[0, 1]);
        assert_eq!(ticks.recent(0), DECAY_TOKENS * SELECTION / 8 * 7);
    }
}
