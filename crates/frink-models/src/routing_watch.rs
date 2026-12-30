//! Looking on while a layer routes.
//!
//! Most paths count what their router chose whether or not anybody looks
//! ([`RoutingCounts::record`]): the expert store and the placement plan
//! rank by it. The launches that route a whole batch on the device never
//! brought their choices back, and the policy never had them. Those hand
//! them over only while somebody watches, and into a tally of their own:
//! [`RoutingCounts::observe`]. Watching a model can then change neither
//! what it evicts nor where it places an expert, and so no token.
//!
//! What such a launch chose while nobody looked is not known afterwards.
//! [`RoutingCounts::is_partial`] says that there was some.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use crate::routing_counts::RoutingCounts;

/// Set once a launch went by uncounted.
const MISSED: u32 = 1 << 31;

/// One layer's onlookers.
#[derive(Debug)]
pub(crate) struct RoutingWatch {
    /// How many watch, and [`MISSED`]: one load answers both questions a
    /// launch asks.
    state: AtomicU32,
    /// Selections only an onlooker had counted.
    seen: Box<[AtomicU64]>,
}

impl RoutingWatch {
    pub(crate) fn new(n_experts: usize) -> Self {
        RoutingWatch {
            state: AtomicU32::new(0),
            seen: (0..n_experts).map(|_| AtomicU64::new(0)).collect(),
        }
    }
}

impl RoutingCounts {
    /// Counts for an engine that keeps none for itself: nothing but
    /// [`Self::observe_if_watched`] is called on them.
    pub(crate) fn for_onlookers(n_experts: usize) -> Arc<Self> {
        Arc::new(Self::new(n_experts, 1))
    }

    /// Whether a launch that would not count its choices is to hand them
    /// over. Asked once a layer and launch. A `false` leaves the layer
    /// marked [`Self::is_partial`].
    pub fn is_watched(&self) -> bool {
        let state = self.watch.state.load(Ordering::Relaxed);
        if state & !MISSED != 0 {
            return true;
        }
        if state & MISSED == 0 {
            self.watch.state.fetch_or(MISSED, Ordering::Relaxed);
        }
        false
    }

    /// Counts what tokens chose, for whoever watches and for nobody else:
    /// not [`Self::totals`], not [`Self::recent`].
    pub fn observe(&self, expert_ids: impl IntoIterator<Item = usize>) {
        for e in expert_ids {
            if let Some(seen) = self.watch.seen.get(e) {
                seen.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// [`Self::observe`] for a router whose choice is at hand.
    pub fn observe_if_watched(&self, expert_ids: &[usize]) {
        if self.is_watched() {
            self.observe(expert_ids.iter().copied());
        }
    }

    /// Whether tokens were routed that no count here includes.
    pub fn is_partial(&self) -> bool {
        self.watch.state.load(Ordering::Relaxed) & MISSED != 0
    }

    /// Every selection known, into `out`: [`Self::totals`] and what was
    /// counted while somebody watched.
    pub fn known_into(&self, out: &mut Vec<u64>) {
        out.clear();
        let seen = self.watch.seen.iter().map(|s| s.load(Ordering::Relaxed));
        out.extend(self.totals().into_iter().zip(seen).map(|(t, s)| t + s));
    }
}

/// Keeps layers watched until it is dropped. It holds their counts and
/// nothing of the model.
pub struct Watching {
    counts: Vec<Arc<RoutingCounts>>,
}

impl Watching {
    pub fn start(counts: Vec<Arc<RoutingCounts>>) -> Self {
        for c in &counts {
            c.watch.state.fetch_add(1, Ordering::Relaxed);
        }
        Watching { counts }
    }

    pub fn counts(&self) -> &[Arc<RoutingCounts>] {
        &self.counts
    }
}

impl Drop for Watching {
    fn drop(&mut self) {
        for c in &self.counts {
            c.watch.state.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(c: &RoutingCounts) -> Vec<u64> {
        let mut out = Vec::new();
        c.known_into(&mut out);
        out
    }

    /// Two onlookers, one leaves: the other still sees. What went by with
    /// nobody there is owned up to, once and for good.
    #[test]
    fn a_layer_is_watched_until_the_last_onlooker_leaves() {
        let c = Arc::new(RoutingCounts::new(4, 2));
        let first = Watching::start(vec![Arc::clone(&c)]);
        let second = Watching::start(vec![Arc::clone(&c)]);
        assert!(c.is_watched());
        drop(first);
        assert!(c.is_watched());
        assert!(!c.is_partial(), "nothing went by unseen yet");
        drop(second);
        assert!(!c.is_partial(), "nobody routed meanwhile");
        assert!(!c.is_watched());
        assert!(c.is_partial());
        let again = Watching::start(vec![Arc::clone(&c)]);
        assert!(c.is_watched());
        assert!(c.is_partial(), "the gap does not close");
        drop(again);
        assert_eq!(Arc::strong_count(&c), 1);
    }

    /// What was observed reaches the onlooker and not the policy: the
    /// eviction score and the placement plan's totals stay as they were.
    #[test]
    fn observing_moves_no_count_the_policy_reads() {
        let c = RoutingCounts::new(3, 2);
        c.record(&[0, 1]);
        let before: Vec<u64> = (0..3).map(|e| c.recent(e)).collect();
        c.observe([1, 2, 9]);
        assert_eq!(known(&c), [1, 2, 1]);
        assert_eq!(c.totals(), [1, 1, 0]);
        assert_eq!((0..3).map(|e| c.recent(e)).collect::<Vec<_>>(), before);
    }
}
