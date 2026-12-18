//! [`Prefetch`]: reads started before anyone asks for the experts, so
//! the rest of a layer's work overlaps them.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::readers::PendingRead;
use super::{ExpertKey, ExpertSource, ExpertStore};

/// Reads a [`ExpertStore::prefetch`] started. An acquire of one of its
/// keys while the handle lives takes the read over instead of starting
/// another; dropping the handle forgets the reads nobody took, so a
/// stale batch (the router chose differently, the launch went
/// elsewhere) costs its I/O and nothing else: no entry, no slot.
#[must_use = "dropping a Prefetch at once discards its reads"]
pub struct Prefetch<'a, S: ExpertSource> {
    pub(super) store: &'a ExpertStore<S>,
    pub(super) started: Vec<(ExpertKey, Arc<PendingRead>)>,
}

impl<S: ExpertSource> Prefetch<'_, S> {
    /// Reads this prefetch started: keys already resident, already in
    /// flight, or past the in-flight cap are left to the acquire.
    pub fn started(&self) -> usize {
        self.started.len()
    }
}

impl<S: ExpertSource> Drop for Prefetch<'_, S> {
    fn drop(&mut self) {
        if self.started.is_empty() {
            return;
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        for (key, read) in self.started.drain(..) {
            // Still ours only if no acquire claimed it (a claim removes
            // it) and nothing replaced it after a claim.
            let ours = inner
                .in_flight
                .get(&key)
                .is_some_and(|(r, _)| Arc::ptr_eq(r, &read));
            if ours {
                let (_, len) = inner.in_flight.remove(&key).expect("just found");
                inner.in_flight_bytes -= len;
                self.store
                    .prefetch_discarded
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
