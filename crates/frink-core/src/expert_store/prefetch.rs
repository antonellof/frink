//! [`Prefetch`]: reads started before anyone asks for the experts, so
//! the rest of a layer's work overlaps them.
//!
//! Two callers start reads early, in the reader pool's two classes. The
//! router has CHOSEN the keys of [`ExpertStore::prefetch`], so those are
//! demand reads an acquire is about to wait on. The keys of
//! [`ExpertStore::prefetch_predicted`] are a guess at a later layer's
//! routing: they start only when no demand read is queued, they are
//! bounded apart from the demand reads so a guess never costs a chosen
//! expert its early start, and when the router does choose one, its
//! `prefetch` takes the read over and moves it into the demand class.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::readers::{PendingRead, Priority, SpeculativeBytes};
use super::{ExpertKey, ExpertSource, ExpertStore};

/// Predicted reads may hold at most this fraction of the budget, though
/// one read is always allowed, so the memory a wrong guess takes beside
/// the slab is a quarter of it and not a second slab.
const PREDICTED_SHARE: usize = 4;

/// `FRINK_EXPERT_GATE_AHEAD`, read once by whoever builds a store: `1`
/// is on, `0` or unset off, anything else refused.
pub fn gate_ahead_from_env() -> Result<bool, String> {
    match std::env::var("FRINK_EXPERT_GATE_AHEAD") {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(e) => Err(format!("FRINK_EXPERT_GATE_AHEAD: {e}")),
        Ok(v) => parse_gate_ahead(&v),
    }
}

fn parse_gate_ahead(v: &str) -> Result<bool, String> {
    match v.trim() {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(format!("FRINK_EXPERT_GATE_AHEAD={v:?} is not `0` or `1`")),
    }
}

/// A read some [`Prefetch`] started that no acquire has taken yet.
pub(super) struct InFlight {
    pub(super) read: Arc<PendingRead>,
    pub(super) len: usize,
    /// The [`Prefetch`] that discards it if nobody takes it.
    owner: u64,
    /// Started by a prediction, whoever owns it now: which counters it
    /// is told in, and which byte bound it was admitted under.
    pub(super) predicted: bool,
}

/// Reads a [`ExpertStore::prefetch`] or
/// [`ExpertStore::prefetch_predicted`] answers for. An acquire of one of
/// its keys while the handle lives takes the read over instead of
/// starting another; dropping the handle forgets the reads nobody took:
/// one no reader has started is cancelled, one already running costs its
/// I/O and nothing else. Either way, no entry and no slot.
#[must_use = "dropping a Prefetch at once discards its reads"]
pub struct Prefetch<'a, S: ExpertSource> {
    store: &'a ExpertStore<S>,
    id: u64,
    started: Vec<(ExpertKey, Arc<PendingRead>)>,
    /// How many of `started` this handle took over from a prediction.
    adopted: usize,
}

impl<S: ExpertSource> Prefetch<'_, S> {
    /// Reads this prefetch started: keys already resident, already in
    /// flight, or past the in-flight cap are not among them.
    pub fn started(&self) -> usize {
        self.started.len() - self.adopted
    }
}

impl<S: ExpertSource> ExpertStore<S> {
    /// Starts reading every key of `keys` that is neither resident nor
    /// already in flight, and returns at once. An acquire of one of them
    /// while the returned [`Prefetch`] lives waits only for what is left
    /// of that read; see the module docs.
    ///
    /// The decoder calls this right after the router, so the rest of
    /// the layer overlaps the reads. In-flight prefetch bytes never pass
    /// the budget: a key past it, or one the source does not know, is
    /// left to the acquire, which reads it (or reports it) as it would
    /// without a prefetch. Placement still happens at the acquire, in
    /// its key order, so a prefetch changes when bytes are read and
    /// nothing about which experts end up resident.
    ///
    /// A key a prediction is already reading becomes this handle's, as a
    /// demand read, so the prediction's own handle can drop at once and
    /// cancel exactly the guesses the router did not confirm.
    pub fn prefetch(&self, keys: &[ExpertKey]) -> Prefetch<'_, S> {
        self.start_prefetch(keys, Priority::Demand)
    }

    /// [`Self::prefetch`] for keys a PREDICTION names: read after every
    /// demand read, within a quarter of the budget (one read is always
    /// allowed). What the caller goes on to acquire is its own decision,
    /// made as if this had not been called.
    pub fn prefetch_predicted(&self, keys: &[ExpertKey]) -> Prefetch<'_, S> {
        self.predictions.fetch_add(1, Ordering::Relaxed);
        self.start_prefetch(keys, Priority::Speculative)
    }

    fn start_prefetch(&self, keys: &[ExpertKey], priority: Priority) -> Prefetch<'_, S> {
        let predicted = priority == Priority::Speculative;
        let id = self.next_prefetch.fetch_add(1, Ordering::Relaxed);
        let mut new: Vec<(ExpertKey, Arc<PendingRead>)> = Vec::new();
        let mut adopted: Vec<(ExpertKey, Arc<PendingRead>)> = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            for &key in keys {
                if inner.entries.contains_key(&key) {
                    continue;
                }
                if let Some(flight) = inner.in_flight.get_mut(&key) {
                    if flight.predicted && !predicted && flight.owner != id {
                        flight.owner = id;
                        adopted.push((key, Arc::clone(&flight.read)));
                    }
                    continue;
                }
                let Some(len) = self.source.expert_len(key) else {
                    continue;
                };
                let charge = if predicted {
                    if !self.admits_predicted(len) {
                        continue;
                    }
                    Some(SpeculativeBytes::charge(&self.predicted_bytes, len))
                } else {
                    if inner.in_flight_bytes.saturating_add(len) > self.budget_bytes {
                        continue;
                    }
                    inner.in_flight_bytes += len;
                    None
                };
                let read = PendingRead::new(charge);
                inner.in_flight.insert(
                    key,
                    InFlight {
                        read: Arc::clone(&read),
                        len,
                        owner: id,
                        predicted,
                    },
                );
                new.push((key, read));
            }
        }
        // Submitted after the lock drops: a reader never waits on it,
        // and an acquire that claims one of these first simply waits.
        for (key, read) in &new {
            self.start_read(*key, read, priority);
        }
        for (_, read) in &adopted {
            self.pool().promote(read);
        }
        let counter = if predicted {
            &self.predicted
        } else {
            &self.prefetched
        };
        counter.fetch_add(new.len() as u64, Ordering::Relaxed);
        let taken_over = adopted.len();
        new.extend(adopted);
        Prefetch {
            store: self,
            id,
            started: new,
            adopted: taken_over,
        }
    }

    fn admits_predicted(&self, len: usize) -> bool {
        let held = self.predicted_bytes.load(Ordering::Relaxed);
        held == 0 || held.saturating_add(len) <= self.budget_bytes / PREDICTED_SHARE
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
            // it), nothing replaced it after a claim, and no later
            // prefetch took it over.
            let ours = inner
                .in_flight
                .get(&key)
                .is_some_and(|f| f.owner == self.id && Arc::ptr_eq(&f.read, &read));
            if !ours {
                continue;
            }
            let flight = inner.in_flight.remove(&key).expect("just found");
            if !flight.predicted {
                inner.in_flight_bytes -= flight.len;
            }
            // Nobody waits on it: it is out of the map and unclaimed.
            let unread = self.store.pool().cancel(&read);
            let counter = match (flight.predicted, unread) {
                (false, _) => &self.store.prefetch_discarded,
                (true, true) => &self.store.predicted_cancelled,
                (true, false) => &self.store.predicted_wasted,
            };
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unknown_gate_ahead_value_is_refused_not_read_as_off() {
        assert_eq!(parse_gate_ahead("1"), Ok(true));
        assert_eq!(parse_gate_ahead("0 "), Ok(false));
        for bad in ["", "on", "true", "2"] {
            assert!(parse_gate_ahead(bad).is_err(), "{bad:?} accepted");
        }
    }
}
