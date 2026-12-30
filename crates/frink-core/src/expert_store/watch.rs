//! What a store says about itself to somebody who only looks on: a
//! report, a metrics page, the live view of the experts.
//!
//! One object-safe trait, because the stores differ in where their bytes
//! come from ([`ExpertSource`]) and an onlooker does not care.

use std::sync::atomic::Ordering;

use super::{ExpertKey, ExpertSource, ExpertStore, ExpertStoreStats};

/// The counters that move with every acquire, read without the store
/// lock.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreCounters {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub bytes_read: u64,
}

/// What the store holds at one moment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Residents {
    pub bytes: u64,
    /// The experts held, in no order.
    pub keys: Vec<ExpertKey>,
    /// Reads started early that no acquire has taken yet. A miss nobody
    /// announced is read without appearing here, and so is what
    /// [`ExpertStore::warm`] reads: that is seen once it is held.
    pub reading: Vec<ExpertKey>,
}

/// A store as an onlooker sees it.
pub trait StoreWatch: Send + Sync {
    /// Every counter, under the store lock.
    fn stats(&self) -> ExpertStoreStats;
    fn counters(&self) -> StoreCounters;
    fn budget_bytes(&self) -> usize;
    /// The experts of `layers`, held or not: pairs of a layer and how many
    /// it has.
    fn experts_bytes(&self, layers: &[(usize, usize)]) -> u64;
    /// What is held now, or `None` while somebody else has the store
    /// lock: an onlooker never makes the decoder wait for its turn.
    fn try_residents(&self) -> Option<Residents>;
}

impl<S: ExpertSource> StoreWatch for ExpertStore<S> {
    fn stats(&self) -> ExpertStoreStats {
        ExpertStore::stats(self)
    }

    fn counters(&self) -> StoreCounters {
        StoreCounters {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
        }
    }

    fn budget_bytes(&self) -> usize {
        ExpertStore::budget_bytes(self)
    }

    fn experts_bytes(&self, layers: &[(usize, usize)]) -> u64 {
        let key = |layer: usize, expert: usize| ExpertKey {
            layer: layer as u32,
            expert: expert as u32,
        };
        let keys = layers
            .iter()
            .flat_map(|&(layer, n)| (0..n).map(move |e| key(layer, e)));
        keys.filter_map(|key| self.source.expert_len(key))
            .map(|n| n as u64)
            .sum()
    }

    fn try_residents(&self) -> Option<Residents> {
        let inner = self.inner.try_lock().ok()?;
        Some(Residents {
            bytes: inner.resident_bytes as u64,
            keys: inner.entries.keys().copied().collect(),
            reading: inner.in_flight.keys().copied().collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Bytes;

    impl ExpertSource for Bytes {
        fn expert_len(&self, key: ExpertKey) -> Option<usize> {
            (key.expert < 4).then_some(10)
        }

        fn read_expert(&self, key: ExpertKey) -> std::io::Result<Vec<u8>> {
            Ok(vec![key.expert as u8; 10])
        }
    }

    /// The onlooker sees what the store holds, and is turned away rather
    /// than made to wait while the store is in use.
    #[test]
    fn an_onlooker_sees_the_held_experts_and_never_waits() {
        let store = ExpertStore::new(Bytes, 20);
        let key = |expert| ExpertKey { layer: 3, expert };
        for e in [0, 1, 2, 2] {
            store.acquire(key(e)).unwrap();
        }
        let seen = store.try_residents().expect("nobody has the lock");
        assert_eq!(seen.bytes, 20);
        let mut keys = seen.keys;
        keys.sort_unstable();
        assert_eq!(keys, [key(1), key(2)], "0 was evicted for 2");
        assert_eq!(seen.reading, []);
        assert_eq!(store.experts_bytes(&[(3, 4), (5, 2)]), 60);
        let c = StoreWatch::counters(&store);
        assert_eq!((c.hits, c.misses, c.evictions, c.bytes_read), (1, 3, 1, 30));

        let held = store.inner.lock().unwrap();
        assert_eq!(store.try_residents(), None);
        assert_eq!(StoreWatch::counters(&store), c, "counters need no lock");
        drop(held);
        assert!(store.try_residents().is_some());
    }
}
