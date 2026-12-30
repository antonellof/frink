//! [`super::run_ahead`]: a look at what is resident changes nothing.

use super::*;
use crate::expert_slab::HostSlotSlab;

struct Source;

impl ExpertSource for Source {
    fn expert_len(&self, _: ExpertKey) -> Option<usize> {
        Some(16)
    }
    fn read_expert(&self, k: ExpertKey) -> io::Result<Vec<u8>> {
        Ok(vec![k.expert as u8; 16])
    }
}

fn keys(experts: &[u32]) -> Vec<ExpertKey> {
    let layer = 0;
    let key = |&expert| ExpertKey { layer, expert };
    experts.iter().map(key).collect()
}

fn store(slots: usize) -> ExpertStore<Source> {
    let slab = HostSlotSlab::host(1, slots, 16).unwrap();
    ExpertStore::with_slots(Source, Box::new(slab))
}

/// The leases pin; the look counts no hit and starts no read.
#[test]
fn what_is_held_is_pinned_and_not_counted() {
    let s = store(2);
    s.acquire_many(&keys(&[1, 2])).unwrap();
    let before = s.stats();
    let held = s.held(keys(&[2, 5, 1]));
    assert!(held[0].is_some() && held[1].is_none() && held[2].is_some());
    let after = s.stats();
    assert_eq!((after.hits, after.misses), (before.hits, before.misses));
    let beside = s.acquire_many_with(&keys(&[9]), Admission::Required);
    assert_eq!(beside.unwrap()[0].slot(), None, "a held slot was taken");
    drop(held);
    let beside = s.acquire_many_with(&keys(&[9]), Admission::Required);
    assert!(beside.unwrap()[0].slot().is_some());
}
