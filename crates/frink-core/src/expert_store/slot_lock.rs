//! Keeping a store's filled slots in physical memory, so the system
//! neither swaps nor compresses the experts that were kept to save a read
//! from disk.
//!
//! A slab can be tens of gigabytes, so it is not locked in one call. That
//! would make every page of it present at load, and take the memory from
//! the machine before anybody knows whether it can spare it. A thread
//! follows the slots as they fill and locks them a piece at a time,
//! asking before each piece whether there is still room. No decode locks
//! anything or waits for a lock.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::Duration;

use super::bytes::SlotPool;
use super::{ExpertSource, ExpertStore, Storage};
use crate::load_mode;

/// The most one call locks, but for a slot that is larger.
const PIECE_BYTES: usize = 256 << 20;

/// How often newly filled slots are looked for.
const TICK: Duration = Duration::from_secs(1);

impl<S: ExpertSource> ExpertStore<S> {
    /// Locks the store's slots in RAM once they are filled, up to `bytes`
    /// of them, for as long as `room` says before each piece that the
    /// machine can spare it. The first lock the system refuses is printed
    /// ([`crate::load_mode`]) and is the last one tried. Returns at once.
    /// Nothing in heap mode.
    pub fn lock_in_ram(&self, bytes: u64, room: impl Fn() -> bool + Send + 'static) {
        let Storage::Slots(pool) = &self.storage else {
            return;
        };
        pool.lock_up_to(usize::try_from(bytes).unwrap_or(usize::MAX));
        if !pool.may_lock_more() {
            return;
        }
        let pool = Arc::downgrade(pool);
        let started = std::thread::Builder::new()
            .name("frink-expert-lock".to_string())
            .spawn(move || follow(&pool, room));
        if let Err(e) = started {
            eprintln!("frink: the expert cache is not locked in memory: no thread ({e})");
        }
    }

    /// Slots locked in RAM now ([`Self::lock_in_ram`]).
    pub fn locked_slots(&self) -> usize {
        match &self.storage {
            Storage::Heap => 0,
            Storage::Slots(pool) => pool.locked.load(Ordering::Relaxed),
        }
    }
}

/// Runs until every slot that may be locked is, the system refuses, or
/// the pool is gone.
fn follow(pool: &Weak<SlotPool>, room: impl Fn() -> bool) {
    loop {
        let Some(pool) = pool.upgrade() else { return };
        while pool.lock_next(PIECE_BYTES, &room) {}
        if !pool.may_lock_more() {
            return;
        }
        drop(pool);
        std::thread::sleep(TICK);
    }
}

impl SlotPool {
    /// Admits the slots `bytes` hold, counted from slot 0. None in a pool
    /// that is not one range, whose pieces would not be ranges either.
    pub(super) fn lock_up_to(&self, bytes: usize) {
        let slots = bytes.checked_div(self.slot_bytes).unwrap_or(0);
        let slots = self.span().map_or(0, |_| slots.min(self.slots()));
        self.lockable.store(slots, Ordering::Relaxed);
    }

    fn may_lock_more(&self) -> bool {
        self.locked.load(Ordering::Relaxed) < self.lockable.load(Ordering::Relaxed)
    }

    /// Locks the next filled slots, at most `piece` bytes of them or one
    /// slot. False when there is none to lock now, or no room.
    ///
    /// Slots are first used in order from 0, so the filled ones are the
    /// first `used` and the locked ones the first `locked`.
    pub(super) fn lock_next(&self, piece: usize, room: &impl Fn() -> bool) -> bool {
        let locked = self.locked.load(Ordering::Relaxed);
        let filled = self.used.load(Ordering::Relaxed);
        let end = filled.min(self.lockable.load(Ordering::Relaxed));
        let most = (piece / self.slot_bytes).max(1);
        let slots = end.saturating_sub(locked).min(most);
        if slots == 0 || !room() {
            return false;
        }
        let agreed = load_mode::lock_at(self.slot_addrs[locked], slots * self.slot_bytes);
        if agreed {
            self.locked.store(locked + slots, Ordering::Relaxed);
        } else {
            self.lockable.store(locked, Ordering::Relaxed);
        }
        agreed
    }
}

impl Drop for SlotPool {
    /// Before `device` frees them, since who allocated the memory may
    /// keep it.
    fn drop(&mut self) {
        let locked = *self.locked.get_mut();
        if locked > 0 {
            load_mode::unlock_at(self.slot_addrs[0], locked * self.slot_bytes);
        }
    }
}
