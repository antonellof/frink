//! Filling a cold store's empty room with experts somebody expects to be
//! used (`frink_models::expert_profile`: the ones earlier runs used
//! most), behind everything a decode asks for.
//!
//! A step must never wait for one of these reads, and three rules see to
//! it. They run on a thread of their own, so they hold none of the
//! readers a miss needs. One starts only while the reader pool has
//! nothing to do, one at a time, so at most one is on the disk when a
//! step's reads arrive. And what they read is placed only in room no
//! expert holds ([`Admission::Vacant`]), without waiting for a slab a GPU
//! launch is reading; a step that wants the expert being read reads it
//! itself.
//!
//! A warmed expert is one more resident entry. It changes which reads a
//! run makes, never which experts it runs.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use super::readers::ReadPool;
use super::{Admission, ExpertKey, ExpertSource, ExpertStore, Placement, Storage};

/// How long the warmer sleeps before it looks again whether the readers
/// have gone idle, or the slab has been handed back.
const PAUSE: Duration = Duration::from_millis(1);

impl<S: ExpertSource> ExpertStore<S> {
    /// Reads `keys`, the most wanted first, into the store's empty slots
    /// in the background, until they are read or no slot is empty.
    /// Returns at once. The thread does not keep the store alive: it ends
    /// at the next expert once the store is dropped. `None` when there is
    /// nothing to do or no thread to be had.
    pub fn warm(self: &Arc<Self>, keys: Vec<ExpertKey>) -> Option<JoinHandle<()>> {
        if keys.is_empty() || !self.has_vacancy() {
            return None;
        }
        let store = Arc::downgrade(self);
        std::thread::Builder::new()
            .name("frink-expert-warm".to_string())
            .spawn(move || warm_all(&store, keys))
            .map_err(|e| eprintln!("frink: the expert cache starts empty: no thread ({e})"))
            .ok()
    }

    /// A slot no entry holds. Heap mode has none: its budget is under one
    /// expert.
    fn has_vacancy(&self) -> bool {
        matches!(self.storage, Storage::Slots(_))
            && !self
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .free_slots
                .is_empty()
    }

    fn readers_idle(&self) -> bool {
        self.pool.get().is_none_or(ReadPool::is_idle)
    }

    /// Places warmed bytes, or hands them back when the slab is lent or
    /// no slot is empty.
    fn place_warmed(&self, key: ExpertKey, data: Vec<u8>) -> Result<(), Vec<u8>> {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if inner.entries.contains_key(&key) {
            return Ok(()); // a step read it first
        }
        match self.place(&mut inner, key, data, Admission::Vacant) {
            Placement::Cached(_) => {
                self.warmed.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Placement::PassThrough(data) => Err(data),
        }
    }
}

fn warm_all<S: ExpertSource>(store: &Weak<ExpertStore<S>>, keys: Vec<ExpertKey>) {
    'keys: for key in keys {
        // The store is held only between reads, so dropping a model never
        // waits for one.
        let source = loop {
            let Some(store) = store.upgrade() else { return };
            if !store.has_vacancy() {
                return;
            }
            if store.is_resident(key) {
                continue 'keys;
            }
            if store.readers_idle() {
                break Arc::clone(&store.source);
            }
            drop(store);
            std::thread::sleep(PAUSE);
        };
        let mut data = match source.read_expert(key) {
            Ok(data) => data,
            Err(e) => {
                // A step that needs this expert reports its own error.
                eprintln!("frink: filling the expert cache stopped: {e}");
                return;
            }
        };
        loop {
            let Some(store) = store.upgrade() else { return };
            match store.place_warmed(key, data) {
                Ok(()) => break,
                Err(back) if store.has_vacancy() => data = back,
                Err(_) => return,
            }
            drop(store);
            std::thread::sleep(PAUSE);
        }
    }
}
