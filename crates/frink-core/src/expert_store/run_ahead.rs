//! What a launch encoded before its router has run asks of the store: the
//! experts that are here now.

use super::{ExpertKey, ExpertLease, ExpertSource, ExpertStore};
use std::sync::Arc;

impl<S: ExpertSource> ExpertStore<S> {
    /// Leases on those of `keys` that are resident now, `out[i]` for the
    /// `i`th and `None` for one that is not. Reads nothing, and counts as no
    /// use: which of them a launch then reads is not known yet, and whoever
    /// learns it acquires those.
    pub fn held(&self, keys: impl IntoIterator<Item = ExpertKey>) -> Vec<Option<ExpertLease>> {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        keys.into_iter()
            .map(|key| {
                let data = Arc::clone(&inner.entries.get(&key)?.data);
                Some(ExpertLease { data })
            })
            .collect()
    }
}
