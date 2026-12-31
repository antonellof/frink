//! Whether attention was computed on the host, noted where it is: what
//! `frink parity` reports is what ran, not what a switch asked for (#1163).

use std::sync::atomic::{AtomicBool, Ordering};

static HOST: AtomicBool = AtomicBool::new(false);

/// Called by every host kernel that weighs keys, on whichever thread it
/// runs. Read before written, so threads share the line.
#[inline]
pub(crate) fn note_host() {
    if !HOST.load(Ordering::Relaxed) {
        HOST.store(true, Ordering::Relaxed);
    }
}

/// Whether any host kernel attended since the last call, process-wide.
/// The device's half is `frink_metal::take_attention_ran`.
pub fn take_host_attention_ran() -> bool {
    HOST.swap(false, Ordering::Relaxed)
}
