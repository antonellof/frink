//! Cutting a cache back, and the rows that only a device holds.
//!
//! A fused Metal prefill leaves the host rows zeros that keep the count,
//! and a fused decode step does not even count its row
//! (`frink_models::decoder::metal_kv`). Cutting the host cache alone then
//! leaves the device longer than the host, and the next forward takes the
//! host for the authority: it uploaded the zeros and answered from them,
//! with no error (#1163). So a cache knows which of its rows are
//! placeholders, a cut that would leave one to be read refuses, and so
//! does reading one ([`KvCache::k_rows`]). `Decoder::truncate_kv` cuts
//! both sides and is what a caller wants.

use super::{KvCache, KvPoolExhausted};
#[cfg(doc)]
use crate::kv_swa::KvWindow;

/// What a caller does instead, for every refusal here.
const INSTEAD: &str = "Roll back with `Decoder::truncate_kv`, which cuts the device's rows too, \
     and copy a sequence with `Decoder::fork_kv`; or bring the rows to the host first with \
     `Decoder::sync_metal_attn_kv_to_host`; a Gemma 4 state is rolled back by giving its engine \
     the earlier position; or run with FRINK_METAL_ATTN=0";

impl KvCache {
    /// [`Self::advance_len`] for rows a device holds and the host does
    /// not: the zeros are remembered as placeholders until
    /// [`Self::rewrite_from`] replaces them.
    pub fn advance_on_device(&mut self, n: usize) -> Result<(), KvPoolExhausted> {
        if n > 0 && self.device_from.is_none() {
            self.device_from = Some(self.rows());
        }
        self.advance_len(n)
    }

    /// The first row that only a device holds, `None` when every row is
    /// real here.
    pub fn device_rows_from(&self) -> Option<usize> {
        self.device_from
    }

    /// Panics, by name, when a host row is a placeholder.
    pub(super) fn assert_rows_are_real(&self) {
        if let Some(from) = self.device_from {
            panic!(
                "the K/V rows from {from} on are only on the Metal device, and this cache holds \
                 zeros in their place. {INSTEAD}."
            );
        }
    }

    /// The sequence starts over: nothing on the device is its own.
    pub(super) fn forget_device_rows(&mut self) {
        self.device_from = None;
        #[cfg(feature = "metal")]
        {
            self.metal_arena = None;
        }
    }

    /// Whether the device holds rows this cache does not count. Known to
    /// the first layer's cache, which holds the arena.
    fn device_is_ahead(&self) -> bool {
        #[cfg(feature = "metal")]
        if let Some(first) = self.metal_arena.as_ref().and_then(|a| a.first()) {
            return first.host_owner == Some(self.identity) && first.seq_len > self.rows();
        }
        false
    }

    /// Whether cutting the host alone to `len` positions leaves rows to
    /// be read that only the device holds.
    fn needs_the_device_to(&self, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let ahead = self.device_is_ahead();
        if len >= self.positions {
            // Nothing to cut here; the device's own rows are the issue.
            return ahead && (len > self.positions || self.device_from.is_some());
        }
        let kept = self.rows().saturating_sub(self.positions - len);
        self.device_from.is_some_and(|from| from < kept)
    }

    /// Whether [`Self::truncate`] to `new_seq_len` is possible.
    ///
    /// [`Self::can_truncate_with_device`], and not when rows it would
    /// keep are only on a device.
    pub fn can_truncate_to(&self, new_seq_len: usize) -> bool {
        self.can_truncate_with_device(new_seq_len) && !self.needs_the_device_to(new_seq_len)
    }

    /// Whether `Decoder::truncate_kv` can cut this cache to
    /// `new_seq_len`, the device's rows with it.
    ///
    /// Always, for an attention layer's cache: its rows are a history.
    /// For a cache holding a recurrent state only to zero (the state
    /// resets) or to where it already is: the state is a reduction
    /// over the whole prefix and has no "one token ago"
    /// (`crate::recurrent_state`). Every caller that rolls a cache back
    /// to a middle position asks this first, or is fenced off the model.
    ///
    /// For a windowed cache (#61), only while the rows left behind still
    /// cover the window the next query reads
    /// ([`KvWindow::rows_needed_at`]). A cache that has drained to
    /// `window` rows and is rolled back `d` positions would otherwise
    /// hand the next query `d - 1` rows fewer than the model attends
    /// over, with nothing to say so. [`Self::rollback_limit`] is how far
    /// a caller may plan to roll back before it writes.
    pub fn can_truncate_with_device(&self, new_seq_len: usize) -> bool {
        if new_seq_len > self.positions {
            return false;
        }
        let recurrent_ok =
            self.recurrent.is_none() || new_seq_len == 0 || new_seq_len == self.positions;
        let dropped = self.positions - new_seq_len;
        let rows = self.rows();
        // Only a windowed cache can hold fewer rows than positions. An
        // unwindowed one with no rows at all is a recurrent layer's,
        // whose history is its state and not its rows.
        let window_ok = match self.window {
            None => true,
            Some(w) => {
                dropped <= rows
                    && (new_seq_len == 0 || rows - dropped >= w.rows_needed_at(new_seq_len))
            }
        };
        recurrent_ok && window_ok
    }

    /// How many of the positions written from now on a later
    /// [`Self::truncate`] is guaranteed to be able to undo.
    ///
    /// The question a speculative decoder asks BEFORE it writes a draft
    /// block, because asking [`Self::can_truncate_to`] afterwards is too
    /// late: the rows are written and some of them are already wrong.
    ///
    /// - Unbounded for an ordinary attention cache: its rows are a
    ///   history.
    /// - Zero for one holding a recurrent state, which is a reduction
    ///   over the whole prefix with no "one token ago".
    /// - [`KvWindow::max_rollback`] for a windowed one, because the
    ///   drain may run between the write and the rollback and only the
    ///   window's reserve is kept for it.
    pub fn rollback_limit(&self) -> usize {
        if self.recurrent.is_some() {
            return 0;
        }
        match self.window {
            None => usize::MAX,
            Some(w) => w.max_rollback(),
        }
    }

    /// Rolls the cache back to exactly `new_seq_len` positions,
    /// discarding everything after. Used to reject speculatively
    /// decoded draft tokens that turned out wrong: their K/V were
    /// already pushed during batched verification, and rejection means
    /// removing them so the next real decode step continues from the
    /// last *accepted* position, not the last *attempted* one. The
    /// target is in POSITIONS.
    ///
    /// A windowed cache can only roll back into rows it still holds, and
    /// only as far as leaves the window the next query reads still
    /// resident ([`Self::can_truncate_to`]). Further back names a
    /// position this cache dropped, or leaves a hole the next query
    /// would attend across, and there is no honest thing to return for
    /// either. So it stops, rather than silently answering the next
    /// token out of a shorter history than the model reads.
    ///
    /// Unreachable for a cache that has not been armed by
    /// [`Self::arm_window`]: `rows == positions` there, so every target
    /// at or below `positions` is a row it holds.
    ///
    /// Panics when it would keep rows that only the Metal device holds:
    /// this cuts the host's rows and no other. `Decoder::truncate_kv`
    /// cuts both. When the host's rows are real it lets the device copy
    /// go, and the next forward uploads them.
    pub fn truncate(&mut self, new_seq_len: usize) {
        assert!(
            !self.needs_the_device_to(new_seq_len),
            "KvCache::truncate to {new_seq_len} positions would keep rows that are only on the \
             Metal device. {INSTEAD}."
        );
        let cuts = new_seq_len < self.positions || self.device_is_ahead();
        self.truncate_with_device(new_seq_len);
        if cuts {
            self.forget_device_rows();
        }
    }

    /// [`Self::truncate`] for a caller that cuts the device's rows to
    /// match, or replaces the placeholders: `Decoder::truncate_kv` and
    /// the Metal catch-up. Placeholders it keeps stay placeholders.
    pub fn truncate_with_device(&mut self, new_seq_len: usize) {
        assert!(
            new_seq_len <= self.positions,
            "truncate target {new_seq_len} must not exceed current seq_len {}",
            self.positions
        );
        let rows = self.rows();
        let dropped = self.positions - new_seq_len;
        assert!(
            self.recurrent.is_some() || self.can_truncate_with_device(new_seq_len),
            "truncate target {new_seq_len} is {dropped} positions back but only {rows} rows \
             are resident: this cache evicted behind a {:?} window (#61), and what is left \
             would not cover the window the next query reads. A caller that rolls back asks \
             `rollback_limit` before it writes, or `can_truncate_to` before it truncates; \
             FRINK_KV_WINDOW=0 keeps every row for a workload that needs more.",
            self.window.map(|w| w.window())
        );
        assert!(
            self.can_truncate_with_device(new_seq_len),
            "truncate target {new_seq_len} on a cache holding a recurrent state at {} positions: \
             a Mamba state is a reduction over the whole prefix and cannot be rolled back to a \
             middle position (`crate::recurrent_state`); the caller should have asked \
             `can_truncate_to` or been fenced off a recurrent model",
            self.positions
        );
        if new_seq_len == 0 {
            self.recurrent = None;
        }
        let keep_rows = rows.saturating_sub(dropped);
        self.k.truncate(keep_rows * self.k_width());
        self.v.truncate(keep_rows * self.v_width());
        self.positions = new_seq_len;
        self.lag.cut_to(new_seq_len);
        self.device_from = self.device_from.filter(|&from| from < keep_rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two real rows, then two that a device holds.
    fn half_on_device() -> KvCache {
        let mut c = KvCache::new(1, 2);
        for p in 1..3 {
            c.push(&[p as f32; 2], &[p as f32; 2]).unwrap();
        }
        c.advance_on_device(1).unwrap();
        c.advance_on_device(1).unwrap();
        c
    }

    /// Sabotage: let `needs_the_device_to` answer `false`; the cut to 3
    /// is then allowed.
    #[test]
    fn only_a_cut_that_keeps_a_placeholder_refuses() {
        let c = half_on_device();
        assert_eq!(
            (0..=4).map(|n| c.can_truncate_to(n)).collect::<Vec<_>>(),
            [true, true, true, false, true]
        );
        assert!(c.can_truncate_with_device(3));
        let mut real = c.clone();
        real.truncate(2);
        assert_eq!(real.k_rows().to_f32_vec(), [1.0, 1.0, 2.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "Decoder::truncate_kv")]
    fn a_cut_among_the_placeholders_names_the_call_to_use() {
        half_on_device().truncate(3);
    }

    #[test]
    #[should_panic(expected = "sync_metal_attn_kv_to_host")]
    fn reading_placeholders_names_the_call_to_use() {
        let mut c = half_on_device();
        c.truncate_with_device(3);
        c.clone().k_rows();
    }

    /// Real values in their place make it an ordinary cache again.
    #[test]
    fn rewritten_rows_are_real() {
        let mut c = half_on_device();
        c.rewrite_from(2, |c| {
            c.push(&[3.0; 2], &[3.0; 2]).unwrap();
            c.push(&[4.0; 2], &[4.0; 2]).unwrap();
        });
        assert_eq!(c.v_rows().to_f32_vec()[4..], [3.0, 3.0, 4.0, 4.0]);
        c.truncate(3);
        assert_eq!(c.positions(), 3);
    }
}
