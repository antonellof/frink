//! How many rows a sliding-window (SWA) layer's KV cache keeps, and
//! when it drops the ones behind the window.
//!
//! A sliding layer only ever reads the most recent `window` positions,
//! so a cache that keeps every position pays for rows no query reads.
//! [`KvWindow`] is the one statement of which rows are kept: the
//! contiguous cache (`frink_core::cache::KvCache`) calls it to evict and
//! the budget (`frink_models::kv_budget`) calls it to price, so the two
//! cannot disagree about what is resident.

/// How many rows a *contiguous* windowed KV cache keeps resident, and
/// when it drops the ones behind the window.
///
/// This is the answer for `frink_core::cache::KvCache`, where the
/// eviction unit is a row and the only thing stopping a per-token drain
/// is arithmetic.
///
/// # Why there is slack
///
/// Dropping exactly one row per push moves every remaining row down by
/// one every single token: `window * n_kv_heads * head_dim` floats per
/// layer per token, about a megabyte per token per layer on Gemma-3-4B.
/// So the cache is allowed to run `slack` rows past the window and then
/// drops `slack + 1` at once, which amortises the move to roughly
/// `window / (slack + 1)` rows per token.
///
/// # Why this is a type and not two lines in `push`
///
/// The store keeps these rows and the budget
/// (`frink_models::kv_budget`) has to price exactly what the store
/// keeps. #33 is the record of what happens when those two are separate
/// statements of the same rule: the budget capped a sliding layer that
/// no store ever capped, `-c auto` approved a context that did not fit,
/// and the failure arrived as an OOM. [`KvWindow::rows_after`] is the
/// single rule; the store calls it to decide and the budget calls it to
/// price, so there is nothing left for them to disagree about.
///
/// # Why there is a rollback reserve
///
/// Speculative decoding writes a block of draft rows, reads them back,
/// and then truncates the ones it rejected. A cache that has just
/// drained down to exactly `window` rows cannot do that: rolling back
/// `d` positions leaves `window - d` rows, and the next query, which
/// reads `window - 1` rows behind itself, would silently read `d - 1`
/// fewer than the model asks for. So a drain never takes the cache below
/// `window + reserve` rows, which is what makes rolling back up to
/// [`Self::max_rollback`] positions safe at every phase of the cycle.
/// The reserve sits inside the slack, so it costs no memory: the peak
/// is still `window + slack`, and only the drain gets more frequent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvWindow {
    window: usize,
    slack: usize,
    /// Rows above `window` a drain keeps, so a rollback of up to
    /// `reserve + 1` positions still leaves every row the next query
    /// reads. Never more than `slack`; see [`Self::with_reserve`].
    reserve: usize,
}

impl KvWindow {
    /// `None` for a zero window: a query that attends to nothing is not
    /// a model, and a model without sliding-window attention has no
    /// window at all rather than a window of zero.
    ///
    /// No rollback reserve: [`Self::with_reserve`] adds one.
    pub fn new(window: usize, slack: usize) -> Option<Self> {
        (window > 0).then_some(KvWindow {
            window,
            slack,
            reserve: 0,
        })
    }

    /// The same window, draining no lower than `window + reserve` rows.
    ///
    /// `None` when the reserve does not fit inside the slack: a drain
    /// has to drop at least one row, and a reserve above the slack would
    /// either make the peak exceed `window + slack`, which the budget
    /// prices as the ceiling, or make the drain drop nothing at all.
    pub fn with_reserve(self, reserve: usize) -> Option<Self> {
        (reserve <= self.slack).then_some(KvWindow { reserve, ..self })
    }

    /// The window a caller gets when it has no opinion: half a window of
    /// slack, so the cache peaks at 1.5x the window, and half of that
    /// slack held back as the rollback reserve, so a speculative block
    /// of up to a quarter window can be rejected without a hole in the
    /// history. The drain still moves a handful of rows per token
    /// instead of `window` of them.
    pub fn with_default_slack(window: usize) -> Option<Self> {
        let slack = (window / 2).max(1);
        Self::new(window, slack)?.with_reserve(slack / 2)
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn slack(&self) -> usize {
        self.slack
    }

    pub fn reserve(&self) -> usize {
        self.reserve
    }

    /// The rows this cache must still hold behind a query it is about to
    /// answer at `positions`: the `window - 1` before it, or every one
    /// there is when the sequence is shorter than that. A cache holding
    /// fewer answers out of a history with a hole in it.
    pub fn rows_needed_at(&self, positions: usize) -> usize {
        positions.min(self.window - 1)
    }

    /// How many positions written from now on a truncate may roll back,
    /// at any phase of the drain cycle, and still leave
    /// [`Self::rows_needed_at`] resident. `reserve + 1`: a drain never
    /// leaves fewer than `window + reserve` rows once it has started, and
    /// the next query needs `window - 1`.
    pub fn max_rollback(&self) -> usize {
        self.reserve + 1
    }

    /// The most rows this window ever leaves resident.
    pub fn max_rows(&self) -> usize {
        self.window + self.slack
    }

    /// The most rows a cache evicting behind this window ever holds at
    /// once over a sequence of `positions`, between a forward's pushes
    /// and the eviction after it: what a store that cannot grow
    /// mid-forward (the KV pool, #61) must reserve up front.
    ///
    /// Two forwards bound it, given that the holder evicts after every
    /// forward ([`Self::rows_after`] rows are left, at most
    /// [`Self::max_rows`]):
    ///
    /// - the prompt's, which pushes `prompt` rows into an empty cache
    ///   (the server's private path forwards the prompt as one batch);
    /// - every later one, which pushes at most [`Self::max_rollback`]
    ///   rows on top of `max_rows`: one for a decode step, and a
    ///   speculative block no longer than the rollback limit, which
    ///   every speculative caller bounds its block by.
    ///
    /// Never above `positions`, since a cache cannot hold a row that was
    /// never pushed. llama.cpp's SWA cache is sized the same way:
    /// `n_swa + n_ubatch` cells (`llama-kv-cache-iswa.cpp`), the window
    /// plus the largest batch one forward writes.
    pub fn peak_rows(&self, positions: usize, prompt: usize) -> usize {
        let decode = self.max_rows() + self.max_rollback();
        prompt.max(decode).min(positions)
    }

    /// **The rule.** Rows resident once the sequence has consumed
    /// `positions` positions and the holder has evicted at every step.
    ///
    /// Grows one per position up to `window + slack`, then drops back to
    /// `window + reserve` and climbs again, so the resident count cycles
    /// through `[window + reserve, window + slack]` with period
    /// `slack - reserve + 1`.
    ///
    /// The invariant every reader depends on is
    /// `rows_after(p) >= min(p, window)`: the rows kept are always at
    /// least the last `window` positions, which is exactly the set a
    /// windowed attention kernel reads. Everything above that is slack
    /// the kernel skips, so evicting can only ever change *where* a row
    /// sits, never *whether* it is read. That is why turning eviction on
    /// is token-identical rather than approximately so, and it is
    /// asserted in this module's tests rather than argued here.
    pub fn rows_after(&self, positions: usize) -> usize {
        let peak = self.window + self.slack;
        if positions <= peak {
            return positions;
        }
        let floor = self.window + self.reserve;
        floor + (positions - peak - 1) % (peak - floor + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window of zero would mean a query attends to nothing.
    #[test]
    fn a_zero_window_is_not_a_window() {
        assert!(KvWindow::new(0, 4).is_none());
        assert!(KvWindow::with_default_slack(0).is_none());
        assert!(KvWindow::new(1, 0).is_some());
    }

    /// The closed form must agree with the loop it stands for.
    ///
    /// `rows_after` is a formula and the store is a loop that pushes one
    /// row and drops back to the formula's answer. Two statements of one
    /// rule is this repo's dominant bug shape, so the formula is checked
    /// against a simulation of the loop rather than against hand-written
    /// numbers that were themselves derived from the formula.
    #[test]
    fn the_closed_form_matches_a_step_by_step_simulation() {
        for (window, slack, reserve) in shapes() {
            {
                let w = KvWindow::new(window, slack)
                    .and_then(|w| w.with_reserve(reserve))
                    .expect("positive window, reserve inside the slack");
                let mut rows = 0usize;
                for positions in 1..=200usize {
                    // What the store does: append one row, then drop
                    // back to whatever the rule allows.
                    rows += 1;
                    rows = rows.min(w.rows_after(positions));
                    assert_eq!(
                        rows,
                        w.rows_after(positions),
                        "window {window} slack {slack} reserve {reserve} at {positions} positions"
                    );
                }
            }
        }
    }

    /// The property attention depends on, and the only reason evicting
    /// is allowed to be token-identical: whatever else it drops, a
    /// windowed cache still holds the last `min(positions, window)`
    /// positions.
    #[test]
    fn the_last_window_positions_are_always_still_resident() {
        for (window, slack, reserve) in shapes() {
            {
                let w = KvWindow::new(window, slack)
                    .and_then(|w| w.with_reserve(reserve))
                    .expect("positive window, reserve inside the slack");
                for positions in 0..=200usize {
                    let rows = w.rows_after(positions);
                    assert!(
                        rows >= positions.min(window),
                        "window {window} slack {slack} at {positions}: kept {rows} rows, \
                         which is fewer than the {} the kernel reads",
                        positions.min(window)
                    );
                    assert!(rows <= positions, "cannot keep rows that were never pushed");
                    assert!(rows <= w.max_rows(), "resident rows must stay bounded");
                }
            }
        }
    }

    /// Every (window, slack, reserve) the formula tests sweep: the reserve
    /// runs from none to the whole slack, which is the range
    /// [`KvWindow::with_reserve`] accepts.
    fn shapes() -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for window in 1..=9usize {
            for slack in 0..=7usize {
                for reserve in 0..=slack {
                    out.push((window, slack, reserve));
                }
            }
        }
        out
    }

    /// A reserve above the slack is refused: the drain would have to
    /// drop nothing, or the peak would pass the `window + slack` the
    /// budget prices as the ceiling.
    #[test]
    fn a_reserve_larger_than_the_slack_is_refused() {
        let w = KvWindow::new(8, 3).expect("positive window");
        assert!(w.with_reserve(3).is_some());
        assert!(w.with_reserve(4).is_none());
    }

    /// **The rollback guarantee**, which is what lets a speculative
    /// decoder write a draft block into a draining cache and reject it.
    ///
    /// At every phase of the cycle, a cache that has followed the rule
    /// and is then rolled back by up to `max_rollback` positions still
    /// holds the `window - 1` rows behind the next query. Swept against
    /// the formula the store follows rather than against hand-picked
    /// numbers. Sabotaged by making `max_rollback` return `reserve + 2`,
    /// this goes red on the first window that drains.
    #[test]
    fn rolling_back_up_to_max_rollback_never_leaves_a_hole_in_the_window() {
        for (window, slack, reserve) in shapes() {
            let w = KvWindow::new(window, slack)
                .and_then(|w| w.with_reserve(reserve))
                .expect("positive window, reserve inside the slack");
            for positions in 0..=120usize {
                let rows = w.rows_after(positions);
                for back in 0..=w.max_rollback().min(positions) {
                    let target = positions - back;
                    assert!(
                        rows - back >= w.rows_needed_at(target),
                        "window {window} slack {slack} reserve {reserve}: rolling back {back} \
                         from {positions} leaves {} rows, the next query reads {}",
                        rows - back,
                        w.rows_needed_at(target)
                    );
                }
            }
        }
    }

    /// The default window keeps a real reserve, so the server's prompt
    /// lookup drafter (five tokens) can speculate on any window of 24 or
    /// more, and the peak is still the 1.5x window the budget prices.
    #[test]
    fn the_default_window_reserves_a_quarter_window_inside_its_slack() {
        let w = KvWindow::with_default_slack(1024).expect("positive window");
        assert_eq!(w.slack(), 512);
        assert_eq!(w.reserve(), 256);
        assert_eq!(w.max_rows(), 1536);
        assert_eq!(w.max_rollback(), 257);
        assert!(KvWindow::with_default_slack(24).unwrap().max_rollback() >= 5);
        // The smallest windows still build: a reserve of zero is legal.
        assert_eq!(KvWindow::with_default_slack(1).unwrap().max_rollback(), 1);
    }

    /// `peak_rows` against the loop it bounds: a prompt pushed in one
    /// batch, then forwards of every length up to the rollback limit,
    /// each followed by the eviction the holder runs, and rollbacks of
    /// rejected blocks. The rows held between a push and its eviction
    /// never pass the bound. Sabotaged by dropping `max_rollback` from
    /// the decode term, this goes red on the first block longer than
    /// one row past a full window.
    #[test]
    fn no_forward_holds_more_rows_than_peak_rows() {
        for (window, slack, reserve) in shapes() {
            let w = KvWindow::new(window, slack)
                .and_then(|w| w.with_reserve(reserve))
                .expect("positive window, reserve inside the slack");
            for prompt in [0usize, 1, window, window + slack + 3, 40] {
                let total = prompt + 120;
                let bound = w.peak_rows(total, prompt.max(1));
                let (mut positions, mut rows) = (prompt.max(1), prompt.max(1));
                assert!(rows <= bound, "the prompt alone passed {bound}");
                rows = rows.min(w.rows_after(positions));
                let mut block = 1;
                while positions + block <= total {
                    // The push, before any eviction: the peak.
                    rows += block;
                    positions += block;
                    assert!(
                        rows <= bound,
                        "window {window} slack {slack} reserve {reserve} prompt {prompt}: \
                         {rows} rows after a {block}-row forward, bound {bound}"
                    );
                    rows = rows.min(w.rows_after(positions));
                    // Every other block is rejected but its first row,
                    // as a speculative verify does.
                    if block > 1 && positions % 2 == 0 {
                        rows -= block - 1;
                        positions -= block - 1;
                    }
                    block = block % w.max_rollback() + 1;
                }
            }
        }
    }

    /// The point of the whole exercise: resident rows STOP GROWING.
    #[test]
    fn a_windowed_layer_stops_growing_while_positions_do_not() {
        let w = KvWindow::with_default_slack(1024).expect("positive window");
        assert_eq!(w.rows_after(512), 512);
        assert!(w.rows_after(32_768) <= w.max_rows());
        assert_eq!(w.max_rows(), 1024 + 512);
        // 21x fewer rows than positions at a 32k context.
        assert!(w.rows_after(32_768) * 20 < 32_768);
    }

    /// Slack is what makes the drain a block move instead of a per-token
    /// one: with `slack` rows of headroom the cache only actually drops
    /// rows once every `slack + 1` positions.
    #[test]
    fn rows_are_dropped_once_per_slack_plus_one_positions() {
        let w = KvWindow::new(8, 3).expect("positive window");
        let drops = (1..=400usize)
            .filter(|p| w.rows_after(*p) < w.rows_after(p - 1) + 1)
            .count();
        // The first drop is at position 12 (the first that would take
        // the cache past `window + slack` = 11), then one every
        // `slack + 1` = 4 positions.
        assert_eq!(drops, (400 - 12) / 4 + 1);
        // The same statement the other way round: 400 positions cost 98
        // block moves, not 400 per-token ones.
        assert!(drops * 4 <= 400);
    }
}
