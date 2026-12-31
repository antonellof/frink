//! How far a cache's slots run ahead of the RoPE position its next row
//! takes (docs/plans/multimodal.md, step 6).
//!
//! A token advances both by one. An image does not: its `nx * ny` rows
//! take `nx * ny` slots and advance the position by `max(nx, ny)`
//! (`mtmd_image_tokens_get_n_pos`), so after it every later row sits
//! `nx * ny - max(nx, ny)` slots past its position. The host bodies
//! never need the difference (they rotate at the position the caller
//! passes and attend over the rows they hold), but a device KV mirror
//! does: it holds rows, and decides whether it holds THIS sequence up to
//! the token in hand by comparing its row count with that token's
//! position. That check reads `pos + position_lag()`, so a text-only
//! sequence (lag 0) is compared exactly as before.

use super::KvCache;

/// The lag after each image, with the slots held when it was set: what a
/// cut back past an image must return to. Empty for a text-only sequence,
/// so it costs a token nothing.
#[derive(Clone, Debug, Default)]
pub(super) struct Lag(Vec<Mark>);

#[derive(Clone, Copy, Debug)]
struct Mark {
    /// Slots held when the image ended.
    slots: usize,
    lag: usize,
}

impl Lag {
    pub(super) fn now(&self) -> usize {
        self.0.last().map_or(0, |m| m.lag)
    }

    /// The next row goes at position `next`, with `slots` held
    /// ([`KvCache::resume_at`]).
    pub(super) fn resume_at(&mut self, slots: usize, next: usize) {
        assert!(
            next <= slots,
            "resume at position {next}, but the cache holds {slots} slots"
        );
        self.cut_to(slots);
        self.0.push(Mark {
            slots,
            lag: slots - next,
        });
    }

    /// Forgets every image that ended past `slots`.
    pub(super) fn cut_to(&mut self, slots: usize) {
        let kept = self.0.partition_point(|m| m.slots <= slots);
        self.0.truncate(kept);
    }
}

impl KvCache {
    /// Slots this cache holds past the RoPE position its next row takes:
    /// zero for a sequence without embedding rows.
    #[inline]
    pub fn position_lag(&self) -> usize {
        self.lag.now()
    }

    /// Records that the next row this cache takes is at RoPE position
    /// `next`: what `mtmd_helper_eval_chunks` hands back as `new_n_past`
    /// after an image, which the cache cannot work out from the rows it
    /// was given.
    ///
    /// [`Self::truncate`] undoes it for every image it cuts into or off,
    /// and [`Self::clear`] for all of them. A cut inside an image leaves
    /// the lag from before that image: no token can follow there, because
    /// an image's rows are one unit.
    ///
    /// Panics if `next` is past the slots held: a position ahead of
    /// every row would leave a gap the next token attends across.
    pub fn resume_at(&mut self, next: usize) {
        self.lag.resume_at(self.positions, next);
    }

    /// Replaces every row from position `from` on with the ones `push`
    /// appends: the same sequence, with its real values. What a Metal
    /// catch-up does to placeholder rows, and the one cut that keeps the
    /// lag of an image it goes back past, because the image's rows come
    /// back. A recurrent state stays too: it already counts these
    /// positions, and a layer that attends beside its state space
    /// (Falcon-H1) holds both in one cache.
    ///
    /// Panics if `push` leaves fewer positions than there were.
    pub fn rewrite_from(&mut self, from: usize, push: impl FnOnce(&mut Self)) {
        let (positions, lag) = (self.positions, self.lag.clone());
        let recurrent = self.recurrent.take();
        self.truncate_with_device(from);
        push(self);
        assert!(
            self.positions >= positions,
            "{positions} positions were rewritten with {}",
            self.positions
        );
        self.lag = lag;
        self.recurrent = recurrent;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pushed(n: usize) -> KvCache {
        let mut c = KvCache::new(1, 2);
        for i in 0..n {
            c.push(&[i as f32; 2], &[i as f32; 2]).unwrap();
        }
        c
    }

    /// The rows of a sequence's first token are caught up from position
    /// 0, where [`KvCache::truncate`] would start a new sequence and drop
    /// the state that token left (#947: Falcon-H1 on Metal).
    ///
    /// Sabotage: leave `recurrent` where it is in `rewrite_from`; the
    /// first case goes red, and the second panics in `truncate`.
    #[test]
    fn a_rewrite_keeps_the_recurrent_state() {
        for (held, from) in [(0, 0), (4, 0), (4, 2)] {
            let mut c = pushed(held);
            let mut state = crate::recurrent_state::RecurrentState::zeros(1, 1);
            state.ssm[0] = 7.0;
            c.recurrent = Some(state);
            c.rewrite_from(from, |c| {
                for _ in from..=held {
                    c.push(&[1.0; 2], &[1.0; 2]).unwrap();
                }
            });
            assert_eq!(c.positions(), held + 1);
            let kept = c.recurrent.as_ref().map(|r| r.ssm[0]);
            assert_eq!(kept, Some(7.0), "{held} rows, from {from}");
        }
    }

    /// The lag is set once, after an image, and every token after it
    /// keeps it: a push advances the slots and the position together.
    /// A clone is the same sequence and carries it; `clear` starts a new
    /// one and drops it.
    ///
    /// Sabotage: reset the lag in `push_rows` / `append_rows`; the
    /// second assertion goes red.
    #[test]
    fn the_lag_an_image_leaves_survives_every_token_after_it() {
        // 3 tokens, then a 4 by 3 image (12 rows, 4 positions).
        let mut c = pushed(15);
        assert_eq!(c.position_lag(), 0);
        c.resume_at(3 + 4);
        assert_eq!(c.position_lag(), 8);
        c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        c.advance_len(2).unwrap();
        assert_eq!((c.positions(), c.position_lag()), (18, 8));
        assert_eq!(c.clone().position_lag(), 8);
        c.clear();
        assert_eq!(c.position_lag(), 0);
    }

    /// After several images the lag is the sum of what each one's rows
    /// ran ahead of its positions, as llama-server's
    /// `server_tokens::pos_next` sums `n_tokens - n_pos` over every media
    /// chunk: `resume_at` sets it from the slots, so the second image
    /// does not replace the first's share or count it twice.
    ///
    /// Sabotage: `self.position_lag += self.positions - next`; the
    /// second assertion reads 32.
    #[test]
    fn the_lag_after_several_images_is_their_sum() {
        // 3 tokens, a 4 by 3 image (12 rows, 4 positions): lag 8.
        let mut c = pushed(15);
        c.resume_at(3 + 4);
        assert_eq!(c.position_lag(), 8);
        // 1 token, then a 3 by 8 image (24 rows, 8 positions): 16 more.
        for _ in 0..25 {
            c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        }
        c.resume_at(7 + 1 + 8);
        assert_eq!(c.position_lag(), 8 + 16);
        // Two adjacent images, no token between: 5 by 2, then 2 by 5.
        for _ in 0..10 {
            c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        }
        c.resume_at(16 + 5);
        for _ in 0..10 {
            c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        }
        c.resume_at(21 + 5);
        assert_eq!((c.positions(), c.position_lag()), (60, 8 + 16 + 5 + 5));
    }

    /// The Metal catch-up cuts a placeholder suffix and pushes the real
    /// rows back (`catch_up_host_kv_from_metal`), and the sequence after
    /// it is the one before it, its image included.
    ///
    /// Sabotage: do not restore `lag` in `rewrite_from`; it reads 0.
    #[test]
    fn a_rewrite_past_an_image_keeps_the_lag() {
        let mut c = pushed(15);
        c.resume_at(7);
        c.rewrite_from(3, |c| {
            for _ in 0..13 {
                c.push(&[1.0; 2], &[1.0; 2]).unwrap();
            }
        });
        assert_eq!((c.positions(), c.position_lag()), (16, 8));
    }

    /// A cut back past an image takes its lag with it, so what is pushed
    /// next lands where the shorter sequence says: text, A, text, B cut
    /// back to before B has A's lag, and cut back to before A has none.
    ///
    /// Sabotage: drop `lag.cut_to` from `truncate`; the first cut still
    /// reads 24.
    #[test]
    fn a_truncate_undoes_the_lag_of_each_image_it_cuts_off() {
        // 3 tokens, 12 rows over 4 positions, 2 tokens, 24 over 8, 1.
        let mut c = pushed(15);
        c.resume_at(7);
        for _ in 0..26 {
            c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        }
        c.resume_at(7 + 2 + 8);
        c.push(&[0.0; 2], &[0.0; 2]).unwrap();
        let lag_at = |len: usize| {
            let mut cut = c.clone();
            cut.truncate(len);
            cut.position_lag()
        };
        assert_eq!(lag_at(42), 24);
        assert_eq!(lag_at(41), 24, "right after B");
        assert_eq!(lag_at(40), 8, "inside B");
        assert_eq!(lag_at(17), 8, "right before B");
        assert_eq!(lag_at(15), 8, "right after A");
        assert_eq!(lag_at(3), 0, "right before A");
        assert_eq!(lag_at(0), 0);
    }

    #[test]
    #[should_panic(expected = "resume at position 16")]
    fn a_position_past_every_slot_is_refused() {
        pushed(15).resume_at(16);
    }
}
