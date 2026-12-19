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

impl KvCache {
    /// Slots this cache holds past the RoPE position its next row takes:
    /// zero for a sequence without embedding rows.
    #[inline]
    pub fn position_lag(&self) -> usize {
        self.position_lag
    }

    /// Records that the next row this cache takes is at RoPE position
    /// `next`: what `mtmd_helper_eval_chunks` hands back as `new_n_past`
    /// after an image, which the cache cannot work out from the rows it
    /// was given.
    ///
    /// Kept by [`Self::truncate`] (which is how a Metal prefill's
    /// placeholder rows are replaced by the real ones, a cut and a push
    /// back of the same count) and reset by [`Self::clear`]. No caller
    /// rolls a cache back into an image: drafting and prefix caching
    /// are refused beside one.
    ///
    /// Panics if `next` is past the slots held: a position ahead of
    /// every row would leave a gap the next token attends across.
    pub fn resume_at(&mut self, next: usize) {
        assert!(
            next <= self.positions,
            "resume at position {next}, but the cache holds {} slots",
            self.positions
        );
        self.position_lag = self.positions - next;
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

    /// A truncate keeps the lag: the Metal catch-up cuts a placeholder
    /// suffix and pushes the real rows back (`catch_up_host_kv_from_
    /// metal`), and the sequence after it is the one before it.
    #[test]
    fn a_truncate_and_push_back_keeps_the_lag() {
        let mut c = pushed(15);
        c.resume_at(7);
        c.truncate(3);
        for _ in 0..12 {
            c.push(&[1.0; 2], &[1.0; 2]).unwrap();
        }
        assert_eq!((c.positions(), c.position_lag()), (15, 8));
    }

    #[test]
    #[should_panic(expected = "resume at position 16")]
    fn a_position_past_every_slot_is_refused() {
        pushed(15).resume_at(16);
    }
}
