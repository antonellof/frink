//! The drafting loop of a small autoregressive head that reads the
//! target's stream: an MTP head ([`crate::mtp`]) or an EAGLE-3 draft
//! ([`crate::eagle3`]).
//!
//! llama.cpp writes it twice (`common_speculative_impl_draft_mtp` with a
//! single head, `common_speculative_impl_draft_eagle3`). Both read each
//! token beside a row of the one before it, the target's for a token the
//! target has seen and the head's own for one the head drafted. What the
//! rows are, and where the head keeps them, is the [`StreamHead`]'s.

use crate::sampling::usable_row::UnusableRow;
use std::borrow::Cow;
use std::collections::VecDeque;

use crate::sampler_chain::Candidates;
use crate::speculative::Drafter;

/// Candidates a draft's probability is taken over
/// (`sparams.top_k = 10`).
const DRAFT_TOP_K: usize = 10;

/// Committed rows kept behind the newest, for a caller that shows a block
/// before it is verified and takes back the rejected end
/// ([`HeadDrafter::rollback`]).
pub(crate) const KEPT_ROWS: usize = 128;

/// The likeliest token of a drafter's row and its logit, `None` where the
/// drafter gives it less than `p_min` (`common_speculative_impl_draft_mtp`,
/// `draft()`). `Err` where the row, which follows the token at `position`,
/// has no likeliest token to speak of ([`crate::sampling::usable_row`]).
pub(crate) fn likeliest(
    logits: &[f32],
    p_min: f32,
    position: usize,
) -> Result<Option<(usize, f32)>, UnusableRow> {
    UnusableRow::check(logits, position, true)?;
    let mut candidates = Candidates::new(logits);
    candidates.top_k(DRAFT_TOP_K);
    let token = candidates.top();
    Ok((candidates.top_probability() >= p_min).then(|| (token, logits[token])))
}

/// A head a [`HeadDrafter`] drives. Positions are the tokens' own.
pub trait StreamHead {
    type Kv;

    /// The target layers it reads
    /// ([`crate::decoder::Decoder::forward_batch_with_taps`]).
    fn target_layers(&self) -> &[usize];
    /// Values in a row.
    fn width(&self) -> usize;
    fn new_kv(&self) -> Self::Kv;
    /// Leaves the KV of tokens `0..len`.
    fn truncate(&self, kv: &mut Self::Kv, len: usize);
    /// The rows the next tokens are read beside, from the target's
    /// features at these ones.
    fn target_rows<'a>(&self, features: &'a [Vec<f32>]) -> Cow<'a, [Vec<f32>]>;
    /// The head's row of each token from `start_pos` on, each beside the
    /// row of the token before it. `None` once the device has failed one of
    /// this KV's batches: the sequence is drafted for no more.
    fn forward<'a>(
        &self,
        tokens: &[usize],
        before: impl Iterator<Item = &'a [f32]>,
        start_pos: usize,
        kv: &mut Self::Kv,
    ) -> Option<Vec<Vec<f32>>>;
    /// The target's vocabulary after one of the head's rows, `None` as
    /// [`Self::forward`].
    fn logits(&self, row: &[f32]) -> Option<Vec<f32>>;
}

/// A head whose KV a second sequence can go on from.
///
/// Not `H::Kv: Clone`: a cache's clone copies its host rows, which are
/// placeholders after a fused Metal prefill, and the copy drafted after a
/// prompt of zeros.
pub trait ForkHead: StreamHead + Clone {
    fn fork_kv(&self, kv: &mut Self::Kv) -> Self::Kv;
}

/// The two rows of one position the target has decoded.
#[derive(Clone)]
struct Followed {
    /// The target's own, which the next token is read beside.
    target: Vec<f32>,
    /// The head's, which its logits come from.
    head: Vec<f32>,
}

/// One sequence's draft state over a head. No `Clone`:
/// [`HeadDrafter::fork`] copies it.
pub struct HeadDrafter<H: StreamHead> {
    head: H,
    kv: H::Kv,
    /// Positions the target decoded and this head followed.
    len: usize,
    /// The newest of them, oldest first.
    rows: VecDeque<Followed>,
    /// The head cannot follow the target any more: the target went on from
    /// a position it never saw, or the device failed one of its batches.
    lost: bool,
    n_max: usize,
    p_min: f32,
}

impl<H: StreamHead> HeadDrafter<H> {
    /// Drafts up to `n_max` tokens a round, and stops at one the head
    /// itself gives less than `p_min`.
    pub fn new(head: H, n_max: usize, p_min: f32) -> Self {
        HeadDrafter {
            kv: head.new_kv(),
            head,
            len: 0,
            rows: VecDeque::new(),
            lost: false,
            n_max,
            p_min,
        }
    }

    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// A drafter that goes on from where this one is: how `n` completions
    /// of one prompt each get one that has seen it.
    pub fn fork(&mut self) -> Self
    where
        H: ForkHead,
    {
        HeadDrafter {
            kv: self.head.fork_kv(&mut self.kv),
            head: self.head.clone(),
            len: self.len,
            rows: self.rows.clone(),
            lost: self.lost,
            n_max: self.n_max,
            p_min: self.p_min,
        }
    }

    /// The target took back everything from position `len` on.
    pub fn rollback(&mut self, len: usize) {
        if len < self.len {
            self.head.truncate(&mut self.kv, len);
            self.rows
                .truncate(self.rows.len().saturating_sub(self.len - len));
            self.len = len;
        }
    }

    /// The target's row a token at `self.len` is read beside. Zeros for
    /// the first token (`pending_h`), and after a rollback past every kept
    /// row, which costs a draft and never an answer.
    fn before(&self) -> Vec<f32> {
        match self.rows.back() {
            Some(row) => row.target.clone(),
            None => vec![0.0; self.head.width()],
        }
    }

    /// Drafts after `anchor`, the token at `anchor_pos`, each token with
    /// its logit. The target may have decoded the anchor or not: the
    /// server's loop has, and the head's row for it is then at hand.
    pub fn draft_after(
        &mut self,
        anchor: usize,
        anchor_pos: usize,
        max_len: usize,
    ) -> Result<Vec<(usize, f32)>, UnusableRow> {
        let budget = self.n_max.min(max_len);
        if budget == 0 || self.lost {
            return Ok(Vec::new());
        }
        let mut h = if anchor_pos == self.len {
            let before = self.before();
            match self.step(anchor, &before, anchor_pos) {
                Some(h) => h,
                None => return Ok(Vec::new()),
            }
        } else if anchor_pos + 1 == self.len {
            match self.rows.back() {
                Some(row) => row.head.clone(),
                None => return Ok(Vec::new()),
            }
        } else {
            return Ok(Vec::new());
        };
        let mut draft = Vec::with_capacity(budget);
        let unusable = loop {
            let Some(logits) = self.head.logits(&h) else {
                self.lost = true;
                break None;
            };
            let (token, score) = match likeliest(&logits, self.p_min, anchor_pos + draft.len()) {
                Ok(Some(chosen)) => chosen,
                Ok(None) => break None,
                Err(why) => break Some(why),
            };
            draft.push((token, score));
            if draft.len() == budget {
                break None;
            }
            match self.step(token, &h, anchor_pos + draft.len()) {
                Some(next) => h = next,
                None => break None,
            }
        };
        self.head.truncate(&mut self.kv, self.len);
        unusable.map_or(Ok(draft), Err)
    }

    fn step(&mut self, token: usize, before: &[f32], pos: usize) -> Option<Vec<f32>> {
        let before = std::iter::once(before);
        let rows = self.head.forward(&[token], before, pos, &mut self.kv);
        self.lost |= rows.is_none();
        rows?.pop()
    }
}

impl<H: StreamHead> Drafter for HeadDrafter<H> {
    fn propose(
        &mut self,
        history: &[usize],
        _target_hidden: &[f32],
        max_len: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let Some(&anchor) = history.last() else {
            return Ok(Vec::new());
        };
        let draft = self.draft_after(anchor, self.len, max_len)?;
        Ok(draft.into_iter().map(|(token, _)| token).collect())
    }

    fn target_layers(&self) -> &[usize] {
        self.head.target_layers()
    }

    /// `process()`: the head reads what the target read, each token beside
    /// the target's row of the one before.
    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        debug_assert_eq!(tokens.len(), features.len());
        if start_pos > self.len {
            self.lost = true;
        }
        if self.lost || tokens.is_empty() {
            return;
        }
        self.rollback(start_pos);
        let target = self.head.target_rows(features);
        let first = self.before();
        let before = std::iter::once(first.as_slice())
            .chain(target.iter().map(Vec::as_slice))
            .take(tokens.len());
        let head = self.head.forward(tokens, before, start_pos, &mut self.kv);
        let Some(head) = head else {
            self.lost = true;
            return;
        };
        let newest = tokens.len().saturating_sub(KEPT_ROWS);
        let pairs = target[newest..].iter().zip(head.into_iter().skip(newest));
        self.rows.extend(pairs.map(|(target, head)| Followed {
            target: target.clone(),
            head,
        }));
        let stale = self.rows.len().saturating_sub(KEPT_ROWS);
        self.rows.drain(..stale);
        self.len = start_pos + tokens.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: drop the check from `likeliest`; red.
    #[test]
    fn a_heads_unusable_row_is_named_as_the_drafters() {
        let why = likeliest(&[1.0, f32::NAN], 0.0, 7).unwrap_err();
        assert!(why.drafter && why.position == 7, "{why}");
        assert_eq!(likeliest(&[1.0, 2.0], 0.0, 7), Ok(Some((1, 2.0))));
    }
}
