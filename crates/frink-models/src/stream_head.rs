//! The drafting loop of a small autoregressive head that reads the
//! target's stream: an MTP head ([`crate::mtp`]) or an EAGLE-3 draft
//! ([`crate::eagle3`]).
//!
//! llama.cpp writes it twice (`common_speculative_impl_draft_mtp` with a
//! single head, `common_speculative_impl_draft_eagle3`). Both read each
//! token beside a row of the one before it, the target's for a token the
//! target has seen and the head's own for one the head drafted. What the
//! rows are, and where the head keeps them, is the [`StreamHead`]'s.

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
const KEPT_ROWS: usize = 128;

/// A head a [`HeadDrafter`] drives. Positions are the tokens' own.
pub trait StreamHead {
    type Kv: Clone;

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
    /// row of the token before it.
    fn forward<'a>(
        &self,
        tokens: &[usize],
        before: impl Iterator<Item = &'a [f32]>,
        start_pos: usize,
        kv: &mut Self::Kv,
    ) -> Vec<Vec<f32>>;
    /// The target's vocabulary after one of the head's rows.
    fn logits(&self, row: &[f32]) -> Vec<f32>;
}

/// The two rows of one position the target has decoded.
#[derive(Clone)]
struct Followed {
    /// The target's own, which the next token is read beside.
    target: Vec<f32>,
    /// The head's, which its logits come from.
    head: Vec<f32>,
}

/// One sequence's draft state over a head.
#[derive(Clone)]
pub struct HeadDrafter<H: StreamHead> {
    head: H,
    kv: H::Kv,
    /// Positions the target decoded and this head followed.
    len: usize,
    /// The newest of them, oldest first.
    rows: VecDeque<Followed>,
    /// The target went on from a position this head never saw.
    gapped: bool,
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
            gapped: false,
            n_max,
            p_min,
        }
    }

    pub fn n_max(&self) -> usize {
        self.n_max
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
    ) -> Vec<(usize, f32)> {
        let budget = self.n_max.min(max_len);
        if budget == 0 || self.gapped {
            return Vec::new();
        }
        let mut h = if anchor_pos == self.len {
            let before = self.before();
            self.step(anchor, &before, anchor_pos)
        } else if anchor_pos + 1 == self.len {
            match self.rows.back() {
                Some(row) => row.head.clone(),
                None => return Vec::new(),
            }
        } else {
            return Vec::new();
        };
        let mut draft = Vec::with_capacity(budget);
        loop {
            let logits = self.head.logits(&h);
            let mut candidates = Candidates::new(&logits);
            candidates.top_k(DRAFT_TOP_K);
            if candidates.top_probability() < self.p_min {
                break;
            }
            let token = candidates.top();
            draft.push((token, logits[token]));
            if draft.len() == budget {
                break;
            }
            h = self.step(token, &h, anchor_pos + draft.len());
        }
        self.head.truncate(&mut self.kv, self.len);
        draft
    }

    fn step(&mut self, token: usize, before: &[f32], pos: usize) -> Vec<f32> {
        self.head
            .forward(&[token], std::iter::once(before), pos, &mut self.kv)
            .pop()
            .expect("one row in, one row out")
    }
}

impl<H: StreamHead> Drafter for HeadDrafter<H> {
    fn propose(&mut self, history: &[usize], _target_hidden: &[f32], max_len: usize) -> Vec<usize> {
        let Some(&anchor) = history.last() else {
            return Vec::new();
        };
        let draft = self.draft_after(anchor, self.len, max_len);
        draft.into_iter().map(|(token, _)| token).collect()
    }

    fn target_layers(&self) -> &[usize] {
        self.head.target_layers()
    }

    /// `process()`: the head reads what the target read, each token beside
    /// the target's row of the one before.
    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        debug_assert_eq!(tokens.len(), features.len());
        if start_pos > self.len {
            self.gapped = true;
        }
        if self.gapped || tokens.is_empty() {
            return;
        }
        self.rollback(start_pos);
        let target = self.head.target_rows(features);
        let first = self.before();
        let before = std::iter::once(first.as_slice())
            .chain(target.iter().map(Vec::as_slice))
            .take(tokens.len());
        let head = self.head.forward(tokens, before, start_pos, &mut self.kv);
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
