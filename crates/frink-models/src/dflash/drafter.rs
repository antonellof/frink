//! [`DFlashDrafter`]: a DFlash draft behind [`crate::speculative::Drafter`].

use crate::sampling::usable_row::UnusableRow;
use std::ops::Deref;
use std::sync::Arc;

use crate::decoder::Decoder;
use crate::draft_shape::HeadKv;
use crate::speculative::Drafter;

use super::config::DFlashError;
use super::forward::DFlashDraft;
use super::selector::read_out;

/// Drafts for one sequence of `target`.
///
/// The draft's KV holds the target's features for every committed
/// position, fed by [`Drafter::observe_target`] after each target
/// forward. A block is drafted at the position after them, from the
/// anchor (the last committed token, whose features the target has not
/// computed yet), exactly as `common_speculative_impl_draft_dflash`
/// drafts at `pos0` from `id_last`.
///
/// `Clone` copies the context, which is how `n` completions of one
/// prompt each get a drafter that has seen it; the weights are shared.
///
/// `T` is how the target is held: a borrow (`&Decoder`) for a caller
/// whose decoder outlives the drafter on its stack, or an
/// `Arc<Decoder>` for one that keeps the drafter in a longer-lived
/// structure, such as a row of the server's continuous batch.
#[derive(Clone)]
pub struct DFlashDrafter<T: Deref<Target = Decoder>> {
    draft: Arc<DFlashDraft>,
    target: T,
    ctx: Vec<HeadKv>,
    /// Positions the context holds: `0..ctx_len`.
    ctx_len: usize,
    /// Set when the target reported positions past a gap in the
    /// context; the drafter then proposes nothing rather than draft
    /// from a context with a hole in it.
    gapped: bool,
    n_max: usize,
    p_min: f32,
}

impl<T: Deref<Target = Decoder>> DFlashDrafter<T> {
    /// Pairs `draft` with `target`, refusing a pair that does not fit
    /// (widths, vocabulary, the layers it reads), and a DSpark draft
    /// without a confidence head to hold `p_min` against. `n_max` is clamped to
    /// the trained block, as `common_speculative` clamps it
    /// (`speculative.cpp:1099-1105`).
    pub fn new(
        draft: impl Into<Arc<DFlashDraft>>,
        target: T,
        n_max: usize,
        p_min: f32,
    ) -> Result<Self, DFlashError> {
        let draft = draft.into();
        draft.check_target(&target)?;
        // `common_speculative_impl_draft_dspark` refuses it too.
        if p_min > 0.0
            && draft
                .markov
                .as_ref()
                .is_some_and(|m| m.confidence.is_none())
        {
            return Err(DFlashError::NoConfidence);
        }
        let n_max = n_max.min(draft.config().max_draft());
        let layers = draft.config().n_layer;
        Ok(Self {
            draft,
            target,
            ctx: vec![HeadKv::default(); layers],
            ctx_len: 0,
            gapped: false,
            n_max,
            p_min,
        })
    }

    pub fn config(&self) -> &super::DFlashConfig {
        self.draft.config()
    }

    /// The most tokens one block drafts.
    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// Forgets the context past `len` positions: the target rolled
    /// them back. Positions it never held are not invented.
    pub fn rollback(&mut self, len: usize) {
        if len < self.ctx_len {
            self.truncate(len);
        }
    }

    fn truncate(&mut self, len: usize) {
        let kvw = self.draft.config().n_head_kv * self.draft.config().head_dim;
        for kv in &mut self.ctx {
            kv.truncate(len, kvw);
        }
        self.ctx_len = len;
    }

    /// Drafts after `anchor` at the position after the context, with
    /// up to `max_len` tokens, each with the score the walk chose it on
    /// (the lattice score for DFlash2, the logit for DFlash, the biased
    /// one for DSpark). Public for
    /// the reference test, which pins both against libllama's.
    pub fn draft_block(
        &self,
        anchor: usize,
        max_len: usize,
    ) -> Result<Vec<(usize, f32)>, UnusableRow> {
        self.draft_after(anchor, self.ctx_len, max_len)
    }

    /// [`Self::draft_block`] for an anchor at `anchor_pos`, reading the
    /// context of positions `0..anchor_pos` only. A caller whose target
    /// has already committed the anchor (the server's loop feeds every
    /// committed token before it drafts) passes its position, and the
    /// draft sees exactly what llama.cpp's would: the target's features
    /// up to, and not including, the anchor.
    pub fn draft_after(
        &self,
        anchor: usize,
        anchor_pos: usize,
        max_len: usize,
    ) -> Result<Vec<(usize, f32)>, UnusableRow> {
        let n_draft = self.n_max.min(max_len);
        if n_draft == 0 || self.gapped || anchor_pos == 0 || anchor_pos > self.ctx_len {
            return Ok(Vec::new());
        }
        let d = &self.draft;
        let first = d.cfg.first_draft_row();
        let out = d.block_forward(&self.target, anchor, n_draft + first, anchor_pos, &self.ctx);
        if let Some(markov) = &d.markov {
            return markov.walk(
                &out,
                first,
                (anchor, anchor_pos),
                d.d2t.as_ref(),
                self.p_min,
            );
        }
        match &d.selector {
            Some(sel) => sel.walk(&out, (anchor, anchor_pos), self.p_min),
            None => read_out(&out, anchor_pos, self.p_min),
        }
    }
}

impl<T: Deref<Target = Decoder>> Drafter for DFlashDrafter<T> {
    fn propose(
        &mut self,
        history: &[usize],
        _target_hidden: &[f32],
        max_len: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let Some(&anchor) = history.last() else {
            return Ok(Vec::new());
        };
        let block = self.draft_block(anchor, max_len)?;
        Ok(block.into_iter().map(|(t, _)| t).collect())
    }

    fn target_layers(&self) -> &[usize] {
        &self.draft.config().target_layers
    }

    fn observe_target(&mut self, start_pos: usize, _tokens: &[usize], features: &[Vec<f32>]) {
        if start_pos > self.ctx_len {
            self.gapped = true;
            return;
        }
        // Positions at and after `start_pos` are being recomputed by
        // the target: a rejected block's rows go, the verified ones
        // come back.
        self.truncate(start_pos);
        self.draft.inject(features, start_pos, &mut self.ctx);
        self.ctx_len = start_pos + features.len();
    }
}
