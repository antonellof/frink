//! Speculative decoding inside the continuous batch (#533).
//!
//! A row samples its next token as it always has, then drafts a block
//! after it, and every row's `[token, draft...]` goes through ONE
//! forward (`Decoder::forward_multi_seq_lanes`), each row attending over
//! its own sequence. The rows are then settled one lane at a time by
//! agreement, as the private loop's `speculate` settles them: the
//! token drawn from each verify row is committed, and the block stops
//! at the first draw that differs from the draft.
//!
//! Every committed token is drawn ONCE, from the logits a plain decode
//! would have drawn it from, in the same order: the last draw of a
//! block (the one that disagreed, or the bonus after a fully accepted
//! block) is committed but not yet fed, and the next tick feeds it
//! instead of sampling (`Slot::pending`). So the sampler and the
//! grammar walk the answer as they do without a drafter. The logits
//! they read are a block's, which can differ in the last bits from a
//! single step's where the backend uses another kernel for a batch
//! (ADR 0009, #905).

use frink_models::mmproj::cursor::CacheRows;
use std::sync::Arc;

use frink_models::dflash::DFlashDrafter;
use frink_models::ngram_draft::NgramDrafter;
use frink_models::speculative::{accept_draft, Accepted, Drafter, PromptLookupSpeculator};
use frink_models::{Decoder, DraftModelSpeculator};

use crate::sampling_loop::{DEFAULT_DRAFT_MAX, DRAFT_NGRAM};
use crate::server_draft::ServerDraft;

use super::config::DecodeFn;
use super::row::{RowKv, Slot};
use super::worker::draw;

/// What drafts for one row: `--spec-type`'s n-gram drafters, then the
/// other in the rounds they have nothing for.
pub(super) struct RowDrafter {
    ngram: Option<NgramDrafter>,
    other: Option<Other>,
}

enum Other {
    /// An n-gram match over the row's own output, as on the private
    /// loop when no `--model-draft` is set.
    Lookup(PromptLookupSpeculator),
    /// The server's `--model-draft`, with KV of this row's own.
    Model(Box<DraftModelSpeculator>, usize),
    /// A DFlash `--model-draft`, fed the target's layer inputs at every
    /// position the row writes: the prompt's at the prefill handover,
    /// then every verify forward's.
    DFlash(Box<DFlashDrafter<Arc<Decoder>>>),
}

impl RowDrafter {
    /// The drafter for a row, or `None` where the row must not draft: a
    /// recurrent target, whose batched state has no checkpoint. A
    /// grammar drafts, as on the private loop: [`settle`] commits one
    /// draw at a time, so the grammar only sees tokens of the answer.
    pub(super) fn for_row(draft: Option<&ServerDraft>, decoder: &Arc<Decoder>) -> Option<Self> {
        if decoder.config.has_recurrent_layers() {
            return None;
        }
        let Some(draft) = draft else {
            return Some(RowDrafter {
                ngram: None,
                other: Some(Other::Lookup(PromptLookupSpeculator::new(
                    DRAFT_NGRAM,
                    DEFAULT_DRAFT_MAX,
                ))),
            });
        };
        let other = draft.model.as_ref().and_then(|model| {
            if let Some(d) = model.dflash(Arc::clone(decoder)) {
                return Some(Other::DFlash(Box::new(d)));
            }
            let speculator = model.speculator(&decoder.config)?;
            Some(Other::Model(Box::new(speculator), model.max))
        });
        let ngram = draft.ngram();
        (ngram.is_some() || other.is_some()).then_some(RowDrafter { ngram, other })
    }

    /// One more like this for another answer to the same prompt. A DFlash
    /// draft's copy has read the prompt already; the others read the
    /// row's own tokens when they first draft.
    pub(super) fn another(
        &self,
        draft: Option<&ServerDraft>,
        decoder: &Arc<Decoder>,
    ) -> Option<Self> {
        let mut another = Self::for_row(draft, decoder)?;
        if let Some(Other::DFlash(d)) = &self.other {
            another.other = Some(Other::DFlash(d.clone()));
        }
        Some(another)
    }

    pub(super) fn max_len(&self) -> usize {
        let ngram = self.ngram.as_ref().map_or(0, NgramDrafter::n_max);
        ngram.max(self.other.as_ref().map_or(0, Other::max_len))
    }

    /// The target layers whose inputs this drafter reads, for a DFlash
    /// draft; `None` for every drafter that reads only tokens.
    pub(super) fn target_layers(&self) -> Option<&[usize]> {
        match &self.other {
            Some(Other::DFlash(d)) => Some(d.target_layers()),
            Some(Other::Lookup(_) | Other::Model(..)) | None => None,
        }
    }

    /// The prompt's layer inputs, from the tapped prefill.
    pub(super) fn observe_prompt(&mut self, features: &[Vec<f32>]) {
        if let Some(Other::DFlash(d)) = &mut self.other {
            d.observe_target(0, features);
        }
    }

    /// `anchor_pos` is where the row's newest token goes: it is not fed
    /// yet, and a DFlash draft reads the context before it, as
    /// llama.cpp's loop drafts from `id_last` at `pos0`.
    fn propose(
        &mut self,
        prompt: &[usize],
        generated: &[usize],
        anchor_pos: usize,
        max: usize,
    ) -> Vec<usize> {
        let sequence = || [prompt, generated].concat();
        if let Some(ngram) = &mut self.ngram {
            let block = ngram.propose_tokens(&sequence(), max);
            if !block.is_empty() {
                return block;
            }
        }
        let Some(other) = &mut self.other else {
            return Vec::new();
        };
        let max = max.min(other.max_len());
        let mut block = match other {
            Other::DFlash(d) => match generated.last() {
                Some(&anchor) => d
                    .draft_after(anchor, anchor_pos, max)
                    .into_iter()
                    .map(|(t, _)| t)
                    .collect(),
                None => Vec::new(),
            },
            Other::Lookup(d) => d.propose_tokens(generated),
            // The draft model continues the whole sequence and rolls its
            // own KV back to it each round.
            Other::Model(d, _) => d.propose(&sequence(), &[], max),
        };
        block.truncate(max);
        block
    }
}

impl Other {
    fn max_len(&self) -> usize {
        match self {
            Other::Lookup(_) => DEFAULT_DRAFT_MAX,
            Other::Model(_, max) => *max,
            Other::DFlash(d) => d.n_max(),
        }
    }
}

/// The block to verify after the row's newest token, empty when the row
/// does not draft this tick.
///
/// No longer than the budget allows: the newest token and the drafts
/// are committed now, and the draw after them commits one more, so a
/// block may run to `max_tokens - generated - 1`. And no longer than
/// the row's KV can roll back: a windowed layer keeps only so many rows
/// of headroom, and a paged lease under a sliding window none. And no
/// longer than the row holds KV for: `capacity` positions, of which
/// the newest token takes one (`super::growth`).
pub(super) fn draft_block(slot: &mut Slot, decoder: &Decoder, capacity: usize) -> Vec<usize> {
    let Some(drafter) = slot.drafter.as_mut() else {
        return Vec::new();
    };
    let room = slot
        .max_tokens
        .saturating_sub(slot.answer.tokens.generated_ids.len() + 1);
    let undoable = match &slot.kv {
        RowKv::Contiguous(caches) => caches
            .iter()
            .map(|c| c.rollback_limit())
            .min()
            .unwrap_or(usize::MAX),
        RowKv::Paged(lease) if lease.can_roll_back(decoder) => usize::MAX,
        RowKv::Paged(_) => 0,
    };
    let held = capacity.saturating_sub(slot.at.rows.0 + 1);
    let max = drafter.max_len().min(room).min(undoable).min(held);
    if max == 0 {
        return Vec::new();
    }
    drafter.propose(
        slot.prompt.ids(),
        &slot.answer.tokens.generated_ids,
        slot.at.next.0,
        max,
    )
}

/// Hands a DFlash row's drafter the layer inputs of the rows this
/// forward wrote at `pos`. A no-op for every other drafter.
pub(super) fn observe_verify(slot: &mut Slot, pos: usize, features: &[Vec<f32>]) {
    if let Some(Other::DFlash(d)) = slot.drafter.as_mut().and_then(|d| d.other.as_mut()) {
        d.observe_target(pos, features);
    }
}

/// Once the row has settled, forgets the layer inputs of rows a
/// rejection undid. A no-op for every other drafter.
pub(super) fn forget_rejected(slot: &mut Slot) {
    if let Some(Other::DFlash(d)) = slot.drafter.as_mut().and_then(|d| d.other.as_mut()) {
        d.rollback(slot.at.rows.0);
    }
}

/// Settles a row after the forward that fed its newest token and
/// `draft` at `slot.at`: `rows[i]` are the logits after the newest
/// token and the first `i` drafts.
pub(super) fn settle(slot: &mut Slot, rows: &[Vec<f32>], draft: &[usize], decode: &DecodeFn) {
    debug_assert_eq!(rows.len(), draft.len() + 1, "one row per fed token");
    // The newest token, fed by this forward.
    slot.at.advance_tokens(1);
    slot.answer.rounds.forwards += 1;
    slot.answer.rounds.drafted += draft.len();
    // The private loop's rule, from the same function: a draft is kept
    // while the draw at its position equals it, and nothing is drawn after
    // the token that ended the answer.
    let Ok(Accepted { agreed, kept, next }) = accept_draft(draft, |i| {
        Ok::<_, std::convert::Infallible>(draw(slot, &rows[i], decode))
    });
    slot.answer.rounds.accepted += agreed;
    slot.answer.rounds.positions.record(draft.len(), agreed);
    if let Some(ngram) = slot.drafter.as_mut().and_then(|d| d.ngram.as_mut()) {
        ngram.accepted(agreed);
    }
    // Their rows are in the KV, written by this forward from the same
    // tokens.
    slot.at.advance_tokens(kept);
    // The draw that disagreed with the draft, or the one after a fully
    // accepted block: committed, and fed next tick.
    slot.pending = next;
    // Rows past the committed tokens describe drafts that never
    // happened; a published prefix must not contain them.
    truncate(&mut slot.kv, slot.at.rows);
}

/// Drops every row past the first `rows`.
fn truncate(kv: &mut RowKv, rows: CacheRows) {
    match kv {
        RowKv::Contiguous(caches) => {
            for cache in caches {
                cache.truncate(rows.0);
            }
        }
        RowKv::Paged(lease) => {
            for cache in lease.caches_mut() {
                cache.truncate(rows.0);
            }
        }
    }
}
