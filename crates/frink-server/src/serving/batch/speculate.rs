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
use frink_models::sampling::usable_row::UnusableRow;
use std::sync::Arc;

use frink_models::ngram_draft::NgramDrafter;
use frink_models::speculative::{accept_draft, Accepted, Drafter, PromptLookupSpeculator};
use frink_models::tapped_drafter::TappedDrafter;
use frink_models::{Decoder, DraftModelSpeculator};

use crate::generate::{undoable, BlockCheckpoint};
use crate::sampling_loop::{DEFAULT_DRAFT_MAX, DRAFT_NGRAM};
use crate::server_draft::ServerDraft;

use super::config::DecodeFn;
use super::overlap::draw;
use super::row::{RowKv, Slot};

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
    /// A DFlash `--model-draft` or an MTP head, shown the target's stream
    /// at every position the row writes: the prompt's at the prefill
    /// handover, then every verify forward's.
    Tapped(Box<TappedDrafter<Arc<Decoder>>>),
}

impl RowDrafter {
    /// The drafter for a row, or `None` when the server was told not to
    /// draft, or not told to and the target is recurrent: a rejected block
    /// costs it a second forward, so it drafts only when asked. A grammar drafts, as on the private loop: [`settle`] commits
    /// one draw at a time, so the grammar only sees tokens of the answer.
    pub(super) fn for_row(draft: Option<&ServerDraft>, decoder: &Arc<Decoder>) -> Option<Self> {
        let Some(draft) = draft else {
            if decoder.config.has_recurrent_layers() {
                return None;
            }
            return Some(RowDrafter {
                ngram: None,
                other: Some(Other::Lookup(PromptLookupSpeculator::new(
                    DRAFT_NGRAM,
                    DEFAULT_DRAFT_MAX,
                ))),
            });
        };
        let other = draft.model.as_ref().and_then(|model| {
            if let Some(d) = model.tapped(Arc::clone(decoder)) {
                return Some(Other::Tapped(Box::new(d)));
            }
            let speculator = model.speculator(&decoder.config)?;
            Some(Other::Model(Box::new(speculator), model.max))
        });
        let ngram = draft.ngram();
        (ngram.is_some() || other.is_some()).then_some(RowDrafter { ngram, other })
    }

    /// One more like this for another answer to the same prompt. A tapped
    /// drafter's copy has read the prompt already; the others read the
    /// row's own tokens when they first draft.
    pub(super) fn another(
        &mut self,
        draft: Option<&ServerDraft>,
        decoder: &Arc<Decoder>,
    ) -> Option<Self> {
        let mut another = Self::for_row(draft, decoder)?;
        if let Some(Other::Tapped(d)) = &mut self.other {
            another.other = Some(Other::Tapped(Box::new(d.fork())));
        }
        Some(another)
    }

    pub(super) fn max_len(&self) -> usize {
        let ngram = self.ngram.as_ref().map_or(0, NgramDrafter::n_max);
        ngram.max(self.other.as_ref().map_or(0, Other::max_len))
    }

    /// What this drafter reads of the target's stream; `None` for one that
    /// reads only tokens.
    pub(super) fn target_layers(&self) -> Option<&[usize]> {
        match &self.other {
            Some(Other::Tapped(d)) => Some(d.target_layers()),
            Some(Other::Lookup(_) | Other::Model(..)) | None => None,
        }
    }

    /// The prompt and its taps, from the tapped prefill.
    pub(super) fn observe_prompt(&mut self, prompt: &[usize], features: &[Vec<f32>]) {
        if let Some(Other::Tapped(d)) = &mut self.other {
            d.observe_target(0, prompt, features);
        }
    }

    /// `anchor_pos` is where the row's newest token goes: it is not fed
    /// yet, and a tapped drafter reads the context before it, as
    /// llama.cpp's loop drafts from `id_last` at `pos0`.
    fn propose(
        &mut self,
        prompt: &[usize],
        generated: &[usize],
        anchor_pos: usize,
        max: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let sequence = || [prompt, generated].concat();
        if let Some(ngram) = &mut self.ngram {
            let block = ngram.propose_tokens(&sequence(), max);
            if !block.is_empty() {
                return Ok(block);
            }
        }
        let Some(other) = &mut self.other else {
            return Ok(Vec::new());
        };
        let max = max.min(other.max_len());
        let mut block = match other {
            Other::Tapped(d) => match generated.last() {
                Some(&anchor) => d.draft_after(anchor, anchor_pos, max)?,
                None => Vec::new(),
            },
            Other::Lookup(d) => d.propose_tokens(generated),
            // The draft model continues the whole sequence and rolls its
            // own KV back to it each round.
            Other::Model(d, _) => d.propose(&sequence(), &[], max)?,
        };
        block.truncate(max);
        Ok(block)
    }
}

impl Other {
    fn max_len(&self) -> usize {
        match self {
            Other::Lookup(_) => DEFAULT_DRAFT_MAX,
            Other::Model(_, max) => *max,
            Other::Tapped(d) => d.n_max(),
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
/// of headroom, and a paged lease none under a sliding window or on a
/// recurrent target. And no
/// longer than the row holds KV for: `capacity` positions, of which
/// the newest token takes one (`super::growth`).
pub(super) fn draft_block(
    slot: &mut Slot,
    decoder: &Decoder,
    capacity: usize,
) -> Result<Vec<usize>, UnusableRow> {
    let Some(drafter) = slot.drafter.as_mut() else {
        return Ok(Vec::new());
    };
    let room = slot
        .max_tokens
        .saturating_sub(slot.answer.tokens.generated_ids.len() + 1);
    let undoable = match &slot.kv {
        RowKv::Contiguous(caches) => undoable(decoder, caches),
        RowKv::Paged(lease) if lease.can_roll_back(decoder) => usize::MAX,
        RowKv::Paged(_) => 0,
    };
    let held = capacity.saturating_sub(slot.at.rows.0 + 1);
    let max = drafter.max_len().min(room).min(undoable).min(held);
    if max == 0 {
        return Ok(Vec::new());
    }
    drafter.propose(
        slot.prompt.ids(),
        &slot.answer.tokens.generated_ids,
        slot.at.next.0,
        max,
    )
}

/// What undoes `draft` on a recurrent target, taken before the forward
/// that feeds it after the row's newest token.
pub(super) fn checkpoint(
    slot: &Slot,
    decoder: &Decoder,
    draft: &[usize],
) -> Option<BlockCheckpoint> {
    let RowKv::Contiguous(caches) = &slot.kv else {
        return None;
    };
    if draft.is_empty() {
        return None;
    }
    let newest = *slot.answer.tokens.generated_ids.last()?;
    let block = [&[newest], draft].concat();
    BlockCheckpoint::before(decoder, caches, block, slot.at.next.0)
}

/// Shows a tapped drafter the block this forward wrote at `pos`: the row's
/// newest token, `draft` and their taps. A no-op for every other drafter.
pub(super) fn observe_verify(slot: &mut Slot, pos: usize, draft: &[usize], taps: &[Vec<f32>]) {
    let Some(&newest) = slot.answer.tokens.generated_ids.last() else {
        return;
    };
    if let Some(Other::Tapped(d)) = slot.drafter.as_mut().and_then(|d| d.other.as_mut()) {
        d.observe_target(pos, &[&[newest], draft].concat(), taps);
    }
}

/// Once the row has settled, has a tapped drafter forget the rows a
/// rejection undid. A no-op for every other drafter.
pub(super) fn forget_rejected(slot: &mut Slot) {
    if let Some(Other::Tapped(d)) = slot.drafter.as_mut().and_then(|d| d.other.as_mut()) {
        d.rollback(slot.at.rows.0);
    }
}

/// Settles a row after the forward that fed its newest token and
/// `draft` at `slot.at`: `rows[i]` are the logits after the newest
/// token and the first `i` drafts, and `block` is [`checkpoint`]'s.
pub(super) fn settle(
    slot: &mut Slot,
    rows: &[Vec<f32>],
    draft: &[usize],
    decode: &DecodeFn,
    decoder: &Decoder,
    block: Option<&BlockCheckpoint>,
) {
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
    match (block, &mut slot.kv) {
        (Some(block), RowKv::Contiguous(caches)) if kept < draft.len() => {
            // The batch reads the rows on the host.
            if block.undo(decoder, caches, slot.at.next.0, true) {
                slot.answer.rounds.forwards += 1;
            }
        }
        (Some(_), _) => {}
        (None, kv) => truncate(kv, decoder, slot.at.rows),
    }
}

/// Settles a row whose answer ended on its newest token while the forward
/// that fed it and `draft` ran: nothing after that token happened. Its pages
/// may be published; contiguous KV leaves with the row.
pub(super) fn discard(slot: &mut Slot, decoder: &Decoder, draft: &[usize]) {
    slot.at.advance_tokens(1);
    slot.answer.rounds.forwards += 1;
    if !draft.is_empty() && matches!(slot.kv, RowKv::Paged(_)) {
        truncate(&mut slot.kv, decoder, slot.at.rows);
    }
}

/// Drops every row past the first `rows`.
pub(super) fn truncate(kv: &mut RowKv, decoder: &Decoder, rows: CacheRows) {
    match kv {
        // With the device's copy, which may hold rows the host does not.
        RowKv::Contiguous(caches) => decoder.truncate_kv(caches, rows.0),
        RowKv::Paged(lease) => {
            for cache in lease.caches_mut() {
                cache.truncate(rows.0);
            }
        }
    }
}
