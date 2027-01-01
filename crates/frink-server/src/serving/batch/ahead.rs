//! Steps the device is given before the last one's tokens are read
//! (docs/plans/faster-serving.md, section 2): each step ends in the greedy
//! choice, and the next one feeds it on the device
//! ([`frink_models::GreedyRun`]).
//!
//! **Which batches.** Every row greedy, with nothing of the request's
//! reading or changing the logits (`greedy_gpu_fold_allowed`), over
//! contiguous KV, and without a drafter: a draft is made from the token
//! before it. Any other step is the worker's ordinary one.
//!
//! **What is thrown away.** At most one step of a row. A token's text is
//! held to the stop strings before the step after the one that feeds it is
//! launched, so a stop string costs the step that was running; a stop
//! token is met when its own step is read, and costs the one launched
//! meanwhile. The rows such a step wrote are taken back.
//!
//! **What waits.** The batch is the same rows for the whole run. As soon
//! as one ends, reaches its budget or has no room, or a job or a
//! cancellation arrives, nothing more is launched, and the worker goes on
//! with its tick once the device is done. So admission, eviction and the
//! row table never meet a step in flight.

use std::sync::Arc;

use frink_core::cache::KvCache;
use frink_models::sampling::usable_row::folded;
use frink_models::{Decoder, StepFailed};

use crate::answer_tokens::Untold;
use crate::generate::{greedy_gpu_fold_allowed, FinishReason};

use super::block_budget::BlockBudget;
use super::config::DecodeFn;
use super::overlap::{choose, tell};
use super::row::{RowKv, Rows, Slot, Uid};
use super::speculate::truncate;

/// What became of a batch given to [`run`].
pub(super) enum Ran {
    /// Its steps ran, and every row that goes on has its next token.
    Steps,
    /// The device did not take it. Nothing has changed.
    Refused,
    /// A step failed on the device. Every row is back at its newest token,
    /// which is still to be fed.
    Failed(StepFailed),
}

/// Whether the device may choose every next token of these rows.
pub(super) fn serves(rows: &Rows, active: &[Uid]) -> bool {
    active.iter().all(|&uid| {
        rows.get(uid).is_some_and(|slot| {
            matches!(slot.kv, RowKv::Contiguous(_))
                && slot.drafter.is_none()
                && greedy_gpu_fold_allowed(&slot.params)
        })
    })
}

/// Feeds each row's newest token and goes on for as long as the batch stays
/// as it is. `untold` are the newest tokens whose text is still to come.
///
/// `stepped` is called after each step with its outcome, which a test may
/// change, and says whether the batch may stay as it is.
pub(super) fn run(
    rows: &mut Rows,
    active: &[Uid],
    untold: &mut Vec<(Uid, Untold)>,
    decoder: &Arc<Decoder>,
    decode: &DecodeFn,
    budget: &BlockBudget,
    mut stepped: impl FnMut(&Rows, &mut Result<Vec<Option<usize>>, StepFailed>) -> bool,
) -> Ran {
    let mut tokens = Vec::with_capacity(active.len());
    let mut positions = Vec::with_capacity(active.len());
    let mut kv = Vec::with_capacity(active.len());
    for &uid in active {
        let slot = rows.get_mut(uid).expect("active row exists");
        tokens.push(newest(slot));
        positions.push(slot.at.next.0);
        kv.push(std::mem::take(contiguous(slot)));
    }
    let mut run = match decoder.launch_greedy(&tokens, positions, kv) {
        Ok(run) => run,
        Err(kv) => {
            give_back(rows, active, kv, decoder);
            return Ran::Refused;
        }
    };

    // Rows whose token the oldest step in flight feeds: not one that ended
    // on a stop token, which is no part of its answer.
    let mut fed = vec![true; active.len()];
    let mut unchanged = true;
    let failed = loop {
        for (uid, token) in untold.drain(..) {
            tell(rows.get_mut(uid).expect("active row"), token, decode);
        }
        let more = unchanged
            && active
                .iter()
                .all(|&uid| goes_on(rows.get(uid).expect("active row"), budget))
            && run.launch_next();
        let mut chosen = run.wait_oldest();
        unchanged = stepped(rows, &mut chosen);
        let chosen = match chosen {
            Ok(chosen) => chosen,
            Err(e) => break Some(e),
        };
        for (j, &uid) in active.iter().enumerate() {
            let slot = rows.get_mut(uid).expect("active row");
            if fed[j] {
                slot.at.advance_tokens(1);
                slot.answer.rounds.forwards += 1;
            }
            if slot.finish.is_some() {
                continue;
            }
            if slot.answer.tokens.generated_ids.len() >= slot.max_tokens {
                slot.finish = Some(FinishReason::Length);
                continue;
            }
            // The sampler reads a lone value as the token already chosen,
            // which is how the private loop takes the same fold, and ends
            // this row alone where the device had none to choose.
            let logits = folded(chosen[j]);
            if !more {
                slot.logits = logits;
            } else if let Some(token) = choose(slot, &logits, decode) {
                untold.push((uid, token));
            } else {
                fed[j] = false;
            }
        }
        if !more {
            break None;
        }
    };

    give_back(rows, active, run.finish(), decoder);
    let Some(failed) = failed else {
        return Ran::Steps;
    };
    for &uid in active {
        let slot = rows.get_mut(uid).expect("active row");
        if slot.finish.is_none() {
            slot.pending = Some(newest(slot));
        }
    }
    Ran::Failed(failed)
}

/// Whether the row needs the step after the one running, and may write it.
pub(super) fn goes_on(slot: &Slot, budget: &BlockBudget) -> bool {
    slot.finish.is_none()
        && slot.answer.tokens.generated_ids.len() < slot.max_tokens
        && slot.at.rows.0 + 2 <= slot.capacity(budget)
}

fn newest(slot: &Slot) -> usize {
    let ids = &slot.answer.tokens.generated_ids;
    *ids.last().expect("an active row has a token")
}

fn contiguous(slot: &mut Slot) -> &mut Vec<KvCache> {
    match &mut slot.kv {
        RowKv::Contiguous(caches) => caches,
        RowKv::Paged(_) => unreachable!("`serves` refuses a paged row"),
    }
}

/// Puts the KV back, without the rows of steps that were thrown away.
fn give_back(rows: &mut Rows, active: &[Uid], kv: Vec<Vec<KvCache>>, decoder: &Decoder) {
    for (&uid, caches) in active.iter().zip(kv) {
        let slot = rows.get_mut(uid).expect("active row");
        *contiguous(slot) = caches;
        if slot.kv.at().rows != slot.at.rows {
            truncate(&mut slot.kv, decoder, slot.at.rows);
        }
    }
}
