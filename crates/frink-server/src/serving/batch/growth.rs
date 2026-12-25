//! Lazy KV growth (#690): a row reserves the blocks its prefill writes
//! and takes more as it decodes, instead of its whole answer up front.
//!
//! **When.** With preemption on (`FRINK_CB_PREEMPT_AFTER_TICKS` set).
//! A row that holds less than its answer can need a block nobody has,
//! and the one thing that can then free one is evicting a row. Without
//! preemption, reserving `prompt + max_tokens` at admission is what
//! makes a running row never ask, so that stays the rule there.
//!
//! **What a row holds.** At admission, the positions its prefill
//! writes: `prompt ++ generated` ([`Reservation::for_job`]), on the
//! block budget and, on a paged store, in the lease's page groups.
//! Before each decode step it takes what that step writes
//! ([`reserve_step`]): one position, and room for a speculative block
//! when that is free too. A draft never evicts anybody; a row short of
//! room drafts a shorter block (`speculate::draft_block`).
//!
//! **A block fault.** A step that cannot get its one position evicts
//! rows by `preempt`'s rule: the most recently admitted preemptible
//! decoding row first, until the step fits. That can be the row itself,
//! when it is the newest. An evicted row is continued exactly as one
//! evicted to admit a job (`Slot::preempt`): it keeps its answer, gives
//! its blocks back, and is prefilled again from its tokens.
//!
//! **Why it terminates.** A row reserves lazily only while it can still
//! be preempted: one evicted [`MAX_PREEMPTIONS`] times, one on a lease
//! with a sliding window, or one holding an image is admitted with its
//! whole answer and never faults. So a row that faults can always evict
//! at least itself, each
//! fault evicts somebody, and each eviction spends one of a row's
//! [`MAX_PREEMPTIONS`]. Past them every row holds its whole answer, and
//! the batcher is the eager one, whose strict FIFO cannot starve.

use frink_models::mmproj::cursor::CacheRows;

use crate::generate::{DecodeError, PagedKvConfig};

use super::block_budget::BlockBudget;
use super::config::BatcherConfig;
use super::preempt::{eviction_order, MAX_PREEMPTIONS};
use super::row::{Job, RowKv, Rows, Slot};

/// What admission takes for one job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reservation {
    /// Blocks taken from the budget now.
    pub(super) blocks: usize,
    /// Whether the row takes the rest as it decodes. `false` means
    /// `blocks` is the job's whole answer ([`Job::blocks`]).
    pub(super) grows: bool,
}

impl Reservation {
    /// The job's whole answer, as every row reserved before #690.
    pub(super) fn whole(job: &Job) -> Self {
        Reservation {
            blocks: job.blocks,
            grows: false,
        }
    }

    /// What admission takes for `job`: what its prefill writes, when it
    /// may grow (see the module note), and its whole answer otherwise.
    ///
    /// `slides` is whether this server's paged leases run a sliding
    /// window, which `preempt` refuses to evict: such a row could not
    /// relieve a fault, so it never makes one. Nor can a row holding an
    /// image (`BatchPrompt::recomputable`).
    pub(super) fn for_job(
        job: &Job,
        budget: &BlockBudget,
        config: &BatcherConfig,
        slides: bool,
    ) -> Self {
        let preemptions = job.answer.as_ref().map_or(0, |a| a.preemptions);
        if config.preempt_after_ticks.is_none()
            || slides
            || preemptions >= MAX_PREEMPTIONS
            || !job.prompt.recomputable()
            // Several answers are seated together or not at all, so the
            // fork at the end of the prefill cannot come up short.
            || job.params.choices() > 1
        {
            return Self::whole(job);
        }
        Reservation {
            blocks: budget.blocks_for(prefill_positions(job)).min(job.blocks),
            grows: true,
        }
    }

    /// The positions a paged lease is acquired for: what the prefill
    /// writes for a row that grows, the whole answer (`lifetime`) for
    /// one that does not.
    pub(super) fn lease_positions(&self, run_len: usize, lifetime: usize) -> usize {
        if self.grows {
            run_len.max(1)
        } else {
            lifetime
        }
    }
}

/// Whether this server's paged leases slide, which decides whether its
/// rows may grow at all ([`Reservation::for_job`]).
pub(super) fn leases_slide(decoder: &frink_models::Decoder, paged: Option<&PagedKvConfig>) -> bool {
    paged.is_some_and(|config| crate::generate::paged_window_policy(decoder, config).is_some())
}

/// Positions `job`'s prefill writes: its prompt as run, followed by
/// everything it had generated when it was preempted. An empty prompt
/// still runs one token (`PrefillState::over`).
fn prefill_positions(job: &Job) -> usize {
    let generated = job
        .answer
        .as_ref()
        .map_or(0, |a| a.tokens.generated_ids.len());
    (job.prompt.rows().0 + generated).max(1)
}

impl Slot {
    /// Positions this row's reservation covers: how far a forward over
    /// it may write. Unbounded where nothing bounds it (no block budget,
    /// contiguous KV) and on a sliding lease, which extends itself.
    pub(super) fn capacity(&self, budget: &BlockBudget) -> usize {
        let budgeted = match budget.total {
            Some(_) => self.blocks.saturating_mul(budget.block_size),
            None => usize::MAX,
        };
        let paged = match &self.kv {
            RowKv::Paged(lease) if !lease.slides() => lease.capacity(),
            _ => usize::MAX,
        };
        budgeted.min(paged)
    }

    /// Takes what `rows` rows need: budget blocks first, then
    /// the lease's pages. `false` when either is short, having taken
    /// nothing from the budget.
    fn reserve_to(&mut self, rows: CacheRows, budget: &BlockBudget) -> bool {
        let CacheRows(positions) = rows;
        if matches!(&self.kv, RowKv::Paged(lease) if lease.slides()) {
            return true;
        }
        let extra = budget.blocks_for(positions).saturating_sub(self.blocks);
        if extra > 0 && !budget.try_reserve(extra) {
            return false;
        }
        if let RowKv::Paged(lease) = &mut self.kv {
            if lease.grow_to(positions).is_err() {
                budget.release(extra);
                return false;
            }
        }
        self.blocks += extra;
        true
    }

    /// Positions past its newest token this row would like room for: a
    /// speculative block, no longer than `draft_block` could make one.
    fn draft_room(&self) -> usize {
        let room = self
            .max_tokens
            .saturating_sub(self.answer.tokens.generated_ids.len() + 1);
        self.drafter.as_ref().map_or(0, |d| d.max_len().min(room))
    }
}

/// Before a decode step, gives every ready row what the step writes,
/// evicting rows where the budget or the store cannot supply it, and
/// returns the evicted rows' jobs, newest first.
///
/// Oldest row first, so when two rows are both short it is the newer
/// one that goes, as `preempt::make_room` would choose.
pub(super) fn reserve_step(rows: &mut Rows, budget: &BlockBudget) -> Vec<Job> {
    let mut evicted = Vec::new();
    for uid in rows.ready() {
        // Gone when an older row's fault evicted it.
        while let Some(slot) = rows.get_mut(uid) {
            // The token this step feeds lands after the rows held.
            let must = CacheRows(slot.at.rows.0 + 1);
            let want = CacheRows(must.0 + slot.draft_room());
            if slot.reserve_to(want, budget) || slot.reserve_to(must, budget) {
                break;
            }
            let Some(&victim) = eviction_order(rows).first() else {
                // A row that grows can always be preempted, so it is a
                // victim itself; one that cannot (an image's, say) holds
                // its whole answer and does not get here. Were one to,
                // it ends with the pool's named refusal and the batch
                // goes on: running past its reservation would, on a
                // paged store, write a page no lease records.
                if let Some(slot) = rows.get_mut(uid) {
                    slot.fail(DecodeError::KvPoolExhausted);
                }
                break;
            };
            let slot = rows
                .remove(victim)
                .expect("the victim was read from the table above");
            evicted.push(slot.preempt(budget));
            if victim == uid {
                break;
            }
        }
    }
    evicted
}
