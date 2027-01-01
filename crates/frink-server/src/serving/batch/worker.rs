//! The worker tick: drain, admit, apply cancellations, run one prefill
//! chunk and one batched decode step, then flush whatever finished.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::Arc;

use frink_core::cache::{KvCache, PagedKvCache};
use frink_models::MultiSeqKv;
use frink_models::{Decoder, Scope, StepFailed};

use crate::answer_tokens::Untold;
use crate::generate::{FinishReason, PagedKvConfig};

use super::accept::{accept, Accepted};
use super::ahead::{self, Ran};
use super::block_budget::BlockBudget;
use super::cache_aware;
use super::config::{decode_log_interval_from_env, BatcherConfig, DecodeFn};
use super::counters::Counters;
use super::fork;
use super::growth::{self, Reservation};
use super::overlap::{choose, tell};
use super::preempt;
use super::prefill::Prefill;
use super::queue::{AbortId, AbortInbox, QueueGate};
use super::row::{Job, RowKv, Rows, Uid};
use super::status::{BatchStatus, PoolUsage, PrefillSnapshot, StatusReporter};
use super::step_budget;

/// Moves everything currently on the channel into the worker's own
/// admission queue. Both are "waiting for admission" as far as
/// [`QueueGate`] is concerned, so nothing is released here.
pub(super) fn drain_channel(rx: &Receiver<Job>, waiting: &mut VecDeque<Job>) {
    while let Ok(job) = rx.try_recv() {
        waiting.push_back(job);
    }
}

/// Admits as many waiting jobs as *both* caps allow, turning each into
/// a `Prefill`.
///
/// The sequence cap counts prompts that are still prefilling as well as
/// rows already decoding: a prefilling prompt holds a full set of KV
/// caches, so not counting it would let the worker exceed `max_seqs` by
/// however many prompts happen to be in flight. A prompt with several
/// answers counts once for each ([`super::fork`]).
///
/// The block cap is the real memory statement:
/// `blocks_needed <= blocks_free`, reserved here and released in
/// `Rows::flush_finished`. `blocks_needed` is the request's whole
/// answer, or with preemption on what its prefill writes, the rest
/// taken as it decodes ([`super::growth`]).
///
/// A head job that does not fit stops the line rather than being
/// skipped over: the capacity rule stays strict FIFO, because skipping
/// on SIZE is the starvation bug the module note refuses.
///
/// WHICH job is at the head is a separate question, and
/// [`super::cache_aware`] answers it: when a radix prefix cache is
/// configured, a job whose prompt is already computed may be admitted
/// ahead of one that is not, bounded so nothing can be passed over
/// more than a few times. With no radix cache, or on a cold one, every
/// depth is zero and the choice is the front of the queue -- this is
/// FIFO until the cache has something to say.
#[allow(clippy::too_many_arguments)] // one per thing admission needs;
                                     // bundling them would only move the
                                     // same list behind a struct.
pub(super) fn admit(
    decoder: &Arc<Decoder>,
    waiting: &mut VecDeque<Job>,
    prefills: &mut VecDeque<Prefill>,
    rows: &mut Rows,
    config: &BatcherConfig,
    queue: &QueueGate,
    budget: &BlockBudget,
    paged: Option<&PagedKvConfig>,
    counters: &Counters,
) -> PrefillSnapshot {
    // Counted HERE, as each prompt is accepted, and not read back off
    // the live requests afterwards. By the time this tick's forward has
    // run, every admitted prompt's processed-token count has advanced
    // to its device length -- so a line built from the live rows would
    // report `#new-token` as one per request and `#cached-token` as the
    // whole prompt, which is the upstream test's planted-wrong-values
    // case exactly.
    let mut snapshot = PrefillSnapshot::default();
    // Rows preempted this pass, newest first. Held aside until the loop
    // is done, so none of them can be re-admitted into the room it was
    // evicted to make.
    let mut evicted: Vec<Job> = Vec::new();
    let slides = growth::leases_slide(decoder, paged);
    loop {
        if waiting.is_empty() {
            break;
        }
        if rows.len() + fork::seats(prefills) >= config.max_seqs
            && config.preempt_after_ticks.is_none()
        {
            break;
        }
        // Which of the waiting jobs goes next. Both slices are built
        // from the queue itself, so they cannot be a different length
        // from it.
        let pick = cache_aware_pick(decoder, waiting, paged);
        // What this job takes now: its whole answer, or what its
        // prefill writes when it grows as it decodes (`super::growth`).
        let reservation = Reservation::for_job(&waiting[pick], budget, config, slides);
        let blocks = reservation.blocks;
        // One place in the queue, and a seat for every answer.
        let seated =
            rows.len() + fork::seats(prefills) + waiting[pick].params.choices() <= config.max_seqs;
        // The capacity rule is still strict FIFO with respect to the
        // job it chose: if that one does not fit, the line stops.
        // Trying the next one instead is the skip-on-size policy the
        // module note refuses, and the cache policy does not license
        // it. What CAN happen is that room is made for that same job,
        // by preempting decoding rows (`super::preempt`), and only for
        // a job that has waited past the configured bound.
        if !(seated && budget.try_reserve(blocks)) {
            let prefilling = fork::seats(prefills);
            let made = preempt::make_room(rows, prefilling, &waiting[pick], blocks, budget, config);
            if made.is_empty() {
                break;
            }
            counters
                .preempted
                .fetch_add(made.len() as u64, Ordering::Relaxed);
            evicted.extend(made);
            if !budget.try_reserve(blocks) {
                debug_assert!(false, "make_room returned without making room");
                break;
            }
        }
        // Everything the pick jumped is one skip older. This is what
        // makes the bound in `cache_aware` bite.
        for job in waiting.iter_mut().take(pick) {
            job.skips = job.skips.saturating_add(1);
        }
        let job = waiting.remove(pick).expect("pick indexes the queue");
        // Admitted: the job has stopped waiting, so its queue slot goes
        // back now rather than when it was pulled off the channel.
        queue.release();
        match accept(decoder, job, config.prefill_chunk, paged, reservation) {
            Accepted::Prefill(prefill) => {
                snapshot.new_seqs += 1;
                snapshot.new_tokens += prefill.answer.prompt_tokens;
                prefills.push_back(*prefill);
            }
            // Rejected at validation (a token outside the vocabulary),
            // or a fresh job the paged store refused: it never becomes
            // a row, so nothing else would ever give its reservation
            // back.
            Accepted::Refused => budget.release(blocks),
            // A RESUMED job the paged store could not seat right now.
            // Its client already holds part of the answer, so it goes
            // back to the head of the line to wait for pages rather than
            // being failed mid-stream. Its reservation goes back too, so
            // the budget does not count a row that is not running. The
            // line stops here: the store is short, and admitting the
            // jobs behind it would take the pages it is waiting for.
            Accepted::Requeue(job) => {
                budget.release(blocks);
                queue.requeue();
                waiting.push_front(*job);
                break;
            }
        }
    }
    // Everything still waiting has waited one more pass. Counted after
    // the loop, so a job evicted in this pass starts at zero.
    for job in waiting.iter_mut() {
        job.waited = job.waited.saturating_add(1);
    }
    // Lowest priority first (ties newest first), so pushing each to the
    // front leaves the highest-priority, oldest evicted row at the head.
    for job in evicted {
        queue.requeue();
        waiting.push_front(job);
    }
    snapshot
}

/// The index of the waiting job to admit next.
///
/// Ranks the first [`cache_aware::WINDOW`] waiting jobs by `priority`
/// first (`None` = `0`), then by cached prefix depth when a radix cache
/// is configured, keeping arrival order on ties and respecting
/// [`cache_aware::MAX_SKIPS`]. Without a radix cache every depth is
/// zero, so priority still orders waiting jobs and unprioritised
/// traffic stays FIFO.
///
/// The peek is read-only (`SaltedRadix::cached_len`), so ranking a job
/// that is not admitted neither splits a node nor stamps the LRU
/// clock. Asking through the ordinary lookup would make the cache's
/// own recency reflect what was CONSIDERED rather than what was
/// served.
fn cache_aware_pick(
    decoder: &Decoder,
    waiting: &VecDeque<Job>,
    paged: Option<&PagedKvConfig>,
) -> usize {
    if waiting.len() < 2 {
        return 0;
    }
    let window = waiting.len().min(cache_aware::WINDOW);
    let skips: Vec<u32> = waiting.iter().take(window).map(|j| j.skips).collect();
    let priorities: Vec<Option<i32>> = waiting
        .iter()
        .take(window)
        .map(|j| j.params.priority)
        .collect();
    let Some(radix) = paged.and_then(|c| c.radix.as_ref()) else {
        return cache_aware::choose(&vec![0; window], &skips, &priorities);
    };
    let depths: Vec<usize> = {
        let tree = radix.lock().unwrap_or_else(|p| p.into_inner());
        waiting
            .iter()
            .take(window)
            .map(|job| {
                let scope = Arc::new(Scope::of(
                    decoder,
                    job.params.lora.as_deref(),
                    job.params.cache_salt,
                ));
                tree.cached_len(&scope, &job.prompt.stored_as())
            })
            .collect()
    };
    cache_aware::choose(&depths, &skips, &priorities)
}

/// Applies every pending cancellation, at a step boundary, on the
/// worker thread.
///
/// `carried` holds ids that arrived before their job did -- a cancel
/// can beat its own submission through the channel -- so they are kept
/// and retried rather than dropped, which would leave a request running
/// after the client asked it to stop.
///
/// Every row of a request with several answers has the request's one id,
/// and one of them may be back in the queue, so an id is spent only when
/// all three places have been searched.
///
/// The three states a cancelled request can be in are handled where
/// they live, because they cost different things to abandon:
///
/// - **waiting**: no KV, no reservation, no work done. Replied to and
///   dropped; its queue slot goes back.
/// - **prefilling**: holds KV and a reservation but has produced no
///   tokens. Dropped, reservation released.
/// - **decoding**: marked finished, and left to leave through
///   `flush_finished` like any other completed row, so there is exactly
///   one path that releases blocks and replies.
pub(super) fn apply_aborts(
    inbox: &AbortInbox,
    carried: &mut HashSet<AbortId>,
    waiting: &mut VecDeque<Job>,
    prefills: &mut VecDeque<Prefill>,
    rows: &mut Rows,
    queue: &QueueGate,
    budget: &BlockBudget,
) {
    carried.extend(inbox.drain());
    if carried.is_empty() {
        return;
    }

    let mut stopped: HashSet<AbortId> = HashSet::new();

    // Queued, never started.
    let mut still_waiting = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if carried.contains(&job.abort) {
            stopped.insert(job.abort);
            queue.release();
            match job.answer {
                // Preempted after producing output: that output is the
                // partial answer, exactly as it would be had the cancel
                // landed one tick earlier while the row was decoding.
                Some(answer) => answer.reply(&job.reply, FinishReason::Cancelled, None),
                None => fork::cancel_queued(&job),
            }
        } else {
            still_waiting.push_back(job);
        }
    }
    *waiting = still_waiting;

    // Mid-prefill: the remaining chunks are never run.
    let mut still_prefilling = VecDeque::with_capacity(prefills.len());
    while let Some(prefill) = prefills.pop_front() {
        if carried.contains(&prefill.abort) {
            stopped.insert(prefill.abort);
            budget.release(prefill.blocks);
            // Through the answer, because a re-admitted row being
            // prefilled again already has output its client has seen.
            // A fresh one has none, and replies with nothing.
            fork::cancel(prefill);
        } else {
            still_prefilling.push_back(prefill);
        }
    }
    *prefills = still_prefilling;

    // Decoding: marked here, removed by `flush_finished` below.
    stopped.extend(rows.mark_cancelled(carried));
    carried.retain(|id| !stopped.contains(id));
    inbox
        .aborted
        .fetch_add(stopped.len() as u64, Ordering::Relaxed);
}

/// The gauges both status lines carry.
///
/// `window` and `recurrent` are `None` and not zero: frink serves no
/// windowed or recurrent model through this batcher, and the reporter
/// omits a pool it is given `None` for entirely rather than printing a
/// row of zeros an operator would size against.
///
/// With no block budget configured there is no pool to report, so the
/// KV gauge is an empty one -- `used` and `total` both zero, which
/// `ratio()` reads as an idle pool rather than a full one.
pub(super) fn batch_status(
    rows: &Rows,
    prefills: &VecDeque<Prefill>,
    waiting: &VecDeque<Job>,
    budget: &BlockBudget,
) -> BatchStatus {
    let kv_pages = match budget.total {
        Some(total) => PoolUsage::from_available(total, budget.free.load(Ordering::Relaxed)),
        None => PoolUsage::default(),
    };
    BatchStatus {
        running_reqs: rows.len() + fork::seats(prefills),
        queue_reqs: waiting.len(),
        kv_pages,
        page_size: budget.block_size,
        window: None,
        recurrent: None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn worker_loop(
    decoder: Arc<Decoder>,
    decode: DecodeFn,
    rx: Receiver<Job>,
    config: BatcherConfig,
    counters: Arc<Counters>,
    queue: Arc<QueueGate>,
    budget: Arc<BlockBudget>,
    aborts: Arc<AbortInbox>,
    paged: Option<PagedKvConfig>,
    draft: Option<crate::server_draft::ServerDraft>,
) {
    let mut rows = Rows::default();
    // Where upstream cuts an image it may not cut anywhere else.
    let n_batch = crate::prefill_batch::logical_batch();
    let mut prefills: VecDeque<Prefill> = VecDeque::new();
    let mut waiting: VecDeque<Job> = VecDeque::new();
    // Cancellations that arrived before the job they name.
    let mut carried_aborts: HashSet<AbortId> = HashSet::new();
    // The operator-facing batch log. `frink-edge` holds no clock, so
    // the clock is here: one `Instant` per worker, read as seconds,
    // which is all the reporter's throughput arithmetic needs.
    let started = std::time::Instant::now();
    let mut reporter = StatusReporter::new(
        decode_log_interval_from_env(),
        started.elapsed().as_secs_f64(),
    );
    // Until a step fails there: after that the host chooses.
    let mut device_chooses = config.overlap && decoder.chooses_on_device();
    loop {
        // Only a completely idle worker blocks: with a prompt still
        // chunking, or a job waiting for capacity that an in-flight row
        // will return, there is always work to do on the next tick.
        if rows.is_empty() && prefills.is_empty() && waiting.is_empty() {
            // Whatever ended the last request, nothing is seated while
            // the worker waits: the store below ran before it ended.
            counters.running.store(0, Ordering::Relaxed);
            match rx.recv() {
                Ok(job) => waiting.push_back(job),
                Err(_) => break,
            }
        }
        drain_channel(&rx, &mut waiting);
        // Before anything else this tick, and before any forward pass:
        // the one window in which mutating the batch is safe.
        apply_aborts(
            &aborts,
            &mut carried_aborts,
            &mut waiting,
            &mut prefills,
            &mut rows,
            &queue,
            &budget,
        );
        rows.flush_finished(&budget);
        let admitted = admit(
            &decoder,
            &mut waiting,
            &mut prefills,
            &mut rows,
            &config,
            &queue,
            &budget,
            paged.as_ref(),
            &counters,
        );
        if admitted.new_seqs > 0 {
            let status = batch_status(&rows, &prefills, &waiting, &budget);
            tracing::info!(
                "{}",
                reporter.report_prefill(started.elapsed().as_secs_f64(), &admitted, &status)
            );
        }
        let held = rows.blocks_held() + prefills.iter().map(|p| p.blocks).sum::<usize>();
        counters.peak_blocks.fetch_max(held, Ordering::Relaxed);
        // After the flush and the admission. A row that ends later in this
        // tick is counted out by the next one, or before the worker blocks.
        counters
            .running
            .store(rows.len() + fork::seats(&prefills), Ordering::Relaxed);
        // With nothing in flight the whole budget is free, and a job
        // that could not fit an empty server was refused at submission
        // -- so an idle worker with a non-empty queue would be a spin,
        // and this is where it would show up.
        debug_assert!(
            !(rows.is_empty() && prefills.is_empty() && !waiting.is_empty()),
            "idle worker cannot admit its queue: {} jobs stuck",
            waiting.len()
        );

        // One bounded prefill chunk per tick, round-robin across the
        // waiting prompts. Round-robin rather than "finish the head
        // first" so a long prompt cannot starve a short one behind it;
        // one chunk rather than "advance every pending prefill" so N
        // concurrent long prompts cost decode one chunk per tick, not N.
        //
        // The chunk is sized against the decode step it SHARES the tick
        // with: every decoding row waits out the whole chunk before its
        // next token, so a constant chunk made admitting a prompt cost
        // more the busier the server was. `rows.len()` is the decode
        // width, known here because the decode step runs below.
        if let Some(mut prefill) = prefills.pop_front() {
            // Before the first chunk: built per row, and again after a
            // preemption, since a draft's state is this row's own and is
            // not carried. A tapped drafter reads the prompt from here.
            if prefill.drafter.is_none() {
                // An image row drafts nothing, as on the private loop.
                let drafter = (config.speculate && !prefill.state.holds_image())
                    .then(|| super::speculate::RowDrafter::for_row(draft.as_ref(), &decoder))
                    .flatten();
                if let Some(layers) = drafter.as_ref().and_then(|d| d.target_layers()) {
                    prefill.state.tap(layers);
                }
                prefill.drafter = Some(drafter);
            }
            let step = step_budget::prefill_budget(
                config.max_batch_tokens,
                rows.len(),
                prefill.state.chunk_ceiling(),
            );
            let before = prefill.state.tokens_processed();
            let chunk_started = std::time::Instant::now();
            let stepped = prefill.state.step_chunk(step, n_batch);
            let chunk_tokens = prefill.state.tokens_processed() - before;
            counters.prefill_chunks.fetch_add(1, Ordering::Relaxed);
            counters
                .prefill_tokens
                .fetch_add(chunk_tokens as u64, Ordering::Relaxed);
            // Per chunk, as it is computed, stamped when it started. A
            // preempted row prefilled again is counted again: the rate
            // is of work done, and that work was done twice.
            if let Some(feed) = &prefill.params.serving {
                feed.prefilled(chunk_started, chunk_tokens);
            }
            prefill.report_progress();
            let done = match stepped {
                Ok(done) => done,
                // This request's failure and nobody else's: its
                // reservation goes back and the batch carries on.
                Err(e) => {
                    budget.release(prefill.blocks);
                    let Prefill { answer, reply, .. } = prefill;
                    answer.reply(&reply, FinishReason::Stop, Some(e));
                    continue;
                }
            };
            if done {
                fork::seat(prefill, &decoder, draft.as_ref(), &mut rows);
            } else {
                prefills.push_back(prefill);
            }
        }

        // Every row that steps takes the KV the step writes first; one
        // that cannot get it evicts rows to make it (`super::growth`).
        // A no-op for rows that reserved their whole answer.
        let evicted = growth::reserve_step(&mut rows, &budget);
        if !evicted.is_empty() {
            counters
                .preempted
                .fetch_add(evicted.len() as u64, Ordering::Relaxed);
            // Newest first, so the oldest lands at the head: the order
            // they were admitted in, as `admit` requeues its own.
            for job in evicted {
                queue.requeue();
                waiting.push_front(job);
            }
        }

        if rows.is_empty() {
            continue;
        }

        let ready = rows.ready();
        if ready.is_empty() {
            rows.flush_finished(&budget);
            continue;
        }

        // Sample one token per ready row. A row that finishes here (EOS
        // or a stop match) simply does not join `active`.
        let mut active: Vec<Uid> = Vec::with_capacity(ready.len());
        // Tokens whose text waits for the forward that feeds them.
        let mut untold: Vec<(Uid, Untold)> = Vec::new();
        for uid in ready {
            let Some(slot) = rows.get_mut(uid) else {
                continue;
            };
            // A token a speculative block already drew and committed:
            // fed now, never drawn twice (`super::speculate`).
            if slot.pending.take().is_some() {
                active.push(uid);
                continue;
            }
            // Moved out, not copied: the forward below replaces them,
            // and a row that ends here never reads them again.
            let logits = std::mem::take(&mut slot.logits);
            if let Some(token) = choose(slot, &logits, &decode) {
                if config.overlap {
                    untold.push((uid, token));
                } else if tell(slot, token, &decode).is_some() {
                    continue;
                }
                active.push(uid);
            }
        }

        // Not while something waits for this worker's tick: a prompt to
        // prefill, a row that just ended, or a job that may evict a row.
        // A job there is no room for waits for a row to end either way.
        if device_chooses
            && active.len() == rows.len()
            && prefills.is_empty()
            && (waiting.is_empty() || config.preempt_after_ticks.is_none())
            && ahead::serves(&rows, &active)
        {
            let stepped = |rows: &Rows, chosen: &mut Result<Vec<Option<usize>>, StepFailed>| {
                let step = 1 + counters.decode_steps.fetch_add(1, Ordering::Relaxed);
                #[cfg(test)]
                if config.fail_step == Some(step) {
                    *chosen = Err(StepFailed::Device("a test said so".to_string()));
                }
                #[cfg(not(test))]
                let _ = (step, chosen);
                if let Some(line) = reporter.report_decode(
                    started.elapsed().as_secs_f64(),
                    active.len(),
                    &batch_status(rows, &prefills, &waiting, &budget),
                ) {
                    tracing::info!("{line}");
                }
                let before = waiting.len();
                drain_channel(&rx, &mut waiting);
                waiting.len() == before && aborts.is_empty()
            };
            let ran = ahead::run(
                &mut rows,
                &active,
                &mut untold,
                &decoder,
                &decode,
                &budget,
                stepped,
            );
            if let Ran::Failed(e) = &ran {
                tracing::warn!("{e}; the step runs again, and the host chooses from here on");
                device_chooses = false;
            }
            if !matches!(ran, Ran::Refused) {
                rows.flush_finished(&budget);
                continue;
            }
        }

        if !active.is_empty() {
            // Each row's speculative block after its newest token, empty
            // for a row that does not draft (`super::speculate`).
            let mut drafts: Vec<Vec<usize>> = Vec::with_capacity(active.len());
            active.retain(|&uid| {
                let slot = rows.get_mut(uid).expect("active row exists");
                let capacity = slot.capacity(&budget);
                match super::speculate::draft_block(slot, &decoder, capacity) {
                    Ok(draft) => drafts.push(draft),
                    // This row's failure alone: it is not fed again, and the
                    // text of the token it has drawn still goes out.
                    Err(why) => {
                        if let Some(i) = untold.iter().position(|(of, _)| *of == uid) {
                            tell(slot, untold.remove(i).1, &decode);
                        }
                        slot.fail(why.into());
                        return false;
                    }
                }
                true
            });
            if active.is_empty() {
                rows.flush_finished(&budget);
                continue;
            }
            let mut checkpoints: Vec<_> = active
                .iter()
                .zip(&drafts)
                .map(|(&uid, draft)| {
                    let slot = rows.get(uid).expect("active row exists");
                    super::speculate::checkpoint(slot, &decoder, draft)
                })
                .collect();
            // A tapped drafter reads the target's stream at every
            // position its row writes, so a batch holding one is tapped, and
            // goes through the lanes body even on a tick nobody drafts.
            // Every such row shares the server's one draft, so one list
            // of taps serves them all.
            let taps: Vec<usize> = active
                .iter()
                .find_map(|&uid| {
                    rows.get(uid)
                        .and_then(|s| s.drafter.as_ref())
                        .and_then(|d| d.target_layers())
                        .map(<[usize]>::to_vec)
                })
                .unwrap_or_default();
            let speculating = !taps.is_empty() || drafts.iter().any(|d| !d.is_empty());
            // `active[j]` names the row that owns `logits_batch[j]`.
            // The kernel takes slices, so the batch itself is
            // positional -- but the position maps to a *uid*, so the
            // scatter below cannot land on the wrong request even if
            // the table changes shape between steps.
            let tokens: Vec<usize> = active
                .iter()
                .map(|&uid| {
                    *rows
                        .get(uid)
                        .unwrap()
                        .answer
                        .tokens
                        .generated_ids
                        .last()
                        .unwrap()
                })
                .collect();
            let positions: Vec<usize> = active
                .iter()
                .map(|&uid| rows.get(uid).unwrap().at.next.0)
                .collect();
            // Taken out of the rows for the call and put straight
            // back below, so one call sees the whole batch. For a paged
            // row this moves only the per-layer caches; the LEASE stays
            // in the row, so the page groups stay accounted even though
            // the caches are momentarily elsewhere.
            let paged = matches!(rows.get(active[0]).map(|s| &s.kv), Some(RowKv::Paged(_)));
            let mut contiguous_refs: Vec<Vec<KvCache>> = Vec::new();
            let mut paged_refs: Vec<Vec<PagedKvCache>> = Vec::new();
            for &uid in &active {
                let slot = rows.get_mut(uid).expect("active row exists");
                let held = slot.at.rows.0;
                let token = *slot
                    .answer
                    .tokens
                    .generated_ids
                    .last()
                    .expect("an active row has a token");
                match &mut slot.kv {
                    RowKv::Contiguous(c) => contiguous_refs.push(std::mem::take(c)),
                    RowKv::Paged(lease) => {
                        // Before the caches leave the lease: the slide
                        // moves page groups between the lease's own
                        // books and its block tables, so it has to see
                        // both. A no-op unless every layer slides by the
                        // same window.
                        lease.observe_sampled(token, held + 1, false);
                        lease.before_step(held);
                        paged_refs.push(std::mem::take(lease.caches_mut()));
                    }
                }
            }
            // `j` below indexes `active`, and only one of the two
            // vectors is populated, so it indexes that one. That holds
            // because the backing is a server-wide choice and every row
            // shares it -- asserted rather than assumed, since a mixed
            // batch would silently pair row `j` with another row's KV.
            debug_assert!(
                contiguous_refs.len() == active.len() || paged_refs.len() == active.len(),
                "every row in a batch must share one KV backing"
            );
            let store = paged.then(|| {
                Arc::clone(match &rows.get(active[0]).expect("active row exists").kv {
                    RowKv::Paged(lease) => lease.store(),
                    RowKv::Contiguous(_) => unreachable!("checked above"),
                })
            });
            let mut kv = match &store {
                Some(store) => MultiSeqKv::Paged {
                    caches: &mut paged_refs,
                    stores: store,
                },
                None => MultiSeqKv::Contiguous(&mut contiguous_refs),
            };
            // `first_row[j]` is where row `active[j]`'s logits start: one
            // row for its newest token, and one per drafted token after.
            let mut first_row = Vec::with_capacity(active.len());
            let mut features_batch: Vec<Vec<f32>> = Vec::new();
            let (first, features) = (&mut first_row, &mut features_batch);
            let mut forward = || {
                if !speculating {
                    first.extend(0..active.len());
                    return decoder.forward_multi_seq_kv(&tokens, &positions, &mut kv);
                }
                let (mut row_tokens, mut row_positions, mut row_lanes) =
                    (Vec::new(), Vec::new(), Vec::new());
                for (j, draft) in drafts.iter().enumerate() {
                    first.push(row_tokens.len());
                    for (i, &t) in std::iter::once(&tokens[j]).chain(draft).enumerate() {
                        row_tokens.push(t);
                        row_positions.push(positions[j] + i);
                        row_lanes.push(j);
                    }
                }
                let out = decoder
                    .forward_multi_seq_lanes(
                        &row_tokens,
                        &row_positions,
                        &row_lanes,
                        &mut kv,
                        &taps,
                    )
                    .expect("the draft's layers were checked against the target at startup");
                *features = out.features;
                out.logits
            };
            let mut logits_batch = if untold.is_empty() {
                forward()
            } else {
                frink_core::par::on_workers_beside(forward, || {
                    for (uid, token) in untold.drain(..) {
                        tell(rows.get_mut(uid).expect("active row"), token, &decode);
                    }
                })
            };
            counters.decode_steps.fetch_add(1, Ordering::Relaxed);
            // Every forward counts; only every Nth emits. The silent
            // ones are exactly what the emitted line's throughput is
            // measuring, and it measures the gap since the LAST EMITTED
            // line rather than the whole run -- what an operator reads
            // a decode log for is a change, and a lifetime mean is the
            // one statistic that cannot show one.
            if let Some(line) = reporter.report_decode(
                started.elapsed().as_secs_f64(),
                active.len(),
                &batch_status(&rows, &prefills, &waiting, &budget),
            ) {
                tracing::info!("{line}");
            }
            for (j, &uid) in active.iter().enumerate() {
                let slot = rows
                    .get_mut(uid)
                    .expect("an active row cannot vanish mid-step");
                match &mut slot.kv {
                    RowKv::Contiguous(c) => *c = std::mem::take(&mut contiguous_refs[j]),
                    RowKv::Paged(lease) => *lease.caches_mut() = std::mem::take(&mut paged_refs[j]),
                }
                let first = first_row[j];
                if !taps.is_empty() {
                    super::speculate::observe_verify(
                        slot,
                        positions[j],
                        &drafts[j],
                        &features_batch[first..first + 1 + drafts[j].len()],
                    );
                }
                if slot.finish.is_some() {
                    // A stop string ended the answer while this step ran:
                    // of the block, only the newest token is the answer's.
                    super::speculate::discard(slot, &decoder, &drafts[j]);
                } else if drafts[j].is_empty() {
                    slot.logits = std::mem::take(&mut logits_batch[first]);
                    slot.at.advance_tokens(1);
                    slot.answer.rounds.forwards += 1;
                } else {
                    let rows_of = &logits_batch[first..first + 1 + drafts[j].len()];
                    let block = checkpoints[j].take();
                    super::speculate::settle(
                        slot,
                        rows_of,
                        &drafts[j],
                        &decode,
                        &decoder,
                        block.as_ref(),
                    );
                }
                super::speculate::forget_rejected(slot);
                // A pending token is fed next tick, and the budget is
                // checked after that forward, as for any other token.
                if slot.pending.is_none()
                    && slot.finish.is_none()
                    && slot.answer.tokens.generated_ids.len() >= slot.max_tokens
                {
                    slot.finish = Some(FinishReason::Length);
                }
            }
        }

        rows.flush_finished(&budget);
    }
}
