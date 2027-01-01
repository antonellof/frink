//! The handle callers hold: submits a job, owns the worker thread, and
//! reports what the worker has done.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use frink_models::mmproj::cursor::CacheRows;
use frink_models::tokenizer::StopTokens;
use frink_models::Decoder;

use crate::budget::ContextCeiling;
use crate::generate::{
    paged_hold_positions, paged_window_policy, DecodeError, ForkRefused, GenerationParams,
    PagedKvConfig, PagedRoom,
};
#[cfg(test)]
use crate::generate::{FinishReason, Usage};
use crate::policy::anchor::WindowPolicy;

use super::block_budget::BlockBudget;
use super::config::{BatcherConfig, BatcherEvent, DecodeFn, Finished};
use super::counters::{BatcherStats, Counters};
use super::fork::Batched;
use super::prompt::BatchPrompt;
use super::queue::{AbortInbox, QueueGate, QueueSlot};
use super::row::Job;
use super::worker::worker_loop;

/// Owns a dedicated worker thread that batches decode steps. Cheap to
/// clone (`Sender` only); the worker stays alive as long as any clone
/// (or the original) exists.
#[derive(Clone)]
pub struct ContinuousBatcher {
    tx: Sender<Job>,
    counters: Arc<Counters>,
    queue: Arc<QueueGate>,
    budget: Arc<BlockBudget>,
    aborts: Arc<AbortInbox>,
    /// The window a paged row slides by, when the store is paged and
    /// every layer of this model slides by the same window.
    ///
    /// Held here so the block budget prices a request at what it will
    /// actually hold. Without it the budget would keep pricing a
    /// windowed request at its whole context and refuse admissions the
    /// paged store would happily serve -- two components disagreeing
    /// about the same server.
    paged_window: Option<WindowPolicy>,
    /// The paged store's whole size: a request it could never hold is
    /// refused before it queues.
    paged_room: Option<PagedRoom>,
    /// The knobs this worker was spawned with, kept so `stats()` can
    /// report them. The worker owns its own copy (`BatcherConfig` is
    /// `Copy`); this one exists to be *read back*, which is what makes
    /// `-np` and `-ub` verifiable from outside the process rather than
    /// only assertable from inside it.
    config: BatcherConfig,
}

/// A place in the queue, taken before the job exists
/// ([`ContinuousBatcher::reserve`]), and what the prompt's size settled.
/// Dropped unsent, the place is free again.
pub(crate) struct Seat {
    slot: QueueSlot,
    /// The rows it was priced for.
    rows: CacheRows,
    /// The answers it was priced for.
    choices: usize,
    /// The request's `max_tokens`, cut to what the context leaves.
    max_tokens: usize,
    /// For every answer together.
    blocks: usize,
}

pub(super) struct WorkerGuard {
    pub(super) _join: JoinHandle<()>,
}

impl ContinuousBatcher {
    /// Spawns the worker. Holds `decoder` and a detokenize callback for
    /// the worker's lifetime. Returns the shareable handle; the worker
    /// exits when the last `ContinuousBatcher` clone is dropped.
    /// Spawns the worker with the scheduler knobs passed in rather than
    /// read from the environment, building the ceiling from
    /// `config.max_context` and the decoder's own shape.
    ///
    /// Tests use this: two tests setting `FRINK_CB_*` in one process
    /// would race each other. Production goes through
    /// [`Self::spawn_with_ceiling`], so the ceiling the batched path
    /// enforces is the same *object* the private path enforces rather
    /// than a second copy of the same arithmetic.
    #[cfg(test)]
    pub fn spawn_with_config(
        decoder: Arc<Decoder>,
        decode: DecodeFn,
        config: BatcherConfig,
    ) -> Self {
        Self::spawn_with_config_paged(decoder, decode, config, None)
    }

    /// `spawn_with_config` with a paged store, for the tests that check
    /// batching and paging compose.
    #[cfg(test)]
    pub fn spawn_with_config_paged(
        decoder: Arc<Decoder>,
        decode: DecodeFn,
        config: BatcherConfig,
        paged: Option<PagedKvConfig>,
    ) -> Self {
        let ceiling = Arc::new(ContextCeiling::new(
            config.max_context,
            // Prefill runs one token at a time here, so a sliding layer
            // needs `window + 1 - 1` positions live: chunk = 1.
            frink_models::KvShape::host(&decoder.config),
        ));
        Self::spawn_with_ceiling(decoder, decode, config, ceiling, paged, None)
    }

    /// `spawn_with_config` with the per-request context ceiling handed
    /// in rather than rebuilt from `config.max_context`.
    ///
    /// This is the production entry point. The point of passing the
    /// `Arc` is that `crate::main` builds exactly one `ContextCeiling`
    /// for the loaded model and gives it to both the batcher and the
    /// private `generate` path: a request refused by one is refused by
    /// the other, priced identically, counted once.
    pub fn spawn_with_ceiling(
        decoder: Arc<Decoder>,
        decode: DecodeFn,
        config: BatcherConfig,
        ceiling: Arc<ContextCeiling>,
        paged: Option<PagedKvConfig>,
        draft: Option<crate::server_draft::ServerDraft>,
    ) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let counters = Arc::new(Counters::default());
        let queue = Arc::new(QueueGate::new(config.max_queue));
        let budget = Arc::new(BlockBudget::new(
            config.kv_block_size,
            config.kv_blocks,
            ceiling,
        ));
        let aborts = Arc::new(AbortInbox::default());
        let paged_window = paged
            .as_ref()
            .and_then(|p| paged_window_policy(&decoder, p));
        let paged_room = paged.as_ref().map(|p| PagedRoom::of(&decoder, p));
        let worker_counters = Arc::clone(&counters);
        let worker_queue = Arc::clone(&queue);
        let worker_budget = Arc::clone(&budget);
        let worker_aborts = Arc::clone(&aborts);
        let worker_paged = paged.clone();
        let _join = thread::Builder::new()
            .name("frink-continuous-batch".into())
            .spawn(move || {
                #[cfg(test)]
                let _host = config
                    .on_host
                    .then(frink_core::weight_matrix::HostScope::new);
                worker_loop(
                    decoder,
                    decode,
                    rx,
                    config,
                    worker_counters,
                    worker_queue,
                    worker_budget,
                    worker_aborts,
                    worker_paged,
                    draft,
                )
            })
            .expect("spawn continuous-batch worker");
        // Detach join handle intentionally: dropping the last Sender
        // closes `rx` and ends the loop. Keep a process-lifetime leak
        // of the JoinHandle via Box::leak so dropping batcher clones
        // does not join (callers may still be mid-generate).
        let _guard: &'static WorkerGuard = Box::leak(Box::new(WorkerGuard { _join }));
        ContinuousBatcher {
            tx,
            counters,
            queue,
            budget,
            aborts,
            paged_window,
            paged_room,
            config,
        }
    }

    /// Whether this batcher's rows draft speculative blocks: what
    /// `GET /slots` reports per seat, as llama.cpp's `can_speculate`.
    pub fn speculates(&self) -> bool {
        self.config.speculate
    }

    /// Live scheduler counters. Cheap (a handful of relaxed atomic
    /// loads) and safe to call from any thread while the worker runs.
    pub fn stats(&self) -> BatcherStats {
        BatcherStats {
            prefill_chunks: self.counters.prefill_chunks.load(Ordering::Relaxed),
            prefill_tokens: self.counters.prefill_tokens.load(Ordering::Relaxed),
            decode_steps: self.counters.decode_steps.load(Ordering::Relaxed),
            queue_depth: self.queue.depth(),
            queue_rejected: self.queue.rejected(),
            kv_blocks_total: self.budget.total.unwrap_or(0),
            kv_blocks_free: self.budget.free(),
            kv_block_size: self.budget.block_size,
            kv_rejected_too_large: self.budget.rejected_too_large.load(Ordering::Relaxed),
            kv_rejected_context_length: self.budget.ceiling.refused(),
            kv_blocks_peak: self.counters.peak_blocks.load(Ordering::Relaxed),
            aborted: self.aborts.aborted(),
            preempted: self.counters.preempted.load(Ordering::Relaxed),
            // `usize::MAX` is `BatcherConfig`'s "unlimited"; a gauge
            // reporting 18446744073709551615 would read as a number
            // somebody chose.
            max_seqs: if self.config.max_seqs == usize::MAX {
                0
            } else {
                self.config.max_seqs
            },
            prefill_chunk: self.config.prefill_chunk,
            running: self.counters.running.load(Ordering::Relaxed),
        }
    }

    /// Submit one generation job and block until it finishes. Safe to
    /// call from many `spawn_blocking` tasks concurrently -- they
    /// serialize only on the shared decode worker, which is the point.
    ///
    /// For tests: the server calls [`Self::reserve`] itself, before an
    /// image prompt is encoded, and then [`Self::generate_seated`].
    #[cfg(test)]
    pub fn generate(
        &self,
        prompt: impl Into<BatchPrompt>,
        params: GenerationParams,
        stop_tokens: StopTokens,
    ) -> Result<(FinishReason, Vec<usize>, String, Usage), DecodeError> {
        self.generate_streaming(prompt, params, stop_tokens, None::<fn(&str)>)
    }

    /// Like [`Self::generate`], but invokes `on_chunk` on the worker
    /// thread for each detokenized piece as it becomes visible.
    #[cfg(test)]
    pub fn generate_streaming(
        &self,
        prompt: impl Into<BatchPrompt>,
        params: GenerationParams,
        stop_tokens: StopTokens,
        mut on_chunk: Option<impl FnMut(&str)>,
    ) -> Result<(FinishReason, Vec<usize>, String, Usage), DecodeError> {
        let prompt = prompt.into();
        let on_chunk = on_chunk.as_mut().map(|f| |_: usize, text: &str| f(text));
        let batched = self.generate_choices(prompt, params, stop_tokens, on_chunk)?;
        let f = batched.choices.into_iter().next().expect("one answer");
        Ok((f.finish, f.ids, f.text, batched.usage))
    }

    /// Every answer of a request, for the tests that ask for several.
    #[cfg(test)]
    pub(crate) fn generate_choices(
        &self,
        prompt: impl Into<BatchPrompt>,
        params: GenerationParams,
        stop_tokens: StopTokens,
        on_chunk: Option<impl FnMut(usize, &str)>,
    ) -> Result<Batched, DecodeError> {
        let prompt = prompt.into();
        let (rows, image) = (prompt.rows(), !prompt.recomputable());
        let seat = self.reserve(rows, image, params.max_tokens, params.choices())?;
        self.generate_seated(seat, prompt, params, stop_tokens, on_chunk)
    }

    /// Refuses more answers than one request may have here: the batch's
    /// seats, as llama-server's `n` runs from 1 to `-np`, and one on a
    /// store whose pages slide. Asked by [`Self::reserve`], and by a
    /// stream before its 200.
    pub(crate) fn refuse_choices(&self, choices: usize) -> Result<(), DecodeError> {
        let limit = self.config.max_seqs;
        if choices > limit {
            return Err(DecodeError::TooManyChoices { choices, limit });
        }
        if choices > 1 && self.paged_window.is_some() {
            return Err(ForkRefused::SlidingWindow.into());
        }
        Ok(())
    }

    /// Takes a place in the queue for a prompt of `rows` rows and
    /// `choices` answers, or refuses it: everything that can be refused
    /// from its size. Apart from [`Self::generate_seated`] because an image
    /// prompt's size is known before its images are encoded, and encoding
    /// one for a request the queue then refuses would be the dearest work
    /// an overloaded server does.
    pub fn reserve(
        &self,
        rows: CacheRows,
        holds_image: bool,
        max_tokens: usize,
        choices: usize,
    ) -> Result<Seat, DecodeError> {
        // Priced before a queue slot is taken for the prompt, so a retry
        // storm costs a rejection rather than memory.
        let (max_tokens, blocks) = self.price(rows, holds_image, max_tokens, choices)?;
        let slot = self.queue.slot().map_err(|queued| DecodeError::QueueFull {
            queued,
            cap: self.queue.cap,
        })?;
        Ok(Seat {
            slot,
            rows,
            choices,
            max_tokens,
            blocks,
        })
    }

    /// [`Self::reserve`] for an image prompt that held a place and lost
    /// the prefix it was counting on ([`DecodeError::PrefixEvicted`]): it
    /// goes back into the queue, which may be full, as a preempted row
    /// does.
    pub(crate) fn reserve_again(
        &self,
        rows: CacheRows,
        max_tokens: usize,
        choices: usize,
    ) -> Result<Seat, DecodeError> {
        let (max_tokens, blocks) = self.price(rows, true, max_tokens, choices)?;
        Ok(Seat {
            slot: self.queue.slot_again(),
            rows,
            choices,
            max_tokens,
            blocks,
        })
    }

    /// What a prompt of `rows` rows may generate and the blocks that
    /// takes for `choices` answers, each charged its whole length, or why
    /// no wait would serve it.
    fn price(
        &self,
        rows: CacheRows,
        holds_image: bool,
        max_tokens: usize,
        choices: usize,
    ) -> Result<(usize, usize), DecodeError> {
        self.refuse_choices(choices)?;
        // A request that could never fit is refused first, and refused
        // with the ceiling named: queueing it would only make it wait
        // for capacity that will never be enough. This is the
        // immovable half of the rejection split -- 400, not 503.
        //
        // `fit` first, the same call the private loop makes: a prompt
        // that fits with room to spare is SERVED with whatever output
        // budget remains, rather than refused over a `max_tokens` the
        // caller never sent (`ContextCeiling::fit`). Only the prompt's
        // own size and an unrepresentable sum refuse here.
        //
        // Rows, not ids: an image holds KV and no id.
        let prompt_rows = rows.0;
        let max_tokens = self.budget.ceiling.fit(prompt_rows, max_tokens)?;
        let max_tokens = self.shared_out(prompt_rows, max_tokens, choices);
        let max_seq_len = prompt_rows.saturating_add(max_tokens);
        // What this request will HOLD, which is its whole length unless
        // a sliding window gives the tail back as it goes. The ceiling
        // is still checked against the full length below: a window
        // bounds the memory, not what the request asked for, and a
        // deployment that caps context at 8k means 8k either way.
        let positions = paged_hold_positions(
            max_seq_len,
            prompt_rows,
            self.budget.block_size,
            self.paged_window.as_ref(),
        );
        let blocks = self.budget.blocks_for(positions).saturating_mul(choices);
        if let Some(refusal) = self
            .budget
            .immovable_refusal(max_seq_len, positions, choices)
        {
            return Err(refusal);
        }
        // A row that takes its pages as it decodes (`super::growth`) is
        // refused here only when its prompt alone could never fit.
        let grows = self.config.preempt_after_ticks.is_some()
            && self.paged_window.is_none()
            && !holds_image
            && choices == 1;
        let least = if grows { prompt_rows } else { max_seq_len };
        let room = self.paged_room.as_ref();
        if let Some(refusal) = room.and_then(|room| room.refusal(prompt_rows, least, choices)) {
            return Err(refusal);
        }
        Ok((max_tokens, blocks))
    }

    /// `max_tokens` cut to what each of `choices` answers can hold when all
    /// of them are seated together. The context ceiling alone would let one
    /// answer fill the KV, and derived limits make the two the same size.
    ///
    /// Never cut below one token: a prompt that leaves no room for it is
    /// refused by the checks that follow, which name what is too small.
    fn shared_out(&self, prompt_rows: usize, max_tokens: usize, choices: usize) -> usize {
        if choices == 1 {
            return max_tokens;
        }
        let ledger = self.budget.share(choices);
        let store = self.paged_room.as_ref();
        let store = store.map(|room| room.share(prompt_rows, choices));
        [ledger, store]
            .into_iter()
            .flatten()
            .map(|positions| positions.saturating_sub(prompt_rows).max(1))
            .fold(max_tokens, usize::min)
    }

    /// Runs a prompt whose place was taken by [`Self::reserve`], and
    /// returns once every one of its answers has ended. `on_chunk` is told
    /// which answer a piece of text belongs to.
    pub fn generate_seated(
        &self,
        seat: Seat,
        prompt: BatchPrompt,
        mut params: GenerationParams,
        stop_tokens: StopTokens,
        mut on_chunk: Option<impl FnMut(usize, &str)>,
    ) -> Result<Batched, DecodeError> {
        let Seat {
            slot,
            rows,
            choices,
            max_tokens,
            blocks,
        } = seat;
        let asked = (prompt.rows(), params.choices());
        if (rows, choices) != asked {
            return Err(DecodeError::Unsupported(format!(
                "a prompt of {} rows and {} answers was given the queue place of one of {} and \
                 {choices}",
                asked.0 .0, asked.1, rows.0
            )));
        }
        params.max_tokens = max_tokens;
        let (reply_tx, reply_rx) = mpsc::channel::<BatcherEvent>();
        let abort = self.aborts.next_id();
        let cancel = params.cancel.clone();
        if self
            .tx
            .send(Job {
                prompt,
                params,
                stop_tokens,
                reply: reply_tx,
                abort,
                blocks,
                skips: 0,
                waited: 0,
                answer: None,
            })
            .is_err()
        {
            // The worker is gone, so nothing will ever dequeue this
            // job: `slot` gives its place back.
            return Err(DecodeError::KvPoolExhausted);
        }
        slot.sent();
        // Registered after the send, so an id only ever reaches the
        // inbox for a job the worker will actually see. `on_cancel`
        // fires immediately if the token is already cancelled, so the
        // window between the send and this line loses nothing.
        if let Some(token) = cancel {
            let inbox = Arc::clone(&self.aborts);
            token.on_cancel(move || inbox.enqueue(abort));
        }
        let mut ended: Vec<Option<Finished>> = (0..choices).map(|_| None).collect();
        loop {
            match reply_rx.recv() {
                Ok(BatcherEvent::Chunk { choice, text }) => {
                    if let Some(ref mut f) = on_chunk {
                        f(choice, &text);
                    }
                }
                Ok(BatcherEvent::Finished { choice, result }) => {
                    match *result {
                        Ok(answer) => ended[choice] = Some(answer),
                        // One answer that cannot be given fails the
                        // request, as on the private loop, and the others
                        // are not decoded for nobody.
                        Err(e) => {
                            if choices > 1 {
                                self.aborts.enqueue(abort);
                            }
                            return Err(e);
                        }
                    }
                    if ended.iter().all(Option::is_some) {
                        return Ok(Batched::of(ended.into_iter().flatten().collect()));
                    }
                }
                Err(_) => return Err(DecodeError::KvPoolExhausted),
            }
        }
    }
}
