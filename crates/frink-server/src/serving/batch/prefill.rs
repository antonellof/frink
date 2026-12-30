//! Chunked prefill: a prompt as a resumable state machine rather than
//! one uninterruptible `forward_token` loop.
//!
//! Chunking is a *scheduling* boundary, not a numerical one. Each chunk
//! runs the same prompt slice at the same positions, so chunk size never
//! changes the final logits or sampled tokens (asserted by
//! `prefill_chunking_does_not_change_logits`).
//!
//! The prompt is chunks, text being the case of one. An image runs
//! through [`ChunkRun`], the cursor and image step the private loop's
//! `eval_chunks` runs on, so the two cannot place or cut one differently.

use std::sync::mpsc::Sender;

use frink_core::cache::KvCache;
use frink_models::mmproj::cursor::{Batch, CacheRows, ChunkRun, Cursor, ImageSlice};
use frink_models::mmproj::decode::{prompt_rows, text_tokens, Chunk, ENDS_WITH_AN_IMAGE};
use frink_models::mmproj::target::CachedDecoder;
use frink_models::tokenizer::StopTokens;
use frink_models::Decoder;
use std::sync::Arc;

use crate::generate::{DecodeError, FinishReason, GenerationParams, PagedLease};

use super::answer::Answer;
use super::config::BatcherEvent;
use super::prompt::BatchPrompt;
use super::queue::AbortId;
use super::row::{RowKv, Slot};

/// One request's prefill as a resumable state machine.
///
/// Holds the KV `caches` being built, how many prompt rows have been
/// processed, and the logits produced by the most recent token.
/// `step_chunk` advances by at most `chunk_size` tokens and reports
/// whether the prompt is finished, which converts an unbounded prefill
/// into a bounded unit of work the scheduler can interleave with
/// decode.
pub struct PrefillState {
    decoder: Arc<Decoder>,
    kv: RowKv,
    /// What this prefill must run. An *empty* prompt is stored as
    /// a single token 0, matching the private `generate` loop: one
    /// forward pass is still required to produce the logits the first
    /// sampled token comes from.
    chunks: Arc<[Chunk]>,
    /// The prompt's rows.
    total: CacheRows,
    /// The prompt, when it holds an image.
    media: Option<BatchPrompt>,
    /// How far through `chunks` this prefill has got. Never assigned a
    /// literal: it is seeded from, and re-checked against,
    /// [`RowKv::at`] -- see [`PrefillState::over`].
    run: ChunkRun,
    logits: Vec<f32>,
    chunk_size: usize,
    /// Layers whose inputs a DFlash draft reads, empty for every other
    /// row; and those inputs at every position run so far.
    taps: Vec<usize>,
    features: Vec<Vec<f32>>,
}

impl PrefillState {
    pub fn new(decoder: Arc<Decoder>, prompt_tokens: &[usize], chunk_size: usize) -> Self {
        let kv = RowKv::Contiguous(decoder.config.new_kv_caches());
        PrefillState::over(
            decoder,
            kv,
            text_chunks(prompt_tokens),
            Cursor::default(),
            chunk_size,
        )
    }

    /// A prefill of a prompt that holds an image, its chunks encoded, into
    /// `lease` or a contiguous store of its own. A lease must have adopted
    /// every row the chunks do not hold.
    pub(super) fn new_media(
        decoder: Arc<Decoder>,
        prompt: BatchPrompt,
        chunk_size: usize,
        lease: Option<PagedLease>,
    ) -> Self {
        let kv = match lease {
            Some(lease) => RowKv::Paged(lease),
            None => RowKv::Contiguous(decoder.config.new_kv_caches()),
        };
        let media = prompt.media().expect("a prompt that holds an image");
        let (chunks, start) = (Arc::clone(&media.chunks), media.start);
        PrefillState {
            media: Some(prompt),
            ..PrefillState::over(decoder, kv, chunks, start, chunk_size)
        }
    }

    /// A prefill whose KV lives in a shared paged store, with its
    /// pages already reserved.
    ///
    /// Reserved for `prompt + max_tokens` at admission for the same
    /// reason the private path does it: the decode step has nowhere to
    /// report a store that ran dry mid-answer. With preemption on it is
    /// reserved for the prefill alone, and the batcher grows it before
    /// each step, where a fault does have somewhere to go: an eviction
    /// (`super::growth`).
    ///
    /// The lease may arrive with a radix prefix already installed. That
    /// is not this constructor's business to know: [`Self::over`] reads
    /// the starting position off the KV, so a pre-seeded lease and a
    /// cold one take the same path.
    pub fn new_paged(
        decoder: Arc<Decoder>,
        prompt_tokens: &[usize],
        chunk_size: usize,
        lease: PagedLease,
    ) -> Self {
        PrefillState::over(
            decoder,
            RowKv::Paged(lease),
            text_chunks(prompt_tokens),
            Cursor::default(),
            chunk_size,
        )
    }

    /// The ONE place a prefill's starting position is decided, for
    /// every kind of KV a row can have.
    ///
    /// It is read off the KV rather than assumed, because the KV is the
    /// only thing that knows: `push` writes at its cache's `seq_len`
    /// whatever position the caller names. A second constructor that
    /// wrote `tokens_processed: 0` beside this one is exactly how issue
    /// #37 happened -- a paged lease that had adopted a cached prefix
    /// re-ran the whole prompt on top of it -- so there is no second
    /// constructor, and no literal to get wrong.
    ///
    /// `from` is where `chunks` starts.
    fn over(
        decoder: Arc<Decoder>,
        kv: RowKv,
        chunks: Arc<[Chunk]>,
        from: Cursor,
        chunk_size: usize,
    ) -> Self {
        assert!(chunk_size > 0, "prefill chunk size must be positive");
        let total = CacheRows(from.rows.0 + prompt_rows(&chunks));
        let at = kv.at();
        let done = at.rows;
        // `acquire_paged_caches` backs the adopted prefix off by a page
        // so that at least one token is left to run: a prefill with
        // nothing to run produces no logits, and the first sampled
        // token has nowhere to come from. This is the assertion that
        // holds that back-off and this loop to the same story.
        debug_assert!(
            done < total,
            "a prefill must have at least one token left to run, \
             got {} already done of {} -- the adopted \
             prefix was not backed off",
            done.0,
            total.0
        );
        PrefillState {
            decoder,
            kv,
            total,
            media: None,
            run: ChunkRun::past(&chunks, from, at),
            logits: Vec::new(),
            taps: Vec::new(),
            features: Vec::new(),
            chunk_size,
            chunks,
        }
    }

    /// Prompt rows already in this row's KV. Includes any prefix
    /// the lease adopted from the radix tree: those positions are
    /// computed and resident, they were just computed by an earlier
    /// request.
    pub fn tokens_processed(&self) -> usize {
        self.run.at().rows.0
    }

    /// Whether the prompt holds an image.
    pub(super) fn holds_image(&self) -> bool {
        self.media.is_some()
    }

    /// Prompt rows still to run.
    pub fn tokens_remaining(&self) -> usize {
        self.total.0 - self.tokens_processed()
    }

    pub fn is_done(&self) -> bool {
        self.tokens_remaining() == 0
    }

    /// Has every chunk from here on also return the inputs of `layers`
    /// at each position, for a DFlash draft (`super::speculate`). Only
    /// before the first chunk: a draft must see every prompt position.
    /// Contiguous only; a DFlash draft is refused beside the paged
    /// store.
    pub(super) fn tap(&mut self, layers: &[usize]) {
        debug_assert_eq!(self.tokens_processed(), 0, "tapped after a chunk ran");
        debug_assert!(matches!(self.kv, RowKv::Contiguous(_)));
        self.taps = layers.to_vec();
    }

    /// The tapped layer inputs of every position run, handed over once.
    pub(super) fn take_features(&mut self) -> Vec<Vec<f32>> {
        std::mem::take(&mut self.features)
    }

    /// The ceiling this prompt was admitted under (`prefill_chunk`).
    ///
    /// Kept on the state so the worker does not have to thread the
    /// config through to every prefill it advances.
    pub fn chunk_ceiling(&self) -> usize {
        self.chunk_size
    }

    /// Runs at most `budget` further prompt rows, and none past the end
    /// of the chunk it is in. Returns `true` once the whole prompt has
    /// been processed. Calling it again after that is a no-op that still
    /// returns `true`.
    ///
    /// An image whose rows attend to each other is the exception: it runs
    /// up to `n_batch` rows whatever the budget, because cutting it would
    /// change its answer ([`frink_models::mmproj::cursor`]). Every
    /// decoding row waits that one forward out, as on llama-server.
    ///
    /// An error is this prompt's own: rows its model cannot take, or a
    /// prompt with no token after its last image.
    ///
    /// The budget is an ARGUMENT rather than the `chunk_size` field it
    /// used to read, because how much prompt a tick may run depends on
    /// how many rows are decoding in the same tick -- a fact this type
    /// does not have and the worker does. See
    /// [`super::step_budget`].
    pub fn step_chunk(&mut self, budget: usize, n_batch: usize) -> Result<bool, DecodeError> {
        debug_assert!(budget > 0, "a zero prefill budget cannot make progress");
        debug_assert_eq!(
            self.kv.at().rows,
            self.run.at().rows,
            "the KV write cursor and the prompt cursor diverged"
        );
        // A batched decode that attends on the host reads the prompt's rows
        // there, and a Metal prefill leaves placeholders unless it is asked
        // for them. One that stays on the device reads the device's.
        let host_kv = !self.decoder.batch_decodes_on_device();
        let chunks = Arc::clone(&self.chunks);
        let chunk = match self.run.next(&chunks, budget, n_batch) {
            None => return Ok(true),
            Some(Batch::Image(slice)) => {
                let (run, decoder) = (&mut self.run, &self.decoder);
                let mut decode = |slice: ImageSlice<'_>, host_kv, caches: &mut [KvCache]| {
                    let mut target = CachedDecoder {
                        decoder,
                        caches,
                        host_kv,
                    };
                    run.decode_image(&mut target, &chunks, slice)
                        .map_err(DecodeError::from)
                };
                match &mut self.kv {
                    RowKv::Contiguous(caches) => decode(slice, host_kv, caches)?,
                    RowKv::Paged(lease) => {
                        let store = Arc::clone(lease.store());
                        let (rows, pages) = (slice.rows(), lease.caches_mut());
                        decoder.on_contiguous_copy(rows, pages, &store, |copy| {
                            decode(slice, true, copy)
                        })?
                    }
                }
                self.logits = Vec::new();
                return match self.is_done() {
                    true => Err(DecodeError::Unsupported(ENDS_WITH_AN_IMAGE.into())),
                    false => Ok(false),
                };
            }
            Some(Batch::Text(ids)) => ids,
        };
        let pos = self.run.at().next.0;
        self.logits = match &mut self.kv {
            RowKv::Contiguous(caches) if !self.taps.is_empty() => {
                let (logits, features) = self
                    .decoder
                    .forward_batch_last_with_taps(chunk, pos, caches, &self.taps, host_kv)
                    .expect("the draft's layers were checked against the target at startup");
                self.features.extend(features);
                logits
            }
            RowKv::Contiguous(caches) if host_kv => {
                self.decoder.forward_batch_last_host_kv(chunk, pos, caches)
            }
            RowKv::Contiguous(caches) => self.decoder.forward_batch_last(chunk, pos, caches),
            RowKv::Paged(lease) => {
                let store = Arc::clone(lease.store());
                self.decoder
                    .forward_batch_last_paged(chunk, pos, lease.caches_mut(), &store)
                    .expect("the row's pages were reserved at admission")
            }
        };
        self.run.text_decoded(&chunks, chunk.len());
        Ok(self.is_done())
    }

    /// Consumes a finished prefill into the pieces a decode row needs:
    /// KV caches, the logits the first token is sampled from, and where
    /// the first generated token goes.
    ///
    /// Hands the row over to decode, returning the prompt as run
    /// too.
    ///
    /// The ids used to be dropped here, which is why the batched path
    /// could ADOPT a radix prefix and never PUBLISH one: publishing
    /// needs the whole token sequence and the row no longer had it. The
    /// private generate loop kept them and published; the batcher did
    /// not, so prefix sharing under `FRINK_CONTINUOUS_BATCHING=1` was
    /// adopt-only against a tree nothing filled.
    pub(super) fn into_decode_start(self) -> (RowKv, Vec<f32>, Cursor, BatchPrompt) {
        debug_assert!(self.is_done(), "prefill must finish before decoding");
        let at = self.run.at();
        let prompt = match self.media {
            Some(prompt) => prompt,
            None => text_tokens(&self.chunks).into(),
        };
        (self.kv, self.logits, at, prompt)
    }
}

/// A text prompt as the one chunk it is.
fn text_chunks(tokens: &[usize]) -> Arc<[Chunk]> {
    let ids = match tokens {
        [] => vec![0],
        _ => tokens.to_vec(),
    };
    Arc::new([Chunk::Text(ids)])
}

/// An accepted job whose prompt is still being prefilled: the
/// resumable `PrefillState` plus everything the decode row will need
/// once the prompt is through.
pub(super) struct Prefill {
    pub(super) state: PrefillState,
    pub(super) params: GenerationParams,
    pub(super) stop_tokens: StopTokens,
    pub(super) reply: Sender<BatcherEvent>,
    pub(super) abort: AbortId,
    /// Blocks reserved at admission; carried into the `Slot` so the
    /// reservation survives the prefill-to-decode handover.
    pub(super) blocks: usize,
    /// The request's whole answer in blocks, for `Slot::lifetime_blocks`.
    pub(super) lifetime_blocks: usize,
    /// What this request has produced, carried into the `Slot` whole.
    ///
    /// Fresh for a new request. For one re-admitted after a preemption
    /// it is the answer the evicted row held, and `state` is running
    /// the prompt followed by `answer.tokens.generated_ids`.
    ///
    /// Its clock was started at FIRST admission and spans prefill AND
    /// decode. Two clocks handed over at this seam would be two things
    /// that must agree about when prefill ended.
    pub(super) answer: Answer,
    /// What will draft this row's speculative blocks, built at its
    /// first chunk so a DFlash draft can tap the prompt (`None` inside
    /// means the row does not draft).
    pub(super) drafter: Option<Option<super::speculate::RowDrafter>>,
}

impl Prefill {
    /// Tells a stream that asked how much of the prompt is done.
    pub(super) fn report_progress(&self) {
        if let Some(live) = &self.params.live {
            let done = self.state.tokens_processed();
            live.prompt(self.answer.prompt_tokens, self.answer.cached_tokens, done);
        }
    }

    pub(super) fn into_slot(self) -> Slot {
        let Prefill {
            state,
            params,
            stop_tokens,
            reply,
            abort,
            blocks,
            lifetime_blocks,
            mut answer,
            drafter,
        } = self;
        let (kv, logits, at, mut prompt) = state.into_decode_start();
        // A resumed prefill ran the prompt AND what the row had already
        // generated. The row's prompt is the part before that, so the
        // radix publish and the penalties window see the same split an
        // un-preempted row would.
        if !answer.tokens.generated_ids.is_empty() {
            prompt = prompt.before(&answer.tokens.generated_ids);
        }
        // The handover IS the end of prefill, so it is marked here
        // rather than at the call site: every path from a prompt to a
        // decode row goes through this function. Only the first one
        // counts, so a re-admitted row keeps the TTFT it was served at.
        answer.clock.prefill_finished();
        let max_tokens = params.max_tokens;
        Slot {
            kv,
            at,
            logits,
            answer,
            prompt,
            max_tokens,
            stop_tokens,
            params,
            reply,
            // No token to draw, so it ends here: the length is checked
            // after a forward, and this row would never run one.
            finish: (max_tokens == 0).then_some(FinishReason::Length),
            error: None,
            abort,
            blocks,
            lifetime_blocks,
            drafter: drafter.flatten(),
            pending: None,
        }
    }
}
