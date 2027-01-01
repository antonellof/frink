//! The batcher's knobs, and where each one is read from.
//!
//! Every value here is a scalar with a default. Tests pass a
//! [`BatcherConfig`] explicitly rather than setting process environment,
//! which two tests running in parallel cannot do without racing.

use std::sync::mpsc::Sender;
use std::sync::Arc;

use crate::generate::{DecodeError, FinishReason, Usage};
use crate::token_probs::PerTokenProbs;

use super::status::DEFAULT_DECODE_LOG_INTERVAL;

/// Detokenize to RAW BYTES, not text.
///
/// Bytes because a character can straddle two tokens and a batched row
/// is decoded one token at a time: resolving UTF-8 per token turns each
/// half into U+FFFD and loses it (#124). Each row buffers its own tail
/// through `crate::utf8_stream::Utf8Stream` -- per row, because rows
/// interleave and one shared buffer would splice two answers together.
pub(super) type DecodeFn = Arc<dyn Fn(&[usize]) -> Vec<u8> + Send + Sync>;

/// One finished row.
#[derive(Debug)]
pub(crate) struct Finished {
    pub(crate) finish: FinishReason,
    pub(crate) ids: Vec<usize>,
    /// The detokenized answer, stop-trimmed: a stop string may have cut it
    /// short of a full `decode(ids)`.
    pub(crate) text: String,
    /// EMPTY unless the request set `GenerationParams::reports`.
    pub(crate) probs: PerTokenProbs,
    pub(crate) usage: Usage,
    /// What `usage`'s speculation fields were made from, which several
    /// answers' cannot be added up without (`super::fork::Batched`).
    pub(crate) rounds: crate::draft_tally::Rounds,
}

pub(super) type JobResult = Result<Finished, DecodeError>;

/// Worker → caller messages, each saying which of the request's answers it
/// is about. Chunks carry incremental detokenized text; `Finished` ends
/// that answer, and an error in it ends the request.
pub(super) enum BatcherEvent {
    Chunk {
        choice: usize,
        text: String,
    },
    Finished {
        choice: usize,
        result: Box<JobResult>,
    },
}

pub(super) fn send_finished(reply: &Sender<BatcherEvent>, choice: usize, result: JobResult) {
    let result = Box::new(result);
    let _ = reply.send(BatcherEvent::Finished { choice, result });
}

/// Refuses a request before any answer of it exists.
pub(super) fn send_refused(reply: &Sender<BatcherEvent>, error: DecodeError) {
    send_finished(reply, 0, Err(error));
}

/// Prompt tokens run per prefill chunk when `FRINK_CB_PREFILL_CHUNK`
/// is unset. Large enough that a short prompt still prefills in one
/// tick, small enough that a long one cannot monopolize the worker.
pub const DEFAULT_PREFILL_CHUNK: usize = 128;

/// Token positions per KV block when `FRINK_CB_KV_BLOCK_SIZE` is
/// unset. The block is the admission quantum: smaller wastes less on
/// the rounding-up of each request, larger keeps the ledger cheap.
pub const DEFAULT_KV_BLOCK_SIZE: usize = 256;

/// Jobs allowed to wait for admission when `FRINK_CB_MAX_QUEUE` is
/// unset. Deep enough that a normal burst queues instead of failing,
/// shallow enough that a retry storm is refused while the server can
/// still refuse cheaply.
pub const DEFAULT_MAX_QUEUE: usize = 512;

/// Scheduler knobs, read from the environment by `from_env` and passed
/// explicitly by tests (which must not race each other over process
/// environment).
#[derive(Clone, Copy, Debug)]
pub struct BatcherConfig {
    /// Cap on in-flight sequences, counting prompts still prefilling.
    pub max_seqs: usize,
    /// Prompt tokens per `PrefillState::step_chunk` call.
    pub prefill_chunk: usize,
    /// Tokens one tick may run, prompt and generated together.
    ///
    /// The prefill chunk is sized against this minus the decode width,
    /// so a tick's cost stays near it instead of growing with the
    /// batch. See [`super::step_budget`].
    pub max_batch_tokens: usize,
    /// Jobs that may wait for admission before new ones are refused.
    pub max_queue: usize,
    /// Token positions per KV block, the admission quantum.
    pub kv_block_size: usize,
    /// Total KV blocks the scheduler may hand out, or `None` for no
    /// block budget (sequence count alone, the pre-budget behaviour).
    pub kv_blocks: Option<usize>,
    /// Token positions (prompt + `max_tokens`) any single request may
    /// ask for, or `None` for no per-request ceiling.
    pub max_context: Option<usize>,
    /// Admission passes the job admission would take next may wait
    /// before the most recently admitted decoding rows are preempted to
    /// make room for it, or `None` for no preemption (the default).
    /// See [`super::preempt`].
    pub preempt_after_ticks: Option<u32>,
    /// Whether rows draft speculative blocks (`super::speculate`). On
    /// in production; off for the scheduling tests that count one
    /// token per decode step.
    pub speculate: bool,
    /// Whether a token's text is decoded, held to the stop strings and sent
    /// beside the forward that feeds it (`super::overlap`), or before it,
    /// and whether a step the device chose the tokens of is followed by the
    /// next before they are read (`super::ahead`). The answers are the same.
    pub overlap: bool,
    /// Which decode step, from 1, is reported as failed on the device.
    #[cfg(test)]
    pub fail_step: Option<u64>,
    /// Whether the worker keeps to the host: a `HostScope` in the test holds
    /// for the test's own thread only.
    #[cfg(test)]
    pub on_host: bool,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        BatcherConfig {
            max_seqs: usize::MAX,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            max_batch_tokens: super::step_budget::DEFAULT_MAX_BATCH_TOKENS,
            max_queue: DEFAULT_MAX_QUEUE,
            kv_block_size: DEFAULT_KV_BLOCK_SIZE,
            kv_blocks: None,
            max_context: None,
            preempt_after_ticks: None,
            speculate: true,
            overlap: true,
            #[cfg(test)]
            fail_step: None,
            #[cfg(test)]
            on_host: false,
        }
    }
}

impl BatcherConfig {
    pub fn from_env() -> Self {
        BatcherConfig {
            max_seqs: env_positive("FRINK_CB_MAX_SEQS").unwrap_or(usize::MAX),
            prefill_chunk: env_positive(
                crate::prefill_batch::PREFILL_CHUNK_ENV_KEYS[crate::prefill_batch::BATCH_PATH_KEY],
            )
            .unwrap_or(DEFAULT_PREFILL_CHUNK),
            max_batch_tokens: env_positive("FRINK_CB_MAX_BATCH_TOKENS")
                .unwrap_or(super::step_budget::DEFAULT_MAX_BATCH_TOKENS),
            max_queue: env_positive("FRINK_CB_MAX_QUEUE").unwrap_or(DEFAULT_MAX_QUEUE),
            kv_block_size: env_positive("FRINK_CB_KV_BLOCK_SIZE").unwrap_or(DEFAULT_KV_BLOCK_SIZE),
            kv_blocks: env_positive("FRINK_CB_KV_BLOCKS"),
            max_context: env_positive("FRINK_CB_MAX_CONTEXT"),
            preempt_after_ticks: env_ticks("FRINK_CB_PREEMPT_AFTER_TICKS"),
            speculate: true,
            overlap: std::env::var("FRINK_CB_OVERLAP").as_deref() != Ok("0"),
            #[cfg(test)]
            fail_step: None,
            #[cfg(test)]
            on_host: false,
        }
    }
}

pub(super) fn env_positive(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let value: usize = raw
        .parse()
        .unwrap_or_else(|_| panic!("{name} must be a positive integer"));
    assert!(value > 0, "{name} must be a positive integer");
    Some(value)
}

/// A tick count that may be zero: `0` is a meaningful bound ("preempt
/// as soon as the head cannot fit"), unlike the sizes above.
fn env_ticks(name: &str) -> Option<u32> {
    let raw = std::env::var(name).ok()?;
    Some(
        raw.parse()
            .unwrap_or_else(|_| panic!("{name} must be a non-negative integer")),
    )
}

/// How many decode forwards pass between two status lines.
///
/// `FRINK_DECODE_LOG_INTERVAL=0` means "every forward", which the
/// reporter clamps to one rather than dividing by zero. An unparseable
/// value takes the default rather than failing a server to start over a
/// log setting.
pub(super) fn decode_log_interval_from_env() -> usize {
    std::env::var("FRINK_DECODE_LOG_INTERVAL")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(DEFAULT_DECODE_LOG_INTERVAL)
}
