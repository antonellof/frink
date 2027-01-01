//! Why a generation could not run.

use frink_models::mmproj::target::EvalError;
use frink_models::sampling::constrained::DrawError;
use frink_models::sampling::usable_row::UnusableRow;

impl From<EvalError> for DecodeError {
    fn from(why: EvalError) -> Self {
        match why {
            EvalError::Refused(why) => DecodeError::Unsupported(why),
            EvalError::Failed(why) => why.into(),
        }
    }
}

impl From<UnusableRow> for DecodeError {
    fn from(why: UnusableRow) -> Self {
        frink_models::StepFailed::from(why).into()
    }
}

impl From<DrawError> for DecodeError {
    fn from(why: DrawError) -> Self {
        match why {
            DrawError::Row(why) => why.into(),
            DrawError::Constraint(why) => DecodeError::GrammarConstraint {
                detail: why.to_string(),
            },
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("prompt encoded to token id {token}, which is outside this model's vocabulary of {vocab_size} (its tokenizer does not match this checkpoint)")]
    TokenOutOfVocab { token: usize, vocab_size: usize },
    #[error("server is at capacity: the shared KV cache block pool has no free blocks for a new request; retry shortly")]
    KvPoolExhausted,
    /// The paged store no longer holds a prefix this image prompt was
    /// found to start with, and the images in it were not encoded. Raised
    /// before anything is sent; `run_generation_emit` encodes them and
    /// asks again, once, so a client never sees it.
    #[error(
        "the stored prefix of this image prompt was evicted before it was admitted; retry shortly"
    )]
    PrefixEvicted,
    /// A well-formed request this deployment cannot serve, named rather
    /// than approximated. The standing case is `n` > 1 on the paged
    /// store when the checkpoint slides a window, and on an engine
    /// whose recurrent state cannot be forked at all.
    #[error("{0}")]
    Unsupported(String),
    /// The batch scheduler's admission queue is full. Distinct from
    /// `KvPoolExhausted`: nothing is exhausted, the server is simply
    /// further behind than it is willing to queue. Naming the depth and
    /// the cap keeps a retry storm diagnosable -- an operator can tell
    /// "too many clients" from "one request too big".
    #[error("server is at capacity: {queued} requests are already queued for the batch scheduler (limit {cap}); retry shortly")]
    QueueFull { queued: usize, cap: usize },
    /// More answers than the batch decodes sequences at once. Not a wait:
    /// every answer of a request is seated together, so an idle server
    /// refuses it too.
    #[error("`n` (or `best_of`) asks for {choices} answers, and this server decodes at most {limit} sequences at once (-np, FRINK_CB_MAX_SEQS): ask for 1 to {limit}")]
    TooManyChoices { choices: usize, limit: usize },
    /// The request cannot fit a ceiling that will not move: a typed
    /// refusal rather than an out-of-memory kill somewhere downstream.
    ///
    /// `binding` names *which* ceiling, because the two send an
    /// operator to different knobs -- `context_length_exceeded` is the
    /// request's size against what this deployment admits per request,
    /// `device_memory_budget_exceeded` is the whole server's KV budget.
    /// `estimated_bytes` and `limit_bytes` are the KV cost of the
    /// request and of the ceiling, so the arithmetic is checkable
    /// rather than asserted.
    ///
    /// Deliberately not a 503: an idle server refuses this identically,
    /// so "retry shortly" would be a lie.
    #[error("{binding}: {detail}")]
    KvBudgetExceeded {
        /// Machine-readable ceiling code from
        /// [`frink_models::Ceiling::code`].
        binding: &'static str,
        /// KV bytes this request would cost at its full length.
        estimated_bytes: u64,
        /// KV bytes the binding ceiling allows.
        limit_bytes: u64,
        /// Token positions the request asked for (prompt + max_tokens).
        positions: usize,
        /// Token positions the binding ceiling allows.
        positions_limit: usize,
        detail: String,
    },
    /// Grammar-constrained decoding could not continue.
    ///
    /// Two live causes, both properties of the *request* rather than of
    /// the server: a grammar this model's vocabulary cannot spell, so
    /// every logit was masked; and a sampled token the grammar's accept
    /// refused, which means its check and its accept disagreed. Either way the
    /// only alternative is to emit a token the caller's grammar forbids
    /// and report it as constrained output, so this stops instead. See
    /// [`frink_models::grammar_sampler::ConstraintError`], whose text
    /// is carried in `detail`.
    #[error("grammar-constrained decoding stopped: {detail}")]
    GrammarConstraint { detail: String },
    /// A reasoning budget reached the sampler that it could not
    /// enforce: unresolved (a path skipped the tokenizer seam that
    /// turns the caller's number into token sequences) or asked of a
    /// family whose closer cannot be forced. Either way the only
    /// alternative is an unbounded thought served as a bounded one, so
    /// this stops instead. Both causes are meant to be caught earlier
    /// -- the route refuses the family with a 501 -- which is why this
    /// is an error and not a fallback.
    #[error("reasoning budget could not be enforced: {detail}")]
    ReasoningBudget { detail: String },
    /// The device did not finish a batch of this request, and its rows are
    /// lost, or a row it gave cannot be read (#1205). The model is not lost:
    /// the next request starts its own.
    #[error(transparent)]
    DeviceFailed(#[from] frink_models::StepFailed),
}

impl DecodeError {
    /// Seconds to advise a client to wait before retrying, or `None`
    /// for an error retrying cannot fix.
    pub fn retry_after_secs(&self) -> Option<u64> {
        match self {
            DecodeError::TokenOutOfVocab { .. } => None,
            DecodeError::TooManyChoices { .. } => None,
            // A feature this deployment does not have does not appear
            // on a retry.
            DecodeError::Unsupported(_) => None,
            // The same grammar against the same vocabulary fails the
            // same way on every retry.
            DecodeError::GrammarConstraint { .. } => None,
            DecodeError::ReasoningBudget { .. } => None,
            // Out of memory stays so; nothing says when it would not. And
            // the same prompt leaves its range again.
            DecodeError::DeviceFailed(_) => None,
            // Retrying an over-budget request changes nothing: the
            // ceiling it hit is the whole server, not the current load.
            DecodeError::KvBudgetExceeded { .. } => None,
            DecodeError::KvPoolExhausted
            | DecodeError::PrefixEvicted
            | DecodeError::QueueFull { .. } => Some(1),
        }
    }
}
