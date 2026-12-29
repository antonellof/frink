//! What a request asks the decode loop for, and how it may end.

use super::*;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    /// A caller-supplied stop STRING matched, and this is the one that
    /// did.
    ///
    /// Separate from [`Stop`](FinishReason::Stop), which is the model
    /// ending its own turn, because two protocols ask which it was:
    /// Anthropic reports `stop_reason: "stop_sequence"` with the text
    /// beside it, and an agent branches on that to tell "I hit the
    /// fence I put up" from "the model was done". Both still answer
    /// `"stop"` on the OpenAI surface, which has no field for the
    /// distinction.
    ///
    /// The string is the stop as the CALLER spelled it, not the text
    /// that matched it -- they are the same today and the caller's
    /// spelling is the one it can compare against.
    StopSequence(String),
    Length,
    /// A canceller asked for this generation to stop; see the `cancel`
    /// module. Deliberately not folded into `Stop`: the tokens that did
    /// arrive are a partial answer, and a client that cannot tell a
    /// completed answer from an interrupted one will show the second as
    /// the first.
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            // A caller's stop string is still "stop" here: OpenAI's
            // vocabulary has no other value for it, and inventing one
            // would make a completed answer look like a failure to a
            // client that checks against the documented set. The
            // surfaces that CAN say more read the variant instead.
            FinishReason::Stop | FinishReason::StopSequence(_) => "stop",
            FinishReason::Length => "length",
            // Not an OpenAI-defined value -- OpenAI has no cancel
            // endpoint to produce one. A client that does not know the
            // string still sees a terminated stream with *a* finish
            // reason, which is what stops it being read as truncation.
            FinishReason::Cancelled => "cancelled",
        }
    }

    /// The caller-supplied stop string this generation ran into, if it
    /// ran into one.
    ///
    /// `None` covers every other ending, a stop TOKEN included: a
    /// control token in the caller's stop set is not a string the
    /// caller can compare its own `stop` list against, so naming one
    /// here would report a match the caller never asked for.
    pub fn matched_stop(&self) -> Option<&str> {
        match self {
            FinishReason::StopSequence(stop) => Some(stop),
            _ => None,
        }
    }

    /// Proof that this generation produced a WHOLE answer, or `None`
    /// if it did not.
    ///
    /// The match is exhaustive with no `_` arm on purpose: it is the
    /// one place in the server that decides what "the answer is
    /// finished" means, and a variant added to this enum later must
    /// stop this crate compiling here rather than defaulting to
    /// whichever side of the question its author never considered.
    ///
    /// Anything that stores an answer for a LATER caller needs this,
    /// because storing a partial answer republishes it as a finished
    /// one. Today that is the whole-response cache; see
    /// [`crate::response_cache::CachedCompletion::cacheable`], which is
    /// the only holder of a [`Completed`] outside this module and
    /// cannot mint one itself.
    pub fn completed(&self) -> Option<Completed> {
        match self {
            // Every one of these is the generation reaching an end the
            // request asked for: the model's own turn end, a stop
            // string the caller supplied, or the caller's own token
            // budget (`max_tokens` is part of the cache key, so
            // replaying a `Length` answer replays it under the same
            // budget that produced it).
            FinishReason::Stop | FinishReason::StopSequence(_) | FinishReason::Length => {
                Some(Completed(()))
            }
            // A canceller cut this short. The tokens that arrived are
            // the honest answer to THIS request and a truncation of
            // every other one.
            FinishReason::Cancelled => None,
        }
    }
}

/// Evidence that a generation ran to an end of its own, produced only
/// by [`FinishReason::completed`].
///
/// The unit field is private to this module, so no other module can
/// build one, clone one out of thin air, or forget to obtain one: a
/// function that requires a `Completed` is a function a partial answer
/// cannot be passed to. That is the difference between this and a
/// `bool` beside the data, which the next caller does not have to look
/// at (#57).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Completed(());

/// OpenAI-convention token accounting, reported in the response's
/// `usage` field. Counted from the exact token ids the generation loop
/// processed (prompt after BOS insertion, and every generated id), not
/// re-tokenized after the fact.
///
/// Defined in `frink-api` rather than here because the shape is part
/// of the public wire contract: the UI, `frink chat` and any external
/// client read these fields, so exactly one definition may exist (see
/// that crate's module docs for why the prefill and decode phases stay
/// separate).
pub use frink_api::Usage;

#[derive(Clone)]
pub struct GenerationParams {
    /// The reasoning split this request's checkpoint implies, resolved
    /// once by whoever holds the model name
    /// (`ReasoningFormat::infer`). `None` when the checkpoint has no
    /// reasoning format at all, which is what makes
    /// `usage.completion_tokens_details` ABSENT rather than a zero the
    /// model did not earn.
    ///
    /// Whether the prompt already opened the block is not carried here:
    /// it is a property of the rendered prompt, which `generate` has,
    /// so deriving it there keeps one source instead of two.
    pub reasoning: Option<crate::policy::parser::ReasoningFormat>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub seed: u64,
    /// OpenAI's `n`: how many completions to return for ONE prompt.
    ///
    /// `1` is every request that says nothing, and is the path this
    /// server has always taken. Above 1 the prompt is prefilled ONCE
    /// and the KV cache forked per choice, which is the only reason
    /// the field exists -- a caller who wanted `k` independent
    /// generations could already send `k` requests
    /// (`bc5074aa:docs/plans/done/several-completions-per-request.md`).
    ///
    /// Choice `i` samples from `seed + i`, derived rather than drawn,
    /// so a seeded request is reproducible and choice 0 of `n = 4` is
    /// byte-identical to the single answer of `n = 1`.
    pub n: usize,
    /// Whether the choices must arrive INTERLEAVED, a token at a time,
    /// rather than one completion after another.
    ///
    /// What a streaming `n` needs, and the only thing that was ever
    /// missing for it: a client reading `choices[].index` expects the
    /// choices together, and the sequential order gives it choice 0's
    /// whole answer before choice 1 says anything.
    ///
    /// It costs the drafter (`crate::round_robin`): a speculative
    /// round commits a BLOCK, and delivering five tokens of one choice
    /// and then five of the next is the bursty delivery this exists to
    /// avoid. A buffered request keeps the sequential order and keeps
    /// speculation with it, because the order it collects in cannot be
    /// observed.
    pub interleave_choices: bool,
    /// Advisory scheduling priority for the continuous batcher: higher
    /// values are admitted ahead of lower ones, and preemption evicts
    /// lower-priority rows first without evicting any row above the
    /// waiting request's priority.
    ///
    /// Never changes what comes back -- no token, text or timing is
    /// derived from it -- so it rides here beside `interleave_choices`
    /// and is ignored by the private decode loop. `None` means the
    /// caller said nothing (`0`, arrival order).
    pub priority: Option<i32>,
    /// Which per-token distribution this request will READ, if any.
    ///
    /// Not "report always": it costs the device's greedy fold, which
    /// hands back an id and no vocabulary
    /// ([`Self::needs_vocab_logits`]), and a pass over the vocabulary
    /// per token.
    pub(crate) reports: crate::token_probs::Reports,
    /// How many alternatives to report per PROMPT position, or `None`
    /// for a request that did not ask.
    ///
    /// Separate from `reports` because the costs are different
    /// and so are the refusals: scoring the prompt projects the
    /// lm_head at every prompt position rather than once, and the
    /// paged store cannot do it at all (its prefill skips what the
    /// radix tree already holds, so it has no rows for those
    /// positions).
    pub prompt_logprobs: Option<usize>,
    /// `logit_bias` as the request spelled it (`crate::logit_bias`).
    /// `run_generation_emit` resolves it against the model into
    /// `sampling.logit_bias`, which is what the sampler reads, and leaves
    /// this empty.
    pub logit_bias: crate::logit_bias::LogitBias,
    /// `skip_special_tokens: false`: keep the model's
    /// end-of-generation token in the answer.
    ///
    /// It ENDS the generation either way -- this is about whether the
    /// marker that ended it is part of what comes back. A caller
    /// debugging a chat template wants to see the `<|im_end|>` the
    /// model actually produced; every other caller wants the text
    /// without it, which is why `true` (skip) stays the default.
    ///
    /// A caller-supplied `stop_token_ids` entry is NOT affected. They
    /// asked to stop ON it, which means before it, exactly as a stop
    /// STRING is excluded from the text it ends. Only the model's own
    /// marker is a special token in the sense this field names.
    pub keep_special_tokens: bool,
    /// Keep only the LAST `k` tokens of the prompt.
    ///
    /// The most dangerous field this server takes, which is why it was
    /// refused rather than ignored: a server that drops it answers a
    /// DIFFERENT prompt than the caller believes they sent, with no
    /// error. Applied after the BOS is prepended and before anything
    /// is prefilled, so the truncated sequence is the only one that
    /// ever exists.
    pub truncate_prompt_tokens: Option<usize>,
    /// `allowed_token_ids` and `bad_words`, as one mask
    /// (`crate::token_mask`). Both steer the draw rather than ending
    /// it, which is what separates them from `stop`.
    ///
    /// Resolved where `stop_token_ids` is, because `bad_words` are
    /// STRINGS and turning them into ids needs the model's tokenizer:
    /// one seam that has both, rather than two answers that can drift.
    pub token_mask: crate::token_mask::TokenMask,
    /// `cache_salt`: which caller's namespace this request's
    /// prefix cache entries belong to, hashed to a `u64`.
    ///
    /// `None` is the shared namespace, which is what every request got
    /// before this field existed and what every request that names no
    /// salt still gets. A prefix cache is shared state keyed by token
    /// ids, so WITHOUT a salt one caller's prompt can be answered from
    /// another's cached prefix -- that is not a performance question
    /// but an isolation one, and naming a salt is how a caller asks
    /// for their own.
    pub cache_salt: Option<u64>,
    pub stop: Vec<String>,
    /// Stop strings that are exactly one token in this model's
    /// vocabulary, resolved once by whoever holds the tokenizer.
    ///
    /// Layer 1 of [`crate::stop`]: matched on the id, before the token
    /// is detokenized, so a control token stops the answer whatever it
    /// renders as. Empty when no stop string is a single token, or when
    /// the caller has no tokenizer to resolve them with.
    pub stop_token_ids: Vec<usize>,
    /// A GBNF grammar every sampled token must keep parseable.
    ///
    /// The *initial* machine, shared: a request's live parse state is
    /// per-generation and lives in `sample_step::SampleState`, which
    /// clones this on its first constrained step. An `Arc` because
    /// `GenerationParams` is cloned per request and a compiled grammar
    /// is a rule table, not a flag.
    ///
    /// `response_format: {"type": "json_object"}` arrives here too, as
    /// the grammar for the schema `{"type": "object"}`
    /// (`crate::grammar_request`), the way llama.cpp serves it.
    pub grammar: Option<std::sync::Arc<frink_models::grammar::Grammar>>,
    /// Where `grammar` came from, which decides whether it waits for a
    /// reasoning block to close (`crate::grammar_request::GrammarType`).
    /// Ignored when `grammar` is `None`.
    pub grammar_type: crate::grammar_request::GrammarType,
    /// Cooperative stop flag, polled once per decoded token.
    ///
    /// It rides on the params rather than being a separate argument
    /// because every path that already threads params through -- the
    /// streaming and non-streaming chat handlers, `/v1/completions`,
    /// the Anthropic surface -- then gets cancellation without a new
    /// parameter each, and a caller that has no cancellation to offer
    /// leaves it `None`. See the `cancel` module for the two tiers that
    /// set it.
    pub cancel: Option<crate::cancel::CancelToken>,
    /// Where this generation's prefilled and decoded tokens are counted
    /// for `/v1/stats`. Set by `crate::run_generation_emit` from the
    /// server's feed and read by both decode paths; `None` (a test, or
    /// `frink run`) counts nothing. Rides here for the reason `cancel`
    /// does: the batch worker gets it with the job.
    pub(crate) serving: Option<crate::stats::ServingFeed>,
    /// What a stream reports of this generation while it runs
    /// (`crate::live`). `None` when its request asked for nothing.
    pub(crate) live: Option<crate::live::LiveHandle>,
    /// Run past the model's own end-of-generation tokens: do not stop
    /// on one. llama.cpp's `ignore_eos` also bans them, and that half
    /// rides `logit_bias` (`crate::request_defaults`), where upstream
    /// puts it, so a request's own `logit_bias` can clear it as
    /// upstream's does.
    ///
    /// A serving run needs every request to produce EXACTLY
    /// `max_tokens`, or the slowest percentile is whichever request
    /// happened to be asked for the most tokens -- a fact about the
    /// prompts, reported as a fact about the server.
    ///
    /// Suppresses the MODEL's set only. A stop string or stop token the
    /// caller supplied still ends the answer: the caller asking to
    /// ignore the model's opinion about length is not the caller
    /// withdrawing their own fence.
    pub ignore_eos: bool,
    /// llama.cpp's `reasoning_budget_tokens`: a token budget for the
    /// chain of thought, enforced in the sampler by forcing the closer
    /// once it is spent. `Unrestricted` (llama.cpp's `-1`) is no
    /// machine at all. A `Requested` number becomes an `Armed` plan at
    /// the same seam that resolves `stop_token_ids`, because both need
    /// the tokenizer -- and the sampler refuses a `Requested` budget
    /// rather than run without it. See [`crate::reasoning_budget`].
    pub reasoning_budget: crate::reasoning_budget::ReasoningBudget,
    /// A per-request override of every LoRA adapter's scale, by id --
    /// the request's `lora: [{id, scale}]` field resolved against the
    /// loaded adapters (`crate::lora::resolve_request`). `None` runs
    /// with the scales `POST /lora-adapters` (or the command line) set;
    /// `Some` makes the generation exclusive for its duration.
    pub lora: Option<Vec<f32>>,
}

impl GenerationParams {
    /// How many answers this generates: `n`, and one for a zero.
    pub(crate) fn choices(&self) -> usize {
        self.n.max(1)
    }

    /// The parameters answer `choice` is drawn under, on both loops.
    ///
    /// Its seed is DERIVED, not drawn: `n: 4, seed: 7` is stable across
    /// runs and across `n`, so choice 0 of four is byte-identical to the
    /// single answer of one.
    pub(crate) fn for_choice(&self, choice: usize) -> Self {
        GenerationParams {
            n: 1,
            seed: self.seed.wrapping_add(choice as u64),
            live: self.live.as_ref().map(|live| live.for_choice(choice)),
            ..self.clone()
        }
    }

    /// Whether a constraint on this generation waits for the reasoning
    /// block to close: a grammar that did not come from the caller's own
    /// `grammar` field (`crate::grammar_request::GrammarType`), JSON
    /// mode's included. A tool-call grammar that is not lazy does not
    /// wait: it scans the thought as free text, and a call there ends
    /// the thought (`grammar_should_apply`, `common/sampling.cpp`). The
    /// one rule both the seam that arms the block tracker and the
    /// sampler that obeys it ask, so the tracker exists exactly when
    /// something reads it.
    pub(crate) fn constraint_waits_for_reasoning(&self) -> bool {
        use crate::grammar_request::GrammarType;
        self.grammar
            .as_ref()
            .is_some_and(|grammar| match self.grammar_type {
                GrammarType::User => false,
                GrammarType::ToolCalls => grammar.is_lazy(),
                GrammarType::OutputFormat => true,
            })
    }

    /// Whether a canceller has asked this generation to stop.
    ///
    /// `None` -- no cancellation wired up -- is never cancelled, so a
    /// caller that does not care pays one branch and no atomic.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c.is_cancelled())
    }

    /// Whether anything about this request has to LOOK at the logits of
    /// the whole vocabulary before a token is chosen.
    ///
    /// The question exists because a decode backend is allowed to skip
    /// producing a vocabulary-shaped vector at all: the Metal dense and
    /// MoE stacks fold `final_norm + lm_head + argmax` onto the device
    /// and hand `forward_token` back a ONE-element vector holding the
    /// chosen id (`frink_models::decoder`, guarded by
    /// `FoldedLmHead::permit`). That is a large win, and it is only
    /// sound when nothing downstream needs the vocabulary.
    ///
    /// A grammar needs it: when it refuses the first choice its mask
    /// scores every vocabulary entry. Handed a one-element vector it
    /// once masked a number that is not a logit, the constraint
    /// silently did nothing, and the caller got a 200 carrying
    /// unstructured text. That was the live bug for
    /// `response_format: {"type":"json_object"}` (then a character mask,
    /// now a grammar) -- and `temperature: 0` with it is the ORDINARY
    /// way to ask for structured output, so it was the common case
    /// rather than a corner.
    ///
    /// It is a predicate rather than a second clause on the fold's own
    /// condition so that the next thing to need the vocabulary --
    /// `logit_bias`, a min-p that must see the full distribution -- is
    /// one arm added here and is then true everywhere the question is
    /// asked. Both askers are named in the doc of
    /// [`greedy_gpu_fold_allowed`].
    ///
    /// The sampler arm is the third such thing, and it arrived with
    /// llama.cpp's `xtc` and `typ_p`. Both of those can remove the
    /// MAXIMUM from the candidate list, and `dry` can move which logit
    /// the maximum is, so at `temperature <= 0` the answer is no longer
    /// the argmax of the raw logits. A device that folded the argmax
    /// away would hand the sampler one precomputed id with no
    /// vocabulary left for XTC to remove anything from, and XTC would
    /// silently not run. `SamplingParams::greedy_equals_raw_argmax` is
    /// the single predicate deciding that, shared with
    /// `frink_cli::run`'s copy of this gate.
    ///
    /// The repetition / presence / frequency penalties are the FOURTH,
    /// and they were missing from that predicate until GitHub issue
    /// #170. They move logits over the whole vocabulary before the
    /// candidate list exists, so a device argmax over raw logits skips
    /// them entirely -- a wrong token, not a wrong distribution. A
    /// request carrying any of `repeat_penalty`, `presence_penalty` or
    /// `frequency_penalty` therefore needs the vocabulary even at
    /// `temperature: 0`.
    ///
    /// Reported probabilities are the fifth (#915): of a folded argmax
    /// there is no distribution, and the answer came back with none.
    pub(crate) fn needs_vocab_logits(&self) -> bool {
        !self.logit_bias.is_empty()
            || !self.token_mask.is_empty()
            || self.grammar.is_some()
            || self.reasoning_budget.needs_vocab_logits()
            || !self.sampling.greedy_equals_raw_argmax()
            || self.reports != crate::token_probs::Reports::Nothing
    }
}

/// Whether this request may let a backend fold `lm_head + argmax` into
/// its decode stack and return a token id instead of logits.
///
/// Greedy decoding is a necessary condition -- an argmax computed on
/// device cannot be re-sampled at temperature -- but it is NOT a
/// sufficient one, and treating it as sufficient is what broke JSON mode
/// at `temperature: 0`. The fold is sound only when the answer to
/// [`GenerationParams::needs_vocab_logits`] is also no.
///
/// A free function, taking the params, so it can be asserted in the
/// default (non-Metal) build the gates actually run: the fold itself is
/// `#[cfg(feature = "metal")]`, and a condition that only type-checks
/// under a feature flag is a condition nothing tests. Same `cfg` shape,
/// and for the same reason, as `FoldedLmHead` on the models side.
#[cfg(any(feature = "metal", test))]
pub(crate) fn greedy_gpu_fold_allowed(params: &GenerationParams) -> bool {
    params.sampling.temperature <= 0.0 && !params.needs_vocab_logits()
}

pub(super) fn chunked_prefill_tokens() -> Option<usize> {
    std::env::var(
        crate::prefill_batch::PREFILL_CHUNK_ENV_KEYS[crate::prefill_batch::PRIVATE_PATH_KEY],
    )
    .ok()
    .and_then(|v| v.parse().ok())
    .filter(|&n| n > 0)
}

#[cfg(feature = "metal")]
pub(super) fn cpu_kv_offload_enabled() -> bool {
    matches!(
        std::env::var("FRINK_CPU_KV_OFFLOAD").ok().as_deref(),
        Some("1")
    )
}
