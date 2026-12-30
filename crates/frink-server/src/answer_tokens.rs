//! The tokens of one answer: each drawn, held to the stop rules,
//! counted, and turned into text.
//!
//! Both decode loops hold one of these per answer, the private loop in
//! `crate::choice_stream` and the continuous batch in
//! `serving::batch::answer`. Each used to carry its own copy of the
//! per-token rules, and the batch's had fallen behind: it dropped the
//! distribution `logprobs` reports, the end marker
//! `skip_special_tokens: false` keeps, and the bytes of a character the
//! answer ended inside (#911).

use frink_models::tokenizer::StopTokens;

use crate::control_text::ControlText;
use crate::generate::{DecodeError, FinishReason, GenerationParams};
use crate::sample_step::{sample_next, SampleState, Step};
use crate::stop::{StopMatcher, StopStep};
use crate::token_probs::{PerTokenProbs, TokenProbs};
use crate::utf8_stream::Utf8Stream;

/// The request-wide facts every step reads and none of them changes.
///
/// One value rather than four arguments repeated at each call, and
/// borrowed rather than owned so a round-robin driver can hand the
/// same context to every choice: the prompt, the stop rules and the
/// tokenizer are the REQUEST's, and only the seed differs per choice.
pub(crate) struct StepContext<'a> {
    pub(crate) params: &'a GenerationParams,
    pub(crate) prompt_ids: &'a [usize],
    pub(crate) stop_tokens: &'a StopTokens,
    pub(crate) decode_token: &'a dyn Fn(usize) -> String,
}

/// What one draw did to the answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Took {
    /// This token is part of the answer, which goes on.
    Live(usize),
    /// The answer is finished: on this token, or with none because the
    /// grammar's parse is complete.
    Ended(Option<usize>, FinishReason),
}

/// What [`AnswerTokens::choose`] did to the answer.
pub(crate) enum Chosen {
    /// This token is part of the answer, and its text is still to come.
    Token(Untold),
    /// The answer is finished: on this token, or with none because the
    /// grammar's parse is complete.
    Ended(Option<usize>, FinishReason),
}

/// A token of the answer whose text no stop string has been held to and no
/// client has seen: [`AnswerTokens::tell`] does both.
#[must_use]
pub(crate) struct Untold {
    pub(crate) id: usize,
    probs: Option<TokenProbs>,
}

pub(crate) struct AnswerTokens {
    /// The seeded sampler AND the live grammar parse, in one value: an
    /// answer that could hold the first without the second could sample a
    /// token its grammar forbids. See [`crate::sample_step`].
    state: SampleState,
    /// Both stop layers, including the text withheld against a stop
    /// string that may still complete.
    stops: StopMatcher,
    /// Sits BEFORE the stop matcher: a stop string is text, so it can
    /// only be matched against whole characters, and half of one is
    /// not text yet.
    utf8: Utf8Stream,
    control_text: ControlText,
    pub(crate) generated_ids: Vec<usize>,
    /// One entry per token that did not end the answer, EMPTY unless the
    /// request set `GenerationParams::reports`.
    pub(crate) probs: PerTokenProbs,
}

impl AnswerTokens {
    pub(crate) fn new(params: &GenerationParams) -> Self {
        // NOT `with_capacity(params.max_tokens)`. That is a
        // caller-supplied number sizing an allocation, and it reached
        // `Vec::with_capacity(usize::MAX)` from one unauthenticated
        // POST. The vector grows as tokens are produced, so the
        // reservation only ever saved reallocations on a path that
        // performs a full model forward pass per element. A cap keeps
        // that saving for the sizes it was worth having for, and
        // refuses to pre-size beyond them.
        const PREALLOC_CAP: usize = 4096;
        AnswerTokens {
            state: SampleState::new(params.seed),
            stops: StopMatcher::new(&params.stop, &params.stop_token_ids),
            utf8: Utf8Stream::default(),
            control_text: params.control_text.clone(),
            generated_ids: Vec::with_capacity(params.max_tokens.min(PREALLOC_CAP)),
            probs: PerTokenProbs::new(),
        }
    }

    /// Draws one token from `row` and commits it.
    ///
    /// An ordinary step and a speculative round both call this, on both
    /// loops, so a drafted token meets the same sampler, grammar and stop
    /// rules, in the same order, as one that was not. Nothing is drawn
    /// after the token that ended the answer: a grammar asked for one
    /// more could refuse, and turn a finished answer into an error.
    ///
    /// Note what is NOT here: feeding the token forward. A speculated
    /// token's row may already exist, and the caller knows which.
    pub(crate) fn draw(
        &mut self,
        row: &[f32],
        ctx: &StepContext<'_>,
        decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>,
        emit: &mut impl FnMut(&str),
    ) -> Result<Took, DecodeError> {
        Ok(match self.choose(row, ctx, decode_one, emit)? {
            Chosen::Ended(next, reason) => Took::Ended(next, reason),
            Chosen::Token(token) => {
                let next = token.id;
                match self.tell(token, decode_one, emit) {
                    None => Took::Live(next),
                    Some(reason) => Took::Ended(Some(next), reason),
                }
            }
        })
    }

    /// The first half of [`Self::draw`]: the token, and every rule that
    /// reads its id. The model may be fed it before [`Self::tell`] has
    /// run, which is what the batch does beside the forward; nothing more
    /// may be drawn before then.
    pub(crate) fn choose(
        &mut self,
        row: &[f32],
        ctx: &StepContext<'_>,
        decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>,
        emit: &mut impl FnMut(&str),
    ) -> Result<Chosen, DecodeError> {
        let (next, probs) = match sample_next(
            &mut self.state,
            row,
            ctx.params,
            ctx.prompt_ids,
            &self.generated_ids,
            ctx.stop_tokens,
            ctx.decode_token,
        )? {
            Step::Token { id, probs } => (id, probs),
            // The grammar's parse is complete and nothing may follow
            // it. A finished answer, so `Stop` -- the same reason the
            // model's own end-of-generation token gives, since it is
            // the same statement made by the constraint instead of by
            // the model.
            Step::GrammarComplete => return Ok(Chosen::Ended(None, FinishReason::Stop)),
        };
        // `ignore_eos` suppresses the MODEL's end-of-generation set and
        // only that: a benchmark asking to run past EOS is not
        // withdrawing its own fence.
        if !ctx.params.ignore_eos && ctx.stop_tokens.contains(next) {
            // `skip_special_tokens: false`: the marker that ended the
            // answer is part of the answer. It still ends it -- the
            // field is about what comes back, not about when to stop.
            if ctx.params.keep_special_tokens {
                self.keep(next, ctx);
                let text = self.piece(next, decode_one);
                let text = self.stops.flush_with(&text);
                if !text.is_empty() {
                    emit(&text);
                }
            }
            return Ok(Chosen::Ended(Some(next), FinishReason::Stop));
        }
        // Layer 1: before the token is detokenized or counted. A
        // control token the client asked to stop on is not part of the
        // answer, so it contributes neither an id nor a character --
        // exactly how the model's own is treated above.
        if self.stops.is_stop_token(next) {
            return Ok(Chosen::Ended(Some(next), FinishReason::Stop));
        }
        self.keep(next, ctx);
        Ok(Chosen::Token(Untold { id: next, probs }))
    }

    /// The second half of [`Self::draw`]: the token's text, held to the
    /// stop strings and sent. Why the answer ended on it, or `None` when it
    /// goes on.
    pub(crate) fn tell(
        &mut self,
        token: Untold,
        decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>,
        emit: &mut impl FnMut(&str),
    ) -> Option<FinishReason> {
        let piece = self.piece(token.id, decode_one);
        let (text, ended) = match self.stops.push(&piece) {
            StopStep::Emit(text) => (text, None),
            StopStep::Matched { text, stop } => (text, Some(FinishReason::StopSequence(stop))),
        };
        // Layer 2: only text that can no longer become part of a stop
        // string leaves here. An empty piece is the middle of a
        // character: nothing to show, and nothing a stop could match yet.
        if !text.is_empty() {
            emit(&text);
        }
        if ended.is_none() {
            // Recorded only for tokens that did not end the answer: a
            // stop token is not part of it, so a logprob for one
            // would describe a position no `choices[]` entry has.
            self.probs.extend(token.probs);
        }
        ended
    }

    /// The whole characters `token` completes. A hidden token has none, so
    /// no stop string sees it either: only [`StopMatcher::is_stop_token`],
    /// which reads the id, can stop on one.
    fn piece(&mut self, token: usize, decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>) -> String {
        if self.control_text.hides(token) {
            return String::new();
        }
        self.utf8.push(&decode_one(&[token]))
    }

    /// Appends `next` to the answer, and counts it toward `/v1/stats`'
    /// decode rate: every path that keeps a token keeps it here, so the
    /// rate and `usage.completion_tokens` count the same tokens.
    fn keep(&mut self, next: usize, ctx: &StepContext<'_>) {
        self.generated_ids.push(next);
        if let Some(feed) = &ctx.params.serving {
            feed.decoded(1);
        }
        if let Some(live) = &ctx.params.live {
            live.token();
        }
    }

    /// Everything the matcher and the decoder were still holding.
    ///
    /// A generation that stopped mid-character cannot complete it, so
    /// the held bytes surface as U+FFFD rather than vanishing, and
    /// that goes through the matcher like any other text. Whatever is
    /// still withheld after it was output no stop ever claimed.
    pub(crate) fn flush(&mut self, emit: &mut impl FnMut(&str)) {
        let partial = self.utf8.flush();
        if !partial.is_empty() {
            let (StopStep::Emit(text) | StopStep::Matched { text, .. }) = self.stops.push(&partial);
            if !text.is_empty() {
                emit(&text);
            }
        }
        let tail = self.stops.flush();
        if !tail.is_empty() {
            emit(&tail);
        }
    }
}
