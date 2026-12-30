//! One completion's decode state, steppable one token at a time.
//!
//! `sample_until_stop` used to hold this as eight locals inside a
//! `for` loop, which made "run this completion to its end" the only
//! thing the sampler could do. That is exactly why `n` > 1 with
//! `stream` was refused: a client reading `choices[].index` expects
//! the choices interleaved, and a loop that runs choice 0 to its end
//! before choice 1 begins cannot interleave anything.
//!
//! So the state is a value now, and the SCHEDULE is the caller's:
//! `sample_until_stop` steps one of these until it is done, and
//! `crate::round_robin` steps several a token at a time. One
//! implementation of the per-token rules, two orders -- rather than a
//! second copy of the decode loop, which is how this repo lost five
//! model features from one duplicated path.

use crate::answer_tokens::{AnswerTokens, Took};
use crate::generate::{DecodeError, FinishReason, GenerationParams};
use crate::token_probs::PerTokenProbs;
use frink_models::speculative::Drawn;

pub(crate) use crate::answer_tokens::StepContext;

/// One completion in progress.
pub(crate) struct ChoiceStream {
    /// The tokens so far, and the per-token rules the continuous batch
    /// shares.
    pub(crate) answer: AnswerTokens,
    pub(crate) finish: FinishReason,
    /// The prediction for the position after the last committed token.
    pub(crate) logits: Vec<f32>,
    pub(crate) pos: usize,
    /// Set by whatever ended this completion. A done stream is never
    /// stepped again, which is the property a round-robin driver rests
    /// on: it skips them and stops when every one is done.
    done: bool,
}

impl ChoiceStream {
    pub(crate) fn new(logits: Vec<f32>, pos: usize, params: &GenerationParams) -> Self {
        ChoiceStream {
            answer: AnswerTokens::new(params),
            finish: FinishReason::Length,
            logits,
            pos,
            done: false,
        }
    }

    /// Ends this completion for `reason`, so no later step runs.
    pub(crate) fn stop(&mut self, reason: FinishReason) {
        self.finish = reason;
        self.done = true;
    }

    /// Whether the budget or a cancel has already ended this one.
    ///
    /// Checked before sampling so a cancel that lands between two
    /// tokens costs no further work, and whatever the matcher already
    /// holds is still flushed by [`Self::flush`] -- an interrupted
    /// answer keeps the tokens it earned.
    pub(crate) fn check_budget(&mut self, params: &GenerationParams) -> bool {
        if self.done {
            return false;
        }
        // The budget is a number of TOKENS, and a speculative round
        // commits a whole block, so the count is asked directly rather
        // than inferred from an iteration count. Without this a
        // `max_tokens` of 6 returned nine tokens.
        if self.answer.generated_ids.len() >= params.max_tokens {
            self.stop(FinishReason::Length);
            return false;
        }
        if params.is_cancelled() {
            self.stop(FinishReason::Cancelled);
            return false;
        }
        true
    }

    /// [`AnswerTokens::draw`], ending this completion when that did.
    pub(crate) fn draw(
        &mut self,
        row: &[f32],
        ctx: &StepContext<'_>,
        decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>,
        emit: &mut impl FnMut(&str),
    ) -> Result<Drawn, DecodeError> {
        Ok(match self.answer.draw(row, ctx, decode_one, emit)? {
            Took::Live(next) => Drawn::Live(next),
            Took::Ended(next, reason) => {
                self.stop(reason);
                Drawn::Ended(next)
            }
        })
    }

    /// Draws one token, commits it, and feeds it forward.
    ///
    /// The whole of the ordinary decode step, so a caller that wants a
    /// different ORDER of completions does not get a different set of
    /// stop rules with it.
    pub(crate) fn step(
        &mut self,
        ctx: &StepContext<'_>,
        engine: &mut dyn crate::sampling_loop::DecodeEngine,
        decode_one: &mut impl FnMut(&[usize]) -> Vec<u8>,
        emit: &mut impl FnMut(&str),
    ) -> Result<(), DecodeError> {
        let row = std::mem::take(&mut self.logits);
        self.logits = match self.draw(&row, ctx, decode_one, emit)? {
            Drawn::Live(next) => {
                let logits = engine.step(next, self.pos)?;
                self.pos += 1;
                logits
            }
            Drawn::Ended(_) => row,
        };
        Ok(())
    }

    /// [`AnswerTokens::flush`].
    pub(crate) fn flush(&mut self, emit: &mut impl FnMut(&str)) {
        self.answer.flush(emit);
    }

    pub(crate) fn into_parts(self) -> (FinishReason, Vec<usize>, Vec<f32>, PerTokenProbs) {
        (
            self.finish,
            self.answer.generated_ids,
            self.logits,
            self.answer.probs,
        )
    }
}
