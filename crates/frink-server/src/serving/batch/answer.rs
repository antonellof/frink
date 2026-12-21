//! What one request has produced so far, as a single value.
//!
//! A row's state splits into two kinds. The KV, the position and the
//! logits are a function of the tokens the row has run, so they can be
//! recomputed from those tokens. Everything here cannot: the sampler's
//! RNG has advanced, the grammar has consumed every generated token,
//! the stop matcher is withholding a tail the client has not seen, the
//! UTF-8 buffer may hold half a character, and some text has already
//! been streamed. Recompute any of that and a client sees a duplicate
//! or missing delta, or a seeded request that no longer reproduces.
//!
//! That split is what preemption (`super::preempt`) needs: a row is
//! evicted by dropping the recomputable half and carrying this one back
//! to the queue. Keeping it as ONE type, rather than as fields on
//! `Slot` that a preemption path copies across one at a time, is what
//! stops the two from disagreeing about which fields survive -- a field
//! added here survives by construction, and a field added to `Slot` has
//! to be classified in `Slot::into_parts`, whose destructure has no
//! `..`.

use std::sync::mpsc::Sender;

use crate::answer_tokens::AnswerTokens;
use crate::generate::{DecodeError, FinishReason, GenerationParams};

use super::clock::RowClock;
use super::config::{send_finished, BatcherEvent, Finished};

pub(super) struct Answer {
    /// Which of the request's answers this is (`super::fork`): the index
    /// every message about it carries.
    pub(super) choice: usize,
    /// The sampler, the stop rules, the ids and what `logprobs` reports of
    /// them: the same type the private loop holds per answer.
    pub(super) tokens: AnswerTokens,
    /// Detokenized text already safe to expose (past the stop
    /// hold-back), and therefore already sent to a streaming client.
    pub(super) visible: String,
    /// The row's own clock, started at FIRST admission. A preempted row
    /// keeps it, so its `Usage` spans the whole request and its TTFT is
    /// the one the client actually waited.
    pub(super) clock: RowClock,
    /// The *real* prompt length, for `Usage`. Not the length of the
    /// tokens a prefill runs, which is 1 for an empty prompt and, on a
    /// resumed row, includes everything it had generated.
    pub(super) prompt_tokens: usize,
    /// Prompt positions adopted from the radix tree at FIRST admission.
    ///
    /// Read off the lease where it was taken rather than at the end: a
    /// finished row has already published its own prefix, and so has a
    /// preempted one, so asking a later lease would count this
    /// request's own contribution as its reuse.
    ///
    /// `None` when no radix tree is configured, which is the same
    /// distinction `usage.cached_tokens` carries everywhere else.
    pub(super) cached_tokens: Option<usize>,
    /// Times this request has been evicted and re-queued. Bounded by
    /// [`super::preempt::MAX_PREEMPTIONS`], which is what makes the
    /// policy terminate.
    pub(super) preemptions: u32,
    /// Forwards this row took part in, and what its drafter proposed and
    /// had accepted: `usage`'s speculation fields, as the private loop
    /// reports them.
    pub(super) rounds: crate::draft_tally::Rounds,
}

impl Answer {
    /// The state of a request that has produced nothing yet. The clock
    /// starts here, at admission.
    pub(super) fn fresh(
        params: &GenerationParams,
        prompt_tokens: usize,
        cached_tokens: Option<usize>,
    ) -> Self {
        Answer {
            choice: 0,
            tokens: AnswerTokens::new(params),
            visible: String::new(),
            clock: RowClock::start(),
            prompt_tokens,
            cached_tokens,
            preemptions: 0,
            rounds: crate::draft_tally::Rounds::default(),
        }
    }

    /// Answer `choice` of the same request, with nothing produced yet:
    /// one prompt was read for all of them, on one clock. `params` are
    /// that answer's own ([`GenerationParams::for_choice`]).
    pub(super) fn for_choice(&self, choice: usize, params: &GenerationParams) -> Self {
        Answer {
            choice,
            clock: self.clock.clone(),
            ..Answer::fresh(params, self.prompt_tokens, self.cached_tokens)
        }
    }

    /// Sends this answer to its caller as finished. The one exit every
    /// admitted request takes, however it ended: finished, cancelled
    /// mid-prefill, cancelled while waiting after a preemption, or
    /// failed.
    pub(super) fn reply(
        mut self,
        reply: &Sender<BatcherEvent>,
        finish: FinishReason,
        error: Option<DecodeError>,
    ) {
        let choice = self.choice;
        // A row that failed reports the failure, not the partial text it
        // had produced: the caller asked for output under a constraint,
        // and text that stops short of satisfying it is not a shorter
        // answer to that question.
        if let Some(error) = error {
            send_finished(reply, choice, Err(error));
            return;
        }
        let Answer {
            tokens, visible, ..
        } = &mut self;
        tokens.flush(&mut |text: &str| {
            visible.push_str(text);
            let text = text.to_string();
            let _ = reply.send(BatcherEvent::Chunk { choice, text });
        });
        let usage = self.clock.usage(
            self.prompt_tokens,
            self.tokens.generated_ids.len(),
            self.cached_tokens,
        );
        send_finished(
            reply,
            choice,
            Ok(Finished {
                finish,
                ids: self.tokens.generated_ids,
                text: self.visible,
                probs: self.tokens.probs,
                usage: self.rounds.reported_in(usage),
                rounds: self.rounds,
            }),
        );
    }
}
