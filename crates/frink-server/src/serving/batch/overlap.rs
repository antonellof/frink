//! One token of one row, in the two halves the batch runs apart: which
//! token it is, before the forward that feeds it, and its text, beside that
//! forward ([`frink_core::par::on_workers_beside`]).
//!
//! The device used to stand idle while every row's text was decoded, held
//! to its stop strings and sent. The price is that a row a stop string ends
//! is found out one step late, and that step is thrown away
//! (`super::speculate::discard`). No answer changes: the halves run in the
//! same order, and nothing is drawn between them.

use frink_models::speculative::Drawn;

use crate::answer_tokens::{Chosen, StepContext, Untold};
use crate::generate::FinishReason;

use super::config::{BatcherEvent, DecodeFn};
use super::row::Slot;

/// Draws this row's next token from `logits` and commits it to the row's
/// answer, streaming its text. A row that ends here, on a terminator, a
/// finished grammar or a constraint it cannot satisfy, is marked so.
///
/// Both halves are [`AnswerTokens`]'s own, the private loop's step: an env
/// var the caller cannot see (`FRINK_CONTINUOUS_BATCHING`) must not decide
/// what a request's fields mean.
///
/// [`AnswerTokens`]: crate::answer_tokens::AnswerTokens
pub(super) fn draw(slot: &mut Slot, logits: &[f32], decode: &DecodeFn) -> Drawn {
    let Some(token) = choose(slot, logits, decode) else {
        return Drawn::Ended(None);
    };
    let next = token.id;
    match tell(slot, token, decode) {
        None => Drawn::Live(next),
        Some(()) => Drawn::Ended(Some(next)),
    }
}

/// The row's next token, in its answer. `None` for a row that ended.
pub(super) fn choose(slot: &mut Slot, logits: &[f32], decode: &DecodeFn) -> Option<Untold> {
    let ctx = StepContext {
        params: &slot.params,
        // The row already keeps its prompt, for the radix publish. The
        // penalties window is the tail of `prompt ++ generated`, so it
        // needs the same slice.
        prompt_ids: slot.prompt.ids(),
        stop_tokens: &slot.stop_tokens,
        // Text, for the grammar and single-token stop decisions. Lossy
        // per token; the EMITTED text goes through the row's own UTF-8
        // buffer (#124).
        decode_token: &|id| String::from_utf8_lossy(&decode(&[id])).into_owned(),
    };
    let answer = &mut slot.answer;
    let before = answer.tokens.generated_ids.len();
    let (visible, choice, reply) = (&mut answer.visible, answer.choice, &slot.reply);
    let chosen = answer
        .tokens
        .choose(logits, &ctx, &mut |ids| decode(ids), &mut |text: &str| {
            send(visible, choice, reply, text)
        });
    if answer.tokens.generated_ids.len() > before {
        answer.clock.token();
    }
    match chosen {
        Ok(Chosen::Token(token)) => Some(token),
        Ok(Chosen::Ended(_, reason)) => {
            slot.finish = Some(reason);
            None
        }
        // A constraint this row cannot satisfy. It is this ROW's failure
        // and nobody else's, so it is answered with an error and the
        // batch carries on -- the same statement `sample_until_stop`
        // makes by returning `Err`, which on the private path ends the
        // one generation it is running.
        Err(e) => {
            slot.fail(e);
            None
        }
    }
}

/// The text of a chosen token. `Some` when a stop string ended the row on it.
pub(super) fn tell(slot: &mut Slot, token: Untold, decode: &DecodeFn) -> Option<()> {
    let answer = &mut slot.answer;
    let (visible, choice, reply) = (&mut answer.visible, answer.choice, &slot.reply);
    let ended: Option<FinishReason> =
        answer
            .tokens
            .tell(token, &mut |ids| decode(ids), &mut |text: &str| {
                send(visible, choice, reply, text)
            });
    ended.map(|reason| slot.finish = Some(reason))
}

fn send(
    visible: &mut String,
    choice: usize,
    reply: &std::sync::mpsc::Sender<BatcherEvent>,
    text: &str,
) {
    visible.push_str(text);
    let text = text.to_string();
    let _ = reply.send(BatcherEvent::Chunk { choice, text });
}
