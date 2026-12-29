//! A queued job turned into a row that prefills, or refused.

use std::sync::Arc;

use frink_models::{Decoder, PromptKey};

use crate::generate::{acquire_paged_choices, DecodeError, PagedKvConfig};

use super::answer::Answer;
use super::config::send_refused;
use super::growth::Reservation;
use super::prefill::{Prefill, PrefillState};
use super::row::Job;

/// What [`accept`] did with a job.
pub(super) enum Accepted {
    /// Admitted: it prefills from here.
    Prefill(Box<Prefill>),
    /// Finished with an error already sent; its reservation is free.
    Refused,
    /// A resumed job the paged store could not seat yet, handed back
    /// whole for the head of the queue.
    Requeue(Box<Job>),
}

impl Accepted {
    /// The prefill, when the job was admitted.
    #[cfg(test)]
    pub(super) fn into_prefill(self) -> Option<Prefill> {
        match self {
            Accepted::Prefill(p) => Some(*p),
            Accepted::Refused | Accepted::Requeue(_) => None,
        }
    }
}

/// Validates a job and turns it into a waiting `Prefill`. No model work
/// happens here -- every prompt token is run by `step_chunk` on the
/// scheduler's own tick, which is the whole point of chunked prefill.
/// Returns `None` (having replied with the error) for a prompt this
/// model cannot accept at all.
pub(super) fn accept(
    decoder: &Arc<Decoder>,
    job: Job,
    chunk_size: usize,
    paged: Option<&PagedKvConfig>,
    reservation: Reservation,
) -> Accepted {
    let vocab_size = decoder.config.vocab_size;
    if let Some(&bad) = job.prompt.ids().iter().find(|&&t| t >= vocab_size) {
        let token = bad;
        send_refused(
            &job.reply,
            DecodeError::TokenOutOfVocab { token, vocab_size },
        );
        return Accepted::Refused;
    }

    // ONE admission for a new request and for one coming back from a
    // preemption. The only difference is what the prefill runs: a
    // resumed request runs its prompt AS RUN followed by every token it
    // had generated, which leaves its KV exactly where eviction found
    // it, and its answer comes back with it.
    let Job {
        prompt,
        params,
        stop_tokens,
        reply,
        abort,
        blocks,
        // Admission bookkeeping; a job that is admitted has stopped
        // waiting and stopped being skipped.
        skips: _,
        waited: _,
        answer,
    } = job;
    let answer = answer.map(|a| *a);
    let reported_prompt = answer.as_ref().map_or(prompt.rows().0, |a| a.prompt_tokens);
    let media = prompt.media().cloned();
    // `BatchPrompt::recomputable` keeps an image row from coming back here
    // with an answer.
    if media.is_some() && answer.is_some() {
        let e = DecodeError::Unsupported(
            "computing an image prompt's KV again is not implemented (docs/plans/multimodal.md)"
                .into(),
        );
        send_refused(&reply, e);
        return Accepted::Refused;
    }
    let mut run = prompt.ids().to_vec();
    let prompt_len = run.len();
    if let Some(a) = answer.as_ref() {
        run.extend_from_slice(&a.tokens.generated_ids);
    }

    // Set beside the lease that decides it. Read HERE rather than when
    // the row finishes, because by then this row has published its own
    // prefix and the lease would report that back as reuse. A resumed
    // row keeps the figure from its first admission, for the same
    // reason: what it adopts now is mostly what it published itself.
    let mut cached_tokens = None;
    let state = match paged {
        Some(config) => {
            // Worst case for this row: its prompt plus everything it
            // may generate. The REPORTED prompt length, so a resumed
            // row asks for exactly what it was first admitted with. A
            // row that grows asks for what its prefill writes, and its
            // lease takes the rest as it decodes (`super::growth`).
            let max_seq_len =
                reservation.lease_positions(run.len(), reported_prompt + params.max_tokens);
            // A resumed row asks the store without waiting: if it cannot
            // be seated now it goes back to the queue (below), and a
            // retry that blocked the worker for `queue_wait` every tick
            // would stall the very rows whose pages it is waiting for.
            let no_wait;
            let config = if answer.is_some() {
                no_wait = PagedKvConfig {
                    queue_wait: std::time::Duration::ZERO,
                    ..config.clone()
                };
                &no_wait
            } else {
                config
            };
            match acquire_paged_choices(
                decoder,
                config,
                match &media {
                    Some(media) => media.key.clone(),
                    None => PromptKey::from(&run),
                },
                max_seq_len,
                // With the pages its other answers will write, so the fork
                // at the end of the prefill has them (`super::fork`).
                params.choices(),
                crate::generate::PrefixIntent::of(&params),
            ) {
                Ok(lease) => {
                    // Looked up before its images were encoded, and the
                    // pages it found have gone since: the request's own
                    // thread encodes what they held.
                    if media
                        .as_ref()
                        .is_some_and(|m| lease.at().rows < m.start.rows)
                    {
                        send_refused(&reply, DecodeError::PrefixEvicted);
                        return Accepted::Refused;
                    }
                    if config.radix.is_some() {
                        cached_tokens = Some(lease.adopted_positions(lease.block_size()));
                    }
                    let decoder = Arc::clone(decoder);
                    match media {
                        Some(_) => {
                            PrefillState::new_media(decoder, prompt, chunk_size, Some(lease))
                        }
                        None => PrefillState::new_paged(decoder, &run, chunk_size, lease),
                    }
                }
                Err(_) => {
                    // The block budget said yes and the store said no
                    // (the radix tree can pin pages the budget counts
                    // as free). A resumed row has streamed part of its
                    // answer, so failing it now would end that stream
                    // with an error: it waits for pages instead, with
                    // everything it produced intact.
                    if let Some(answer) = answer {
                        run.truncate(prompt_len);
                        return Accepted::Requeue(Box::new(Job {
                            prompt: run.into(),
                            params,
                            stop_tokens,
                            reply,
                            abort,
                            blocks,
                            skips: 0,
                            waited: 0,
                            answer: Some(Box::new(answer)),
                        }));
                    }
                    // A fresh row has sent nothing: refuse it, with the
                    // retryable error, rather than admit one with no
                    // pages. The two counts are meant to agree, and the
                    // store is the one holding real memory.
                    send_refused(&reply, DecodeError::KvPoolExhausted);
                    return Accepted::Refused;
                }
            }
        }
        None if media.is_some() => {
            PrefillState::new_media(Arc::clone(decoder), prompt, chunk_size, None)
        }
        None => PrefillState::new(Arc::clone(decoder), &run, chunk_size),
    };
    let answer = answer.unwrap_or_else(|| Answer::fresh(&params, reported_prompt, cached_tokens));
    let prefill = Box::new(Prefill {
        state,
        params,
        stop_tokens,
        reply,
        abort,
        blocks: reservation.blocks,
        lifetime_blocks: blocks,
        answer,
        drafter: None,
    });
    prefill.report_progress();
    Accepted::Prefill(prefill)
}
