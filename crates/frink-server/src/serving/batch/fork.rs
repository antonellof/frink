//! Several answers to one prompt (`n` and `best_of`): one job in the
//! queue, one prefill, and a decoding row per answer from there on.
//!
//! llama-server's shape: a parent task and its `n - 1` children start only
//! once there is a slot for each, the parent reads the prompt, and the
//! children copy its state before anything is sampled (`copy_state_to`,
//! `server-context.cpp`). Here the request waits for `n` seats and for the
//! KV of `n` whole answers together, so the fork cannot come up short: the
//! block budget counts every answer at its whole length, and a paged lease
//! holds the pages its forks will write from admission
//! (`PagedLease::fork_held`).
//!
//! After [`seat`] a row does not know it has siblings. Each has its own
//! sampler, seeded for its choice, its own stop rules, its own KV and its
//! own place in the preemption order, and goes back to the queue alone.
//! What they still share is the request's abort id and its reply channel,
//! where every message says which answer it is about.

use std::collections::VecDeque;
use std::sync::Arc;

use frink_models::Decoder;

use crate::draft_tally::Rounds;
use crate::generate::{FinishReason, Usage};
use crate::server_draft::ServerDraft;

use super::config::{send_finished, Finished};
use super::prefill::Prefill;
use super::row::{Job, Rows, Slot};

/// The sequences `prefills` will decode: one for each answer.
pub(super) fn seats(prefills: &VecDeque<Prefill>) -> usize {
    prefills.iter().map(|p| p.params.choices()).sum()
}

/// Turns a finished prefill into its rows, before any of them has sampled.
pub(super) fn seat(
    mut prefill: Prefill,
    decoder: &Arc<Decoder>,
    draft: Option<&ServerDraft>,
    rows: &mut Rows,
) {
    let features = prefill.state.take_features();
    let mut first = prefill.into_slot();
    if let Some(drafter) = first.drafter.as_mut() {
        // A row resumed after a preemption ran its answer too.
        let run = [first.prompt.ids(), &first.answer.tokens.generated_ids].concat();
        drafter.observe_prompt(&run, &features);
    }
    let n = first.params.choices();
    let params = first.params.clone();
    first.params = params.for_choice(0);
    let kvs = match first.kv.forks(decoder, n - 1) {
        Ok(kvs) => kvs,
        // It leaves as any failed row does, with the whole reservation.
        Err(why) => {
            first.fail(why.into());
            rows.insert(first);
            return;
        }
    };
    // `n` whole answers were reserved (`Reservation::for_job`).
    first.blocks /= n;
    first.lifetime_blocks /= n;
    let forks: Vec<Slot> = kvs
        .into_iter()
        .enumerate()
        .map(|(i, kv)| {
            let choice = i + 1;
            let params = params.for_choice(choice);
            Slot {
                kv,
                at: first.at,
                logits: first.logits.clone(),
                answer: first.answer.for_choice(choice, &params),
                prompt: first.prompt.clone(),
                max_tokens: first.max_tokens,
                stop_tokens: first.stop_tokens.clone(),
                params,
                reply: first.reply.clone(),
                finish: first.finish.clone(),
                error: None,
                abort: first.abort,
                blocks: first.blocks,
                lifetime_blocks: first.lifetime_blocks,
                drafter: first
                    .drafter
                    .as_ref()
                    .and_then(|d| d.another(draft, decoder)),
                pending: None,
            }
        })
        .collect();
    rows.insert(first);
    for fork in forks {
        rows.insert(fork);
    }
}

/// Answers a job cancelled before it was ever admitted.
pub(super) fn cancel_queued(job: &Job) {
    for choice in 0..job.params.choices() {
        let nothing = Finished {
            finish: FinishReason::Cancelled,
            ids: Vec::new(),
            text: String::new(),
            probs: Vec::new(),
            usage: Usage::new(job.prompt.rows().0, 0),
            rounds: Rounds::default(),
        };
        send_finished(&job.reply, choice, Ok(nothing));
    }
}

/// Answers a prefill cancelled before its rows existed.
pub(super) fn cancel(prefill: Prefill) {
    let Prefill {
        params,
        reply,
        answer,
        ..
    } = prefill;
    for choice in 1..params.choices() {
        answer.for_choice(choice, &params.for_choice(choice)).reply(
            &reply,
            FinishReason::Cancelled,
            None,
        );
    }
    answer.reply(&reply, FinishReason::Cancelled, None);
}

/// Every answer of a request, in choice order, and the one bill for them.
#[derive(Debug)]
pub(crate) struct Batched {
    pub(crate) choices: Vec<Finished>,
    pub(crate) usage: Usage,
}

impl Batched {
    /// The prompt is counted once and the answers together, as the private
    /// loop counts them. The rows decoded side by side, so the time is the
    /// longest one's and the first token is the first any of them gave.
    pub(super) fn of(choices: Vec<Finished>) -> Self {
        let first = &choices[0].usage;
        if choices.len() == 1 {
            let usage = first.clone();
            return Batched { choices, usage };
        }
        let each = |of: fn(&Usage) -> Option<f64>| choices.iter().filter_map(move |c| of(&c.usage));
        let generated = choices.iter().map(|c| c.ids.len()).sum();
        let mut usage = Usage::new(first.prompt_tokens, generated);
        let decode_ms = each(|u| u.generation_duration_ms).reduce(f64::max);
        if let (Some(prompt_ms), Some(decode_ms)) = (first.prompt_eval_duration_ms, decode_ms) {
            usage = usage.with_timings(prompt_ms / 1000.0, decode_ms / 1000.0);
        }
        if let Some(ms) = each(|u| u.time_to_first_token_ms).reduce(f64::min) {
            usage = usage.with_ttft(ms / 1000.0);
        }
        if let Some(cached) = first.cached_tokens {
            usage = usage.with_cached_tokens(cached);
        }
        let mut rounds = Rounds::default();
        for choice in &choices {
            rounds.merge(&choice.rounds);
        }
        let usage = rounds.reported_in(usage);
        Batched { choices, usage }
    }
}
