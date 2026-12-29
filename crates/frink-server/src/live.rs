//! What a stream says about itself while it runs: llama.cpp's
//! `return_progress` and `timings_per_token`.
//!
//! The decode paths report each batch of the prompt and each token they
//! keep, and the stream reads the counts back. One value for the private
//! loop and the batch worker, so that a client is told the same on both.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use frink_api::{PromptProgress, Usage};

/// Called with each batch of the prompt, on the thread that ran it. For a
/// batched request that thread serves every other row too, so it must not
/// wait.
type OnPrompt = Box<dyn Fn(PromptProgress) + Send + Sync>;

struct Live {
    on_prompt: Option<OnPrompt>,
    counts: Mutex<Counts>,
}

#[derive(Default)]
struct Counts {
    /// When the first batch of the prompt was about to run.
    started: Option<Instant>,
    /// When the last one had.
    prompt_done: Option<Instant>,
    prompt_tokens: usize,
    cached: Option<usize>,
    /// Tokens kept so far, by choice.
    generated: Vec<usize>,
}

/// One choice's hold on its request's counts.
#[derive(Clone)]
pub(crate) struct LiveHandle {
    live: Arc<Live>,
    choice: usize,
}

impl std::fmt::Debug for LiveHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LiveHandle({})", self.choice)
    }
}

impl LiveHandle {
    pub(crate) fn new(on_prompt: Option<OnPrompt>) -> Self {
        LiveHandle {
            live: Arc::new(Live {
                on_prompt,
                counts: Mutex::default(),
            }),
            choice: 0,
        }
    }

    pub(crate) fn for_choice(&self, choice: usize) -> Self {
        LiveHandle {
            live: Arc::clone(&self.live),
            choice,
        }
    }

    fn counts(&self) -> std::sync::MutexGuard<'_, Counts> {
        self.live.counts.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// `processed` of the prompt's `total` tokens are in the KV cache,
    /// `cached` of them from an earlier request (`None` where there is no
    /// prefix cache). Said once before the first batch and after each.
    ///
    /// A row that was preempted runs its prompt again. Its client has part
    /// of the answer by then, so that is not reported.
    pub(crate) fn prompt(&self, total: usize, cached: Option<usize>, processed: usize) {
        let time_ms = {
            let mut counts = self.counts();
            if counts.generated.iter().any(|&n| n > 0) {
                return;
            }
            let started = *counts.started.get_or_insert_with(Instant::now);
            counts.prompt_tokens = total;
            counts.cached = cached;
            if processed >= total {
                counts.prompt_done.get_or_insert_with(Instant::now);
            }
            started.elapsed().as_millis() as u64
        };
        if let Some(report) = &self.live.on_prompt {
            report(PromptProgress {
                total,
                cache: cached.unwrap_or(0),
                processed,
                time_ms,
            });
        }
    }

    /// This choice kept a token.
    pub(crate) fn token(&self) {
        let mut counts = self.counts();
        if counts.generated.len() <= self.choice {
            counts.generated.resize(self.choice + 1, 0);
        }
        counts.generated[self.choice] += 1;
    }

    /// The usage of this choice so far. `None` before its first token.
    pub(crate) fn usage(&self) -> Option<Usage> {
        let counts = self.counts();
        let generated = *counts.generated.get(self.choice).filter(|&&n| n > 0)?;
        let (started, done) = (counts.started?, counts.prompt_done?);
        let usage = Usage::new(counts.prompt_tokens, generated).with_timings(
            done.duration_since(started).as_secs_f64(),
            done.elapsed().as_secs_f64(),
        );
        Some(match counts.cached {
            Some(cached) => usage.with_cached_tokens(cached),
            None => usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_is_reported_until_the_first_token_and_choices_count_apart() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let live = LiveHandle::new(Some(Box::new(move |p| {
            sink.lock().unwrap().push((p.total, p.cache, p.processed));
        })));
        live.prompt(10, Some(4), 4);
        live.prompt(10, Some(4), 10);
        assert!(live.usage().is_none(), "no token yet");
        let second = live.for_choice(1);
        live.token();
        second.token();
        second.token();
        // The same prompt again, after a preemption.
        live.prompt(10, Some(4), 7);
        assert_eq!(*seen.lock().unwrap(), [(10, 4, 4), (10, 4, 10)]);
        let count = |h: &LiveHandle| h.usage().map(|u| (u.completion_tokens, u.cached_tokens));
        assert_eq!(count(&live), Some((1, Some(4))));
        assert_eq!(count(&second), Some((2, Some(4))));
    }
}
