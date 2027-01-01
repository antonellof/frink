//! The decoder as the decode loop drives it.

use super::*;
use frink_models::speculative::Drafter;
use frink_models::tapped_drafter::TappedDrafter;

/// Batched prompt prefill, optionally split into `FRINK_CHUNKED_PREFILL`-sized
/// chunks that append into the same KV caches.
/// `host_kv`: whether these caches will be READ afterwards rather than
/// only decoded from. `done` hears the position after each chunk but the last. A Metal prefill otherwise leaves the real K/V on
/// the device and placeholders on the host until
/// `Decoder::sync_metal_attn_kv_to_host` replaces them. The prefix
/// cache reads them, and a snapshot stored before that was all zeros:
/// the next request restoring it answered fluent nonsense. Paid for only when a
/// prefix cache is configured, because it costs one KV download per
/// layer and nothing else in this path reads the rows back.
pub(crate) fn forward_prompt_batch(
    decoder: &Decoder,
    tokens: &[usize],
    start_pos: usize,
    caches: &mut [KvCache],
    host_kv: bool,
    done: &dyn Fn(usize),
) -> Vec<f32> {
    let run = |part: &[usize], pos: usize, caches: &mut [KvCache]| {
        if host_kv {
            decoder.forward_batch_last_host_kv(part, pos, caches)
        } else {
            decoder.forward_batch_last(part, pos, caches)
        }
    };
    if let Some(chunk) = chunked_prefill_tokens() {
        let mut pos = start_pos;
        let mut last = Vec::new();
        for part in tokens.chunks(chunk) {
            last = run(part, pos, caches);
            pos += part.len();
            if pos < start_pos + tokens.len() {
                done(pos);
            }
        }
        last
    } else {
        run(tokens, start_pos, caches)
    }
}

/// The server's decode engine: one forward, and speculation when the
/// store and the request allow it.
///
/// It owns the `&mut Kv` because a speculative round batches and rolls
/// back the same store a step writes to, and two borrows of it cannot
/// coexist (`sampling_loop::DecodeEngine` says why).
///
/// The drafter is [`ServerDrafter`]: prompt lookup by default, or the
/// server's `--model-draft` checkpoint. Either way it is another
/// drafter, not another engine.
/// What drafts for one request's speculation.
pub(super) enum ServerDrafter<'t> {
    /// An n-gram match over the request's own output: no second
    /// checkpoint, no memory, no load time, and useful exactly where a
    /// coding agent lives, output that quotes its input.
    Lookup(frink_models::speculative::PromptLookupSpeculator),
    /// The server's `--model-draft`, with KV of this request's own.
    Model(Box<frink_models::DraftModelSpeculator>),
    /// A DFlash `--model-draft` or an MTP head, shown the target's stream
    /// at every position the engine writes.
    Tapped(Box<TappedDrafter<&'t Decoder>>),
}

/// What `--spec-type`'s n-gram drafters make of the whole sequence.
pub(super) fn ngram_draft(
    ngram: &mut Option<frink_models::ngram_draft::NgramDrafter>,
    prompt: &[usize],
    history: &[usize],
    max: usize,
) -> Vec<usize> {
    ngram.as_mut().map_or(Vec::new(), |ngram| {
        ngram.propose_tokens(&[prompt, history].concat(), max)
    })
}

/// The token a tapped drafter drafts after, and its position: the last
/// committed one, already fed. The draft reads the context BEFORE it, as
/// llama.cpp's does.
pub(super) fn anchor(prompt: &[usize], history: &[usize]) -> Option<(usize, usize)> {
    let &anchor = history.last().or(prompt.last())?;
    Some((anchor, prompt.len() + history.len() - 1))
}

pub(super) struct ServerEngine<'a, 't> {
    pub(super) decoder: &'t Decoder,
    pub(super) kv: &'a mut Kv,
    /// Shared by every choice's engine, so a `Cell` rather than a
    /// `&mut`: `n` completions decode in one request and the time to
    /// FIRST token is the request's, whichever choice produced it.
    pub(super) first_token_at: &'a std::cell::Cell<Option<std::time::Instant>>,
    #[cfg(feature = "metal")]
    pub(super) kv_offload: bool,
    /// `--spec-type`'s n-gram drafters, asked before [`Self::drafter`].
    pub(super) ngram: Option<frink_models::ngram_draft::NgramDrafter>,
    pub(super) drafter: Option<ServerDrafter<'t>>,
    /// The last verify batch's checkpoint, on a recurrent target, until
    /// the next step: a rejection, and a stop inside the block after
    /// it, both roll back through it.
    pub(super) checkpoint: Option<BlockCheckpoint>,
    /// `forwards` counts FORWARD PASSES, not speculative rounds.
    ///
    /// `acceptance_length` divides the answer by this, and a round
    /// that drafted nothing still costs a forward. Counting only the
    /// speculative rounds reported 24 tokens over 3 rounds as 8.0
    /// tokens per step while the run had actually taken more forwards
    /// than that -- a number that flatters the drafter. Tokens per
    /// forward is both honest and the speedup itself: 1.0 means
    /// speculation bought nothing.
    pub(super) rounds: crate::draft_tally::Rounds,
}

impl ServerEngine<'_, '_> {
    /// The verify forward, tapped for a drafter that reads the stream.
    pub(super) fn batch_forward(&mut self, tokens: &[usize], pos: usize) -> Option<Vec<Vec<f32>>> {
        if let Some(ServerDrafter::Tapped(d)) = self.drafter.as_mut() {
            let layers = d.target_layers().to_vec();
            let (rows, features) = self
                .kv
                .step_batch_tapped(self.decoder, tokens, pos, &layers)?;
            // Rows a rejection undoes are rolled back with the target
            // (`truncate`).
            d.observe_target(pos, tokens, &features);
            self.rounds.forwards += 1;
            self.sync_after_step();
            return Some(rows);
        }
        let rows = self.kv.step_batch(self.decoder, tokens, pos)?;
        self.rounds.forwards += 1;
        self.sync_after_step();
        Some(rows)
    }

    pub(super) fn sync_after_step(&mut self) {
        #[cfg(feature = "metal")]
        if self.kv_offload {
            if let Some(caches) = self.kv.contiguous_mut() {
                self.decoder.sync_metal_attn_kv_to_host(caches);
            }
        }
    }
}

impl crate::sampling_loop::DecodeEngine for ServerEngine<'_, '_> {
    fn step(&mut self, next: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
        // The block the checkpoint was taken for is settled.
        self.checkpoint = None;
        if self.first_token_at.get().is_none() {
            self.first_token_at.set(Some(std::time::Instant::now()));
        }
        // The anchor is offered the token that is about to be fed
        // forward, at the length that includes it. A token that ended
        // the generation never reaches here, which is the `finished`
        // case `observe` refuses -- there would be no continuation to
        // rejoin at.
        if let Kv::Paged(lease) = &mut *self.kv {
            lease.observe_sampled(next, lease.at().rows.0 + 1, false);
        }
        self.rounds.forwards += 1;
        if let Some(ServerDrafter::Tapped(d)) = self.drafter.as_mut() {
            let layers = d.target_layers().to_vec();
            if let Some((l, features)) = self.kv.step_tapped(self.decoder, next, pos, &layers) {
                d.observe_target(pos, &[next], &features);
                self.sync_after_step();
                return Ok(l);
            }
        }
        let l = self.kv.step(self.decoder, next, pos);
        self.sync_after_step();
        Ok(l)
    }

    fn draft(
        &mut self,
        prompt: &[usize],
        history: &[usize],
        max: usize,
    ) -> Result<Vec<usize>, DecodeError> {
        // A longer block could not be undone, and `batch` would refuse it.
        let max = max.min(self.kv.undoable(self.decoder));
        let proposal = ngram_draft(&mut self.ngram, prompt, history, max);
        if !proposal.is_empty() {
            return Ok(proposal);
        }
        let mut proposal = match self.drafter.as_mut() {
            None => return Ok(Vec::new()),
            Some(ServerDrafter::Lookup(d)) => d.propose_tokens(history),
            // The draft model continues the whole sequence, prompt
            // included, and rolls its own KV back to it each round.
            Some(ServerDrafter::Model(d)) => {
                let mut sequence = Vec::with_capacity(prompt.len() + history.len());
                sequence.extend_from_slice(prompt);
                sequence.extend_from_slice(history);
                d.propose(&sequence, &[], max)?
            }
            Some(ServerDrafter::Tapped(d)) => match anchor(prompt, history) {
                Some((anchor, at)) => d.draft_after(anchor, at, max)?,
                None => return Ok(Vec::new()),
            },
        };
        proposal.truncate(max);
        Ok(proposal)
    }

    fn batch(&mut self, tokens: &[usize], pos: usize) -> Option<Vec<Vec<f32>>> {
        self.checkpoint = None;
        let checkpoint = self.kv.checkpoint(self.decoder, tokens, pos);
        let rows = self.batch_forward(tokens, pos)?;
        self.checkpoint = checkpoint;
        Some(rows)
    }

    fn truncate(&mut self, pos: usize) {
        if let Some(block) = self.checkpoint.as_ref() {
            if self.kv.undo(self.decoder, block, pos) {
                self.rounds.forwards += 1;
            }
        } else {
            // `step_batch` refused the stores that cannot do this, so a
            // failure here would mean the two have drifted apart.
            //
            // The call is OUTSIDE the assertion. It used to be the
            // assertion's argument, and `debug_assert!` does not
            // evaluate its argument in a release build: every rejected
            // draft in a release server left its rows in the cache, and
            // the next token was answered over a history that never
            // happened. A hard `assert!` because the alternative to
            // stopping is exactly that.
            let rolled_back = self.kv.truncate_to(self.decoder, pos);
            assert!(
                rolled_back,
                "a store that accepted a speculative batch must be able to roll it back"
            );
        }
        if let Some(ServerDrafter::Tapped(d)) = self.drafter.as_mut() {
            d.rollback(pos);
        }
        self.sync_after_step();
    }

    fn observe(&mut self, accepted: usize, drafted: usize) {
        self.rounds.observe(accepted, drafted);
        if let Some(ngram) = self.ngram.as_mut() {
            ngram.accepted(accepted);
        }
    }
}
