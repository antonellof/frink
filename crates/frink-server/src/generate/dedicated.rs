//! The decode loop of the dedicated engines: one request on a fresh
//! sequence, start to finish. The sampling, the stop rules and the emission
//! are [`crate::sampling_loop`]'s, as in [`super::generate`].

use frink_models::ngram_draft::NgramDrafter;
use frink_models::speculative::target::VerifySequence;
use frink_models::speculative::Drafter;
use frink_models::{Qwen4expDrafter, Qwen4expEngine, Qwen4expSequence};

use super::*;
use crate::draft_tally::Rounds;
use crate::media::MediaPrompt;
use crate::sampling_loop::DecodeEngine;
use crate::server_draft::ServerDraft;

/// One request's sequence on a dedicated engine.
pub(crate) trait EngineSequence: DecodeEngine {
    fn vocab_size(&self) -> usize;

    /// Runs the whole prompt, batched where the engine has a batched prompt
    /// path ([`Engine::prefill`]), and returns the row after it.
    fn prompt(&mut self, tokens: &[usize]) -> Result<Vec<f32>, DecodeError>;

    /// Runs a prompt with images, and returns the row after it and where
    /// the next token goes.
    fn media(&mut self, _prompt: &MediaPrompt) -> Result<(Vec<f32>, usize), DecodeError> {
        Err(DecodeError::Unsupported(
            "image input: this engine's sequence takes no image".into(),
        ))
    }

    /// When the first token was fed back: the moment it was sampled.
    fn first_step_at(&self) -> Option<std::time::Instant>;

    /// Tokens a round may draft.
    fn draft_max(&self) -> usize {
        0
    }

    /// What the drafts came to.
    fn rounds(&self) -> Rounds {
        Rounds::default()
    }
}

/// [`super::generate`] for the dedicated engines. Deliberately simpler: no
/// KV block pool, no prefix restoration and one choice. Every request
/// processes its full prompt from scratch.
#[allow(clippy::too_many_arguments)] // `generate`'s, less its stores
pub(crate) fn generate_engine<T: TextTokenizer>(
    sequence: &mut dyn EngineSequence,
    tokenizer: &T,
    stop_tokens: &StopTokens,
    bos_id: Option<usize>,
    prompt: crate::prompt_input::Prompt<'_>,
    params: &GenerationParams,
    ceiling: Option<&crate::budget::ContextCeiling>,
    mut emit: impl FnMut(&str),
    // A `Vec` for the same reason `generate` returns one: two shapes
    // for "what this request produced" is one more chance for a caller
    // to handle the simple case and forget the other. These engines
    // cannot fork a prefix and always answer with exactly one
    // (`crate::field_support` refuses more).
) -> Result<GenerationOutput, DecodeError> {
    let vocab_size = sequence.vocab_size();
    // `Parse`, as the GGUF path above. See `Model::encode`.
    let tokens = prompt.tokens(tokenizer, bos_id);
    let media = prompt.media();
    let prompt_tokens = media.map_or(tokens.len(), |m| m.key.rows().0);
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        return Err(DecodeError::TokenOutOfVocab {
            token: bad,
            vocab_size,
        });
    }

    // The same answer `generate` gives: a prompt with no room left is
    // refused before it is read, and `max_tokens` is what is left.
    let max_tokens = match ceiling {
        Some(ceiling) => ceiling.fit(prompt_tokens, params.max_tokens)?,
        None => params.max_tokens,
    };
    let params = &GenerationParams {
        max_tokens,
        ..params.clone()
    };

    let prefill_start = std::time::Instant::now();
    let progress = |done| {
        if let Some(live) = &params.live {
            live.prompt(prompt_tokens, None, done);
        }
    };
    progress(0);
    // An empty prompt needs one position to sample from.
    let fed: &[usize] = if tokens.is_empty() { &[0] } else { &tokens };
    let (logits, pos) = match media {
        Some(media) => sequence.media(media)?,
        None => (sequence.prompt(fed)?, fed.len()),
    };
    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    if let Some(feed) = &params.serving {
        // Every row just run: the whole prompt, or the one bootstrap
        // token an empty prompt needs.
        feed.prefilled(prefill_start, prompt_tokens.max(1));
    }
    progress(prompt_tokens);
    let decode_start = std::time::Instant::now();

    // Timed for the same reason the `Decoder` path is: a UI that has to
    // wall-clock these engines instead cannot separate prefill from
    // decode, and Kimi/MLA prefill is sequential (one forward per prompt
    // token), so the two phases differ by more here, not less.
    let draft_max = sequence.draft_max();
    let (finish, generated_ids, _final_logits, probs) = crate::sampling_loop::sample_until_stop(
        logits,
        pos,
        &tokens,
        stop_tokens,
        params,
        |ids| tokenizer.decode_bytes(ids),
        &mut *sequence,
        &mut emit,
        &|id: usize| tokenizer.decode(&[id]),
        draft_max,
    )?;
    let decode_secs = decode_start.elapsed().as_secs_f64();

    let mut usage =
        Usage::new(prompt_tokens, generated_ids.len()).with_timings(prefill_secs, decode_secs);
    if let Some(at) = sequence.first_step_at() {
        usage = usage.with_ttft(at.duration_since(prefill_start).as_secs_f64());
    }
    let usage = sequence.rounds().reported_in(usage);
    // These engines serve thinking checkpoints (Kimi, GLM-5.2), so they
    // price the thinking the same way the `Decoder` path does.
    let usage = crate::reasoning_tokens::priced(
        usage,
        params.reasoning,
        prompt.generation_prompt(),
        &[&generated_ids],
        |ids| tokenizer.decode(ids),
    );
    Ok((vec![(finish, probs)], Vec::new(), Vec::new(), usage))
}

/// An engine that decodes one token at a time.
pub(crate) struct Stepper<'a, E: Engine> {
    engine: &'a E,
    state: E::State,
    first_step_at: Option<std::time::Instant>,
}

impl<'a, E: Engine> Stepper<'a, E> {
    pub(crate) fn new(engine: &'a E) -> Self {
        Self {
            engine,
            state: engine.new_state(),
            first_step_at: None,
        }
    }
}

impl<E: Engine> EngineSequence for Stepper<'_, E> {
    fn vocab_size(&self) -> usize {
        self.engine.vocab_size()
    }

    fn prompt(&mut self, tokens: &[usize]) -> Result<Vec<f32>, DecodeError> {
        Ok(self.engine.try_prefill(tokens, 0, &mut self.state)?)
    }

    fn media(&mut self, prompt: &MediaPrompt) -> Result<(Vec<f32>, usize), DecodeError> {
        let target = self.engine.image_target(&mut self.state);
        let mut target = target.ok_or_else(|| {
            DecodeError::Unsupported("image input: this engine takes no image".into())
        })?;
        crate::media::prefill_target(&mut *target, prompt)
    }

    fn first_step_at(&self) -> Option<std::time::Instant> {
        self.first_step_at
    }
}

impl<E: Engine> DecodeEngine for Stepper<'_, E> {
    fn step(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
        self.first_step_at
            .get_or_insert_with(std::time::Instant::now);
        Ok(self.engine.try_forward_token(token, pos, &mut self.state)?)
    }
}

/// A Qwen4 with drafters: its MTP head, the n-gram ones, or both.
pub(crate) struct Drafted<'a> {
    sequence: Qwen4expSequence<'a>,
    vocab_size: usize,
    /// Asked before the head.
    ngram: Option<NgramDrafter>,
    head: Option<Qwen4expDrafter>,
    max: usize,
    first_step_at: Option<std::time::Instant>,
    rounds: Rounds,
}

impl<'a> Drafted<'a> {
    pub(crate) fn new(engine: &'a Qwen4expEngine, draft: &ServerDraft) -> Self {
        Self {
            sequence: Qwen4expSequence::new(engine),
            vocab_size: engine.vocab_size(),
            ngram: draft.ngram(),
            head: draft.model.as_ref().and_then(|m| m.qwen4exp()),
            max: draft.max(),
            first_step_at: None,
            rounds: Rounds::default(),
        }
    }

    /// The layers the head reads of the target.
    fn taps(&self) -> Vec<usize> {
        let head = self.head.as_ref();
        head.map_or(Vec::new(), |h| h.target_layers().to_vec())
    }

    /// A row per token, each shown to the head. Those a rejection undoes
    /// are rolled back with the target ([`Self::truncate`]).
    fn run(&mut self, tokens: &[usize], pos: usize) -> Result<Vec<Vec<f32>>, DecodeError> {
        let taps = self.taps();
        let rows = self.sequence.verify(tokens, &taps)?;
        if let Some(head) = &mut self.head {
            head.observe_target(pos, tokens, &rows.features);
        }
        self.rounds.forwards += 1;
        Ok(rows.logits)
    }
}

impl EngineSequence for Drafted<'_> {
    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn prompt(&mut self, tokens: &[usize]) -> Result<Vec<f32>, DecodeError> {
        let (taps, head) = (self.taps(), &mut self.head);
        let mut show = |start: usize, tokens: &[usize], features: &[Vec<f32>]| {
            if let Some(head) = head {
                head.observe_target(start, tokens, features);
            }
        };
        Ok(self.sequence.prompt(tokens, &taps, &mut show)?.logits)
    }

    fn first_step_at(&self) -> Option<std::time::Instant> {
        self.first_step_at
    }

    fn draft_max(&self) -> usize {
        self.max
    }

    fn rounds(&self) -> Rounds {
        self.rounds.clone()
    }
}

impl DecodeEngine for Drafted<'_> {
    fn step(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
        self.first_step_at
            .get_or_insert_with(std::time::Instant::now);
        Ok(self.run(&[token], pos)?.remove(0))
    }

    fn draft(
        &mut self,
        prompt: &[usize],
        history: &[usize],
        max: usize,
    ) -> Result<Vec<usize>, DecodeError> {
        let proposal = ngram_draft(&mut self.ngram, prompt, history, max);
        if !proposal.is_empty() {
            return Ok(proposal);
        }
        let (Some(head), Some((anchor, at))) = (&mut self.head, anchor(prompt, history)) else {
            return Ok(Vec::new());
        };
        let draft = head.draft_after(anchor, at, max)?;
        Ok(draft.into_iter().map(|(token, _)| token).collect())
    }

    /// `None` when the device failed the batch. The sequence is then over
    /// and the next [`Self::step`] returns why.
    fn batch(&mut self, tokens: &[usize], pos: usize) -> Option<Vec<Vec<f32>>> {
        self.sequence.mark();
        self.run(tokens, pos).ok()
    }

    /// A replay the device fails is reported by the next [`Self::step`] too.
    fn truncate(&mut self, pos: usize) {
        if self.sequence.undo(pos).unwrap_or(false) {
            self.rounds.forwards += 1;
        }
        if let Some(head) = &mut self.head {
            head.rollback(pos);
        }
    }

    fn observe(&mut self, accepted: usize, drafted: usize) {
        self.rounds.observe(accepted, drafted);
        if let Some(ngram) = self.ngram.as_mut() {
            ngram.accepted(accepted);
        }
    }
}
