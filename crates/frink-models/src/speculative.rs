//! Speculative decoding: propose several candidate next tokens with
//! something cheap, then verify them all in a single
//! `Decoder::forward_batch` call instead of one `forward_token` call
//! per token.
//!
//! Two halves, deliberately separated:
//!
//! * **Drafting** is the [`Drafter`] trait. [`PromptLookupSpeculator`]
//!   is an n-gram match over the history with no model at all
//!   (prompt-lookup drafting), which needs no GPU, no second set of
//!   weights and no checkpoint to be useful.
//!   `crate::draft_model::DraftModelSpeculator` drafts autoregressively
//!   with a second GGUF. A block drafter conditioned on the target's
//!   hidden states (DFlash2, #600) is another impl of the same trait.
//! * **Verification** is [`speculative_decode_with`], and it does not
//!   know or care which drafter proposed the block.
//!
//! # A draft changes the speed, not the answer
//!
//! Every token of the answer is the caller's own draw from the target's
//! row, and a draft is kept only while it equals that draw
//! ([`accept_draft`]), as llama.cpp's `common_sampler_sample_and_accept_n`
//! does (`common/sampling.cpp`). So the sampler, its seed and a grammar
//! meet the same tokens in the same order as without a draft, at every
//! temperature, and there is nothing in them to roll back. What can still
//! differ is a near tie, where a backend computes a batch with another
//! kernel than a single step (ADR 0009).
//!
//! llama.cpp can also sample the draft and verify it by rejection
//! (`--spec-draft-sampling probabilistic`). That is not its default, and
//! frink does not have it.

use crate::decoder::Decoder;
use crate::penalty_window::PenaltyWindow;
use crate::sampling::{Sampler, SamplingParams};
use frink_core::cache::{KvCache, KvCheckpoint};

/// Proposes a block of candidate continuation tokens.
///
/// Beside the history it is given the target model's hidden state for the
/// last position whose KV is committed. EAGLE and MTP drafters condition
/// on it, and `Decoder::forward_batch_with_hidden` already computes it as
/// a by-product of verification, so a drafter that wanted it would
/// otherwise have to run the target twice. Drafters that do not need it,
/// like [`PromptLookupSpeculator`], ignore the argument.
pub trait Drafter {
    /// Proposes at most `max_len` tokens to follow `history`.
    /// `target_hidden` is the target model's final-layer hidden state
    /// for `history`'s last token, or empty when none is available yet
    /// (which a drafter that needs it must handle by proposing
    /// nothing).
    /// Takes `&mut self` because a drafter that is itself a model
    /// carries KV state across calls, and hiding that behind interior
    /// mutability would put a runtime borrow check on the hot path to
    /// buy nothing. A stateless drafter simply ignores it.
    fn propose(&mut self, history: &[usize], target_hidden: &[f32], max_len: usize) -> Vec<usize>;

    /// Target layers whose INPUT residual this drafter reads, ascending
    /// (llama.cpp's `llama_set_embeddings_layer_inp` indices). Empty,
    /// the default, for a drafter that reads none, and then the loop
    /// runs the target exactly as it would without one.
    fn target_layers(&self) -> &[usize] {
        &[]
    }

    /// `tokens` and the target's features after each, at the positions from
    /// `start_pos`, one row per position with [`Self::target_layers`]'
    /// inputs concatenated. Called after every target forward with the
    /// positions that forward COMMITTED, so a position the drafter saw
    /// before and the target has since rolled back arrives again with
    /// its new value; positions at and after `start_pos` replace
    /// whatever the drafter held there.
    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        let _ = (start_pos, tokens, features);
    }

    /// How many tokens of the last proposal the target agreed with, after
    /// every round that had one.
    fn accepted(&mut self, agreed: usize) {
        let _ = agreed;
    }

    /// How many tokens of the last proposal the target agreed with, after
    /// every round that had one.
    fn accepted(&mut self, agreed: usize) {
        let _ = agreed;
    }
}

/// A drafter whose blocks shorter than `n_min` are dropped, llama.cpp's
/// `--spec-draft-n-min` (`result.clear()` when `result.size() <
/// n_min`, `speculative.cpp`). Everything else passes through.
pub struct MinDraft<'d, D: Drafter + ?Sized> {
    pub inner: &'d mut D,
    pub n_min: usize,
}

impl<D: Drafter + ?Sized> Drafter for MinDraft<'_, D> {
    fn propose(&mut self, history: &[usize], target_hidden: &[f32], max_len: usize) -> Vec<usize> {
        let block = self.inner.propose(history, target_hidden, max_len);
        if block.len() < self.n_min {
            Vec::new()
        } else {
            block
        }
    }
    fn target_layers(&self) -> &[usize] {
        self.inner.target_layers()
    }
    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        self.inner.observe_target(start_pos, tokens, features);
    }
    fn accepted(&mut self, agreed: usize) {
        self.inner.accepted(agreed);
    }
    fn accepted(&mut self, agreed: usize) {
        self.inner.accepted(agreed);
    }
}

/// Proposes candidate continuation tokens by looking for the longest
/// available match of the most recent `ngram_size` tokens earlier in
/// `history`, and returning up to `max_draft_len` tokens that followed
/// that earlier occurrence. Returns an empty block if no match is found
/// or `history` is too short to contain one.
///
/// This is deliberately simple (last-match-wins, not best-match or a
/// frequency-weighted choice): the whole point of prompt-lookup
/// decoding is that it's nearly free to compute, since a wrong guess
/// costs nothing but a rejected batch position, not a correctness bug.
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupSpeculator {
    pub ngram_size: usize,
    pub max_draft_len: usize,
}

impl PromptLookupSpeculator {
    pub fn new(ngram_size: usize, max_draft_len: usize) -> Self {
        assert!(ngram_size >= 1, "ngram_size must be at least 1");
        assert!(max_draft_len >= 1, "max_draft_len must be at least 1");
        PromptLookupSpeculator {
            ngram_size,
            max_draft_len,
        }
    }

    /// Looks for the most recent earlier occurrence of `history`'s
    /// last `ngram_size` tokens, scanning from the end backwards so
    /// the *most recent* match wins (most likely to reflect current
    /// context, e.g. a loop the model is currently in). Returns the
    /// tokens that followed that occurrence, truncated to
    /// `max_draft_len`.
    pub fn propose_tokens(&self, history: &[usize]) -> Vec<usize> {
        if history.len() < self.ngram_size + 1 {
            return Vec::new();
        }
        let needle = &history[history.len() - self.ngram_size..];

        // Search every earlier start position, latest first. The last
        // possible start that still leaves room for the needle without
        // overlapping into the needle itself is history.len() -
        // ngram_size - 1 (exclusive of the needle's own occurrence).
        let last_possible_start = history.len() - self.ngram_size - 1;
        for start in (0..=last_possible_start).rev() {
            if &history[start..start + self.ngram_size] == needle {
                let continuation_start = start + self.ngram_size;
                let available = history.len() - continuation_start;
                let take = available.min(self.max_draft_len);
                return history[continuation_start..continuation_start + take].to_vec();
            }
        }
        Vec::new()
    }
}

impl Drafter for PromptLookupSpeculator {
    fn propose(&mut self, history: &[usize], _target_hidden: &[f32], max_len: usize) -> Vec<usize> {
        let mut tokens = self.propose_tokens(history);
        tokens.truncate(max_len.min(self.max_draft_len));
        tokens
    }
}

/// What one draw did to the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drawn {
    /// Committed this token; the answer goes on and the token still has
    /// to be fed, unless a draft already was.
    Live(usize),
    /// The answer is finished: on this token, or with none because the
    /// grammar's parse is complete. The token is not fed.
    Ended(Option<usize>),
}

/// What [`accept_draft`] kept of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Accepted {
    /// Drafts equal to the draw at their position.
    pub agreed: usize,
    /// Drafts whose rows stay in the store: [`Self::agreed`], less one
    /// the answer ended on, which an ordinary step would not have fed.
    pub kept: usize,
    /// The committed token that still has to be fed: the draw that
    /// disagreed, or the free one after a block that was right
    /// throughout. `None` when the answer ended.
    pub next: Option<usize>,
}

/// Verifies `draft` by agreement, one row at a time: `draw(i)` draws and
/// commits from the target's row after the first `i` drafts, and the next
/// row is read only while the draw equals the draft. Nothing is drawn
/// after the token that ended the answer: a grammar asked for one more
/// could refuse, and turn a finished answer into an error.
pub fn accept_draft<E>(
    draft: &[usize],
    mut draw: impl FnMut(usize) -> Result<Drawn, E>,
) -> Result<Accepted, E> {
    let mut kept = 0;
    loop {
        let wanted = draft.get(kept).copied();
        let (agreed, next) = match draw(kept)? {
            Drawn::Live(t) if wanted == Some(t) => {
                kept += 1;
                continue;
            }
            Drawn::Live(t) => (kept, Some(t)),
            Drawn::Ended(t) => (kept + usize::from(t.is_some() && t == wanted), None),
        };
        return Ok(Accepted { agreed, kept, next });
    }
}

/// Everything `speculative_decode_with` needs beyond the model, the
/// prompt and the drafter.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeOptions {
    pub max_new_tokens: usize,
    /// Absolute position of the first `prompt_tokens` token in the KV
    /// cache: 0 for a fresh cache, `cache.seq_len` when resuming a
    /// warm one (a prefix-cache hit, or a second call continuing the
    /// first). Every position and every rollback length inside the
    /// decode loop is absolute, so a non-zero base is not a special
    /// case -- see `rolls_back_to_absolute_positions_on_a_warm_cache`.
    pub start_pos: usize,
    /// The sampling configuration the *target* model would have used
    /// without speculation: the answer is the one it gives.
    pub sampling: SamplingParams,
    pub seed: u64,
}

/// Result of a speculative decode run, with the counters that make its
/// actual savings observable rather than just assumed.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeDecodeResult {
    pub generated_tokens: Vec<usize>,
    /// Number of `Decoder::forward_batch` calls made (prefill counts as
    /// one call, each subsequent accept/reject round counts as one
    /// more, regardless of how many tokens that round produced).
    pub forward_calls: usize,
    /// Total tokens produced across all rounds -- always equal to
    /// `generated_tokens.len()`, kept as a separate field so the ratio
    /// `tokens_generated / forward_calls` (the actual speedup metric)
    /// is easy to read directly off this struct.
    pub tokens_generated: usize,
    /// Verification rounds: `forward_calls` minus the prefill call, and
    /// minus the replays a recurrent target runs after a partial accept.
    /// This is the denominator of the published *acceptance length*
    /// metric.
    pub verification_steps: usize,
    /// Draft tokens the target actually evaluated. Positions past a
    /// rejection are never evaluated, so they are not counted here --
    /// counting them would deflate the accept rate by the drafter's
    /// block size rather than by its accuracy.
    pub drafted_tokens: usize,
    /// Draft tokens accepted.
    pub accepted_tokens: usize,
    /// Per drafted position (0 = first token after the anchor), how
    /// many times that position was *evaluated*, i.e. reached without
    /// an earlier rejection ending the round.
    pub evaluated_at_position: Vec<usize>,
    /// Per drafted position, how many times it was accepted.
    pub accepted_at_position: Vec<usize>,
}

impl SpeculativeDecodeResult {
    /// Average tokens produced per `forward_batch` call. 1.0 means
    /// speculation never helped (every round produced exactly the
    /// anchor token); higher means draft tokens were accepted.
    pub fn tokens_per_call(&self) -> f64 {
        if self.forward_calls == 0 {
            0.0
        } else {
            self.tokens_generated as f64 / self.forward_calls as f64
        }
    }

    /// The published metric: completion tokens per verification step.
    /// `None` when nothing was verified (an empty run), because a zero
    /// there would read as "speculation made things worse" rather than
    /// "speculation did not run".
    ///
    /// Deliberately not the same number as [`Self::tokens_per_call`],
    /// which charges the one-off prefill call against the average and
    /// so understates a short run.
    pub fn acceptance_length(&self) -> Option<f64> {
        if self.verification_steps == 0 {
            None
        } else {
            Some(self.tokens_generated as f64 / self.verification_steps as f64)
        }
    }

    /// Fraction of drafted positions accepted, over all positions.
    pub fn accept_rate(&self) -> Option<f64> {
        if self.drafted_tokens == 0 {
            None
        } else {
            Some(self.accepted_tokens as f64 / self.drafted_tokens as f64)
        }
    }

    /// Accept rate at each drafted position, conditional on that
    /// position having been reached.
    ///
    /// A single mean cannot distinguish a drafter that is uniformly
    /// mediocre from one that is excellent at position 0 and useless by
    /// position 7, and the two want opposite responses (raise the block
    /// size, or lower it). The published motivation for dFlash2's
    /// two-tap convolution is exactly this curve falling from 99.5% to
    /// 87.8% across a block, so it has to be visible per position or
    /// the diagnosis is not testable here.
    pub fn accept_rate_per_position(&self) -> Vec<f64> {
        self.evaluated_at_position
            .iter()
            .zip(self.accepted_at_position.iter())
            .map(|(&seen, &ok)| {
                if seen == 0 {
                    0.0
                } else {
                    ok as f64 / seen as f64
                }
            })
            .collect()
    }

    fn record_position(&mut self, position: usize, accepted: bool) {
        if self.evaluated_at_position.len() <= position {
            self.evaluated_at_position.resize(position + 1, 0);
            self.accepted_at_position.resize(position + 1, 0);
        }
        self.evaluated_at_position[position] += 1;
        self.drafted_tokens += 1;
        if accepted {
            self.accepted_at_position[position] += 1;
            self.accepted_tokens += 1;
        }
    }
}

/// Greedy speculative decode over a **fresh** KV cache, with
/// prompt-lookup drafting. Thin wrapper over
/// [`speculative_decode_with`], kept for callers that want the original
/// no-options shape.
pub fn speculative_decode<D: Drafter + ?Sized>(
    decoder: &Decoder,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    kv_caches: &mut [KvCache],
    drafter: &mut D,
) -> SpeculativeDecodeResult {
    speculative_decode_with(
        decoder,
        prompt_tokens,
        kv_caches,
        drafter,
        &SpeculativeOptions {
            max_new_tokens,
            ..SpeculativeOptions::default()
        },
    )
}

/// Decodes `options.max_new_tokens` tokens, using `drafter` to propose
/// candidate continuations and verifying each block in a single batched
/// call.
///
/// `prompt_tokens` is processed as one prefill batch (one
/// `forward_batch` call for the whole prompt, not one per prompt token
/// -- itself a real saving independent of speculation).
///
/// # Cache state
///
/// `kv_caches` may be warm. `options.start_pos` states where
/// `prompt_tokens` begins, and must equal every cache's current
/// `seq_len` -- the caches hold exactly the context preceding the
/// prompt, and this function appends to them. On return they hold that
/// context plus the prompt plus every generated token *except* the last
/// (whose KV is not computed until it is fed, which the next call does
/// for free by passing it as the anchor).
///
/// # Output distribution
///
/// Identical to plain token-at-a-time sampling from `decoder` with
/// `options.sampling` and `options.seed`, at any temperature. See the
/// module docs.
pub fn speculative_decode_with<D: Drafter + ?Sized>(
    decoder: &Decoder,
    prompt_tokens: &[usize],
    kv_caches: &mut [KvCache],
    drafter: &mut D,
    options: &SpeculativeOptions,
) -> SpeculativeDecodeResult {
    let mut sampler = Sampler::new(options.seed);
    let never = speculative_decode_drawn(
        decoder,
        prompt_tokens,
        options.start_pos,
        kv_caches,
        options.max_new_tokens,
        drafter,
        |row, window| {
            Ok::<_, std::convert::Infallible>(Drawn::Live(sampler.sample(
                row,
                &options.sampling,
                window,
            )))
        },
    );
    match never {
        Ok(result) => result,
        Err(e) => match e {},
    }
}

/// [`speculative_decode_with`] for a caller with a decode step of its
/// own: `draw` takes the target's row and the answer so far, and commits
/// one token or ends the answer. It is called once per token, in order,
/// never for a draft that was not accepted. So a grammar, a logit bias, a
/// stop rule and streamed output work as in a plain loop, and need no
/// second copy of this one.
///
/// A token that ends the answer is not in the result. After such an end
/// the caches hold every token that is; after one at `max_new_tokens`,
/// all but the last, as [`speculative_decode_with`] says.
pub fn speculative_decode_drawn<D: Drafter + ?Sized, E, F>(
    decoder: &Decoder,
    prompt_tokens: &[usize],
    start_pos: usize,
    kv_caches: &mut [KvCache],
    max_new_tokens: usize,
    drafter: &mut D,
    mut draw: F,
) -> Result<SpeculativeDecodeResult, E>
where
    F: FnMut(&[f32], PenaltyWindow<'_>) -> Result<Drawn, E>,
{
    assert!(!prompt_tokens.is_empty(), "prompt must not be empty");
    // A rejected draft rolls every cache back to the last accepted
    // position, which a recurrent layer's state cannot do
    // (`frink_core::recurrent_state`). On such a target the caches are
    // checkpointed before each verify batch, and a partial accept
    // restores them and replays the committed tokens, as llama.cpp's
    // server does (`frink_core::cache::KvCheckpoint`).
    let recurrent = decoder.config.has_recurrent_layers();
    for cache in kv_caches.iter() {
        assert_eq!(
            cache.positions(),
            start_pos,
            "start_pos must be the caches' current length: they hold exactly the \
             context preceding the prompt"
        );
    }

    let mut result = SpeculativeDecodeResult::default();
    if max_new_tokens == 0 {
        return Ok(result);
    }

    // The prompt, then the answer: one sequence, split where a reader
    // wants the two.
    let mut history: Vec<usize> = prompt_tokens.to_vec();
    let mut draw = |row: &[f32], history: &mut Vec<usize>| {
        let (prompt, generated) = history.split_at(prompt_tokens.len());
        let drawn = draw(row, PenaltyWindow::new(prompt, generated))?;
        if let Drawn::Live(token) = drawn {
            history.push(token);
        }
        Ok(drawn)
    };

    // A drafter that reads the target's intermediate layers gets them
    // from the same forward that verifies; the pairing was checked
    // when the drafter was built (`Decoder::check_layer_taps`).
    let taps = drafter.target_layers().to_vec();
    let forward = |batch: &[usize], start: usize, caches: &mut [KvCache]| {
        if taps.is_empty() {
            let (logits, hidden) = decoder.forward_batch_with_hidden(batch, start, caches);
            (logits, hidden, Vec::new())
        } else {
            let t = decoder
                .forward_batch_with_taps(batch, start, caches, &taps)
                .expect(
                    "the drafter's target layers are checked when it is paired with the target",
                );
            (t.logits, t.hidden, t.features)
        }
    };

    // Prefill: one batched call over the whole prompt.
    let (prefill_logits, prefill_hidden, prefill_features) =
        forward(prompt_tokens, start_pos, kv_caches);
    if !taps.is_empty() {
        drafter.observe_target(start_pos, prompt_tokens, &prefill_features);
    }
    result.forward_calls += 1;
    let last = prefill_logits
        .last()
        .expect("prompt_tokens is non-empty, so forward_batch returns at least one logits vector");
    let mut target_hidden = prefill_hidden.last().cloned().unwrap_or_default();

    // `pending` is committed but its KV is not in the cache yet: it is
    // fed as the anchor of the next batch, which is what lets one
    // forward call both commit it and verify a block after it.
    let mut pending = match draw(last, &mut history)? {
        Drawn::Live(token) => Some(token),
        Drawn::Ended(_) => None,
    };
    let mut pos = start_pos + prompt_tokens.len();

    while let Some(anchor) = pending {
        let generated = history.len() - prompt_tokens.len();
        if generated == max_new_tokens {
            break;
        }
        // One short of the remaining budget on purpose: the last token
        // of the run is always the draw after a block, never an accepted
        // draft. That keeps the cache in exactly one state on return
        // (see the doc comment) instead of one state when the budget
        // runs out on an anchor and another when it runs out mid-block
        // -- and it costs nothing, because the drafted position it gives
        // up is one whose KV would have had to be discarded anyway.
        //
        // And no longer than the caches can roll back. The block is the
        // anchor plus the draft, and a rejection undoes at most the
        // draft. A layer that evicts behind its sliding window keeps
        // only `KvWindow::max_rollback` positions of headroom for that
        // (#61), so a longer draft could be drained before it is
        // rejected and leave the next query reading across a hole.
        // Shortening the draft costs speed, never the answer.
        //
        // A recurrent target's checkpoint holds the state, so only the
        // window bounds its block.
        let rollback = kv_caches
            .iter()
            .map(|c| {
                if recurrent {
                    c.rollback_limit_with_checkpoint()
                } else {
                    c.rollback_limit()
                }
            })
            .min()
            .unwrap_or(usize::MAX);
        let draft_budget = (max_new_tokens - generated - 1).min(rollback);

        // The drafter is asked to continue a history that *includes*
        // the anchor, because the first drafted token lands at pos + 1.
        let mut draft = drafter.propose(&history, &target_hidden, draft_budget);
        draft.truncate(draft_budget);

        let mut batch = Vec::with_capacity(1 + draft.len());
        batch.push(anchor);
        batch.extend_from_slice(&draft);

        let checkpoints: Vec<KvCheckpoint> = if recurrent && !draft.is_empty() {
            kv_caches.iter().map(KvCache::checkpoint).collect()
        } else {
            Vec::new()
        };
        let (batch_logits, batch_hidden, batch_features) = forward(&batch, pos, kv_caches);
        result.forward_calls += 1;
        result.verification_steps += 1;

        // batch_logits[i] is the target's row for the position right
        // after batch[i], the one draft token i is judged against.
        let Accepted { agreed, kept, next } =
            accept_draft(&draft, |i| draw(&batch_logits[i], &mut history))?;
        for i in 0..draft.len().min(agreed + 1) {
            result.record_position(i, i < agreed);
        }
        if !draft.is_empty() {
            drafter.accepted(agreed);
        }

        // Every position past `kept` was computed from a token that
        // is not going to be committed, so its KV is wrong. Lengths are
        // absolute, which is what makes a warm cache work: `pos` is
        // already offset by start_pos.
        let committed_len = pos + 1 + kept;
        if kept < draft.len() {
            if recurrent {
                // The state has run past the rejection and holds no
                // "one token ago": back to before the block, then the
                // committed tokens again. Their logits, hidden states
                // and features are the verify batch's, computed from
                // the same prefix, so the replay is only for the caches.
                decoder.restore_kv(kv_caches, &checkpoints);
                decoder.forward_batch_last(&batch[..=kept], pos, kv_caches);
                result.forward_calls += 1;
            } else {
                decoder.truncate_kv(kv_caches, committed_len);
            }
        }
        // POSITIONS: `committed_len` is absolute, offset by start_pos.
        debug_assert!(kv_caches.iter().all(|c| c.positions() == committed_len));

        target_hidden = batch_hidden[kept].clone();
        if !taps.is_empty() {
            // The anchor and the accepted drafts are committed; the
            // rejected rows' features are of tokens that never were.
            drafter.observe_target(pos, &batch[..=kept], &batch_features[..=kept]);
        }
        pending = next;
        pos = committed_len;
    }

    result.generated_tokens = history.split_off(prompt_tokens.len());
    result.tokens_generated = result.generated_tokens.len();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::glm_5_2;
    use crate::ModelConfig;
    use std::cell::RefCell;

    fn tiny_test_config() -> ModelConfig {
        let mut cfg = glm_5_2();
        cfg.hidden_dim = 16;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 4;
        cfg.moe.hidden_dim = 16;
        cfg.moe.n_experts = 6;
        cfg.moe.n_experts_active = 2;
        cfg.moe.n_shared_experts = 1;
        cfg.moe.expert_ffn_dim = 8;
        cfg
    }

    fn caches(decoder: &Decoder) -> Vec<KvCache> {
        decoder.config.new_kv_caches()
    }

    fn argmax(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// A drafter that always proposes the same block, with a
    /// configurable draft distribution, and records the history it was
    /// asked about.
    struct FixedDrafter {
        block: Vec<usize>,
        seen_history: RefCell<Vec<Vec<usize>>>,
        seen_hidden_len: RefCell<Vec<usize>>,
    }

    impl FixedDrafter {
        fn new(block: Vec<usize>) -> Self {
            FixedDrafter {
                block,
                seen_history: RefCell::new(Vec::new()),
                seen_hidden_len: RefCell::new(Vec::new()),
            }
        }
    }

    impl Drafter for FixedDrafter {
        fn propose(
            &mut self,
            history: &[usize],
            target_hidden: &[f32],
            max_len: usize,
        ) -> Vec<usize> {
            self.seen_history.borrow_mut().push(history.to_vec());
            self.seen_hidden_len.borrow_mut().push(target_hidden.len());
            let mut block = self.block.clone();
            block.truncate(max_len);
            block
        }
    }

    // ---- PromptLookupSpeculator tests ----

    #[test]
    fn proposes_the_continuation_after_a_real_repeat() {
        let mut spec = PromptLookupSpeculator::new(2, 4);
        // "...1 2 3 4 5 9 9 9 1 2" -> earlier "1 2" occurs at the very
        // start (indices 0-1); the 4 tokens that followed it are
        // "3 4 5 9" (capped at max_draft_len=4).
        let history = vec![1, 2, 3, 4, 5, 9, 9, 9, 1, 2];
        assert_eq!(spec.propose_tokens(&history), vec![3, 4, 5, 9]);
        assert_eq!(spec.propose(&history, &[], 8), (vec![3, 4, 5, 9]));
    }

    #[test]
    fn respects_max_draft_len() {
        let spec = PromptLookupSpeculator::new(2, 2);
        let history = vec![1, 2, 3, 4, 5, 6, 7, 1, 2];
        assert_eq!(spec.propose_tokens(&history), vec![3, 4]);
    }

    #[test]
    fn returns_empty_when_no_earlier_match_exists() {
        let spec = PromptLookupSpeculator::new(2, 4);
        let history = vec![1, 2, 3, 4, 5];
        assert_eq!(spec.propose_tokens(&history), Vec::<usize>::new());
    }

    #[test]
    fn returns_empty_when_history_too_short() {
        let spec = PromptLookupSpeculator::new(3, 4);
        let history = vec![1, 2, 3];
        assert_eq!(spec.propose_tokens(&history), Vec::<usize>::new());
    }

    #[test]
    fn finds_the_most_recent_match_when_several_exist() {
        let spec = PromptLookupSpeculator::new(1, 3);
        // needle = [9]. Earlier occurrences at index 0 (-> [8,7,6]) and
        // index 4 (-> [5,4,9]); most recent (index 4) should win.
        let history = vec![9, 8, 7, 6, 9, 5, 4, 9];
        assert_eq!(spec.propose_tokens(&history), vec![5, 4, 9]);
    }

    #[test]
    fn the_trait_caps_a_block_at_the_callers_budget() {
        let mut spec = PromptLookupSpeculator::new(2, 4);
        let history = vec![1, 2, 3, 4, 5, 9, 9, 9, 1, 2];
        let block = spec.propose(&history, &[], 2);
        assert_eq!(block, &[3, 4]);
    }

    // ---- the agreement rule ----

    /// Sabotage: go on past the draw that ended the answer; red.
    #[test]
    fn a_block_is_kept_up_to_the_first_draw_that_is_not_the_draft() {
        use Drawn::{Ended, Live};
        for (draws, agreed, kept, next) in [
            (&[Live(4), Live(5), Live(6)][..], 2, 2, Some(6)),
            (&[Live(4), Live(9)], 1, 1, Some(9)),
            (&[Live(9)], 0, 0, Some(9)),
            // The answer ends: on a draft, beside one, or with no token.
            (&[Live(4), Ended(Some(5))], 2, 1, None),
            (&[Ended(Some(9))], 0, 0, None),
            (&[Live(4), Ended(None)], 1, 1, None),
            (&[Live(4), Live(5), Ended(None)], 2, 2, None),
        ] {
            let mut left = draws.iter();
            let got = accept_draft(&[4, 5], |_| left.next().copied().ok_or("drew too often"));
            assert_eq!(got, Ok(Accepted { agreed, kept, next }), "{draws:?}");
            assert_eq!(left.next(), None, "{draws:?}");
        }
    }

    // ---- speculative_decode correctness tests ----

    #[test]
    fn speculative_decode_matches_greedy_token_for_token() {
        // Quality-neutrality at temperature 0: token-for-token identity
        // against a plain sequential forward_token loop on a
        // separately constructed but identically-seeded decoder.
        let cfg = tiny_test_config();
        let vocab = 8;
        let prompt = vec![1usize, 2, 3, 4, 1, 2];
        let max_new = 6;

        let decoder_a = Decoder::new_random_small(cfg.clone(), 2, vocab);
        let mut caches_a = caches(&decoder_a);
        let mut speculator = PromptLookupSpeculator::new(2, 3);
        let result =
            speculative_decode(&decoder_a, &prompt, max_new, &mut caches_a, &mut speculator);

        let decoder_b = Decoder::new_random_small(cfg, 2, vocab);
        let mut caches_b = caches(&decoder_b);
        let mut pending = decoder_b
            .forward_batch(&prompt, 0, &mut caches_b)
            .pop()
            .unwrap();
        let mut greedy = Vec::with_capacity(max_new);
        for pos in (prompt.len()..).take(max_new) {
            let tok = argmax(&pending);
            greedy.push(tok);
            pending = decoder_b.forward_token(tok, pos, &mut caches_b);
        }

        assert_eq!(
            result.generated_tokens, greedy,
            "speculative decode must produce exactly the same tokens as plain greedy decode"
        );
    }

    /// Speculation and plain token-at-a-time decoding must agree about
    /// WHICH tokens the penalties look back over, including the prompt.
    ///
    /// This is issue #55's other half. `SpeculativeOptions` used to
    /// carry a `penalty_history_start` knob whose only job was to let a
    /// caller line the two paths up by hand, which meant nothing failed
    /// when they drifted -- and `--model-draft` shipped setting it to
    /// `prompt.len()` because the plain loop penalised the generated
    /// tokens alone. Both now go through `PenaltyWindow`, and this test
    /// is what notices if one of them stops.
    ///
    /// Greedy on purpose: the assertion is token-for-token equality, so
    /// a one-token disagreement in the window is a hard failure rather
    /// than a shift in a sampled distribution. The prompt repeats
    /// tokens 1 and 2, so the penalty has something to bite on from the
    /// very first generated position.
    #[test]
    fn speculation_and_plain_decoding_penalise_the_same_window() {
        let cfg = tiny_test_config();
        let vocab = 6;
        let prompt = vec![0usize, 1, 2, 3, 1];
        let max_new = 6;
        let params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 3.0,
            penalty_last_n: 8,
            ..SamplingParams::default()
        };

        let decoder = Decoder::new_random_small(cfg, 2, vocab);

        // Plain token-at-a-time decoding, penalising over the same
        // window `Sampler::sample` would use on any decode loop.
        let mut kv = caches(&decoder);
        let mut pos = 0usize;
        let mut logits = Vec::new();
        for &tok in &prompt {
            logits = decoder.forward_token(tok, pos, &mut kv);
            pos += 1;
        }
        let mut sampler = Sampler::new(7);
        let mut plain: Vec<usize> = Vec::new();
        for _ in 0..max_new {
            let next = sampler.sample(&logits, &params, PenaltyWindow::new(&prompt, &plain));
            plain.push(next);
            logits = decoder.forward_token(next, pos, &mut kv);
            pos += 1;
        }

        let mut speculator = PromptLookupSpeculator::new(2, 3);
        let mut spec_kv = caches(&decoder);
        let out = speculative_decode_with(
            &decoder,
            &prompt,
            &mut spec_kv,
            &mut speculator,
            &SpeculativeOptions {
                max_new_tokens: max_new,
                sampling: params.clone(),
                seed: 7,
                ..SpeculativeOptions::default()
            },
        );
        assert_eq!(
            out.generated_tokens, plain,
            "speculation changed the text at --repeat-penalty {}",
            params.repetition_penalty
        );

        // And the penalty is doing something here, or the equality
        // above is satisfied by a window nobody reads.
        let mut off = params.clone();
        off.repetition_penalty = 1.0;
        let mut kv = caches(&decoder);
        let mut pos = 0usize;
        let mut logits = Vec::new();
        for &tok in &prompt {
            logits = decoder.forward_token(tok, pos, &mut kv);
            pos += 1;
        }
        let mut sampler = Sampler::new(7);
        let mut unpenalised: Vec<usize> = Vec::new();
        for _ in 0..max_new {
            let next = sampler.sample(&logits, &off, PenaltyWindow::new(&prompt, &unpenalised));
            unpenalised.push(next);
            logits = decoder.forward_token(next, pos, &mut kv);
            pos += 1;
        }
        assert_ne!(
            unpenalised, plain,
            "the penalty must change this generation, or the agreement above proves nothing"
        );
    }

    /// Above temperature 0 too, a seed gives the answer it gives without
    /// a draft, token for token, whatever the drafter proposes.
    ///
    /// Sabotage: commit the draft instead of the draw; red.
    #[test]
    fn a_seeded_answer_is_the_one_without_a_draft() {
        let vocab = 6;
        let prompt = vec![1usize, 2, 3, 1, 2];
        let max_new = 8;
        let sampling = SamplingParams {
            temperature: 1.0,
            ..SamplingParams::default()
        };
        let decoder = Decoder::new_random_small(tiny_test_config(), 1, vocab);
        let (mut agreed, mut refused) = (0, 0);
        for seed in 0..60 {
            let mut sampler = Sampler::new(seed);
            let mut kv = caches(&decoder);
            let mut logits = decoder.forward_batch(&prompt, 0, &mut kv).pop().unwrap();
            let mut plain = Vec::new();
            for pos in (prompt.len()..).take(max_new) {
                let t = sampler.sample(&logits, &sampling, PenaltyWindow::new(&prompt, &plain));
                plain.push(t);
                logits = decoder.forward_token(t, pos, &mut kv);
            }
            let out = speculative_decode_with(
                &decoder,
                &prompt,
                &mut caches(&decoder),
                &mut FixedDrafter::new(vec![2, 3, 1]),
                &SpeculativeOptions {
                    max_new_tokens: max_new,
                    sampling: sampling.clone(),
                    seed,
                    ..SpeculativeOptions::default()
                },
            );
            assert_eq!(out.generated_tokens, plain, "seed {seed}");
            agreed += out.accepted_tokens;
            refused += out.drafted_tokens - out.accepted_tokens;
        }
        assert!(
            agreed > 20 && refused > 20,
            "{agreed} agreed, {refused} refused"
        );
    }

    #[test]
    fn speculative_decode_saves_real_calls_when_drafts_hit() {
        let cfg = tiny_test_config();
        let vocab = 8;
        let prompt = vec![1usize, 2, 3, 1, 2];
        let max_new = 8;

        let decoder = Decoder::new_random_small(cfg, 2, vocab);
        let mut kv = caches(&decoder);
        let mut speculator = PromptLookupSpeculator::new(2, 4);
        let result = speculative_decode(&decoder, &prompt, max_new, &mut kv, &mut speculator);

        assert_eq!(result.tokens_generated, max_new);
        // Plain sequential decode needs exactly `max_new` calls here:
        // one prefill plus one per token except the last, whose KV is
        // never needed. Speculation must never need more.
        assert!(
            result.forward_calls <= max_new,
            "speculative decode must never need MORE forward_batch calls than plain \
             sequential decode would (calls={}, tokens={})",
            result.forward_calls,
            max_new
        );
    }

    #[test]
    fn speculative_decode_with_no_repeats_falls_back_to_one_token_per_call() {
        // A prompt with no internal repeats at all must still work
        // correctly, just without any speedup.
        let cfg = tiny_test_config();
        let vocab = 8;
        let prompt = vec![1usize, 2, 3];
        let max_new = 5;

        let decoder = Decoder::new_random_small(cfg, 2, vocab);
        let mut kv = caches(&decoder);
        let mut speculator = PromptLookupSpeculator::new(10, 4); // ngram far longer than any possible history
        let result = speculative_decode(&decoder, &prompt, max_new, &mut kv, &mut speculator);

        assert_eq!(result.tokens_generated, max_new);
        assert_eq!(
            result.forward_calls,
            1 + max_new - 1,
            "prefill (1 call) + one call per token, minus the last token, whose KV is \
             never needed because generation stopped"
        );
        assert_eq!(result.drafted_tokens, 0);
        assert_eq!(result.accept_rate(), None);
    }

    // ---- drafter trait plumbing ----

    #[test]
    fn the_drafter_is_asked_to_continue_the_anchor_token() {
        // The block the drafter proposes lands *after* the pending
        // token, so the history it sees must already contain it.
        // Drafting from a history that stopped one token short would
        // shift every proposal by one position and quietly halve the
        // accept rate without breaking any output-correctness test.
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut kv = caches(&decoder);
        let prompt = vec![1usize, 2, 3];
        let mut drafter = FixedDrafter::new(vec![5, 6]);

        let result = speculative_decode(&decoder, &prompt, 4, &mut kv, &mut drafter);

        let seen = drafter.seen_history.borrow();
        assert!(!seen.is_empty(), "the drafter must actually be consulted");
        for (round, history) in seen.iter().enumerate() {
            assert_eq!(
                history.len(),
                prompt.len() + round + 1,
                "round {round}: history must grow by the committed tokens"
            );
            assert_eq!(
                history[..prompt.len()],
                prompt[..],
                "the prompt must stay at the front of the drafter's history"
            );
        }
        assert_eq!(seen[0][prompt.len()], result.generated_tokens[0]);
    }

    #[test]
    fn the_drafter_receives_the_targets_hidden_state() {
        // The conditioning tensor dFlash/EAGLE need. It is already
        // computed by verification; the trait exists so it stops being
        // discarded.
        let cfg = tiny_test_config();
        let hidden_dim = cfg.hidden_dim;
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut kv = caches(&decoder);
        let mut drafter = FixedDrafter::new(vec![5, 6]);

        speculative_decode(&decoder, &[1usize, 2, 3], 4, &mut kv, &mut drafter);

        let lens = drafter.seen_hidden_len.borrow();
        assert!(!lens.is_empty());
        for len in lens.iter() {
            assert_eq!(
                *len, hidden_dim,
                "every round must pass a full target hidden state, not an empty slice"
            );
        }
    }

    // ---- cache resume + rollback arithmetic ----

    #[test]
    fn resuming_a_warm_cache_gives_the_same_tokens_as_one_fresh_run() {
        // The serving shape: a prefix cache hands the decode loop a
        // cache that already holds part of the context.
        let cfg = tiny_test_config();
        let vocab = 8;
        let decoder = Decoder::new_random_small(cfg, 2, vocab);
        let mut speculator = PromptLookupSpeculator::new(2, 3);
        let full_prompt = vec![1usize, 2, 3, 4, 1, 2];
        let max_new = 6;

        let mut fresh = caches(&decoder);
        let cold = speculative_decode(&decoder, &full_prompt, max_new, &mut fresh, &mut speculator);

        // Warm: feed the first 4 prompt tokens through the decoder
        // first, then resume speculative decoding from position 4.
        let split = 4;
        let mut warm = caches(&decoder);
        decoder.forward_batch(&full_prompt[..split], 0, &mut warm);
        let resumed = speculative_decode_with(
            &decoder,
            &full_prompt[split..],
            &mut warm,
            &mut speculator,
            &SpeculativeOptions {
                max_new_tokens: max_new,
                start_pos: split,
                ..SpeculativeOptions::default()
            },
        );

        assert_eq!(
            resumed.generated_tokens, cold.generated_tokens,
            "resuming a warm cache must not change the output"
        );
    }

    #[test]
    fn rolls_back_to_absolute_positions_on_a_warm_cache() {
        // Rollback lengths are absolute cache lengths, not offsets from
        // the start of this call. With a warm cache the two differ by
        // start_pos, and a rollback that used the offset would truncate
        // into the caller's context. Forced rejections every round make
        // the rollback path run every round.
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        // Token 7 is a fixed guess; whether it is accepted is up to the
        // model, but the invariant below holds either way.
        let mut drafter = FixedDrafter::new(vec![7, 7, 7]);
        let context = vec![1usize, 2, 3, 4];
        let prompt = vec![5usize, 6];
        let max_new = 6;

        let mut kv = caches(&decoder);
        decoder.forward_batch(&context, 0, &mut kv);
        assert_eq!(kv[0].positions(), context.len());

        let result = speculative_decode_with(
            &decoder,
            &prompt,
            &mut kv,
            &mut drafter,
            &SpeculativeOptions {
                max_new_tokens: max_new,
                start_pos: context.len(),
                ..SpeculativeOptions::default()
            },
        );

        assert_eq!(result.tokens_generated, max_new);
        // Exact invariant: the cache holds the context, the prompt and
        // every generated token except the last (whose KV is not
        // computed until it is fed).
        let expected = context.len() + prompt.len() + result.tokens_generated - 1;
        for cache in kv.iter() {
            assert_eq!(
                cache.positions(),
                expected,
                "cache length must be absolute: context {} + prompt {} + generated {} - 1",
                context.len(),
                prompt.len(),
                result.tokens_generated
            );
        }
    }

    #[test]
    fn a_resumed_run_continues_a_previous_one() {
        // Two back-to-back calls on the same caches must equal one long
        // call: this is what "not a demo" means for the serving path.
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut speculator = PromptLookupSpeculator::new(2, 3);
        let prompt = vec![1usize, 2, 3, 4, 1, 2];

        let mut one = caches(&decoder);
        let long = speculative_decode(&decoder, &prompt, 8, &mut one, &mut speculator);

        let mut kv = caches(&decoder);
        let first = speculative_decode(&decoder, &prompt, 4, &mut kv, &mut speculator);
        // The last generated token's KV is not in the cache yet, so it
        // is the first token of the continuation's "prompt".
        let resume_prompt = vec![*first.generated_tokens.last().unwrap()];
        let start = prompt.len() + first.tokens_generated - 1;
        let second = speculative_decode_with(
            &decoder,
            &resume_prompt,
            &mut kv,
            &mut speculator,
            &SpeculativeOptions {
                max_new_tokens: 5,
                start_pos: start,
                ..SpeculativeOptions::default()
            },
        );

        let mut stitched = first.generated_tokens.clone();
        stitched.pop(); // re-fed as the continuation's prompt
        stitched.extend_from_slice(&second.generated_tokens);
        assert_eq!(
            &stitched[..8],
            &long.generated_tokens[..],
            "a decode split across two calls must equal the same decode in one"
        );
    }

    #[test]
    #[should_panic(expected = "start_pos must be the caches' current length")]
    fn a_mismatched_start_pos_is_refused_rather_than_silently_wrong() {
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut kv = caches(&decoder);
        decoder.forward_batch(&[1usize, 2, 3], 0, &mut kv);
        let mut speculator = PromptLookupSpeculator::new(2, 2);
        speculative_decode(&decoder, &[4usize, 5], 2, &mut kv, &mut speculator);
    }

    // ---- acceptance metrics ----

    #[test]
    fn per_position_accept_rates_expose_suffix_decay() {
        // A drafter whose first guess is always right and whose later
        // guesses are always wrong has the same mean accept rate as one
        // that is uniformly mediocre. Only the per-position curve tells
        // them apart, which is the whole reason it exists.
        let mut result = SpeculativeDecodeResult::default();
        for _ in 0..100 {
            result.record_position(0, true);
            result.record_position(1, false);
        }
        result.verification_steps = 100;
        result.tokens_generated = 200;

        assert_eq!(result.accept_rate(), Some(0.5));
        assert_eq!(result.accept_rate_per_position(), vec![1.0, 0.0]);
        assert_eq!(result.acceptance_length(), Some(2.0));
    }

    #[test]
    fn positions_after_a_rejection_are_not_counted_as_drafted() {
        // A round that rejects at position 0 never evaluates positions
        // 1..k. Counting them would report an accept rate that falls
        // with the block size rather than with the drafter's accuracy.
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut kv = caches(&decoder);
        // Token 7 against a random model: whatever happens, every
        // counted position must have been reachable.
        let mut drafter = FixedDrafter::new(vec![7, 7, 7, 7]);
        let result = speculative_decode(&decoder, &[1usize, 2, 3], 6, &mut kv, &mut drafter);

        let evaluated = &result.evaluated_at_position;
        let accepted = &result.accepted_at_position;
        assert!(
            result.drafted_tokens > result.accepted_tokens,
            "the scenario is pointless unless something was actually rejected \
             (drafted {}, accepted {})",
            result.drafted_tokens,
            result.accepted_tokens
        );
        // The sharp invariant: position i+1 is only reached when
        // position i was accepted, so it can never have been evaluated
        // more often. Merely checking that the counts are
        // non-increasing is not enough -- crediting every position of
        // every proposed block, rejected or not, keeps them
        // non-increasing (it makes them equal) while reporting an
        // accept rate that decays with the block size rather than with
        // the drafter.
        for (i, &seen) in evaluated.iter().enumerate().skip(1) {
            assert!(
                seen <= accepted[i - 1],
                "position {i} was evaluated {seen} times but position {} was only \
                 accepted {} times: evaluated={evaluated:?} accepted={accepted:?}",
                i - 1,
                accepted[i - 1]
            );
        }
        assert_eq!(
            result.drafted_tokens,
            evaluated.iter().sum::<usize>(),
            "drafted_tokens must be the per-position counts' total"
        );
        assert_eq!(
            result.accepted_tokens,
            result.accepted_at_position.iter().sum::<usize>()
        );
        assert!(result.accepted_tokens <= result.drafted_tokens);
    }

    #[test]
    fn acceptance_length_is_reported_per_verification_step_not_per_call() {
        // The published metric divides by verification steps; charging
        // the one-off prefill against it understates short runs.
        let cfg = tiny_test_config();
        let decoder = Decoder::new_random_small(cfg, 2, 8);
        let mut kv = caches(&decoder);
        let mut speculator = PromptLookupSpeculator::new(2, 3);
        let result =
            speculative_decode(&decoder, &[1usize, 2, 3, 1, 2], 6, &mut kv, &mut speculator);

        assert_eq!(result.verification_steps, result.forward_calls - 1);
        let length = result.acceptance_length().unwrap();
        assert!(length >= 1.0, "every verification step commits >= 1 token");
        assert!(
            length > result.tokens_per_call(),
            "acceptance length must not be diluted by the prefill call"
        );
    }

    #[test]
    fn an_empty_run_reports_no_acceptance_length_rather_than_zero() {
        let result = SpeculativeDecodeResult::default();
        assert_eq!(result.acceptance_length(), None);
        assert_eq!(result.accept_rate(), None);
        assert_eq!(result.tokens_per_call(), 0.0);
    }

    /// A caller's own draw sees every token of the answer once, in order,
    /// and can end it on a token, which is then not part of it, or on
    /// none. The caches hold what was committed.
    #[test]
    fn the_callers_draw_commits_every_token_and_can_end_the_answer() {
        let prompt = [1usize, 2, 3, 4, 1, 2];
        let decoder = Decoder::new_random_small(tiny_test_config(), 2, 8);
        let full = speculative_decode(
            &decoder,
            &prompt,
            6,
            &mut caches(&decoder),
            &mut PromptLookupSpeculator::new(2, 3),
        )
        .generated_tokens;
        for at in 0..full.len() {
            for with_token in [true, false] {
                let mut kv = caches(&decoder);
                // Right every time, so the end falls inside a block too.
                let mut drafter = Right(prompt.iter().chain(&full).copied().collect());
                let mut seen = Vec::new();
                let out = speculative_decode_drawn(
                    &decoder,
                    &prompt,
                    0,
                    &mut kv,
                    6,
                    &mut drafter,
                    |row, window| {
                        let t = Sampler::new(0).sample(row, &SamplingParams::default(), window);
                        if seen.len() == at {
                            return Ok::<_, ()>(Drawn::Ended(with_token.then_some(t)));
                        }
                        seen.push(t);
                        Ok(Drawn::Live(t))
                    },
                )
                .unwrap();
                assert_eq!(seen, full[..at]);
                assert_eq!(out.generated_tokens, seen);
                for cache in &kv {
                    assert_eq!(cache.positions(), prompt.len() + at, "ended at {at}");
                }
            }
        }
    }

    /// Drafts the rest of a known sequence, three tokens at a time.
    struct Right(Vec<usize>);

    impl Drafter for Right {
        fn propose(&mut self, history: &[usize], _hidden: &[f32], max: usize) -> Vec<usize> {
            let rest = self.0.iter().skip(history.len());
            rest.take(max.min(3)).copied().collect()
        }
    }
}
