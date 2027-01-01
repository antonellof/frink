//! A second, smaller GGUF used as the drafter for speculative decoding.
//!
//! [`crate::speculative`] already had the half that is hard to get
//! right: the verification, which leaves the answer the target's own at
//! every temperature. What it did not have was
//! a drafter worth running. The only implementation in the tree is
//! [`crate::speculative::PromptLookupSpeculator`], an n-gram match over
//! the history with no model at all. It is free, and it helps on
//! repetitive text, and it cannot carry a coding workload.
//!
//! # Why this is the item that moves the ceiling
//!
//! Decode reads every weight in the model to emit one token, so
//!
//! ```text
//! tokens/sec <= memory bandwidth / model bytes
//! ```
//!
//! is arithmetic, not engineering. A 17 GB checkpoint on a 960 GB/s
//! card cannot pass about 56 tok/s however good the kernels are. Better
//! kernels move an engine toward that number; they cannot move it past.
//!
//! A draft model changes what is read per token instead of how fast it
//! is read. A 2 GB drafter proposes `k` tokens, the target checks all
//! `k` in ONE pass over its 17 GB, good guesses are kept and bad ones
//! discarded, and the text is exactly what the target would have
//! written alone.
//!
//! # The two things this has to get right
//!
//! **The draft KV must roll back.** While proposing, the drafter
//! advances its own cache over tokens the target has not accepted and
//! may never accept. If those rows are left in place, the drafter's
//! context silently diverges from the target's. Nothing errors: the
//! accept rate just decays, which reads as "this drafter is bad" rather
//! than "this drafter is desynchronised". [`DraftModelSpeculator`]
//! therefore truncates to `synced` at the top of every `propose`, and
//! `synced` only ever counts tokens the caller's history actually
//! contains.
//!
//! This is the repo's dominant bug shape in its usual dress: two
//! structures that must agree about one thing, here the target's
//! history and the drafter's cache, with nothing enforcing it. What
//! enforces it is that `synced` is derived from the history passed in
//! on every call rather than remembered independently, so the drafter
//! cannot hold an opinion about the history that the history disagrees
//! with.
//!
//! **The vocabularies must match.** See [`VocabMismatch`].

use crate::sampling::usable_row::UnusableRow;
use std::sync::Arc;

use crate::config::ModelConfig;
use crate::decoder::Decoder;
use crate::sampler_chain::Candidates;
use crate::speculative::Drafter;
use frink_core::cache::KvCache;

/// The draft and target checkpoints do not agree about token ids.
///
/// A draft is accepted when its id equals the target's own draw. If the
/// two checkpoints number their vocabularies differently, the same id is
/// another token: the drafter reads a context it does not know, and
/// nearly every draft is a forward paid for nothing, with no error.
///
/// So it is refused at construction, which per this repo's rule is
/// coverage rather than a defect: a partly-implemented thing must stop
/// and say what is missing instead of computing something else.
///
/// Vocabulary size is checked first because it is cheap and catches
/// most real mismatches (a 32000-token Llama drafter against a
/// 152064-token Qwen target). Equal sizes do not imply equal
/// vocabularies, though, so the caller that has both tokenizers should
/// also compare them; `vocab_size` is what a `Decoder` alone can see.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VocabMismatch {
    #[error(
        "draft and target checkpoints disagree about vocabulary size ({draft} vs {target}), so a \
         draft token id does not name the same token in both, and the drafter would be reading \
         and proposing other tokens than the target. Use a draft model from the same family and \
         tokenizer as the target"
    )]
    Size { draft: usize, target: usize },
}

/// A draft checkpoint, loaded once and shared by every drafter that
/// runs it: a server holds one and gives each request a
/// [`DraftModelSpeculator`] with KV of its own.
///
/// Built only by [`Self::new`] or [`load`], both of which turn the
/// decoder's KV-window policy off, so no drafter can be handed a
/// windowed cache it would have to roll back past (see
/// [`DraftModelSpeculator::new`]).
#[derive(Clone)]
pub struct DraftWeights(Arc<Decoder>);

impl DraftWeights {
    pub fn new(mut decoder: Decoder) -> Self {
        decoder.kv_window = crate::decoder::KvWindowPolicy::off();
        DraftWeights(Arc::new(decoder))
    }

    pub fn config(&self) -> &ModelConfig {
        &self.0.config
    }
}

/// Opens `path` as a drafter for `target`, refusing a recurrent draft:
/// the draft's own cache is rolled back after every verification block,
/// and llama.cpp gives a draft context no recurrent checkpoints either
/// (`n_rs_seq = 0`, `common/speculative.cpp:2726` at the pin). A
/// recurrent TARGET is served: its caches are checkpointed around each
/// verify batch (`frink_core::cache::KvCheckpoint`). The draft's KV
/// takes the target's dtype, one `--ctk` for the run. `frink run -md`
/// and `frink-server -md` both load through here.
pub fn load(path: &str, target: &ModelConfig) -> anyhow::Result<DraftWeights> {
    let mut config = ModelConfig::from_gguf(&frink_gguf::ShardedGguf::open(path)?)?;
    config.kv_types = target.kv_types;
    config.flash_attn = target.flash_attn;
    if config.has_recurrent_layers() {
        anyhow::bail!(
            "--model-draft cannot be a model with recurrent (Mamba) layers: the draft cache is \
             rolled back after every verification block"
        );
    }
    Ok(DraftWeights::new(Decoder::from_gguf(path, config)?))
}

/// A [`Drafter`] backed by a second [`Decoder`].
///
/// Owns its own KV caches, entirely separate from the target's. The two
/// models run over the same token sequence but have different layer
/// counts, head counts and head dimensions, so nothing about the two
/// caches is shared.
pub struct DraftModelSpeculator {
    decoder: Arc<Decoder>,
    kv_caches: Vec<KvCache>,
    /// How many tokens of the caller's history this drafter's KV holds.
    ///
    /// Never an independent record of "what I have seen": it is
    /// recomputed against the history handed to `propose`, so a
    /// rejected block cannot leave it overstating what is committed.
    synced: usize,
    /// Positions whose draft probability fell below this stop the
    /// block. A drafter that is guessing is worse than no drafter: the
    /// target pays for the position either way, and a rejection also
    /// throws away every position after it.
    min_prob: f32,
    max_draft: usize,
}

impl DraftModelSpeculator {
    /// True when this drafter's KV really lives in the host caches it
    /// owns.
    ///
    /// A backend that keeps KV on the device leaves these at zero, and
    /// a drafter cannot roll back rows it cannot see. Callers check
    /// this after one warm-up rather than discovering it as a wrong
    /// accept rate.
    pub fn keeps_host_kv(&self) -> bool {
        // ROWS: the question is whether K/V actually landed in the
        // host buffer, which a device-resident backend leaves empty.
        self.kv_caches.first().is_some_and(|c| c.rows() > 0)
    }

    /// How many tokens of history this drafter's KV currently holds.
    /// Exposed so a caller can assert the drafter kept up.
    pub fn synced_len(&self) -> usize {
        self.synced
    }

    /// Fails when the two checkpoints cannot be compared token for
    /// token. See [`VocabMismatch`].
    /// `decoder` is taken by value and has its KV-window policy turned
    /// OFF (#61). [`Self::sync`] rolls the draft cache back to an
    /// arbitrary committed length -- potentially the whole history,
    /// after a long run of rejections -- and a windowed cache cannot
    /// represent a rollback past the rows it kept. The drafter is a
    /// small model whose KV is a small fraction of the target's, so
    /// this gives up almost none of the saving.
    pub fn new(
        decoder: Decoder,
        target_config: &ModelConfig,
        max_draft: usize,
        min_prob: f32,
    ) -> Result<Self, VocabMismatch> {
        Self::from_weights(
            &DraftWeights::new(decoder),
            target_config,
            max_draft,
            min_prob,
        )
    }

    /// As [`Self::new`], over weights loaded once and shared: this
    /// drafter's KV is its own, the weights are not copied.
    pub fn from_weights(
        weights: &DraftWeights,
        target_config: &ModelConfig,
        max_draft: usize,
        min_prob: f32,
    ) -> Result<Self, VocabMismatch> {
        let decoder = Arc::clone(&weights.0);
        let draft_vocab = decoder.config.vocab_size;
        let target_vocab = target_config.vocab_size;
        if draft_vocab != target_vocab {
            return Err(VocabMismatch::Size {
                draft: draft_vocab,
                target: target_vocab,
            });
        }
        let kv_caches = decoder.config.new_kv_caches();
        Ok(DraftModelSpeculator {
            decoder,
            kv_caches,
            synced: 0,
            min_prob,
            max_draft,
        })
    }

    /// Drops every cached row past `len`, on every layer.
    fn truncate_to(&mut self, len: usize) {
        for cache in &mut self.kv_caches {
            cache.truncate(len);
        }
    }

    /// Brings the draft cache up to `history` and returns the logits
    /// that follow its last token.
    ///
    /// Feeds only the tokens the cache does not already hold, which is
    /// what makes drafting cheap across a long conversation: the first
    /// call pays for the prompt and every later call pays for the
    /// handful of tokens the target committed since.
    ///
    /// The cache is rolled back to at most `history.len() - 1` rather
    /// than `history.len()`, and that off-by-one is load-bearing. The
    /// logits a block is drafted from are the ones that follow the last
    /// committed token, and they exist only as the return value of the
    /// forward pass that consumed it. Truncating to the full history
    /// would leave nothing to feed, so there would be no logits to
    /// draft from and every call after a rollback would propose
    /// nothing: speculation would quietly stop happening while
    /// remaining perfectly correct, which is the kind of failure that
    /// shows up as a benchmark result months later.
    ///
    /// The cost is re-feeding exactly one token per call. That is one
    /// step of the small model, against a block of them saved.
    fn sync(&mut self, history: &[usize]) -> Vec<f32> {
        debug_assert!(
            !history.is_empty(),
            "callers return early on an empty history"
        );
        // Everything past what the caller's history contains was
        // drafted and not accepted. It is not context, it is a guess
        // the target threw away.
        // Derived from the CACHE, not only from `self.synced`. The
        // cache is the authority on how many rows exist, and a backend
        // that keeps its KV somewhere other than this host `KvCache`
        // leaves it at zero however many tokens were fed. Trusting the
        // counter there truncated to 7 rows of a cache holding 0 and
        // panicked on a real Metal run. That is the same lesson as the
        // batched prefill: read the cursor, do not keep a copy of it.
        // ROWS, for the same reason: this bounds what can be kept by
        // what is really there, not by what the counter believes.
        let held = self.kv_caches.first().map_or(0, |c| c.rows());
        let keep = self.synced.min(history.len() - 1).min(held);
        self.truncate_to(keep);
        self.synced = keep;

        let mut logits = Vec::new();
        while self.synced < history.len() {
            let pos = self.synced;
            logits = self
                .decoder
                .forward_token(history[pos], pos, &mut self.kv_caches);
            self.synced += 1;
        }
        logits
    }
}

/// Candidates the confidence of a draft is taken over: llama.cpp's draft
/// sampler is top-k alone, at 10 (`common/speculative.cpp`).
const DRAFT_TOP_K: usize = 10;

impl Drafter for DraftModelSpeculator {
    /// The draft's likeliest tokens, as llama.cpp drafts: whatever the
    /// target samples with, its likeliest token is the one most often
    /// drawn, and only a draft equal to the draw is kept.
    fn propose(
        &mut self,
        history: &[usize],
        _target_hidden: &[f32],
        max_len: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let budget = max_len.min(self.max_draft);
        if budget == 0 || history.is_empty() {
            return Ok(Vec::new());
        }

        let mut logits = self.sync(history);
        let mut tokens = Vec::with_capacity(budget);
        for _ in 0..budget {
            UnusableRow::check(&logits, self.synced - 1, true)?;
            let mut candidates = Candidates::new(&logits);
            candidates.top_k(DRAFT_TOP_K);
            if candidates.top_probability() < self.min_prob {
                // Stop before committing this token, so the cache is
                // not advanced over a position nobody drafted.
                break;
            }
            let token = candidates.top();
            tokens.push(token);

            let pos = self.synced;
            logits = self.decoder.forward_token(token, pos, &mut self.kv_caches);
            self.synced += 1;
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::test_dense_fixture;
    use frink_core::weight_matrix::HostScope;

    fn drafter(vocab: usize, max_draft: usize, min_prob: f32) -> DraftModelSpeculator {
        let target = {
            let mut c = test_dense_fixture();
            c.vocab_size = vocab;
            c
        };
        let decoder = Decoder::new_random_small(test_dense_fixture(), 2, vocab);
        DraftModelSpeculator::new(decoder, &target, max_draft, min_prob)
            .expect("matching vocabularies")
    }

    /// A draft model whose vocabulary differs from the target's is
    /// refused at construction, not accepted and corrected later.
    ///
    /// There is nothing to correct: the drafter would read and propose
    /// other tokens than the target, and nearly every draft would be a
    /// forward paid for nothing, with no error.
    #[test]
    fn a_draft_model_with_a_different_vocabulary_is_refused_by_name() {
        let mut target = test_dense_fixture();
        target.vocab_size = 64;
        let decoder = Decoder::new_random_small(test_dense_fixture(), 2, 32);

        let err = DraftModelSpeculator::new(decoder, &target, 4, 0.0)
            .err()
            .expect("32 != 64");

        assert_eq!(
            err,
            VocabMismatch::Size {
                draft: 32,
                target: 64
            }
        );
        let msg = err.to_string();
        // The message has to say both numbers and why it matters, or
        // the next person reads it as an arbitrary compatibility rule
        // and looks for a flag to turn it off.
        assert!(msg.contains("32") && msg.contains("64"), "{msg}");
        assert!(msg.contains("same family and tokenizer"), "{msg}");
    }

    /// Sabotage: drop the check from `propose`; red.
    #[test]
    fn a_draft_models_unusable_row_is_named_as_the_drafters() {
        let mut weights = Decoder::new_random_small(test_dense_fixture(), 2, 32);
        weights.poison_token(3);
        let mut target = test_dense_fixture();
        target.vocab_size = 32;
        let mut d = DraftModelSpeculator::new(weights, &target, 4, 0.0).unwrap();
        let why = d.propose(&[1, 2, 3], &[], 4).unwrap_err();
        assert!(why.drafter && why.position == 2, "{why}");
    }

    /// The block is the draft's greedy continuation, and it ends where
    /// the draft's confidence over its ten best falls under `min_prob`.
    ///
    /// Sabotage: take the confidence over the whole vocabulary; red.
    #[test]
    fn a_block_is_the_greedy_continuation_while_the_draft_is_confident() {
        let prompt = [1usize, 2, 3];
        let plain = Decoder::new_random_small(test_dense_fixture(), 2, 32);
        let mut kv = plain.config.new_kv_caches();
        let mut row = plain.forward_batch(&prompt, 0, &mut kv).pop().unwrap();
        let (mut greedy, mut confidence) = (Vec::new(), Vec::new());
        for pos in (prompt.len()..).take(4) {
            let mut best: Vec<usize> = (0..row.len()).collect();
            best.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let top = row[best[0]];
            let mass: f32 = best[..10].iter().map(|&i| (row[i] - top).exp()).sum();
            greedy.push(best[0]);
            confidence.push(1.0 / mass);
            row = plain.forward_token(best[0], pos, &mut kv);
        }
        assert_eq!(
            drafter(32, 4, 0.0).propose(&prompt, &[], 4).unwrap(),
            greedy
        );
        for floor in confidence.iter().flat_map(|c| [c * 0.999, c * 1.001]) {
            let sure = confidence.iter().take_while(|c| **c >= floor).count();
            let block = drafter(32, 4, floor).propose(&prompt, &[], 4).unwrap();
            assert_eq!(block, greedy[..sure], "floor {floor} of {confidence:?}");
        }
    }

    /// **The rollback.** After a block is proposed, the drafter's cache
    /// holds rows for tokens the target has not accepted. The next call
    /// arrives with a history that does not contain them, and those
    /// rows must be gone before anything else is fed.
    ///
    /// Left in place, the drafter's context silently diverges from the
    /// target's: every later proposal is conditioned on tokens that
    /// were thrown away. Nothing errors. The accept rate decays, which
    /// reads as "this drafter is bad" rather than "this drafter is
    /// desynchronised", and that is why this is asserted on the cache
    /// length rather than on output quality.
    #[test]
    fn the_draft_cache_rolls_back_the_positions_the_target_did_not_accept() {
        // The host's own count: Metal leaves it at 0 (`keeps_host_kv`).
        let _host = HostScope::new();
        let mut d = drafter(32, 4, 0.0);

        let block = d.propose(&[1, 2, 3], &[], 4).unwrap();
        assert_eq!(block.len(), 4);
        assert_eq!(
            d.synced, 7,
            "3 of history plus 4 drafted are in the cache after proposing"
        );

        // The target accepted exactly one of them, so the caller's
        // history grew by one, not by four.
        d.propose(&[1, 2, 3, block[0]], &[], 4).unwrap();

        assert_eq!(
            d.kv_caches[0].positions(),
            d.synced,
            "every layer's cache agrees with the drafter's own count"
        );
        assert_eq!(
            d.synced, 8,
            "4 committed tokens plus 4 freshly drafted, NOT 7 stale rows plus more"
        );
    }

    /// A history shorter than what the cache holds is a rollback too,
    /// and the arithmetic must not underflow into a huge truncate.
    #[test]
    fn a_history_shorter_than_the_cache_truncates_rather_than_underflowing() {
        // The host's own count: Metal leaves it at 0 (`keeps_host_kv`).
        let _host = HostScope::new();
        let mut d = drafter(32, 4, 0.0);
        d.propose(&[1, 2, 3, 4, 5], &[], 4).unwrap();
        assert_eq!(d.synced, 9);

        d.propose(&[1, 2], &[], 1).unwrap();
        assert_eq!(d.synced, 3, "2 of history plus 1 drafted");
        assert_eq!(d.kv_caches[0].positions(), 3);
    }

    /// Drafting stops when the drafter's own probability for the token
    /// it just sampled falls below the floor.
    ///
    /// A guessing drafter is worse than none: the target pays for the
    /// position either way, and a rejection also discards every
    /// position after it. With the floor above 1.0 nothing can clear
    /// it, so the block is empty and the caller falls back to one
    /// ordinary decode step.
    #[test]
    fn a_drafter_below_the_probability_floor_proposes_nothing() {
        let mut d = drafter(32, 4, 1.01);
        let block = d.propose(&[1, 2, 3], &[], 4).unwrap();
        assert!(block.is_empty(), "nothing clears a floor above 1.0");
        assert_eq!(
            d.synced, 3,
            "and the cache holds the history only, no abandoned draft rows"
        );
    }

    /// `max_draft` is a ceiling the caller's budget cannot raise.
    #[test]
    fn the_configured_maximum_bounds_the_callers_budget() {
        let mut d = drafter(32, 2, 0.0);
        assert_eq!(d.propose(&[1, 2, 3], &[], 8).unwrap().len(), 2);
    }

    /// An empty history has nothing to condition on, and a zero budget
    /// asked for nothing. Both propose nothing rather than panicking.
    #[test]
    fn an_empty_history_or_a_zero_budget_proposes_nothing() {
        let mut d = drafter(32, 4, 0.0);
        assert!(d.propose(&[], &[], 4).unwrap().is_empty());
        assert!(d.propose(&[1, 2], &[], 0).unwrap().is_empty());
    }

    /// **The property the whole feature exists to preserve.**
    ///
    /// A draft model is only worth having if the text is exactly what
    /// the target would have written alone. At temperature 0 that is
    /// checkable exactly: token for token against a plain
    /// `forward_token` loop over an identically seeded target.
    ///
    /// This is the test that catches an off-by-one in the block or the
    /// rollback, because both change the output rather than announcing
    /// themselves. A drafter
    /// is allowed to be bad; it is not allowed to be consulted in a way
    /// that changes the answer.
    ///
    /// The drafter here is a genuinely different model from the target
    /// (a different random seed, half the layers), so it is wrong
    /// often, which is exactly the case where rejection and rollback
    /// have to work.
    #[test]
    fn a_draft_model_does_not_change_what_the_target_writes() {
        use crate::speculative::speculative_decode;

        let cfg = test_dense_fixture();
        let vocab = 32;
        let prompt = vec![1usize, 2, 3, 4, 1, 2];
        let max_new = 8;

        let target = Decoder::new_random_small(cfg.clone(), 4, vocab);
        let mut caches: Vec<KvCache> = target.config.new_kv_caches();

        // A different model, not a copy of the target: two layers
        // rather than four, so it disagrees constantly.
        let draft = Decoder::new_random_small(cfg.clone(), 2, vocab);
        let mut drafter = DraftModelSpeculator::new(draft, &target.config, 4, 0.0)
            .expect("matching vocabularies");

        let result =
            speculative_decode(&target, &prompt, max_new, &mut caches, &mut drafter).unwrap();

        // The same target, decoded the ordinary way.
        let plain = Decoder::new_random_small(cfg, 4, vocab);
        let mut plain_caches: Vec<KvCache> = plain.config.new_kv_caches();
        let mut pending = plain
            .forward_batch(&prompt, 0, &mut plain_caches)
            .pop()
            .expect("a non-empty prompt returns logits");
        let mut greedy = Vec::with_capacity(max_new);
        for pos in (prompt.len()..).take(max_new) {
            let tok = pending
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("logits are finite"))
                .map(|(i, _)| i)
                .expect("a non-empty vocabulary");
            greedy.push(tok);
            pending = plain.forward_token(tok, pos, &mut plain_caches);
        }

        assert_eq!(
            result.generated_tokens, greedy,
            "a draft model may make decoding faster and may not make it different"
        );
    }
}
