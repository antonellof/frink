//! The target of a speculative loop: a sequence that verifies a block of
//! drafted tokens in one forward and can take the rejected end back.

use frink_core::cache::{KvCache, KvCheckpoint};

use crate::decoder::{Decoder, StepFailed};

/// The row a prompt leaves: what the next token is drawn from, and the
/// final hidden state where the target hands it out.
pub struct Answered {
    pub logits: Vec<f32>,
    pub hidden: Vec<f32>,
}

/// A verified block, a row per token. `hidden` is empty where the target
/// does not hand it out, and `features` where no tap was asked for.
pub struct TargetRows {
    pub logits: Vec<Vec<f32>>,
    pub hidden: Vec<Vec<f32>>,
    pub features: Vec<Vec<f32>>,
}

/// Given each batch of a prompt: its first position, its tokens and their
/// features.
pub type Seen<'a> = &'a mut dyn FnMut(usize, &[usize], &[Vec<f32>]);

/// One sequence of a target model.
///
/// `taps` are the drafter's [`super::Drafter::target_layers`], checked when
/// the two were paired.
pub trait VerifySequence {
    /// Positions it holds.
    fn positions(&self) -> usize;

    /// The longest draft it can take back.
    fn rollback_limit(&self) -> usize;

    /// Runs `tokens` as a prompt. `seen` is called unless `taps` is empty.
    fn prompt(
        &mut self,
        tokens: &[usize],
        taps: &[usize],
        seen: Seen<'_>,
    ) -> Result<Answered, StepFailed>;

    /// Runs `tokens` in one batch.
    fn verify(&mut self, tokens: &[usize], taps: &[usize]) -> Result<TargetRows, StepFailed>;

    /// Called before a batch whose end may be rejected.
    fn mark(&mut self);

    /// Leaves the first `len` positions, no fewer than at the last
    /// [`Self::mark`]. `true` when that took another forward.
    fn undo(&mut self, len: usize) -> Result<bool, StepFailed>;
}

/// The generic decoder over caches the caller keeps.
///
/// A recurrent layer's state holds no "one token ago"
/// (`frink_core::recurrent_state`). On such a target a mark checkpoints the
/// caches, and an undo restores them and replays the tokens that stay, as
/// llama.cpp's server does ([`KvCheckpoint`]). The replayed rows were
/// computed by the verify batch from the same prefix, so the replay is only
/// for the caches.
pub struct DecoderSequence<'a> {
    decoder: &'a Decoder,
    caches: &'a mut [KvCache],
    /// A recurrent target's last mark, and the tokens run since.
    mark: Option<(Vec<KvCheckpoint>, Vec<usize>)>,
}

impl<'a> DecoderSequence<'a> {
    pub fn new(decoder: &'a Decoder, caches: &'a mut [KvCache]) -> Self {
        Self {
            decoder,
            caches,
            mark: None,
        }
    }

    fn recurrent(&self) -> bool {
        self.decoder.config.has_recurrent_layers()
    }
}

impl VerifySequence for DecoderSequence<'_> {
    fn positions(&self) -> usize {
        self.caches.first().map_or(0, KvCache::positions)
    }

    /// A layer that evicts behind its sliding window keeps only
    /// `KvWindow::max_rollback` positions of headroom (#61), so a longer
    /// draft could be drained before it is rejected and leave the next
    /// query reading across a hole. A recurrent target's checkpoint holds
    /// the state, so only the window bounds its block.
    fn rollback_limit(&self) -> usize {
        let recurrent = self.recurrent();
        let limits = self.caches.iter().map(|c| match recurrent {
            true => c.rollback_limit_with_checkpoint(),
            false => c.rollback_limit(),
        });
        limits.min().unwrap_or(usize::MAX)
    }

    fn prompt(
        &mut self,
        tokens: &[usize],
        taps: &[usize],
        seen: Seen<'_>,
    ) -> Result<Answered, StepFailed> {
        let start = self.positions();
        let mut rows = self.verify(tokens, taps)?;
        if !taps.is_empty() {
            seen(start, tokens, &rows.features);
        }
        Ok(Answered {
            logits: rows.logits.pop().expect("a prompt is not empty"),
            hidden: rows.hidden.pop().unwrap_or_default(),
        })
    }

    fn verify(&mut self, tokens: &[usize], taps: &[usize]) -> Result<TargetRows, StepFailed> {
        let start = self.positions();
        if let Some((_, since)) = &mut self.mark {
            since.extend_from_slice(tokens);
        }
        if taps.is_empty() {
            let batch = self
                .decoder
                .forward_batch_with_hidden(tokens, start, self.caches);
            return Ok(TargetRows {
                logits: batch.0,
                hidden: batch.1,
                features: Vec::new(),
            });
        }
        let batch = self
            .decoder
            .forward_batch_with_taps(tokens, start, self.caches, taps)
            .expect("the drafter's target layers are checked when it is paired with the target");
        Ok(TargetRows {
            logits: batch.logits,
            hidden: batch.hidden,
            features: batch.features,
        })
    }

    fn mark(&mut self) {
        if self.recurrent() {
            let caches = self.caches.iter().map(KvCache::checkpoint);
            self.mark = Some((caches.collect(), Vec::new()));
        }
    }

    fn undo(&mut self, len: usize) -> Result<bool, StepFailed> {
        let Some((at, since)) = &mut self.mark else {
            self.decoder.truncate_kv(self.caches, len);
            return Ok(false);
        };
        self.decoder.restore_kv(self.caches, at);
        let start = self.caches.first().map_or(0, KvCache::positions);
        since.truncate(len - start);
        if since.is_empty() {
            return Ok(false);
        }
        self.decoder.forward_batch_last(since, start, self.caches);
        Ok(true)
    }
}
