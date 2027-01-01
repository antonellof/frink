//! A draw under a grammar, in llama.cpp's order.
//!
//! `common_sampler_sample` (`common/sampling.cpp:614`) draws without the
//! grammar, checks that one token, and only when the grammar refuses it
//! starts again from the model's logits with the grammar's mask in front
//! of the chain. llama-server never asks for the other order
//! (`grammar_first`). The order shows in the answer: top-k, top-p and
//! the rest choose among different candidates once the mask has run. It
//! also decides the cost, since an accepted token is checked alone and
//! the vocabulary is not.
//!
//! A refusal runs the whole chain twice, so every sampler that owns
//! random numbers advances twice: XTC's roll and the final draw here, as
//! upstream's `xtc` and `dist`. At temperature 0 neither side draws.

use super::usable_row::UnusableRow;
use super::{Sampler, SamplingParams};
use crate::grammar_sampler::{ConstraintError, GrammarSampler, MaskOutcome};
use crate::penalty_window::PenaltyWindow;

/// What a token must satisfy beyond the masks that run before the draw.
///
/// The two questions are one rule asked twice: [`Self::admits`] must
/// answer for a token exactly what [`Self::mask`] would leave of it.
pub trait Constraint {
    /// The vocabulary this was built over.
    fn vocab_size(&self) -> usize;
    /// Whether this one token may come next.
    fn admits(&self, token: usize) -> Result<bool, ConstraintError>;
    /// Set every score it forbids to `-inf`.
    fn mask(&self, scores: &mut [f32]) -> Result<MaskOutcome, ConstraintError>;
}

impl Constraint for GrammarSampler {
    fn vocab_size(&self) -> usize {
        GrammarSampler::vocab_size(self)
    }
    fn admits(&self, token: usize) -> Result<bool, ConstraintError> {
        GrammarSampler::admits(self, token)
    }
    fn mask(&self, scores: &mut [f32]) -> Result<MaskOutcome, ConstraintError> {
        self.mask_logits(scores)
    }
}

/// What [`Sampler::sample_constrained`] got.
#[derive(Debug, Clone, PartialEq)]
pub enum Draw {
    /// The token, and the distribution of the draw that gave it when the
    /// caller asked: without the constraint when the first draw stood,
    /// with it after a second one. `common_sampler_get_candidates` holds
    /// the same.
    Token { id: usize, probs: Option<Vec<f32>> },
    /// The parse is complete and nothing may follow it
    /// ([`MaskOutcome::Complete`]).
    Complete,
}

/// Why there is no token.
#[derive(Debug, thiserror::Error)]
pub enum DrawError {
    /// The model's row, whatever the constraint.
    #[error(transparent)]
    Row(#[from] UnusableRow),
    #[error(transparent)]
    Constraint(#[from] ConstraintError),
}

impl Sampler {
    /// Draw one token that `constraint` admits.
    ///
    /// `before` is every other mask. It runs ahead of both draws, as
    /// upstream's reasoning budget and logit bias do.
    pub fn sample_constrained(
        &mut self,
        logits: &[f32],
        params: &SamplingParams,
        history: PenaltyWindow<'_>,
        before: &mut dyn FnMut(&mut [f32]),
        constraint: &dyn Constraint,
        want_probs: bool,
    ) -> Result<Draw, DrawError> {
        // A device-folded argmax holds a token id, not scores.
        if logits.len() != constraint.vocab_size() {
            return Err(DrawError::Constraint(ConstraintError::VocabMismatch {
                got: logits.len(),
                expected: constraint.vocab_size(),
            }));
        }
        // With every score at `-inf` the id is an artefact, not a draw:
        // the constraint's own mask then says whether the parse is
        // finished or stuck.
        let mut any = false;
        let (id, probs) = self.sample_inner(
            logits,
            params,
            history,
            Some(&mut |scores: &mut [f32]| {
                before(scores);
                any = scores.iter().any(|s| *s != f32::NEG_INFINITY);
            }),
            want_probs,
        )?;
        if any && constraint.admits(id)? {
            return Ok(Draw::Token { id, probs });
        }

        // The mask cannot return an error through the sampler, so it is
        // parked here and the token thrown away.
        let mut outcome = Ok(MaskOutcome::Allowed);
        let (id, probs) = self.sample_inner(
            logits,
            params,
            history,
            Some(&mut |scores: &mut [f32]| {
                before(scores);
                outcome = constraint.mask(scores);
            }),
            want_probs,
        )?;
        Ok(match outcome? {
            MaskOutcome::Allowed => Draw::Token { id, probs },
            MaskOutcome::Complete => Draw::Complete,
        })
    }
}

#[cfg(test)]
mod tests;
