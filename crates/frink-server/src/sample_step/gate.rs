//! Whether a constraint applies to a step, from where the reasoning
//! block is (#680).
//!
//! llama.cpp has two mechanisms for this and frink one. A LAZY grammar
//! (a tool call under `tool_choice: auto`) is gated on the reasoning
//! budget sampler's state: `grammar_should_apply`
//! (`common/sampling.cpp:461-473`) holds it back while the block is
//! open, and `common_sampler_accept` replays the sequence that closed the
//! block into it, because a tool-call opener that ended the thought is
//! also the grammar's trigger (`:486-498`). A `response_format` grammar
//! is EAGER and spells the block out instead:
//! `reasoning_parser + space + response_format`
//! (`common/chat-auto-parser-generator.cpp:121`), where the reasoning
//! parser is `optional(<think> until(</think>) </think>)` (`:144-148`).
//!
//! frink has no reasoning parser in its grammars, so the eager case is
//! the same gate as the lazy one plus a LEAD: until the constraint has
//! taken a token of its own, the model may write the whitespace `space`
//! admits and, if no block has happened yet, open one. The machine that
//! says where the block is, is the reasoning budget's
//! ([`ReasoningBudget`]), armed as a tracker when there is no budget
//! (`crate::reasoning_budget::ReasoningBudget::armed`), so there is one
//! answer to "is the model thinking" and not two.
//!
//! | Constraint | Inside the block | Outside it |
//! |---|---|---|
//! | the caller's own `grammar`, or no tracker | applied | applied |
//! | lazy (a tool call, forced or under `auto`) | held | applied |
//! | `response_format` / JSON mode | held | applied, after the lead |
//!
//! The caller's own GBNF is applied from the first token, as upstream
//! applies a `COMMON_GRAMMAR_TYPE_USER` grammar
//! (`crate::grammar_request::GrammarType`).

use frink_models::grammar_sampler::{ConstraintError, GrammarSampler, MaskOutcome};
use frink_models::sampling::constrained::Constraint;
use frink_models::sampling::reasoning_budget::{BudgetState, ReasoningBudget};

use super::SampleState;
use crate::generate::GenerationParams;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Gate {
    /// The constraint masks and is fed, as it always did.
    Apply,
    /// Inside the block: the constraint neither masks nor is fed, though
    /// an unfinished parse still may not end the turn.
    Held,
    /// Outside the block, before the reasoning-first constraint has a
    /// token of its own. `opener_next` holds the opener tokens that
    /// would start or continue a block here; it is empty once one has
    /// closed, because upstream's grammar admits one thought, not
    /// several.
    Lead { opener_next: Vec<usize> },
}

impl Gate {
    pub(super) fn for_step(
        state: &SampleState,
        params: &GenerationParams,
        history: &[usize],
    ) -> Self {
        let Some(budget) = state.budget.as_ref() else {
            return Gate::Apply;
        };
        if !params.constraint_waits_for_reasoning() {
            return Gate::Apply;
        }
        let block_state = budget.state();
        if !matches!(block_state, BudgetState::Idle | BudgetState::Done) {
            return Gate::Held;
        }
        let lazy = params.grammar.as_ref().is_some_and(|g| g.is_lazy());
        if lazy || state.constraint_started {
            return Gate::Apply;
        }
        let opener_next = if block_state == BudgetState::Idle {
            opener_next(budget, history)
        } else {
            Vec::new()
        };
        Gate::Lead { opener_next }
    }

    /// The ids the lead admits beyond the constraint: every whitespace
    /// piece, and the opener's next token. Empty for any other gate.
    /// The whitespace ids are built once per generation, into `cache`.
    pub(super) fn lead_extras(
        &self,
        cache: &mut Option<Vec<usize>>,
        n_vocab: usize,
        decode_token: &dyn Fn(usize) -> String,
    ) -> Vec<usize> {
        let Gate::Lead { opener_next } = self else {
            return Vec::new();
        };
        let whitespace = cache.get_or_insert_with(|| {
            (0..n_vocab)
                .filter(|&id| is_whitespace_piece(&decode_token(id)))
                .collect()
        });
        whitespace.iter().chain(opener_next).copied().collect()
    }
}

/// The grammar as the gate lets it act on this step. All of it is asked
/// after the draw, because upstream's grammar sampler is where each rule
/// lives there: the `space` and the thought in front of the constrained
/// text, and the refusal to end inside a thought, are rules of its
/// grammar (see the module comment), not masks beside it.
pub(super) struct Gated<'a> {
    pub(super) grammar: &'a GrammarSampler,
    pub(super) gate: &'a Gate,
    /// [`Gate::lead_extras`]: a union with the grammar alone, never with
    /// a bias or a ban, which have already run.
    pub(super) lead_extras: &'a [usize],
}

impl Constraint for Gated<'_> {
    fn vocab_size(&self) -> usize {
        self.grammar.vocab_size()
    }

    fn admits(&self, token: usize) -> Result<bool, ConstraintError> {
        if *self.gate == Gate::Held {
            // A parse that has not finished may not END inside the block.
            return Ok(self.grammar.allows_eog() || !self.grammar.is_eog(token));
        }
        Ok(self.lead_extras.contains(&token) || self.grammar.admits(token)?)
    }

    fn mask(&self, scores: &mut [f32]) -> Result<MaskOutcome, ConstraintError> {
        if *self.gate == Gate::Held {
            if self.grammar.allows_eog() {
                return Ok(MaskOutcome::Allowed);
            }
            return self.grammar.mask_eog_only(scores);
        }
        let saved: Vec<(usize, f32)> = self
            .lead_extras
            .iter()
            .map(|&id| (id, scores[id]))
            .filter(|(_, v)| *v != f32::NEG_INFINITY)
            .collect();
        let outcome = self.grammar.mask_logits(scores)?;
        if saved.is_empty() {
            return Ok(outcome);
        }
        for (id, v) in saved {
            scores[id] = v;
        }
        Ok(MaskOutcome::Allowed)
    }
}

/// The next token of any opener whose head is the tail of what was
/// drawn, so an opener of several tokens can be written one at a time.
/// The empty head always matches, so every opener's first token is in.
fn opener_next(budget: &ReasoningBudget, history: &[usize]) -> Vec<usize> {
    let mut next = Vec::new();
    for seq in budget.start_seqs() {
        for k in 0..seq.len() {
            if history.ends_with(&seq[..k]) && !next.contains(&seq[k]) {
                next.push(seq[k]);
            }
        }
    }
    next
}

/// Whether a piece is the `space` llama.cpp's grammar admits between the
/// thought and the constrained text: spaces, tabs and line breaks.
fn is_whitespace_piece(piece: &str) -> bool {
    !piece.is_empty() && piece.chars().all(|c| matches!(c, ' ' | '\t' | '\n' | '\r'))
}
