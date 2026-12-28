//! What a generation returns.

use super::*;

/// Runs the prompt through `decoder`, then generates up to
/// `params.max_tokens` new tokens, calling `emit` with each newly-safe-
/// to-flush chunk of decoded text as it becomes available (see the
/// stop-sequence buffering note below). Returns the reason generation
/// stopped.
///
/// Stop-sequence correctness: a stop string can span more than one
/// generated token (e.g. stop=" END" while the tokenizer emits " "
/// and "END" as separate pieces), so text can't simply be flushed
/// token-by-token as soon as it's decoded -- the tail end of the
/// buffer might still turn into part of a stop match once the next
/// token arrives. This holds back the last `longest_stop_len - 1`
/// bytes of decoded text (respecting UTF-8 char boundaries) until
/// they're confirmed clean, the same buffering approach real
/// inference servers use for this exact reason.
/// What a generation hands back before a wire shapes it: one
/// `(finish reason, per-token distributions)` per choice, the prompt's
/// logit rows and the ids they came from, and the usage.
///
/// A named type because clippy is right that the tuple had become
/// unreadable, and because it is the fourth thing to be added to it in
/// a day -- see `Generated`, which is this plus the text the emit
/// callback collected.
pub(crate) type GenerationOutput = (
    Vec<(FinishReason, crate::token_probs::PerTokenProbs)>,
    Vec<Vec<f32>>,
    Vec<usize>,
    Usage,
);

/// One completion of a request, with everything a wire may render for
/// it.
///
/// A struct rather than a tuple because this grew three times in one
/// day -- `FinishReason`, then `(FinishReason, String)`, then a third
/// member for the distributions -- and each widening was a mechanical
/// edit across every caller. A named field is added once and read by
/// the wires that want it.
/// Everything one request produced.
///
/// A struct because the tuple it replaces grew FOUR times in one day
/// -- `FinishReason`, then with the text, then with the per-choice
/// distributions, then with the prompt's. Each widening was a
/// mechanical edit across every caller, and the fourth is the one that
/// should have been the first.
///
/// `prompt_rows` sits here rather than on a choice because it belongs
/// to the REQUEST: the prompt was prefilled once and scored once,
/// whatever `n` was.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Generated {
    pub(crate) choices: Vec<GeneratedChoice>,
    /// One logit row per prompt position, EMPTY unless the request
    /// asked to score the prompt.
    pub(crate) prompt_rows: Vec<Vec<f32>>,
    /// The prompt ids those rows were computed from, INCLUDING the BOS
    /// the tokenizer prepended.
    ///
    /// Carried beside the rows rather than re-derived at the route,
    /// for the same reason `PerTokenProbs` carries its ids: a renderer
    /// that re-tokenized the prompt could line up a different sequence
    /// with these rows and report a score for a token the model never
    /// saw.
    pub(crate) prompt_ids: Vec<usize>,
    /// The prompt as TEXT when `truncate_prompt_tokens` dropped part
    /// of it, `None` when it did not.
    ///
    /// `echo` returns the prompt that was ANSWERED, and after a
    /// truncation that is not the string the caller sent. Echoing the
    /// full string would report a prompt the model never saw, which is
    /// the same defect ignoring the field would be. `None` costs
    /// nothing: the route echoes the caller's own string, which for an
    /// untruncated request is exactly what was answered.
    pub(crate) truncated_prompt: Option<String>,
    pub(crate) usage: Usage,
}

impl Generated {
    /// What a request cancelled before its prompt of `rows` rows ran
    /// answers with: `n` empty choices that say so.
    pub(crate) fn cancelled(rows: usize, n: usize) -> Self {
        let choice = || GeneratedChoice {
            finish: FinishReason::Cancelled,
            text: String::new(),
            logprobs: Vec::new(),
        };
        Generated {
            choices: std::iter::repeat_with(choice).take(n.max(1)).collect(),
            prompt_rows: Vec::new(),
            prompt_ids: Vec::new(),
            truncated_prompt: None,
            usage: Usage::new(rows, 0),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GeneratedChoice {
    pub(crate) finish: FinishReason,
    pub(crate) text: String,
    /// Per-token `(id, distribution it was drawn from)`, EMPTY unless
    /// the request set `GenerationParams::reports`.
    pub(crate) logprobs: crate::token_probs::PerTokenProbs,
}
