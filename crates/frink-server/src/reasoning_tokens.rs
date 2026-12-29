//! How many of a completion's tokens were spent thinking.
//!
//! `usage.completion_tokens_details.reasoning_tokens` is OpenAI's own
//! field and the only part of a reasoning model's accounting that is in
//! their spec (`reasoning_content`, which this server also speaks, is
//! DeepSeek's convention). It is how a caller prices or budgets a
//! thinking model, and `/v1/responses` reported a hardcoded `0` for it
//! -- which says "this model did not think" rather than "nobody
//! counted", the exact confusion `frink_api::usage`'s header rules out
//! for timings.
//!
//! # Why this counts tokens instead of measuring text
//!
//! `usage`'s doc comment states the rule: counts come from the exact
//! token ids the generation loop processed, because re-tokenizing
//! decoded text is not guaranteed to round-trip to the same count. So
//! the reasoning text is NOT re-encoded. The generated ids are replayed
//! through the same parser the response body is split with, and the
//! tokens are counted.
//!
//! # Why the parser's state, and not "which push emitted content"
//!
//! [`ReasoningParser`] buffers: a token may emit nothing while the
//! parser holds text back against a partial marker, and a later token
//! releases all of it at once. So the push that FIRST emits content is
//! not the token content started at -- it is one or more tokens late,
//! by however much was held. Counting that way was tried and is off by
//! exactly the length of every buffered run.
//!
//! Locating the answer by length does not work either. That was the
//! previous rule: the content is a suffix of the raw text, so it starts
//! at `raw.len() - content.len()`. It holds for the `<think>` families
//! and fails wherever the parser drops markers around or after the
//! answer. Inkling closes its text block with `<|end_message|>` after
//! the answer and opens it with two markers, so the "suffix" started
//! inside the answer's last marker and every token but the last few
//! was charged to reasoning (42 of 42 on Inkling-2-Mini, #753).
//!
//! What buffering cannot move is the parser's own state: it enters a
//! reasoning block on the piece that completes the opener and leaves it
//! on the piece that completes the closer, whatever it holds back
//! (`ReasoningParser::block_state`). So the ids are replayed one piece
//! at a time and each token is charged by the state around it:
//!
//! - a token read inside a reasoning block is reasoning, the one that
//!   closes the block included;
//! - a token read between blocks (a block header, a split opener, the
//!   whitespace before it) belongs to the block it leads into:
//!   reasoning if that is a reasoning block, nothing otherwise;
//! - everything else is the answer.
//!
//! Every block counts, so an Inkling turn that thinks, answers and
//! thinks again is charged for both thoughts. A generation still
//! thinking when it stops is all reasoning; a run still between blocks
//! when it stops is not.

use frink_api::usage::Usage;

use crate::policy::parser::reasoning::{BlockState, PromptBlock, ReasoningFormat, ReasoningParser};

/// `usage` with `completion_tokens_details.reasoning_tokens` filled in,
/// over every answer the request generated, as `completion_tokens` is.
///
/// The one place every decode path prices its thinking: the private
/// loop (`request_tail`), the continuous batcher and the dedicated
/// engines (Kimi, MLA, GLM-5.2) all call this, so `docs/API.md`'s "present
/// whenever the reasoning split ran" holds on each by construction
/// rather than by three call sites remembering to.
///
/// Where the block stands is read off the template's generation prompt
/// (`Prompt::generation_prompt`), not guessed from the family and not
/// off the whole prompt: a template asked to think opens it itself, and
/// then the first generated token is already reasoning with no marker to
/// find, while a `<think>` a user wrote opens nothing. Left untouched (the field ABSENT) when this
/// checkpoint has no reasoning format, since a zero there reads as "this
/// model did not think" rather than "nobody counted" (#120).
pub(crate) fn priced(
    usage: Usage,
    format: Option<ReasoningFormat>,
    generation_prompt: &str,
    answers: &[&[usize]],
    mut decode: impl FnMut(&[usize]) -> String,
) -> Usage {
    let format = format.map(|format| format.in_prompt(generation_prompt));
    let block = format
        .map(|f| f.prompt_block(generation_prompt))
        .unwrap_or(PromptBlock::Absent);
    // Each answer starts where the prompt left the block, so each is
    // replayed on its own.
    let reasoning: Option<usize> = answers
        .iter()
        .map(|ids| count(format, block, ids, &mut decode))
        .sum();
    match reasoning {
        Some(reasoning) => usage.with_reasoning_tokens(reasoning),
        None => usage,
    }
}

/// Counts the tokens spent reasoning, replaying `ids` through the split.
///
/// `decode` turns one id into its piece, which is the same detokenizer
/// the generation loop used. Returns `None` when the served checkpoint
/// has no reasoning format at all, so a model that does not think
/// reports the field as absent rather than as a zero it did not earn.
pub(crate) fn count(
    format: Option<ReasoningFormat>,
    block: PromptBlock,
    ids: &[usize],
    mut decode: impl FnMut(&[usize]) -> String,
) -> Option<usize> {
    let format = format?;
    let mut parser = ReasoningParser::with_block(format, block, true);
    // gpt-oss rescans its whole buffer on every push, which would make
    // a piece-by-piece replay quadratic in a long analysis. Its state
    // changes only on a piece that completes a marker, and every
    // harmony marker ends in `>`, so the other pieces ride along with
    // the next one that does; their state is the one before it.
    let batch = format == ReasoningFormat::GptOss;
    let mut held = String::new();
    let mut state = parser.block_state();
    let mut reasoning = 0usize;
    // Tokens read between blocks, charged to the next block.
    let mut between = 0usize;
    for id in ids {
        let piece = decode(std::slice::from_ref(id));
        let after = if batch && !piece.contains('>') {
            held.push_str(&piece);
            state
        } else {
            held.push_str(&piece);
            parser.push(&std::mem::take(&mut held));
            parser.block_state()
        };
        // A token read inside a block is that block's, the one that
        // closes it included; one read between blocks waits for the
        // block it leads into.
        match (state, after) {
            (BlockState::Reasoning, _) => reasoning += 1,
            (BlockState::Answer, _) => {}
            (BlockState::Between, BlockState::Reasoning) => {
                reasoning += between + 1;
                between = 0;
            }
            (BlockState::Between, BlockState::Between) => between += 1,
            (BlockState::Between, BlockState::Answer) => between = 0,
        }
        state = after;
    }
    Some(reasoning)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces stand in for a tokenizer: each "id" indexes this table,
    /// so a test can place a marker on its own token or bury it inside
    /// one.
    fn decoder(pieces: &'static [&'static str]) -> impl FnMut(&[usize]) -> String {
        move |ids: &[usize]| ids.iter().map(|i| pieces[*i]).collect()
    }

    fn count_in(
        format: ReasoningFormat,
        block: PromptBlock,
        pieces: &'static [&'static str],
    ) -> Option<usize> {
        let ids: Vec<usize> = (0..pieces.len()).collect();
        count(Some(format), block, &ids, decoder(pieces))
    }

    fn count_pieces(pieces: &'static [&'static str]) -> Option<usize> {
        count_in(ReasoningFormat::Think, PromptBlock::Absent, pieces)
    }

    #[test]
    fn thinking_is_charged_to_reasoning_and_the_answer_is_not() {
        // <think> a b </think> answer  ->  the four tokens through the
        // closing marker are reasoning, "answer" is not.
        let n = count_pieces(&["<think>", "a", "b", "</think>", "answer"]);
        assert_eq!(n, Some(4));
    }

    /// Several answers are counted one by one, each from where the prompt
    /// left the block: run together, the second would start inside the
    /// first's unclosed thought.
    #[test]
    fn every_answer_is_counted_from_the_prompt() {
        let pieces = &["<think>", "a", "</think>", "x"];
        let (thinks, answers) = ([0, 1, 1], [3, 3]);
        let usage = priced(
            Usage::new(1, 5),
            Some(ReasoningFormat::Think),
            "",
            &[&thinks, &answers],
            decoder(pieces),
        );
        let details = usage.completion_tokens_details.expect("counted");
        assert_eq!(details.reasoning_tokens, 3);
    }

    /// The regression the prefix rule exists for: a parser that buffers
    /// against a partial marker emits nothing for several tokens, and
    /// counting only the pushes that produced reasoning text would
    /// score those as answer tokens.
    #[test]
    fn a_buffered_run_is_still_reasoning() {
        let n = count_pieces(&["<think>", "a", "<", "/th", "ink>", "answer"]);
        assert_eq!(n, Some(5), "the split marker's tokens are reasoning");
    }

    /// An opener cut across two pieces: the first is read between
    /// blocks and belongs to the block it opens.
    #[test]
    fn a_split_opener_is_reasoning() {
        let n = count_pieces(&["<", "think>", "a", "</think>", "answer"]);
        assert_eq!(n, Some(4));
    }

    /// A template that opened the block: the first token is already
    /// reasoning.
    #[test]
    fn a_block_the_prompt_opened_is_reasoning_from_the_first_token() {
        let n = count_in(
            ReasoningFormat::Think,
            PromptBlock::Open,
            &["a", "b", "</think>", "answer", "."],
        );
        assert_eq!(n, Some(3));
    }

    /// #753: Inkling's answer sits between markers, so it is not a
    /// suffix of the raw text and the old length rule charged it to
    /// reasoning. The thinking block is its header, its kind, its body
    /// and its `<|end_message|>`; the text block is none of it.
    #[test]
    fn inkling_charges_the_thinking_block_and_not_the_answer() {
        let n = count_in(
            ReasoningFormat::Inkling,
            PromptBlock::Absent,
            &[
                "<|message_model|>",
                "<|content_thinking|>",
                "two",
                " and two",
                "<|end_message|>",
                "<|message_model|>",
                "<|content_text|>",
                "four",
                "<|end_message|>",
            ],
        );
        assert_eq!(n, Some(5));
    }

    /// Two thinking blocks around a text block are both reasoning.
    #[test]
    fn inkling_charges_every_thinking_block() {
        let n = count_in(
            ReasoningFormat::Inkling,
            PromptBlock::Absent,
            &[
                "<|message_model|>",
                "<|content_thinking|>",
                "a",
                "<|end_message|>",
                "<|message_model|>",
                "<|content_text|>",
                "b",
                "<|end_message|>",
                "<|message_model|>",
                "<|content_thinking|>",
                "c",
                "<|end_message|>",
            ],
        );
        assert_eq!(n, Some(8));
    }

    /// An Inkling reply that only answers spends nothing on thinking.
    #[test]
    fn an_inkling_answer_alone_is_not_reasoning() {
        let n = count_in(
            ReasoningFormat::Inkling,
            PromptBlock::Absent,
            &[
                "<|message_model|>",
                "<|content_text|>",
                "four",
                "<|end_message|>",
            ],
        );
        assert_eq!(n, Some(0));
    }

    /// gpt-oss: the `analysis` message, header to `<|end|>`, is
    /// reasoning; the `final` one, and the `<|start|>` between them,
    /// are not. Markers cut across pieces move the state on the piece
    /// that completes them, and pieces with no `>` are batched.
    #[test]
    fn harmony_charges_the_analysis_channel_and_not_the_final_one() {
        let n = count_in(
            ReasoningFormat::GptOss,
            PromptBlock::Absent,
            &[
                "<|channel|>",
                "analysis",
                "<|message|>",
                "two and",
                " two",
                "<|end|>",
                "<|start|>",
                "assistant",
                "<|channel|>",
                "final",
                "<|mess",
                "age|>",
                "four",
            ],
        );
        assert_eq!(n, Some(6));
    }

    #[test]
    fn a_model_that_never_thinks_spends_no_reasoning_tokens() {
        assert_eq!(count_pieces(&["hello", " world"]), Some(0));
    }

    /// A checkpoint whose family emits no reasoning must report the
    /// field as ABSENT. Zero is a claim about the model; `None` is the
    /// truth about this build.
    #[test]
    fn no_format_means_no_number_rather_than_zero() {
        let ids = [0usize, 1];
        assert_eq!(
            count(None, PromptBlock::Absent, &ids, decoder(&["a", "b"])),
            None
        );
    }

    /// A generation that is still inside its thinking when it runs out
    /// of budget spent ALL of its tokens reasoning -- this is the case
    /// that rendered as an empty message in #118.
    #[test]
    fn an_answer_that_never_stopped_thinking_is_all_reasoning() {
        let n = count_pieces(&["<think>", "a", "b", "c"]);
        assert_eq!(n, Some(4));
    }
}
