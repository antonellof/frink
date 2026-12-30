//! Draw, print, decode, repeat: the plain token loop of `frink run`, for
//! every engine, and of the library.
//!
//! Text leaves through [`Utf8Stream`], so a character split across two
//! tokens arrives whole, and through [`StopMatcher`], so no part of a stop
//! string ever does.

use std::ops::ControlFlow;

use crate::penalty_window::PenaltyWindow;
use crate::stop_strings::{StopMatcher, StopStep};
use crate::tokenizer::{HiddenTokens, StopTokens};
use crate::utf8_stream::Utf8Stream;
use crate::GgufTokenizer;

/// Why a loop ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ended {
    /// `max_new` tokens were drawn.
    Length,
    /// The model ended its turn.
    EndOfGeneration,
    /// One of the caller's stop strings, which is not part of the text.
    StopString(String),
    /// The draw had nothing left to give: a grammar is complete.
    Complete,
    /// The caller's sink asked to stop.
    Cancelled,
}

/// What a loop drew. The token that ended it is not among `ids`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoded {
    pub ids: Vec<usize>,
    pub ended: Ended,
}

/// Which special tokens have text in the answer. A `USER_DEFINED` one
/// always has, as in llama.cpp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialText {
    /// `CONTROL` and `UNKNOWN` tokens have none: llama.cpp's default. A
    /// stop string made of one does not match then, the text being empty.
    Hidden,
    /// Every token of the answer has its text.
    Written,
    /// And so has the token that ended it: llama.cpp's `--special`.
    WrittenWithEnd,
}

/// What a loop needs besides the model.
pub struct TextLoop<'a> {
    /// The tokens already decoded, for the penalties' window.
    pub prompt: &'a [usize],
    pub max_new: usize,
    pub tokenizer: &'a GgufTokenizer,
    /// Empty to run past the model's own end (`--ignore-eos`).
    pub stop_tokens: &'a StopTokens,
    pub stop_strings: &'a [String],
    pub special: SpecialText,
}

impl TextLoop<'_> {
    /// Runs from `logits`, the prompt's last row.
    ///
    /// `draw` picks a token, or `None` when nothing may follow. `forward`
    /// decodes the `n`-th generated token (from 0) and returns the next row.
    /// `sink` takes each piece of text that is safe to show.
    pub fn run<E>(
        &self,
        mut logits: Vec<f32>,
        mut draw: impl FnMut(&[f32], PenaltyWindow<'_>) -> Result<Option<usize>, E>,
        mut forward: impl FnMut(usize, usize) -> Result<Vec<f32>, E>,
        mut sink: impl FnMut(&str) -> Result<ControlFlow<()>, E>,
    ) -> Result<Decoded, E> {
        let mut ids = Vec::with_capacity(self.max_new.min(4096));
        let mut text = TextOut::new(self.tokenizer, self.stop_strings, self.special);
        let mut end = None;
        let mut ended = Ended::Length;
        while ids.len() < self.max_new {
            let Some(next) = draw(&logits, PenaltyWindow::new(self.prompt, &ids))? else {
                ended = Ended::Complete;
                break;
            };
            if self.stop_tokens.contains(next) {
                ended = Ended::EndOfGeneration;
                end = Some(next);
                break;
            }
            ids.push(next);
            let (piece, stop) = text.push(next);
            let flow = if piece.is_empty() {
                ControlFlow::Continue(())
            } else {
                sink(&piece)?
            };
            if let Some(stop) = stop {
                return Ok(Decoded {
                    ids,
                    ended: Ended::StopString(stop),
                });
            }
            if flow.is_break() {
                return Ok(Decoded {
                    ids,
                    ended: Ended::Cancelled,
                });
            }
            logits = forward(next, ids.len() - 1)?;
        }
        let tail = text.finish(end);
        if !tail.is_empty() {
            let _ = sink(&tail)?;
        }
        Ok(Decoded { ids, ended })
    }
}

/// Tokens in, whole characters out, stop strings withheld.
pub struct TextOut<'a> {
    tokenizer: &'a GgufTokenizer,
    utf8: Utf8Stream,
    stops: StopMatcher,
    hidden: HiddenTokens,
    writes_end: bool,
}

impl<'a> TextOut<'a> {
    pub fn new(
        tokenizer: &'a GgufTokenizer,
        stop_strings: &[String],
        special: SpecialText,
    ) -> Self {
        TextOut {
            tokenizer,
            utf8: Utf8Stream::default(),
            stops: StopMatcher::new(stop_strings, &[]),
            hidden: match special {
                SpecialText::Hidden => tokenizer.control_tokens(),
                SpecialText::Written | SpecialText::WrittenWithEnd => HiddenTokens::default(),
            },
            writes_end: special == SpecialText::WrittenWithEnd,
        }
    }

    /// The text `token` completes, and the stop string it finished.
    pub fn push(&mut self, token: usize) -> (String, Option<String>) {
        if self.hidden.contains(token) {
            return (String::new(), None);
        }
        let whole = self.utf8.push(&self.tokenizer.decode_bytes(&[token]));
        match self.stops.push(&whole) {
            StopStep::Emit(text) => (text, None),
            StopStep::Matched { text, stop } => (text, Some(stop)),
        }
    }

    /// What was held back when the tokens ended, and the text of `end`,
    /// the token the model ended on, where that is written.
    pub fn finish(&mut self, end: Option<usize>) -> String {
        let mut tail = String::new();
        if let Some(end) = end.filter(|_| self.writes_end) {
            tail = self.utf8.push(&self.tokenizer.decode_bytes(&[end]));
        }
        tail.push_str(&self.utf8.flush());
        self.stops.flush_with(&tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Draws `script` over a byte vocabulary, and what came out.
    fn run(script: &[u8], stops: &[&str], max_new: usize, cut: usize) -> (String, Decoded) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let looped = TextLoop {
            prompt: &[],
            max_new,
            tokenizer: &GgufTokenizer::Byte,
            stop_tokens: &StopTokens::from_eos(Some(0)),
            stop_strings: &stops,
            special: SpecialText::Written,
        };
        let (mut out, mut pieces, mut fed) = (String::new(), 0, Vec::new());
        let mut drawn = script.iter();
        let done = looped
            .run(
                Vec::new(),
                |_, window| {
                    assert_eq!(window.len(), fed_len(&drawn, script));
                    Ok::<_, ()>(drawn.next().map(|&b| b as usize))
                },
                |token, n| {
                    fed.push(token);
                    assert_eq!(fed.len(), n + 1, "each token is decoded once, in order");
                    Ok(Vec::new())
                },
                |piece| {
                    out.push_str(piece);
                    pieces += 1;
                    Ok(if pieces == cut {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    })
                },
            )
            .unwrap();
        (out, done)
    }

    fn fed_len(left: &std::slice::Iter<'_, u8>, script: &[u8]) -> usize {
        script.len() - left.len()
    }

    #[test]
    fn a_character_split_across_tokens_is_printed_whole() {
        let (out, done) = run("né 世 😊".as_bytes(), &[], 99, 0);
        assert_eq!(out, "né 世 😊");
        assert_eq!(done.ended, Ended::Complete);
        // Cut inside the last character: said, not dropped.
        let (out, done) = run("ab😊".as_bytes(), &[], 4, 0);
        assert_eq!(out, "ab\u{fffd}");
        assert_eq!((done.ids.len(), done.ended), (4, Ended::Length));
    }

    #[test]
    fn every_ending_says_which_it_was() {
        let (out, done) = run(b"hi\0more", &[], 99, 0);
        assert_eq!((out.as_str(), done.ended), ("hi", Ended::EndOfGeneration));
        assert_eq!(done.ids.len(), 2, "the end token is not an answer token");
        let (out, done) = run(b"one STOP two", &["STOP"], 99, 0);
        assert_eq!(out, "one ");
        assert_eq!(done.ended, Ended::StopString("STOP".into()));
        // A stop that never completes is released at the end.
        let (out, _) = run(b"one STO", &["STOP"], 99, 0);
        assert_eq!(out, "one STO");
        let (out, done) = run(b"abcdef", &[], 99, 2);
        assert_eq!((out.as_str(), done.ended), ("ab", Ended::Cancelled));
    }
}
