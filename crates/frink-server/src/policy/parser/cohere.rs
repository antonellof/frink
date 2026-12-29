//! Cohere's blocks: a thought, then an answer or calls, each in markers of
//! its own (`common/parsers/cohere2moe.cpp`):
//!
//! ```text
//! <|START_THINKING|>…<|END_THINKING|><|START_TEXT|>…<|END_TEXT|>
//! <|START_THINKING|>…<|END_THINKING|><|START_ACTION|>[{…}]<|END_ACTION|>
//! ```
//!
//! Command R7B says `RESPONSE` for `TEXT`. [`Blocks`] takes the thought and
//! the answer out of their markers and hands the calls on in theirs, for the
//! reader of JSON lists ([`super::json_list`]).

use super::json_list::{closer_at, Wrapper};
use super::reasoning::{BlockState, ReasoningDelta, ReasoningFormat};
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

pub(crate) const THOUGHT: (&str, &str) = ("<|START_THINKING|>", "<|END_THINKING|>");
pub(crate) const ACTION: (&str, &str) = ("<|START_ACTION|>", "<|END_ACTION|>");
const TEXT: (&str, &str) = ("<|START_TEXT|>", "<|END_TEXT|>");
const RESPONSE: (&str, &str) = ("<|START_RESPONSE|>", "<|END_RESPONSE|>");
/// What a continued answer of the template with `TEXT` stands after.
pub(crate) const THOUGHT_TO_TEXT: &str = "<|END_THINKING|><|START_TEXT|>";
const TURN_CLOSE: &str = "<|END_OF_TURN_TOKEN|>";

/// Which of the two a template is, if one.
pub(crate) fn of_template(source: &str) -> Option<ReasoningFormat> {
    let has = |text: &str| source.contains(text);
    if !has(ACTION.0) {
        None
    } else if has(TEXT.0) {
        Some(ReasoningFormat::Cohere2)
    } else {
        has(RESPONSE.0).then_some(ReasoningFormat::CommandR7b)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// Before, between and after the blocks. Text here is the answer's: a
    /// continued one stands in no markers.
    Between,
    Thought,
    Answer,
    Calls,
}

/// Splits a reply into its thought and its answer.
#[derive(Debug, Clone)]
pub(crate) struct Blocks {
    at: At,
    buffer: String,
    answer: (&'static str, &'static str),
    /// What ends a thought. Upstream's own parser for `TEXT` has the next
    /// block end one too.
    ends: &'static [&'static str],
    /// `reasoning_format: "none"`: the thought stays in the answer with its
    /// markers, after what the prompt wrote of it, which is sent first.
    kept: Option<String>,
}

impl Blocks {
    /// `open` when the prompt ends inside a thought.
    pub(crate) fn new(format: ReasoningFormat, open: bool) -> Self {
        let (answer, ends): (_, &[_]) = match format {
            ReasoningFormat::CommandR7b => (RESPONSE, &[THOUGHT.1]),
            _ => (TEXT, &[THOUGHT.1, TEXT.0, ACTION.0]),
        };
        Blocks {
            at: if open { At::Thought } else { At::Between },
            buffer: String::new(),
            answer,
            ends,
            kept: None,
        }
    }

    pub(crate) fn keep(&mut self, prefix: String) {
        self.kept = Some(prefix);
    }

    pub(crate) fn block_state(&self) -> BlockState {
        match self.at {
            At::Between => BlockState::Between,
            At::Thought => BlockState::Reasoning,
            At::Answer | At::Calls => BlockState::Answer,
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) -> ReasoningDelta {
        self.buffer.push_str(chunk);
        let mut out = self.start();
        while self.step(&mut out) {}
        out
    }

    /// What was held against a marker that never came. Between two blocks
    /// that is a marker cut off, which is no text.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        let mut out = self.start();
        let held = std::mem::take(&mut self.buffer);
        match self.at {
            At::Thought => self.thought(&held, &mut out),
            At::Between => {}
            At::Answer | At::Calls => out.content += &held,
        }
        out
    }

    fn start(&mut self) -> ReasoningDelta {
        ReasoningDelta {
            content: self.kept.as_mut().map(std::mem::take).unwrap_or_default(),
            ..ReasoningDelta::default()
        }
    }

    fn thought(&self, text: &str, out: &mut ReasoningDelta) {
        match self.kept {
            Some(_) => out.content += text,
            None => out.reasoning += text,
        }
    }

    /// One step, and whether another may follow.
    fn step(&mut self, out: &mut ReasoningDelta) -> bool {
        match self.at {
            At::Calls => {
                let close = Wrapper::Cohere.tags().1;
                let Some(at) = closer_at(&self.buffer, close) else {
                    return false;
                };
                out.content.extend(self.buffer.drain(..at + close.len()));
                self.at = At::Between;
            }
            At::Thought => {
                let (text, marker) = self.until(self.ends);
                self.thought(&text, out);
                let Some(marker) = marker else {
                    return false;
                };
                self.at = At::Between;
                if marker == THOUGHT.1 {
                    self.buffer.drain(..marker.len());
                    if self.kept.is_some() {
                        out.content += marker;
                    }
                }
            }
            At::Answer => {
                // A call begun in an answer that was not closed is one:
                // its grammar held it to be.
                let (text, marker) = self.until(&[self.answer.1, ACTION.0]);
                out.content += &text;
                match marker {
                    None => return false,
                    Some(ACTION_OPEN) => self.at = At::Calls,
                    Some(marker) => {
                        self.buffer.drain(..marker.len());
                        self.at = At::Between;
                    }
                }
            }
            At::Between => {
                let (open, close) = self.answer;
                let (text, marker) = self.until(&[THOUGHT.0, open, close, ACTION.0, TURN_CLOSE]);
                out.content += &text;
                let Some(marker) = marker else {
                    return false;
                };
                if marker == ACTION.0 {
                    self.at = At::Calls;
                    return true;
                }
                self.buffer.drain(..marker.len());
                if marker == THOUGHT.0 {
                    self.at = At::Thought;
                    if self.kept.is_some() {
                        out.content += marker;
                    }
                } else if marker == open {
                    self.at = At::Answer;
                }
            }
        }
        true
    }

    /// Takes the text before the first of `markers`, or all that cannot be
    /// the start of one, and says which is there.
    fn until(&mut self, markers: &[&'static str]) -> (String, Option<&'static str>) {
        let found = markers
            .iter()
            .filter_map(|marker| Some((self.buffer.find(marker)?, *marker)))
            .min();
        let end = found.map_or_else(
            || {
                let markers: Vec<String> = markers.iter().map(|m| m.to_string()).collect();
                let held = stop_prefix_holdback(&self.buffer, &markers);
                floor_char_boundary(&self.buffer, self.buffer.len() - held)
            },
            |(at, _)| at,
        );
        (
            self.buffer.drain(..end).collect(),
            found.map(|(_, marker)| marker),
        )
    }
}

/// [`ACTION`]'s opener as a pattern.
const ACTION_OPEN: &str = ACTION.0;
