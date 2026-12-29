//! Olala's channels, and the head of its calls.
//!
//! A turn is `<|channel_start|>NAME<|content|>TEXT<|channel_end|>` for each
//! of `analysis` (the thought, which the prompt opens), `final` (the
//! answer) and `tools` (`common/parsers/olala.cpp`):
//!
//! ```text
//! <toolcalls><call id="ID"><name>NAME</name><arguments>{…}</arguments></call></toolcalls>
//! ```
//!
//! [`Channels`] takes the first two apart and hands the third on with its
//! header, which is what tells a call from markup in the answer.
//! [`super::headed`] reads the calls.

use super::headed::Dialect;
use super::reasoning::{BlockState, ReasoningDelta};
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// What opens the turn, at the end of the prompt.
pub(crate) const PROMPT: &str = "<|im_start|>assistant";
const CHANNEL_OPEN: &str = "<|channel_start|>";
const CONTENT: &str = "<|content|>";
pub(crate) const CHANNEL_CLOSE: &str = "<|channel_end|>";
pub(crate) const ANALYSIS_OPEN: &str = "<|channel_start|>analysis<|content|>";
pub(crate) const FINAL_OPEN: &str = "<|channel_start|>final<|content|>";
/// What a continued answer stands after.
pub(crate) const ANALYSIS_TO_FINAL: &str = "<|channel_end|><|channel_start|>final<|content|>";

pub(crate) const TOOLS_OPEN: &str = "<|channel_start|>tools<|content|>";
pub(crate) const LIST_OPEN: &str = "<toolcalls>";
pub(crate) const LIST_CLOSE: &str = "</toolcalls>";
/// The id is between this and the next quote.
pub(crate) const CALL_OPEN: &str = "<call id=\"";
pub(crate) const CALL_CLOSE: &str = "</call>";
pub(crate) const NAME: (&str, &str) = ("<name>", "</name>");
pub(crate) const ARGS: (&str, &str) = ("<arguments>", "</arguments>");

/// The templates upstream reads with its Olala parser (`common/chat.cpp`).
pub(crate) fn is_olala_template(source: &str) -> bool {
    source.contains(CHANNEL_OPEN) && source.contains(LIST_OPEN)
}

pub(crate) static DIALECT: Dialect = Dialect {
    markers: &[
        TOOLS_OPEN,
        LIST_OPEN,
        LIST_CLOSE,
        CALL_OPEN,
        CALL_CLOSE,
        ARGS.0,
        ARGS.1,
        CHANNEL_CLOSE,
    ],
    openers: &[TOOLS_OPEN],
    call_open: CALL_OPEN,
    args: ARGS.0,
    last: Some(CHANNEL_CLOSE),
    read_head: |head| {
        let (id, rest) = head.split_once('"').unwrap_or(("", head));
        let name = rest.split_once(NAME.0).map_or("", |(_, name)| name);
        let name = name.split_once(NAME.1).map_or(name, |(name, _)| name);
        (name, Some(id).filter(|id| !id.is_empty()))
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Between,
    Thought,
    Answer,
    /// From the calls on, which is the tool reader's.
    Calls,
}

/// Splits a reply into its thought and its answer.
#[derive(Debug, Clone)]
pub(crate) struct Channels {
    at: At,
    buffer: String,
    /// `reasoning_format: "none"`: the thought stays in the answer with its
    /// markers, after what the prompt wrote of it, which is sent first.
    kept: Option<String>,
}

impl Channels {
    /// `open` when the prompt ends inside a thought.
    pub(crate) fn new(open: bool) -> Self {
        Channels {
            at: if open { At::Thought } else { At::Between },
            buffer: String::new(),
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

    /// What was held against a marker that never came. Between two channels
    /// that is a header cut off, which is no text.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        let mut out = self.start();
        let held = std::mem::take(&mut self.buffer);
        match self.at {
            At::Between => {}
            At::Thought => self.thought(&held, &mut out),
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
                out.content += &std::mem::take(&mut self.buffer);
                false
            }
            At::Thought | At::Answer => {
                let (text, closed) = self.until(CHANNEL_CLOSE);
                if self.at == At::Answer {
                    out.content += &text;
                } else {
                    self.thought(&text, out);
                    if closed && self.kept.is_some() {
                        out.content += CHANNEL_CLOSE;
                    }
                }
                if closed {
                    self.buffer.drain(..CHANNEL_CLOSE.len());
                    self.at = At::Between;
                }
                closed
            }
            At::Between => {
                // Text in no channel, which upstream fails.
                let (text, opened) = self.until(CHANNEL_OPEN);
                out.content += &text;
                let Some(name) = self.buffer.find(CONTENT).filter(|_| opened) else {
                    return false;
                };
                let header = &self.buffer[..name + CONTENT.len()];
                self.at = match header {
                    ANALYSIS_OPEN => At::Thought,
                    TOOLS_OPEN => At::Calls,
                    _ => At::Answer,
                };
                match self.at {
                    At::Calls => {}
                    At::Thought => {
                        if self.kept.is_some() {
                            out.content += header;
                        }
                        self.buffer.drain(..name + CONTENT.len());
                    }
                    _ => {
                        self.buffer.drain(..name + CONTENT.len());
                    }
                }
                true
            }
        }
    }

    /// Takes the text before `marker`, or all that cannot be its start, and
    /// says whether the marker is there.
    fn until(&mut self, marker: &str) -> (String, bool) {
        let found = self.buffer.find(marker);
        let end = found.unwrap_or_else(|| {
            let held = stop_prefix_holdback(&self.buffer, &[marker.to_string()]);
            floor_char_boundary(&self.buffer, self.buffer.len() - held)
        });
        (self.buffer.drain(..end).collect(), found.is_some())
    }
}
