//! Gemma 4's markers and the spelling of its calls.
//!
//! ```text
//! <|tool_call>call:NAME{k:v,k:v}<tool_call|>
//! ```
//!
//! The arguments are the template's `format_argument`: a string is
//! wrapped in [`QUOTE`], a key is bare or quoted, and the rest is as in
//! JSON. [`super::tool_call`] reads a call with these, and
//! `crate::tool_grammar` writes the grammar of one from them.
//! [`Thoughts`] reads what comes before the calls.

use super::reasoning::{BlockState, ReasoningDelta};
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// Opens and closes the call block.
pub(crate) const BLOCK_OPEN: &str = "<|tool_call>";
pub(crate) const BLOCK_CLOSE: &str = "<tool_call|>";
/// Introduces the function's name inside the block.
pub(crate) const CALL_KEY: &str = "call:";
/// Wrap the argument list.
pub(crate) const ARGS_OPEN: &str = "{";
pub(crate) const ARGS_CLOSE: &str = "}";
/// Between two pairs, and between a key and its value.
pub(crate) const PAIR_SEPARATOR: &str = ",";
pub(crate) const KEY_SEPARATOR: &str = ":";
/// What a STRING value is wrapped in. Gemma spells its own quote
/// this way; a `"` is an ordinary character inside one.
pub(crate) const QUOTE: &str = "<|\"|>";

/// What opens the turn, at the end of the prompt.
pub(crate) const PROMPT: &str = "<|turn>model\n";

/// Around a thought.
pub(crate) const CHANNEL_OPEN: &str = "<|channel>";
pub(crate) const CHANNEL_CLOSE: &str = "<channel|>";

/// The templates upstream reads with its Gemma 4 parser
/// (`common/chat.cpp`).
pub(crate) fn is_gemma_template(source: &str) -> bool {
    source.contains(frink_models::chat_template::GEMMA4)
}

/// Where the call at the start of `text` closes: a closer inside a
/// string is text.
pub(crate) fn call_end(text: &str) -> Option<usize> {
    let mut at = 0;
    loop {
        let rest = &text[at..];
        let close = rest.find(BLOCK_CLOSE)?;
        match rest.find(QUOTE) {
            Some(open) if open < close => {
                let text = open + QUOTE.len();
                at += text + rest[text..].find(QUOTE)? + QUOTE.len();
            }
            _ => return Some(at + close),
        }
    }
}

/// The key `text` starts with, and what follows its `:`. `Err` is a key
/// cut off.
pub(crate) fn key(text: &str) -> Result<(&str, &str), &str> {
    for quote in [QUOTE, "\"", "'"] {
        if let Some(quoted) = text.strip_prefix(quote) {
            let (name, rest) = quoted.split_once(quote).ok_or(quoted)?;
            let rest = rest.trim_start();
            return match rest.strip_prefix(KEY_SEPARATOR) {
                Some(value) => Ok((name, value)),
                None => Err(name),
            };
        }
    }
    if QUOTE.starts_with(text) {
        return Err("");
    }
    let (name, value) = text.split_once(KEY_SEPARATOR).ok_or(text)?;
    Ok((name.trim(), value))
}

/// What follows [`CHANNEL_OPEN`] when the channel is a thought.
const THOUGHT: &str = "thought";

/// Where a reply stands between its thoughts, its text and its calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum At {
    /// Nothing but thoughts so far, or a thought just closed.
    #[default]
    Between,
    Text,
    /// `begun` once a byte that is not whitespace was read: the
    /// whitespace after the opener is the opener's.
    Thought {
        begun: bool,
    },
    /// From the first call on, which is the tool reader's.
    Calls,
}

/// Splits the thoughts off a reply: upstream's grammar for a turn is
/// thoughts and text in any order, and then calls. A call may begin
/// before the thought is closed.
#[derive(Debug, Clone, Default)]
pub(crate) struct Thoughts {
    at: At,
    buffer: String,
}

impl Thoughts {
    /// `open` when the prompt ends inside a thought.
    pub(crate) fn new(open: bool) -> Self {
        Thoughts {
            at: match open {
                true => At::Thought { begun: false },
                false => At::Between,
            },
            buffer: String::new(),
        }
    }

    pub(crate) fn block_state(&self) -> BlockState {
        match self.at {
            At::Between => BlockState::Between,
            At::Thought { .. } => BlockState::Reasoning,
            At::Text | At::Calls => BlockState::Answer,
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) -> ReasoningDelta {
        self.buffer.push_str(chunk);
        let mut out = ReasoningDelta::default();
        while self.step(&mut out) {}
        out
    }

    /// What was held against a marker that never came. The start of a
    /// thought's opener is dropped, as upstream drops it.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        let held = std::mem::take(&mut self.buffer);
        match self.at {
            At::Thought { .. } => out.reasoning = held,
            _ if held.starts_with(CHANNEL_OPEN) => {}
            _ => out.content = held,
        }
        out
    }

    /// One step, and whether another may follow.
    fn step(&mut self, out: &mut ReasoningDelta) -> bool {
        match self.at {
            At::Calls => {
                out.content += &std::mem::take(&mut self.buffer);
                false
            }
            At::Thought { begun: false } => {
                let blank = self.buffer.len() - self.buffer.trim_start().len();
                self.buffer.drain(..blank);
                let begun = !self.buffer.is_empty();
                self.at = At::Thought { begun };
                begun
            }
            At::Thought { begun: true } => {
                let (thought, marker) = self.until(&[CHANNEL_CLOSE, BLOCK_OPEN]);
                out.reasoning += &thought;
                match marker {
                    None => return false,
                    Some(CHANNEL_CLOSE) => {
                        self.buffer.drain(..CHANNEL_CLOSE.len());
                        self.at = At::Between;
                    }
                    Some(_) => self.at = At::Calls,
                }
                true
            }
            At::Between | At::Text => {
                let (text, marker) = self.until(&[CHANNEL_OPEN, CHANNEL_CLOSE, BLOCK_OPEN]);
                self.text(&text, out);
                match marker {
                    None => return false,
                    Some(CHANNEL_CLOSE) => {
                        self.buffer.drain(..CHANNEL_CLOSE.len());
                    }
                    Some(CHANNEL_OPEN) => return self.channel(out),
                    Some(_) => self.at = At::Calls,
                }
                true
            }
        }
    }

    /// The channel the buffer starts with. Openers before a thought's
    /// are stray ones. Any other channel is text.
    fn channel(&mut self, out: &mut ReasoningDelta) -> bool {
        let name = self.buffer.trim_start_matches(CHANNEL_OPEN);
        if let Some(thought) = name.strip_prefix(THOUGHT) {
            self.buffer = thought.to_string();
            self.at = At::Thought { begun: false };
            return true;
        }
        if THOUGHT.starts_with(name) || CHANNEL_OPEN.starts_with(name) {
            return false;
        }
        let openers: String = self
            .buffer
            .drain(..self.buffer.len() - name.len())
            .collect();
        self.text(&openers, out);
        true
    }

    fn text(&mut self, text: &str, out: &mut ReasoningDelta) {
        if !text.is_empty() {
            out.content += text;
            self.at = At::Text;
        }
    }

    /// Takes the text before the first of `markers`, which is named, or
    /// all that cannot be the start of one.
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
        (self.buffer.drain(..end).collect(), found.map(|f| f.1))
    }
}
