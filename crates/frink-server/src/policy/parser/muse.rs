//! Muse Glimmer's and Muse Spark's messages.
//!
//! A turn is messages, each with the one it is for in its header
//! (`common/parsers/muse.cpp`):
//!
//! ```text
//! <|start|>assistant to=self<|message|>THOUGHT<|eom|>
//! <|start|>assistant to=commentary<|message|>PREAMBLE<|eom|>
//! <|start|>assistant to=user<|message|>ANSWER
//! <|start|>assistant to=NAME<|message|><atem:function_calls>
//! <atem:invoke name="NAME">
//! <atem:parameter name="KEY">VALUE</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls>
//! ```
//!
//! The prompt ends in the first `<|start|>assistant`. Nothing follows a
//! call but another call, and nothing follows the answer but calls.
//!
//! [`Messages`] takes the text apart and hands the calls on from the first
//! one's header, which is what tells a call from markup in the answer.
//! [`super::tool_call`] reads them. The grammar a call is sampled under is
//! spelled from the same literals (`crate::tool_grammar`).

use super::reasoning::{BlockState, ReasoningDelta};
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// What the generation prompt ends in, and every message starts with.
pub(crate) const PROMPT: &str = "<|start|>assistant";
/// Ends the header.
pub(crate) const MESSAGE: &str = "<|message|>";
/// Ends every message but the turn's last.
pub(crate) const END: &str = "<|eom|>";
/// Whom a message is for, which the header may leave out of the answer's.
pub(crate) const TO: &str = " to=";
pub(crate) const THOUGHT: &str = "self";
pub(crate) const PREAMBLE: &str = "commentary";
pub(crate) const ANSWER: &str = "user";

pub(crate) const THOUGHT_OPEN: &str = "<|start|>assistant to=self<|message|>";
/// What a continued answer stands after.
pub(crate) const THOUGHT_TO_ANSWER: &str = "<|eom|><|start|>assistant to=user<|message|>";
/// The tool's name follows.
pub(crate) const CALL_OPEN: &str = "<|start|>assistant to=";
pub(crate) const BLOCK: (&str, &str) = ("<atem:function_calls>", "</atem:function_calls>");
pub(crate) const INVOKE: (&str, &str) = ("<atem:invoke", "</atem:invoke>");
pub(crate) const PARAM: (&str, &str) = ("<atem:parameter", "</atem:parameter>");

/// The templates upstream reads with its Muse parser (`common/chat.cpp`).
pub(crate) fn is_muse_template(source: &str) -> bool {
    source.contains(BLOCK.0) && source.contains(END)
}

/// The tool whose call `text` begins with the whole header of.
pub(crate) fn called(text: &str) -> Option<&str> {
    let (name, _) = text.strip_prefix(CALL_OPEN)?.split_once(MESSAGE)?;
    Some(name)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Header,
    Thought,
    Preamble,
    Answer,
    /// Past the answer's end, where only a call is read.
    Answered,
    /// From the first call on, which is the tool reader's.
    Calls,
}

/// Splits a reply into its thought and its answer.
#[derive(Debug, Clone)]
pub(crate) struct Messages {
    at: At,
    buffer: String,
    /// `reasoning_format: "none"`: the thought goes into the answer.
    kept: bool,
}

impl Messages {
    /// `open` when the prompt ends inside a thought. Otherwise it ends in
    /// [`PROMPT`], which the first header is read with.
    pub(crate) fn new(open: bool) -> Self {
        let (at, buffer) = if open {
            (At::Thought, String::new())
        } else {
            (At::Header, PROMPT.to_string())
        };
        Messages {
            at,
            buffer,
            kept: false,
        }
    }

    pub(crate) fn keep(&mut self) {
        self.kept = true;
    }

    pub(crate) fn block_state(&self) -> BlockState {
        match self.at {
            At::Header | At::Answered => BlockState::Between,
            At::Thought => BlockState::Reasoning,
            At::Preamble | At::Answer | At::Calls => BlockState::Answer,
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) -> ReasoningDelta {
        self.buffer.push_str(chunk);
        let mut out = ReasoningDelta::default();
        while self.step(&mut out) {}
        out
    }

    /// What was held against a marker that never came. A header cut off is
    /// no text.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        let held = std::mem::take(&mut self.buffer);
        match self.at {
            At::Header | At::Answered => {}
            _ => self.text(&held, &mut out),
        }
        out
    }

    fn text(&self, text: &str, out: &mut ReasoningDelta) {
        match self.at {
            At::Thought if !self.kept => out.reasoning += text,
            _ => out.content += text,
        }
    }

    /// One step, and whether another may follow.
    fn step(&mut self, out: &mut ReasoningDelta) -> bool {
        match self.at {
            At::Calls => {
                out.content += &std::mem::take(&mut self.buffer);
                false
            }
            At::Thought | At::Preamble | At::Answer => {
                let (text, closed) = self.until(END);
                self.text(&text, out);
                if closed {
                    self.buffer.drain(..END.len());
                    self.at = match self.at {
                        At::Answer => At::Answered,
                        _ => At::Header,
                    };
                }
                closed
            }
            At::Header | At::Answered => {
                let (text, opened) = self.until(PROMPT);
                // Text in no message, which upstream fails.
                if self.at == At::Header {
                    out.content += &text;
                }
                opened && self.header()
            }
        }
    }

    /// Reads the header the buffer begins with, once it is whole.
    fn header(&mut self) -> bool {
        let rest = &self.buffer[PROMPT.len()..];
        let Some((to, len)) = recipient(rest) else {
            return false;
        };
        let next = match to {
            THOUGHT => At::Thought,
            PREAMBLE => At::Preamble,
            ANSWER => At::Answer,
            _ => At::Calls,
        };
        if next == At::Calls {
            self.at = next;
            return true;
        }
        self.buffer.drain(..PROMPT.len() + len);
        if self.at == At::Header {
            self.at = next;
        }
        true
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

/// Whom a message is for, and how long its header is after
/// [`PROMPT`]. `None` while more of it may arrive. Text with no header,
/// which upstream fails, is the answer.
fn recipient(rest: &str) -> Option<(&str, usize)> {
    if rest.starts_with(MESSAGE) {
        return Some((ANSWER, MESSAGE.len()));
    }
    if MESSAGE.starts_with(rest) || TO.starts_with(rest) {
        return None;
    }
    let Some(name) = rest.strip_prefix(TO) else {
        return Some((ANSWER, 0));
    };
    let end = name.find(|c: char| c.is_whitespace() || c == '<')?;
    let (name, after) = name.split_at(end);
    if after.starts_with(MESSAGE) {
        Some((name, TO.len() + end + MESSAGE.len()))
    } else if MESSAGE.starts_with(after) {
        None
    } else {
        Some((ANSWER, 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_is_read_once_it_is_whole() {
        for (rest, read) in [
            ("", None),
            ("<|mess", None),
            ("<|message|>Hi", Some((ANSWER, 11))),
            (" t", None),
            (" to=sel", None),
            (" to=self<|mess", None),
            (" to=self<|message|>", Some((THOUGHT, 19))),
            (" to=f.g<|message|>", Some(("f.g", 18))),
            ("Hello", Some((ANSWER, 0))),
            (" to=you and me", Some((ANSWER, 0))),
            (" to=a<b", Some((ANSWER, 0))),
        ] {
            assert_eq!(recipient(rest), read, "{rest:?}");
        }
    }
}
