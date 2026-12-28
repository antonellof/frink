//! Ministral 3's calls: `[TOOL_CALLS]name[ARGS]{...}`, one after the
//! other, as Mistral Large 3, Magistral and Mistral 5 write them too.
//!
//! llama.cpp reads a reply of this family with
//! `common_chat_params_init_ministral_3` (`common/parsers/ministral3.cpp`),
//! chosen by the template's own text
//! (`frink_models::chat_template::Family::Ministral3`):
//!
//! ```text
//! ["[THINK]" REASONING ("[/THINK]" | &"[TOOL_CALLS]")] ws
//! CONTENT-up-to-"[TOOL_CALLS]" ws ("[TOOL_CALLS]" NAME "[ARGS]" JSON)*
//! ```
//!
//! The first line is [`super::ReasoningFormat::Ministral3`]'s; [`Calls`]
//! reads the second. What that grammar does with a reply that does not
//! fit it, each held to libllama's answer by `crate::llama_replies`:
//!
//! - The parse stops at the first byte the grammar does not take, and
//!   what follows is dropped. That is text after a call, whitespace
//!   between two calls, a tool the request did not offer, and arguments
//!   that are not JSON.
//! - A call cut off by the end of the reply keeps the arguments it has,
//!   less trailing whitespace and an unfinished escape, so they need not
//!   be valid JSON. One cut before `[ARGS]` is complete is no call.
//! - Arguments stream as they are written. A call whose arguments turn
//!   out not to be JSON is no call in the whole reply; in a stream its
//!   start has gone out, and it gets no [`ToolCallEvent::CallEnd`].
//! - Arguments that are JSON but not an object leave the `{` every call
//!   starts with.

use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// Opens a call.
pub(crate) const CALL_OPEN: &str = "[TOOL_CALLS]";
/// Between a call's name and its arguments.
pub(crate) const ARGS: &str = "[ARGS]";
/// The thought's two markers.
pub(crate) const THINK_OPEN: &str = "[THINK]";
pub(crate) const THINK_CLOSE: &str = "[/THINK]";

/// `std::isspace` in the C locale.
pub(crate) fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

#[derive(Debug, Default)]
enum Mode {
    /// The answer, up to the first call.
    #[default]
    Text,
    /// Where a call may start: at the first opener, and right after a
    /// call.
    Call,
    /// Inside a call's arguments.
    Args(OpenCall),
    /// The grammar ended; the rest of the reply is dropped.
    Done,
}

#[derive(Debug)]
struct OpenCall {
    json: JsonReader,
    /// The arguments sent so far.
    arguments: String,
    /// Read and not sent: whitespace, which a cut-off call loses, and an
    /// escape still arriving.
    held: String,
    /// Whether the arguments are an object. Others are read, not sent.
    object: bool,
}

/// The tool-stage reader of one reply.
#[derive(Debug, Default)]
pub(crate) struct Calls {
    buffer: String,
    mode: Mode,
    /// The index of the next call.
    next: usize,
}

impl Calls {
    /// `names` are the tools the request offered.
    pub(crate) fn push<'a>(
        &mut self,
        chunk: &str,
        names: impl Iterator<Item = &'a str> + Clone,
        events: &mut Vec<ToolCallEvent>,
    ) {
        self.buffer.push_str(chunk);
        while self.step(names.clone(), events) {}
    }

    /// The reply ended.
    pub(crate) fn finish(&mut self, events: &mut Vec<ToolCallEvent>) {
        let held = std::mem::take(&mut self.buffer);
        match std::mem::replace(&mut self.mode, Mode::Done) {
            Mode::Text if !held.is_empty() => events.push(ToolCallEvent::Text(held)),
            Mode::Args(call) => events.push(ToolCallEvent::CallEnd {
                index: self.next - 1,
                arguments: call.arguments,
            }),
            Mode::Text | Mode::Call | Mode::Done => {}
        }
    }

    /// One decision. Returns whether to run again.
    fn step<'a>(
        &mut self,
        names: impl Iterator<Item = &'a str>,
        events: &mut Vec<ToolCallEvent>,
    ) -> bool {
        match &mut self.mode {
            Mode::Text => {
                let found = self.buffer.find(CALL_OPEN);
                let split = found.unwrap_or_else(|| {
                    let hold = stop_prefix_holdback(&self.buffer, &[CALL_OPEN.to_string()]);
                    floor_char_boundary(&self.buffer, self.buffer.len() - hold)
                });
                if split > 0 {
                    events.push(ToolCallEvent::Text(self.buffer.drain(..split).collect()));
                }
                if found.is_some() {
                    self.mode = Mode::Call;
                }
                found.is_some()
            }
            Mode::Call => {
                let mut arriving = false;
                for name in names {
                    let head = [CALL_OPEN, name, ARGS].concat();
                    if self.buffer.starts_with(&head) {
                        self.buffer.drain(..head.len());
                        self.mode = Mode::Args(OpenCall {
                            json: JsonReader::default(),
                            arguments: "{".to_string(),
                            held: String::new(),
                            object: false,
                        });
                        let index = self.next;
                        self.next += 1;
                        events.push(ToolCallEvent::CallStart {
                            index,
                            name: name.to_string(),
                            id: None,
                        });
                        // Upstream's mapper writes the brace with the
                        // name, before any argument has arrived.
                        events.push(ToolCallEvent::CallArguments {
                            index,
                            fragment: "{".to_string(),
                        });
                        return true;
                    }
                    arriving |= head.starts_with(&self.buffer);
                }
                if !arriving {
                    self.mode = Mode::Done;
                }
                !arriving
            }
            Mode::Args(call) => {
                let index = self.next - 1;
                let sent = call.arguments.len();
                let (read, end) = call.read(&self.buffer);
                self.buffer.drain(..read);
                if call.arguments.len() > sent {
                    events.push(ToolCallEvent::CallArguments {
                        index,
                        fragment: call.arguments[sent..].to_string(),
                    });
                }
                match end {
                    None => false,
                    Some(true) => {
                        events.push(ToolCallEvent::CallEnd {
                            index,
                            arguments: std::mem::take(&mut call.arguments),
                        });
                        self.mode = Mode::Call;
                        true
                    }
                    Some(false) => {
                        self.mode = Mode::Done;
                        true
                    }
                }
            }
            Mode::Done => {
                self.buffer.clear();
                false
            }
        }
    }
}

impl OpenCall {
    /// Reads `text` as far as the value goes. Returns the bytes read, and
    /// whether the value ended (`Some(true)`) or cannot be JSON
    /// (`Some(false)`).
    fn read(&mut self, text: &str) -> (usize, Option<bool>) {
        for (at, c) in text.char_indices() {
            let first = self.json.is_unfed();
            let step = self.json.step(c);
            if first {
                self.object = c == '{';
            }
            match step {
                Step::Hold => self.held.push(c),
                Step::Take | Step::TakeAndEnd => {
                    // The first brace went out with the name.
                    if self.object && !first {
                        self.arguments.push_str(&self.held);
                        self.arguments.push(c);
                    }
                    self.held.clear();
                }
                Step::EndBefore => return (at, Some(true)),
                Step::Fail => return (at, Some(false)),
            }
            if step == Step::TakeAndEnd {
                return (at + c.len_utf8(), Some(true));
            }
        }
        (text.len(), None)
    }
}

/// What one character did to a [`JsonReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    /// Part of the value.
    Take,
    /// Part of the value, once something after it is: whitespace, or an
    /// escape that has not ended.
    Hold,
    /// The value's last character.
    TakeAndEnd,
    /// The value ended before this character: a bare number.
    EndBefore,
    /// Not JSON.
    Fail,
}

/// Reads one JSON value a character at a time and says where it stops
/// being one, as the PEG builder's `json()` does
/// (`common/peg-parser.cpp`). That grammar takes any character in a
/// string but `"` and `\`, a raw newline included, where `serde_json`
/// does not, and a reader that resumes does not read a long argument
/// again for every token.
#[derive(Debug)]
struct JsonReader {
    /// The open containers, by their closing bracket.
    open: Vec<char>,
    at: At,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    /// The value itself, where no whitespace may come first.
    Start,
    /// A value inside a container. `first` in an array, where `]` may
    /// come instead.
    Value {
        first: bool,
    },
    /// A key. `first` in an object, where `}` may come instead.
    Key {
        first: bool,
    },
    Colon,
    /// After a member: a comma, or the container's close.
    Next,
    Str {
        key: bool,
        escape: Escape,
    },
    Number(Number),
    /// What is left of `true`, `false` or `null`.
    Literal(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    /// After the backslash.
    Open,
    /// This many hex digits to come.
    Hex(u8),
}

/// Where in `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Number {
    Minus,
    Zero,
    Int,
    Point,
    Fraction,
    Exponent,
    Sign,
    Power,
}

impl Number {
    fn step(self, c: char) -> Option<Number> {
        use Number as N;
        match (self, c) {
            (N::Minus, '0') => Some(N::Zero),
            (N::Minus, '1'..='9') | (N::Int, '0'..='9') => Some(N::Int),
            (N::Zero | N::Int, '.') => Some(N::Point),
            (N::Point | N::Fraction, '0'..='9') => Some(N::Fraction),
            (N::Zero | N::Int | N::Fraction, 'e' | 'E') => Some(N::Exponent),
            (N::Exponent, '+' | '-') => Some(N::Sign),
            (N::Exponent | N::Sign | N::Power, '0'..='9') => Some(N::Power),
            _ => None,
        }
    }

    /// Whether the number may stop before `c`. Upstream refuses one
    /// followed by any character a number is made of, so `01` is not a
    /// `0`.
    fn may_end_before(self, c: char) -> bool {
        matches!(
            self,
            Number::Zero | Number::Int | Number::Fraction | Number::Power
        ) && !matches!(c, '0'..='9' | '.' | 'e' | 'E' | '+' | '-')
    }
}

impl Default for JsonReader {
    fn default() -> Self {
        JsonReader {
            open: Vec::new(),
            at: At::Start,
        }
    }
}

/// The JSON value `text` starts with, as far as it was written, and
/// whether that is all of it. Whitespace at a cut and an unfinished
/// escape are left out, as upstream leaves them out. A number at the end
/// of `text` may still grow, so it is not whole.
pub(super) fn json_prefix(text: &str) -> (&str, bool) {
    let mut json = JsonReader::default();
    let mut end = 0;
    for (at, c) in text.char_indices() {
        match json.step(c) {
            Step::Take => end = at + c.len_utf8(),
            Step::Hold => {}
            Step::TakeAndEnd => return (&text[..at + c.len_utf8()], true),
            Step::EndBefore => return (&text[..at], true),
            Step::Fail => break,
        }
    }
    (&text[..end], false)
}

impl JsonReader {
    fn is_unfed(&self) -> bool {
        self.at == At::Start
    }

    fn step(&mut self, c: char) -> Step {
        match self.at {
            At::Str { key, escape } => self.string(c, key, escape),
            At::Number(number) => match number.step(c) {
                Some(next) => self.go(At::Number(next)),
                None if !number.may_end_before(c) => Step::Fail,
                None if self.open.is_empty() => Step::EndBefore,
                None => {
                    self.at = At::Next;
                    self.step(c)
                }
            },
            At::Literal(rest) => match rest.strip_prefix(c) {
                Some("") => self.value_ended(),
                Some(rest) => self.go(At::Literal(rest)),
                None => Step::Fail,
            },
            At::Start => self.value(c),
            _ if is_c_space(c) => Step::Hold,
            At::Value { first: true } if c == ']' => self.close(c),
            At::Value { .. } => self.value(c),
            At::Key { first: true } if c == '}' => self.close(c),
            At::Key { .. } if c == '"' => self.go(At::Str {
                key: true,
                escape: Escape::None,
            }),
            At::Colon if c == ':' => self.go(At::Value { first: false }),
            At::Next if c == ',' => self.go(match self.open.last() {
                Some('}') => At::Key { first: false },
                _ => At::Value { first: false },
            }),
            At::Next => self.close(c),
            At::Key { .. } | At::Colon => Step::Fail,
        }
    }

    fn go(&mut self, at: At) -> Step {
        self.at = at;
        Step::Take
    }

    fn value(&mut self, c: char) -> Step {
        let at = match c {
            '{' => {
                self.open.push('}');
                At::Key { first: true }
            }
            '[' => {
                self.open.push(']');
                At::Value { first: true }
            }
            '"' => At::Str {
                key: false,
                escape: Escape::None,
            },
            '-' => At::Number(Number::Minus),
            '0' => At::Number(Number::Zero),
            '1'..='9' => At::Number(Number::Int),
            't' => At::Literal("rue"),
            'f' => At::Literal("alse"),
            'n' => At::Literal("ull"),
            _ => return Step::Fail,
        };
        self.go(at)
    }

    fn close(&mut self, c: char) -> Step {
        if self.open.last() != Some(&c) {
            return Step::Fail;
        }
        self.open.pop();
        self.value_ended()
    }

    fn value_ended(&mut self) -> Step {
        self.at = At::Next;
        if self.open.is_empty() {
            Step::TakeAndEnd
        } else {
            Step::Take
        }
    }

    fn string(&mut self, c: char, key: bool, escape: Escape) -> Step {
        let (escape, step) = match (escape, c) {
            (Escape::None, '"') if key => return self.go(At::Colon),
            (Escape::None, '"') => return self.value_ended(),
            (Escape::None, '\\') => (Escape::Open, Step::Hold),
            (Escape::None, c) if is_c_space(c) => (Escape::None, Step::Hold),
            (Escape::None, _) => (Escape::None, Step::Take),
            (Escape::Open, 'u') => (Escape::Hex(4), Step::Hold),
            (Escape::Open, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {
                (Escape::None, Step::Take)
            }
            (Escape::Hex(1), c) if c.is_ascii_hexdigit() => (Escape::None, Step::Take),
            (Escape::Hex(left), c) if c.is_ascii_hexdigit() => (Escape::Hex(left - 1), Step::Hold),
            _ => return Step::Fail,
        };
        self.at = At::Str { key, escape };
        step
    }
}
