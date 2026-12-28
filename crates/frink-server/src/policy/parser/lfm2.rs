//! LFM2's and LFM2.5's calls, written like Python:
//! `<|tool_call_start|>[name(key='text', other=3), …]<|tool_call_end|>`.
//!
//! llama.cpp reads them with `common_chat_params_init_lfm2`
//! (`common/parsers/lfm2.cpp`) and `python_style_tool_calls`
//! (`common/chat-peg-parser.cpp`), which hand the arguments on as JSON:
//! `'a'` is `"a"`, `True` is `true` and `None` is `null`. A call to a tool
//! that was not offered is a call there, and so it is here.
//!
//! llama.cpp answers a reply that does not fit with an error. Here such a
//! reply is read for what is in it: space where that grammar has none is
//! skipped, text after the calls is text, and a call whose arguments cannot
//! be read ends there with them open.

use super::json_args::{is_c_space, JsonReader, Step};
use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// Opens the list of calls.
pub(crate) const CALL_OPEN: &str = "<|tool_call_start|>";
/// Closes it.
pub(crate) const CALL_CLOSE: &str = "<|tool_call_end|>";

/// The templates upstream reads with this parser (`common/chat.cpp`): LFM2
/// lists its tools between two markers, LFM2.5 after plain text.
pub(crate) fn is_lfm2_template(source: &str) -> bool {
    let marked = ["<|tool_list_start|>", "<|tool_list_end|>"]
        .iter()
        .all(|marker| source.contains(marker));
    marked || source.contains("List of tools: ")
}

/// Whether `name` is one a call may have without being offered.
fn is_identifier(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
}

/// A Python value as it arrives, handed on as JSON.
#[derive(Debug, Default)]
struct PythonValue {
    json: JsonReader,
    /// The quote of the open string.
    quote: Option<char>,
    /// An escape in it that has not ended.
    escape: String,
    /// What is left of `True`, `False` or `None`, and of its JSON.
    word: Option<(&'static str, &'static str)>,
}

impl PythonValue {
    /// Reads one character into `out`. A failed one leaves `out` as it was.
    fn step(&mut self, c: char, out: &mut String) -> Step {
        let mut utf8 = [0; 4];
        if let Some((python, json)) = self.word {
            if !python.starts_with(c) {
                return Step::Fail;
            }
            let (this, rest) = json.split_at(1);
            self.word = Some((&python[1..], rest)).filter(|(left, _)| !left.is_empty());
            return self.write(this, out);
        }
        let Some(quote) = self.quote else {
            return match c {
                '\'' | '"' => {
                    let step = self.write("\"", out);
                    if step != Step::Fail {
                        self.quote = Some(c);
                    }
                    step
                }
                'T' => self.begin_word(("rue", "rue"), "t", out),
                'F' => self.begin_word(("alse", "alse"), "f", out),
                'N' => self.begin_word(("one", "ull"), "n", out),
                _ => self.write(c.encode_utf8(&mut utf8), out),
            };
        };
        if !self.escape.is_empty() {
            self.escape.push(c);
            let whole = match self.escape.as_bytes() {
                [_, b'u', hex @ ..] => match hex.last() {
                    Some(digit) if !digit.is_ascii_hexdigit() => return Step::Fail,
                    _ => hex.len() == 4,
                },
                _ => true,
            };
            if !whole {
                return Step::Hold;
            }
            let escape = std::mem::take(&mut self.escape);
            return match (quote, c) {
                ('\'', '\'') if escape.len() == 2 => self.write("'", out),
                // Upstream's string takes its own quote after a backslash,
                // not the other one.
                ('\'', '"') => Step::Fail,
                _ => self.write(&escape, out),
            };
        }
        match c {
            '\\' => {
                self.escape.push(c);
                Step::Hold
            }
            _ if c == quote => {
                self.quote = None;
                self.write("\"", out)
            }
            '"' => self.write("\\\"", out),
            // A raw control character has to be escaped in JSON.
            '\0'..='\x1f' => {
                let quoted = serde_json::Value::from(c.to_string()).to_string();
                self.write(&quoted[1..quoted.len() - 1], out)
            }
            _ => self.write(c.encode_utf8(&mut utf8), out),
        }
    }

    fn begin_word(
        &mut self,
        rest: (&'static str, &'static str),
        first: &str,
        out: &mut String,
    ) -> Step {
        self.word = Some(rest);
        self.write(first, out)
    }

    /// Hands JSON on, if it is that. Whitespace is part of a value here.
    fn write(&mut self, json: &str, out: &mut String) -> Step {
        let mut last = Step::Take;
        for c in json.chars() {
            last = self.json.step(c);
            if matches!(last, Step::Fail | Step::EndBefore) {
                return last;
            }
        }
        out.push_str(json);
        match last {
            Step::Hold => Step::Take,
            step => step,
        }
    }
}

#[derive(Debug, Default)]
enum Mode {
    /// Text, up to the opener of a list.
    #[default]
    Text,
    /// Before the list's bracket.
    Bracket,
    /// At a call's name.
    Name,
    /// Inside the parentheses, at an argument's name or the end.
    Key,
    /// After an argument's `=`.
    Value(PythonValue),
    /// After an argument.
    Next,
    /// After a call.
    Called,
    /// After the list.
    Closer,
    /// After something that is no call: nothing is text up to the closer.
    Broken,
}

/// The tool-stage reader of one reply.
#[derive(Debug, Default)]
pub(crate) struct Calls {
    buffer: String,
    mode: Mode,
    /// Whether nothing but space came since a list, which is no text.
    after_list: bool,
    /// The index of the next call.
    next: usize,
    /// The open call's arguments, as sent.
    arguments: Option<String>,
}

impl Calls {
    /// `offered` tells the tools of the request.
    pub(crate) fn push(
        &mut self,
        chunk: &str,
        offered: impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) {
        self.buffer.push_str(chunk);
        let text = std::mem::take(&mut self.buffer);
        let mut rest = text.as_str();
        while self.step(&mut rest, &offered, events) {}
        self.buffer = rest.to_string();
    }

    /// The reply ended.
    pub(crate) fn finish(&mut self, events: &mut Vec<ToolCallEvent>) {
        let held = std::mem::take(&mut self.buffer);
        let blank = self.after_list && held.trim().is_empty();
        if matches!(self.mode, Mode::Text) && !held.is_empty() && !blank {
            events.push(ToolCallEvent::Text(held));
        }
        self.end_call(events);
    }

    /// Sends more of the open call's arguments.
    fn send(&mut self, fragment: String, events: &mut Vec<ToolCallEvent>) {
        if let (Some(arguments), false) = (&mut self.arguments, fragment.is_empty()) {
            arguments.push_str(&fragment);
            let index = self.next - 1;
            events.push(ToolCallEvent::CallArguments { index, fragment });
        }
    }

    fn end_call(&mut self, events: &mut Vec<ToolCallEvent>) {
        if let Some(arguments) = self.arguments.take() {
            let index = self.next - 1;
            events.push(ToolCallEvent::CallEnd { index, arguments });
        }
    }

    /// One decision. Returns whether to run again.
    fn step(
        &mut self,
        rest: &mut &str,
        offered: &impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) -> bool {
        match &mut self.mode {
            Mode::Text => return self.step_text(rest, events),
            Mode::Broken => return self.step_broken(rest, events),
            Mode::Value(value) => {
                if value.json.is_unfed() {
                    *rest = rest.trim_start_matches(is_c_space);
                }
                let mut fragment = String::new();
                let mut end = None;
                for (at, c) in rest.char_indices() {
                    match value.step(c, &mut fragment) {
                        Step::Take | Step::Hold => {}
                        Step::TakeAndEnd => end = Some((at + c.len_utf8(), Mode::Next)),
                        Step::EndBefore => end = Some((at, Mode::Next)),
                        Step::Fail => end = Some((at, Mode::Broken)),
                    }
                    if end.is_some() {
                        break;
                    }
                }
                let going = end.is_some();
                if let Some((at, mode)) = end {
                    *rest = &rest[at..];
                    self.mode = mode;
                } else {
                    *rest = "";
                }
                self.send(fragment, events);
                return going;
            }
            _ => {}
        }
        *rest = rest.trim_start_matches(is_c_space);
        let Some(first) = rest.chars().next() else {
            return false;
        };
        let taken = &rest[first.len_utf8()..];
        self.mode = match (&self.mode, first) {
            (Mode::Bracket, '[') | (Mode::Called, ',') => {
                *rest = taken;
                Mode::Name
            }
            (Mode::Called, ']') => {
                *rest = taken;
                Mode::Closer
            }
            (Mode::Next, ',') => {
                *rest = taken;
                Mode::Key
            }
            (Mode::Next | Mode::Key, ')') => {
                *rest = taken;
                self.send("}".to_string(), events);
                self.end_call(events);
                Mode::Called
            }
            (Mode::Name, _) => {
                let Some(at) = rest.find(['(', '<', '[', ']', ')', ',', '\'', '"']) else {
                    return false;
                };
                let name = rest[..at].trim_end();
                if !rest[at..].starts_with('(') || !(offered(name) || is_identifier(name)) {
                    Mode::Broken
                } else {
                    let index = self.next;
                    self.next += 1;
                    self.arguments = Some(String::new());
                    events.push(ToolCallEvent::CallStart {
                        index,
                        name: name.to_string(),
                        id: None,
                    });
                    self.send("{".to_string(), events);
                    *rest = &rest[at + 1..];
                    Mode::Key
                }
            }
            (Mode::Key, _) => {
                let Some(at) = rest.find(['=', '(', ')', '[', ']', '{', ',', '\'', '"', '<'])
                else {
                    return false;
                };
                let key = rest[..at].trim_end();
                if !rest[at..].starts_with('=') || key.is_empty() {
                    Mode::Broken
                } else {
                    let more = self.arguments.as_deref() != Some("{");
                    let key = serde_json::Value::from(key);
                    self.send(format!("{}{key}:", if more { "," } else { "" }), events);
                    *rest = &rest[at + 1..];
                    Mode::Value(PythonValue::default())
                }
            }
            (Mode::Closer, _) if rest.starts_with(CALL_CLOSE) => {
                *rest = &rest[CALL_CLOSE.len()..];
                Mode::Text
            }
            (Mode::Closer, _) if CALL_CLOSE.starts_with(*rest) => return false,
            _ => Mode::Broken,
        };
        true
    }

    fn step_text(&mut self, rest: &mut &str, events: &mut Vec<ToolCallEvent>) -> bool {
        let found = rest.find(CALL_OPEN);
        let split = found.unwrap_or_else(|| {
            let hold = stop_prefix_holdback(rest, &[CALL_OPEN.to_string()]);
            floor_char_boundary(rest, rest.len() - hold)
        });
        let blank = self.after_list && rest[..split].trim().is_empty();
        if split > 0 && !blank {
            events.push(ToolCallEvent::Text(rest[..split].to_string()));
            self.after_list = false;
        }
        if found.is_some() {
            *rest = &rest[split + CALL_OPEN.len()..];
            self.mode = Mode::Bracket;
            self.after_list = true;
        } else if !blank {
            // Space that an opener may still follow waits.
            *rest = &rest[split..];
        }
        found.is_some()
    }

    fn step_broken(&mut self, rest: &mut &str, events: &mut Vec<ToolCallEvent>) -> bool {
        self.end_call(events);
        let markers = [CALL_CLOSE, CALL_OPEN];
        let found = markers
            .iter()
            .filter_map(|marker| Some((rest.find(marker)?, *marker)))
            .min();
        let Some((at, marker)) = found else {
            let hold = stop_prefix_holdback(rest, &markers.map(str::to_string));
            *rest = &rest[floor_char_boundary(rest, rest.len() - hold)..];
            return false;
        };
        // `step_text` takes an opener.
        let closer = if marker == CALL_CLOSE {
            marker.len()
        } else {
            0
        };
        *rest = &rest[at + closer..];
        self.mode = Mode::Text;
        true
    }
}
