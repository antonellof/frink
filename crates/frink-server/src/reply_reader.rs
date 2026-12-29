//! The one reader of a streamed reply, and of one that continues a
//! message.
//!
//! llama.cpp reads a continued reply as one text, the prompt's part of the
//! turn and what the model adds to it (`common_chat_session`,
//! `common/chat.cpp`). A finished reply is therefore the whole message.
//! A stream sends what is new: it starts from the reading of the part the
//! client wrote, or from nothing under `"echo": true`.
//!
//! Both are kept here by feeding the continued text to the parsers the
//! model's text goes through ([`crate::output::OutputPosture::continued`]),
//! so no format has a rule of its own. A format that emits a call only
//! once it closes has sent nothing of one the client wrote half of;
//! [`Start`] says how far that one had come.

use crate::output::{OutputPosture, ParsedToolCall, ReasoningReader};
use crate::policy::parser::{ToolCallEvent, ToolCallParser};
use crate::ToolDef;

/// What a stream goes on from: the message as far as the client wrote it.
/// Empty when nothing is continued, or under `"echo": true`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Start {
    pub(crate) reasoning: String,
    pub(crate) content: String,
    pub(crate) calls: Vec<ParsedToolCall>,
    /// Whether the last call brought its own id and is whole. The stream
    /// does not name it again.
    pub(crate) identified: bool,
}

impl Start {
    /// The arguments call `index` already had.
    pub(crate) fn arguments_of(&self, index: usize) -> &str {
        self.calls.get(index).map_or("", |call| &call.arguments)
    }

    /// How many of the calls the stream leaves out: all of them, or all but
    /// the last, which it goes on with.
    pub(crate) fn calls_left_out(&self) -> usize {
        let goes_on = usize::from(!self.identified);
        self.calls.len().saturating_sub(goes_on)
    }
}

/// What one piece of the reply adds: thought, then text and calls in
/// order.
#[derive(Debug, Default)]
pub(crate) struct Piece {
    pub(crate) reasoning: String,
    pub(crate) events: Vec<ToolCallEvent>,
    /// Continued text that could have begun a marker, and so was not in
    /// [`Start`], and is thought or text after all. The client has it.
    pub(crate) had: Had,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Had {
    pub(crate) reasoning: String,
    pub(crate) content: String,
}

/// A private-use character, in no marker.
const APART: char = '\u{E000}';

/// The part of `read` that `held` begins with, taken out of both. Once
/// they part, nothing is held.
fn take_held(held: &mut String, read: &mut String) -> String {
    let same = held.chars().zip(read.chars()).take_while(|(h, r)| h == r);
    let at: usize = same.map(|(c, _)| c.len_utf8()).sum();
    if at < held.len() && at < read.len() {
        held.clear();
    } else {
        held.drain(..at);
    }
    let rest = read.split_off(at);
    std::mem::replace(read, rest)
}

/// A request's two parsers, one feeding the other.
struct Parsers {
    reasoning: Option<ReasoningReader>,
    tools: Option<ToolCallParser>,
}

impl Parsers {
    /// `offered` is empty when the request has no live tools.
    fn new(posture: &OutputPosture, offered: &[ToolDef]) -> Self {
        Parsers {
            reasoning: posture.reasoning_parser(),
            tools: (!offered.is_empty() || posture.heads_text())
                .then(|| posture.tool_call_parser(offered)),
        }
    }

    fn push(&mut self, chunk: &str) -> Piece {
        match self.reasoning.as_mut() {
            Some(parser) => {
                let delta = parser.push(chunk);
                Piece {
                    reasoning: delta.reasoning,
                    events: self.calls(delta.content, false),
                    ..Piece::default()
                }
            }
            None => Piece {
                events: self.calls(chunk.to_string(), false),
                ..Piece::default()
            },
        }
    }

    /// Whatever both still withhold when the reply ends. A run that could
    /// have become a marker and did not is ordinary output; dropping it
    /// truncates every answer whose tail looks like half a `</think>`.
    fn finish(&mut self) -> Piece {
        let tail = self.reasoning.as_mut().map(|parser| parser.flush());
        let tail = tail.unwrap_or_default();
        Piece {
            reasoning: tail.reasoning,
            events: self.calls(tail.content, true),
            ..Piece::default()
        }
    }

    fn calls(&mut self, content: String, at_end: bool) -> Vec<ToolCallEvent> {
        match self.tools.as_mut() {
            Some(parser) => {
                let mut events = parser.push(&content);
                if at_end {
                    events.extend(parser.finish());
                }
                events
            }
            None if content.is_empty() => Vec::new(),
            None => vec![ToolCallEvent::Text(content)],
        }
    }
}

/// One streamed reply, for any wire.
pub(crate) struct ReplyReader {
    parsers: Parsers,
    start: Start,
    /// Sent with the first piece: the continued text under `"echo": true`,
    /// and otherwise the last call it holds, by name again, since no
    /// earlier chunk of this stream named it, unless it has its own id.
    first: Option<Piece>,
    /// The arguments read so far of the last call of [`Self::start`], until
    /// they pass what it had.
    again: Option<String>,
    /// What the parsers still withhold of the continued text.
    held: Had,
}

impl ReplyReader {
    /// `offered` is empty when the request has no live tools.
    pub(crate) fn new(posture: &OutputPosture, offered: &[ToolDef]) -> Self {
        let mut reader = ReplyReader {
            parsers: Parsers::new(posture, offered),
            start: Start::default(),
            first: None,
            again: None,
            held: Had::default(),
        };
        let Some(continued) = posture.continued() else {
            return reader;
        };
        let read = reader.parsers.push(&continued.text);
        if continued.echo {
            reader.first = Some(read);
            return reader;
        }
        let content = text_of(&read.events);
        // A character that continues no marker lets go of what could have
        // begun one.
        let mut apart = Parsers::new(posture, offered);
        apart.push(&continued.text);
        let loose = apart.push(&APART.to_string());
        let before = |text: &str| {
            text.split_once(APART)
                .map_or("", |(held, _)| held)
                .to_string()
        };
        reader.held = Had {
            reasoning: before(&loose.reasoning),
            content: before(&text_of(&loose.events)),
        };
        // The calls as if the reply ended there.
        let mut ended = Parsers::new(posture, offered);
        let mut events = ended.push(&continued.text).events;
        events.extend(ended.finish().events);
        let calls = calls_of(events);
        let identified = ended
            .tools
            .is_some_and(|tools| tools.last_has_id() && !tools.last_is_cut());
        if let Some(last) = calls.len().checked_sub(1).filter(|_| !identified) {
            let sent = read.events.iter().filter_map(|event| match event {
                ToolCallEvent::CallArguments { index, fragment } if *index == last => {
                    Some(fragment.as_str())
                }
                _ => None,
            });
            reader.again = Some(sent.collect());
            let ParsedToolCall { name, id, .. } = calls[last].clone();
            reader.first = Some(Piece {
                events: vec![ToolCallEvent::CallStart {
                    index: last,
                    name,
                    id,
                }],
                ..Piece::default()
            });
        }
        reader.start = Start {
            reasoning: read.reasoning,
            content,
            calls,
            identified,
        };
        reader
    }

    /// What this stream goes on from.
    pub(crate) fn start(&self) -> &Start {
        &self.start
    }

    /// One generated piece.
    pub(crate) fn push(&mut self, chunk: &str) -> Piece {
        let read = self.parsers.push(chunk);
        self.new_in(read)
    }

    /// The end of the reply.
    pub(crate) fn finish(&mut self) -> Piece {
        let read = self.parsers.finish();
        self.new_in(read)
    }

    /// What of `read` the client does not have.
    fn new_in(&mut self, mut read: Piece) -> Piece {
        let mut new = self.first.take().unwrap_or_default();
        new.had.reasoning = take_held(&mut self.held.reasoning, &mut read.reasoning);
        new.reasoning += &read.reasoning;
        let out = &mut new.events;
        let left_out = self.start.calls_left_out();
        let last = self.start.calls.len().wrapping_sub(1);
        for event in read.events {
            match event {
                ToolCallEvent::Text(mut text) => {
                    new.had.content += &take_held(&mut self.held.content, &mut text);
                    out.push(ToolCallEvent::Text(text));
                }
                // A format that waits for the end of its list emits the
                // calls the client has only now.
                ToolCallEvent::CallStart { index, .. }
                | ToolCallEvent::CallArguments { index, .. }
                | ToolCallEvent::CallEnd { index, .. }
                    if index < left_out => {}
                ToolCallEvent::CallStart { index, .. } if index == last => {}
                ToolCallEvent::CallArguments { index, fragment } if index == last => {
                    let fragment = self.past_start(&fragment, false);
                    out.push(ToolCallEvent::CallArguments { index, fragment });
                }
                ToolCallEvent::CallEnd { index, arguments } if index == last => {
                    let fragment = self.past_start("", true);
                    out.push(ToolCallEvent::CallArguments { index, fragment });
                    out.push(ToolCallEvent::CallEnd { index, arguments });
                }
                other => {
                    self.held.content.clear();
                    out.push(other);
                }
            }
        }
        new
    }

    /// `fragment` without what of it the continued call already had.
    fn past_start(&mut self, fragment: &str, at_end: bool) -> String {
        let Some(mut read) = self.again.take() else {
            return fragment.to_string();
        };
        read += fragment;
        let had = self.start.arguments_of(self.start.calls.len() - 1);
        let (at, passed) = shared(had, &read);
        if passed || at_end {
            return read[at..].to_string();
        }
        self.again = Some(read);
        String::new()
    }
}

fn text_of(events: &[ToolCallEvent]) -> String {
    let text = |event: &ToolCallEvent| match event {
        ToolCallEvent::Text(text) => Some(text.clone()),
        _ => None,
    };
    events.iter().filter_map(text).collect()
}

/// The calls of a reply's events.
fn calls_of(events: Vec<ToolCallEvent>) -> Vec<ParsedToolCall> {
    let mut calls: Vec<ParsedToolCall> = Vec::new();
    for event in events {
        match event {
            ToolCallEvent::Text(_) => {}
            ToolCallEvent::CallStart { name, id, .. } => calls.push(ParsedToolCall {
                name,
                id,
                arguments: String::new(),
            }),
            ToolCallEvent::CallArguments { index, fragment } => {
                if let Some(call) = calls.get_mut(index) {
                    call.arguments += &fragment;
                }
            }
            ToolCallEvent::CallEnd { index, arguments } => {
                if let Some(call) = calls.get_mut(index) {
                    call.arguments = arguments;
                }
            }
        }
    }
    calls
}

/// One character of JSON: what it stands for, whether it is written as an
/// escape, and how many bytes it takes. `None` for an escape cut short.
fn json_char(text: &str) -> Option<(char, bool, usize)> {
    let first = text.chars().next()?;
    if first != '\\' {
        return Some((first, false, first.len_utf8()));
    }
    let unit = |at: usize| {
        let hex = text.get(at..at + 6)?.strip_prefix("\\u")?;
        u32::from_str_radix(hex, 16).ok()
    };
    let simple = match text[1..].chars().next()? {
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        'b' => '\u{8}',
        'f' => '\u{c}',
        'u' => {
            let first = u16::try_from(unit(0)?).ok()?;
            // A surrogate stands for a character only with the other half.
            let units = match first {
                0xD800..=0xDFFF => vec![first, u16::try_from(unit(6)?).ok()?],
                _ => vec![first],
            };
            let c = char::decode_utf16(units.iter().copied()).next()?;
            return Some((
                c.unwrap_or(char::REPLACEMENT_CHARACTER),
                true,
                6 * units.len(),
            ));
        }
        other => other,
    };
    Some((simple, true, 1 + text[1..].chars().next()?.len_utf8()))
}

/// How many bytes of the arguments `now` the arguments `had` cover, and
/// whether `now` is past them. The two may be spelled differently: a call
/// that is whole is written again without the spaces between its tokens
/// and with its escapes normalised.
fn shared(had: &str, now: &str) -> (usize, bool) {
    let (mut h, mut n) = (had, now);
    let mut string = false;
    loop {
        let at = now.len() - n.len();
        if !string {
            h = h.trim_start();
        }
        if h.is_empty() {
            return (at, true);
        }
        if !string {
            n = n.trim_start();
        }
        if n.is_empty() {
            return (now.len(), false);
        }
        let Some((want, want_escaped, h_len)) = json_char(h) else {
            return (at, true);
        };
        let Some((got, got_escaped, n_len)) = json_char(n) else {
            return (at, false);
        };
        let quote = got == '"' && !got_escaped;
        if want != got || quote != (want == '"' && !want_escaped) {
            return (at, true);
        }
        string ^= quote;
        (h, n) = (&h[h_len..], &n[n_len..]);
    }
}

#[cfg(test)]
mod route_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: compare the two byte by byte; red.
    #[test]
    fn arguments_spelled_otherwise_are_the_same_arguments() {
        for (had, now, at, passed) in [
            ("{", "{\"a\":1}", 1, true),
            ("{\"a\": \"x", "{\"a\":\"xy\"}", 7, true),
            ("{\"a\" : \"\\u00e9", "{\"a\":\"\u{e9}z", 8, true),
            ("{\"a\":\"\\ud83d\\ude00", "{\"a\":\"\u{1F600}z", 10, true),
            ("{\"a\":\"x</ar", "{\"a\":\"x\"}", 7, true),
            ("{\"a\":\"\\\"", "{\"a\":\"\"", 6, true),
            ("{\"a\": 12", "{\"a\":1", 6, false),
            ("{\"a\":\"\\n", "{\"a\":\"\\", 6, false),
            ("{\"a\":1}", "{\"a\":1}", 7, true),
            // Halves of a pair that do not belong together.
            ("{\"a\":\"\\ud800\\u0041", "{\"a\":\"x", 6, true),
            ("{\"a\":\"\\udfff\\udfff", "{\"a\":\"x", 6, true),
            ("{\"a\":\"\\ud800", "{\"a\":\"x", 6, true),
        ] {
            assert_eq!(shared(had, now), (at, passed), "{had} {now}");
        }
    }
}
