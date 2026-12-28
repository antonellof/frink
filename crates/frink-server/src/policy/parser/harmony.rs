//! gpt-oss's harmony messages: their literals, what a header says, and
//! the reader of a call.
//!
//! A call is a message addressed to a function, in the role header or in
//! the channel's (`common/parsers/gpt-oss.cpp`):
//!
//! ```text
//! <|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{…}
//! <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{…}
//! ```
//!
//! [`super::reasoning`] reads the headers and hands a call on in the
//! second form ([`call_header`]), so [`Calls`] knows one. The grammar a
//! call is sampled under is spelled from the same literals
//! (`crate::tool_grammar`).

use super::ministral3::json_prefix;
use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// What the generation prompt ends in, and every message starts with.
pub(crate) const PROMPT: &str = "<|start|>assistant";
/// Opens a channel header.
pub(crate) const CHANNEL_OPEN: &str = "<|channel|>";
/// Ends the header and opens the message body.
pub(crate) const MESSAGE_OPEN: &str = "<|message|>";
/// Ends a thought or a preamble.
pub(crate) const END: &str = "<|end|>";
/// What the model writes after a call, which ends its turn.
pub(crate) const CALL_CLOSE: &str = "<|call|>";
/// Addresses a message to a function, whose name follows.
pub(crate) const TO_FUNCTION: &str = " to=functions.";
/// The optional hint in front of the body's type.
pub(crate) const CONSTRAIN: &str = "<|constrain|>";
/// The channels a call is written on.
pub(crate) const CHANNELS: [&str; 2] = ["commentary", "analysis"];

/// The templates upstream reads with its gpt-oss parser
/// (`common/chat.cpp`): the two it tests for first have their own.
pub(crate) fn is_harmony_template(source: &str) -> bool {
    let has = |text: &str| source.contains(text);
    has(CHANNEL_OPEN)
        && !has("chat_format=llm-jp-harmony-v1")
        && !(has("<|constrain|>xml") && has("rfl:parameter"))
}

/// What the header of one message says.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Header<'a> {
    pub(crate) channel: &'a str,
    /// The function the message calls.
    pub(crate) function: Option<&'a str>,
}

impl<'a> Header<'a> {
    /// `role` is the text in front of the message's first `<|channel|>`,
    /// `channels` all from there to its `<|message|>`. gpt-oss-20b
    /// sometimes writes a channel with no message in front of the real
    /// one, which is the last.
    pub(crate) fn read(role: &'a str, channels: &'a str) -> Self {
        let own = channels.rsplit(CHANNEL_OPEN).next().unwrap_or(channels);
        let word = |text: &'a str| {
            let end = text.find(|c: char| c.is_whitespace() || c == '<');
            &text[..end.unwrap_or(text.len())]
        };
        let channel = word(own);
        let function = [own, role]
            .into_iter()
            .find_map(|text| text.split_once(TO_FUNCTION))
            .map(|(_, name)| word(name))
            .filter(|_| CHANNELS.contains(&channel));
        Header { channel, function }
    }
}

/// The header [`Calls`] reads.
pub(crate) fn call_header(function: &str) -> String {
    format!("{CHANNEL_OPEN}commentary{TO_FUNCTION}{function}{MESSAGE_OPEN}")
}

/// A call's arguments at the start of `body`, as far as they were
/// written, and whether they are whole. The object's own end is the
/// call's: a marker inside one of its strings is text.
pub(crate) fn arguments(body: &str) -> (&str, bool) {
    let body = body.trim_start();
    if body.starts_with('{') {
        json_prefix(body)
    } else {
        ("", false)
    }
}

/// Reads the one call of a turn, and sends its arguments as they arrive.
#[derive(Debug, Default)]
pub(crate) struct Calls {
    buffer: String,
    /// The arguments sent, once the call has begun.
    sent: Option<String>,
    /// Nothing after a call is read.
    done: bool,
}

impl Calls {
    pub(crate) fn push(
        &mut self,
        chunk: &str,
        offered: impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) {
        if self.done {
            return;
        }
        self.buffer.push_str(chunk);
        while self.sent.is_none() {
            let Some(at) = self.buffer.find(CHANNEL_OPEN) else {
                let markers = [CHANNEL_OPEN.to_string()];
                let hold = stop_prefix_holdback(&self.buffer, &markers);
                let end = floor_char_boundary(&self.buffer, self.buffer.len() - hold);
                return self.text(end, events);
            };
            self.text(at, events);
            let Some(message) = self.buffer.find(MESSAGE_OPEN) else {
                return;
            };
            let body = message + MESSAGE_OPEN.len();
            let header = Header::read("", &self.buffer[CHANNEL_OPEN.len()..message]);
            let Some(name) = header.function.map(str::to_string) else {
                self.text(body, events);
                continue;
            };
            if !offered(&name) {
                self.done = true;
                return;
            }
            self.buffer.drain(..body);
            // Open from the first, as a call cut off here is sent.
            self.sent = Some("{".to_string());
            events.push(ToolCallEvent::CallStart {
                index: 0,
                name,
                id: None,
            });
            events.push(ToolCallEvent::CallArguments {
                index: 0,
                fragment: "{".to_string(),
            });
        }
        let (written, whole) = arguments(&self.buffer);
        let sent = self.sent.get_or_insert_default();
        if let Some(fragment) = written.get(sent.len()..).filter(|f| !f.is_empty()) {
            events.push(ToolCallEvent::CallArguments {
                index: 0,
                fragment: fragment.to_string(),
            });
            sent.push_str(fragment);
        }
        if whole {
            self.end(events);
        }
    }

    /// The reply is over: what is left of its text, or the end of a call
    /// cut off. An unfinished header is neither.
    pub(crate) fn finish(&mut self, events: &mut Vec<ToolCallEvent>) {
        if self.sent.is_some() {
            self.end(events);
        } else if !self.done && !self.buffer.starts_with(CHANNEL_OPEN) {
            self.text(self.buffer.len(), events);
        }
    }

    fn text(&mut self, end: usize, events: &mut Vec<ToolCallEvent>) {
        if end > 0 {
            events.push(ToolCallEvent::Text(self.buffer.drain(..end).collect()));
        }
    }

    fn end(&mut self, events: &mut Vec<ToolCallEvent>) {
        self.done = true;
        if let Some(arguments) = self.sent.take() {
            events.push(ToolCallEvent::CallEnd {
                index: 0,
                arguments,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_header_names_its_channel_and_its_function_in_either_place() {
        let read = |role, channels| {
            let Header { channel, function } = Header::read(role, channels);
            (channel, function)
        };
        let to = " to=functions.f";
        assert_eq!(read(PROMPT, "final"), ("final", None));
        assert_eq!(read(to, "analysis json"), ("analysis", Some("f")));
        for rest in ["", " json", " <|constrain|>json", "<|constrain|>json"] {
            let own = format!("commentary{to}{rest}");
            assert_eq!(Header::read("", &own).function, Some("f"), "{own}");
        }
        assert_eq!(
            read("", "commentary to=assistant<|channel|>analysis"),
            ("analysis", None)
        );
        assert_eq!(read("", "final to=functions.f"), ("final", None));
        assert_eq!(
            read("", "commentary to=browser.search"),
            ("commentary", None)
        );
    }

    #[test]
    fn only_gpt_oss_templates_are_harmony() {
        assert!(is_harmony_template("<|channel|>"));
        assert!(!is_harmony_template("<|channel>"));
        assert!(!is_harmony_template(
            "<|channel|> chat_format=llm-jp-harmony-v1"
        ));
        assert!(!is_harmony_template(
            "<|channel|><|constrain|>xml<rfl:parameter"
        ));
    }
}
