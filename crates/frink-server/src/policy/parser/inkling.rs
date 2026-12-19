//! Inkling 1 and 2's chat output: a turn made of blocks.
//!
//! llama.cpp reads it with `common_chat_params_init_inkling`
//! (`common/parsers/inkling.cpp`), chosen by the template's own text
//! ([`is_inkling_template`]). Every block opens with the assistant
//! header and closes with `<|end_message|>`:
//!
//! ```text
//! <|message_model|><|content_thinking|>REASONING<|end_message|>
//! <|message_model|><|content_text|>CONTENT<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{…}}<|end_message|>
//! ```
//!
//! The upstream grammar is `zero_or_more(header + (thinking | text))`,
//! then, when the request offers tools and `tool_choice` is not
//! `none`, an optional run of calls: the first after a header whose
//! block is neither thinking nor text, any further ones each behind a
//! header of their own. Three consequences shape the readers here,
//! each checked against libllama at the pin:
//!
//! - The parse stops at the first byte the grammar does not take, and
//!   what follows is dropped, not delivered: a reply with no header is
//!   an empty message, and a text block after a call is lost.
//! - Several thinking blocks concatenate into one `reasoning_content`
//!   and several text blocks into one `content`, with nothing between.
//! - With `reasoning_format: "none"` a thinking block stays in
//!   `content` with its own two markers (the header does not).
//!
//! A call takes its name from the JSON; the text before
//! `<|content_invoke_tool_json|>` is read up to that marker and thrown
//! away (the research model writes none, and under a forced choice the
//! grammar may leave it out). The arguments are the `args` member as
//! written, or `{}` when it is not an object, which is what upstream's
//! mapper returns.
//!
//! Two stages read this, like every family: [`Blocks`] runs as the
//! reasoning parser and hands each complete call on to the tool parser
//! as one canonical block, which [`Calls`] reads. Calls are emitted
//! whole, like every JSON-payload family.

use crate::policy::detokenize::floor_char_boundary;
use crate::policy::parser::ministral3::json_prefix;
use crate::policy::parser::reasoning::{BlockState, ReasoningDelta};

/// Opens every block the model writes.
pub(crate) const HEADER: &str = "<|message_model|>";
/// Opens a thinking block, after the header.
pub(crate) const THINK: &str = "<|content_thinking|>";
/// Opens a text block, after the header.
pub(crate) const TEXT: &str = "<|content_text|>";
/// Separates a call's (ignored) name from its JSON.
pub(crate) const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
/// Closes every block.
pub(crate) const END: &str = "<|end_message|>";

/// llama.cpp's `is_inkling_template` (`common/parsers/inkling.cpp:3`):
/// the template text names both the user header and the image content
/// marker. Read off the template, never the served name, which comes
/// from `--alias` and can be anything.
pub(crate) fn is_inkling_template(source: &str) -> bool {
    source.contains("<|message_user|>") && source.contains("<|content_image|>")
}

/// Where the block scan stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// A header must come next. `calls` once a call has been read: only
    /// further calls may follow.
    Header { calls: bool },
    /// After a header that may open thinking, text or the first call.
    Kind,
    /// Inside a thinking block.
    Thinking,
    /// Inside a text block.
    Text,
    /// After a header that opens a call: its name, the marker, the JSON.
    Call,
    /// The grammar ended. Everything from here on is dropped, as
    /// llama.cpp's parse stops here.
    Done,
}

/// The reasoning-stage reader: thinking to `reasoning`, text to
/// `content`, and every complete call forwarded to `content` as one
/// canonical block (`<|message_model|><|content_invoke_tool_json|>
/// {"name":…,"args":…}<|end_message|>`) for [`Calls`].
#[derive(Debug, Clone)]
pub(crate) struct Blocks {
    buffer: String,
    mode: Mode,
    /// `reasoning_format: "none"`: a thinking block stays in `content`.
    keep_thinking: bool,
    /// Whether the request offers tools (and `tool_choice` is not
    /// `none`). Without them a call block ends the grammar.
    calls: bool,
    /// The generation prompt's header, which the model does not write
    /// again: Inkling 1's template ends its prompt with one, and
    /// llama.cpp parses the generation prompt and the output as one
    /// text (`common/chat.cpp`, `common_chat_peg_parse`).
    seed: bool,
}

impl Blocks {
    /// `header_in_prompt` is whether the generation prompt ended with
    /// the assistant header ([`prompt_opens_header`]).
    pub(crate) fn new(header_in_prompt: bool, keep_thinking: bool, calls: bool) -> Self {
        Blocks {
            buffer: if header_in_prompt {
                HEADER.to_string()
            } else {
                String::new()
            },
            mode: Mode::Header { calls: false },
            keep_thinking,
            calls,
            seed: header_in_prompt,
        }
    }

    /// The same reader, unfed.
    pub(crate) fn fresh(&self) -> Self {
        Blocks::new(self.seed, self.keep_thinking, self.calls)
    }

    /// The same prompt position, read for one request.
    pub(crate) fn for_request(&self, keep_thinking: bool, calls: bool) -> Self {
        Blocks::new(self.seed, keep_thinking, calls)
    }

    /// Where the blocks read so far stand: a header, or the gap before
    /// one, is [`BlockState::Between`] until its kind is read, because
    /// the header of a thinking block is that block's.
    pub(crate) fn block_state(&self) -> BlockState {
        match self.mode {
            Mode::Header { calls: false } | Mode::Kind => BlockState::Between,
            Mode::Thinking => BlockState::Reasoning,
            Mode::Header { calls: true } | Mode::Text | Mode::Call | Mode::Done => {
                BlockState::Answer
            }
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) -> ReasoningDelta {
        self.buffer.push_str(chunk);
        self.drain(false)
    }

    /// End of output: a block cut off by the token limit keeps what it
    /// has, as upstream's lenient parse does; a partial marker that
    /// never completed is text of the block it is in.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        let out = self.drain(true);
        *self = self.fresh();
        out
    }

    fn drain(&mut self, at_end: bool) -> ReasoningDelta {
        let mut out = ReasoningDelta::default();
        while self.step(at_end, &mut out) {}
        out
    }

    /// One decision. Returns whether to run again.
    fn step(&mut self, at_end: bool, out: &mut ReasoningDelta) -> bool {
        match self.mode {
            Mode::Done => {
                self.buffer.clear();
                false
            }
            Mode::Header { calls } => match expect(&self.buffer, HEADER, at_end) {
                Expect::Matched => {
                    self.buffer.drain(..HEADER.len());
                    self.mode = if calls { Mode::Call } else { Mode::Kind };
                    true
                }
                Expect::NeedMore => false,
                Expect::Failed => self.stop(),
            },
            Mode::Kind => {
                for (marker, mode) in [(THINK, Mode::Thinking), (TEXT, Mode::Text)] {
                    if self.buffer.starts_with(marker) {
                        self.buffer.drain(..marker.len());
                        if mode == Mode::Thinking && self.keep_thinking {
                            out.content.push_str(THINK);
                        }
                        self.mode = mode;
                        return true;
                    }
                }
                let undecided = |m: &str| m.starts_with(self.buffer.as_str());
                if !at_end && (undecided(THINK) || undecided(TEXT)) {
                    return false;
                }
                if self.calls {
                    self.mode = Mode::Call;
                    true
                } else {
                    self.stop()
                }
            }
            Mode::Thinking | Mode::Text => self.body(at_end, out),
            Mode::Call => self.call(at_end, out),
        }
    }

    fn stop(&mut self) -> bool {
        self.mode = Mode::Done;
        self.buffer.clear();
        false
    }

    /// Inside a thinking or text block: everything up to `<|end_message|>`.
    fn body(&mut self, at_end: bool, out: &mut ReasoningDelta) -> bool {
        let thinking = self.mode == Mode::Thinking;
        let to_reasoning = thinking && !self.keep_thinking;
        let sink = if to_reasoning {
            &mut out.reasoning
        } else {
            &mut out.content
        };
        if let Some(at) = self.buffer.find(END) {
            sink.push_str(&self.buffer[..at]);
            if thinking && self.keep_thinking {
                sink.push_str(END);
            }
            self.buffer.drain(..at + END.len());
            self.mode = Mode::Header { calls: false };
            return true;
        }
        let keep = if at_end {
            0
        } else {
            partial_suffix(&self.buffer, END)
        };
        let split = floor_char_boundary(&self.buffer, self.buffer.len() - keep);
        sink.push_str(&self.buffer[..split]);
        self.buffer.drain(..split);
        false
    }

    /// After a call's header: wait for the whole call, then forward it.
    fn call(&mut self, at_end: bool, out: &mut ReasoningDelta) -> bool {
        let Some(marker) = self.buffer.find(TOOL_JSON) else {
            if at_end {
                return self.stop();
            }
            return false;
        };
        let body = marker + TOOL_JSON.len();
        match parse_call(&self.buffer[body..], at_end) {
            CallParse::Complete(call) => {
                out.content.push_str(&call.canonical());
                self.buffer.drain(..body + call.consumed);
                self.mode = Mode::Header { calls: true };
                true
            }
            CallParse::NeedMore => false,
            CallParse::Invalid => self.stop(),
        }
    }
}

/// Whether the generation prompt leaves the model after a header it did
/// not write: Inkling 1's template ends with one, Inkling 2's ends with
/// its effort message and the model writes the header itself.
pub(crate) fn prompt_opens_header(generation_prompt: &str) -> bool {
    generation_prompt.ends_with(HEADER)
}

/// One call, read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Call {
    /// The `name` member's string content as written, escapes and all:
    /// upstream captures the bytes between the quotes.
    pub(crate) name: String,
    /// The `args` member as written when it is an object, else `{}`. Of
    /// a call cut off, as far as it was written.
    pub(crate) arguments: String,
    /// Bytes of the body read, from `{` through `<|end_message|>` (or
    /// as far as the output went, at its end).
    consumed: usize,
    /// Whether the reply ended inside the call.
    cut: bool,
}

impl Call {
    /// The block [`Blocks`] forwards and [`Calls`] reads.
    fn canonical(&self) -> String {
        let close = if self.cut { "" } else { "}" };
        let end = if self.cut { "" } else { END };
        format!(
            "{HEADER}{TOOL_JSON}{{\"name\":\"{}\",\"args\":{}{close}{end}",
            self.name, self.arguments
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CallParse {
    Complete(Call),
    /// The text so far is a prefix of a call.
    NeedMore,
    /// Not a call.
    Invalid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    Matched,
    NeedMore,
    Failed,
}

/// Whether `text` at its start is `literal`, may still become it, or
/// cannot.
fn expect(text: &str, literal: &str, at_end: bool) -> Expect {
    if text.starts_with(literal) {
        Expect::Matched
    } else if !at_end && literal.starts_with(text) {
        Expect::NeedMore
    } else {
        Expect::Failed
    }
}

/// `std::isspace` in the C locale, the PEG builder's `space()`.
fn skip_space(text: &str, mut at: usize) -> usize {
    let bytes = text.as_bytes();
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
        at += 1;
    }
    at
}

/// A call's body, from the byte after `<|content_invoke_tool_json|>`:
///
/// ```text
/// "{" ws "\"name\"" ws ":" ws "\"" NAME "\"" ws "," ws "\"args\"" ws ":" ws JSON ws "}" END
/// ```
///
/// upstream's `tool_body` (`common/parsers/inkling.cpp:129-132`): `<<`
/// admits whitespace between the pieces, `+` does not, so nothing may
/// come between `<|content_invoke_tool_json|>` and `{` or between `}`
/// and `<|end_message|>`. At `at_end` a call whose `args` value is
/// complete stands without its closing brace or marker, as upstream's
/// lenient parse keeps it; one cut after its name keeps the `args` it
/// has, their JSON open.
fn parse_call(text: &str, at_end: bool) -> CallParse {
    let mut at = 0;
    macro_rules! literal {
        ($lit:expr) => {
            match expect(&text[at..], $lit, at_end) {
                Expect::Matched => at += $lit.len(),
                Expect::NeedMore => return CallParse::NeedMore,
                Expect::Failed => return CallParse::Invalid,
            }
        };
    }
    literal!("{");
    at = skip_space(text, at);
    literal!("\"name\"");
    at = skip_space(text, at);
    literal!(":");
    at = skip_space(text, at);
    literal!("\"");
    let name_start = at;
    let Some(name_end) = string_end(text, at) else {
        return if at_end {
            CallParse::Invalid
        } else {
            CallParse::NeedMore
        };
    };
    at = name_end + 1;
    // Once the tool is named, a reply that ends is a call cut off, its
    // JSON open.
    let cut = |arguments: &str| {
        CallParse::Complete(Call {
            name: text[name_start..name_end].to_string(),
            arguments: if arguments.starts_with('{') {
                arguments.to_string()
            } else {
                "{".to_string()
            },
            consumed: text.len(),
            cut: true,
        })
    };
    for lit in [",", "\"args\"", ":"] {
        at = skip_space(text, at);
        if at_end && lit.len() > text.len() - at && lit.starts_with(&text[at..]) {
            return cut("");
        }
        literal!(lit);
    }
    at = skip_space(text, at);
    let args_start = at;
    let mut values =
        serde_json::Deserializer::from_str(&text[at..]).into_iter::<serde::de::IgnoredAny>();
    match values.next() {
        Some(Ok(_)) => at += values.byte_offset(),
        Some(Err(e)) if e.is_eof() && !at_end => return CallParse::NeedMore,
        // Nothing after `:` yet.
        None if !at_end => return CallParse::NeedMore,
        Some(Err(e)) if e.is_eof() => return cut(json_prefix(&text[args_start..]).0),
        None => return cut(""),
        _ => return CallParse::Invalid,
    }
    let args = &text[args_start..at];
    // A number at the very end may still be growing.
    if at == text.len() && !at_end {
        return CallParse::NeedMore;
    }
    let complete = |consumed| {
        CallParse::Complete(Call {
            name: text[name_start..name_end].to_string(),
            arguments: if args.starts_with('{') {
                args.to_string()
            } else {
                "{}".to_string()
            },
            consumed,
            cut: false,
        })
    };
    at = skip_space(text, at);
    if at_end && at == text.len() {
        return complete(at);
    }
    literal!("}");
    if at_end && at == text.len() {
        return complete(at);
    }
    if at_end && END.starts_with(&text[at..]) {
        return complete(text.len());
    }
    literal!(END);
    complete(at)
}

/// The index of the `"` that closes a JSON string whose content starts
/// at `from`, or `None` when it has not arrived.
fn string_end(text: &str, from: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut at = from;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'"' => return Some(at),
            _ => at += 1,
        }
    }
    None
}

/// The length of the longest proper prefix of `marker` that `text` ends
/// with: what has to be held back in case the marker is arriving.
fn partial_suffix(text: &str, marker: &str) -> usize {
    (1..marker.len().min(text.len() + 1))
        .rev()
        .find(|&n| text.ends_with(&marker[..n]))
        .unwrap_or(0)
}

/// What the tool-stage reader found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CallEvent {
    Text(String),
    Call(Call),
}

/// The tool-stage reader: finds the canonical call blocks [`Blocks`]
/// forwarded in the text it passes on. Anything else is text, a
/// literal header the model wrote inside a text block included.
#[derive(Debug, Default)]
pub(crate) struct Calls {
    buffer: String,
}

impl Calls {
    pub(crate) fn push(&mut self, chunk: &str) -> Vec<CallEvent> {
        self.buffer.push_str(chunk);
        self.drain(false)
    }

    pub(crate) fn finish(&mut self) -> Vec<CallEvent> {
        self.drain(true)
    }

    fn drain(&mut self, at_end: bool) -> Vec<CallEvent> {
        let opener = format!("{HEADER}{TOOL_JSON}");
        let mut events = Vec::new();
        let mut text = String::new();
        loop {
            let Some(at) = self.buffer.find(&opener) else {
                let keep = if at_end {
                    0
                } else {
                    partial_suffix(&self.buffer, &opener)
                };
                let split = floor_char_boundary(&self.buffer, self.buffer.len() - keep);
                text.push_str(&self.buffer[..split]);
                self.buffer.drain(..split);
                break;
            };
            text.push_str(&self.buffer[..at]);
            self.buffer.drain(..at);
            match parse_call(&self.buffer[opener.len()..], at_end) {
                CallParse::Complete(call) => {
                    self.buffer.drain(..opener.len() + call.consumed);
                    if !text.is_empty() {
                        events.push(CallEvent::Text(std::mem::take(&mut text)));
                    }
                    events.push(CallEvent::Call(call));
                }
                CallParse::NeedMore => break,
                CallParse::Invalid => {
                    text.push_str(HEADER);
                    self.buffer.drain(..HEADER.len());
                }
            }
        }
        if !text.is_empty() {
            events.push(CallEvent::Text(text));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = "special_function<|content_invoke_tool_json|>\
                        {\"name\":\"special_function\",\"args\":{\"arg1\":1}}<|end_message|>";

    /// Feed `pieces`, then flush: (reasoning, content).
    fn blocks(reader: Blocks, pieces: &[&str]) -> (String, String) {
        let mut reader = reader;
        let mut out = ReasoningDelta::default();
        for piece in pieces {
            let d = reader.push(piece);
            out.reasoning.push_str(&d.reasoning);
            out.content.push_str(&d.content);
        }
        let d = reader.flush();
        out.reasoning.push_str(&d.reasoning);
        out.content.push_str(&d.content);
        (out.reasoning, out.content)
    }

    fn whole(reader: Blocks, text: &str) -> (String, String) {
        blocks(reader, &[text])
    }

    /// Both stages, as the server runs them: the text that reaches the
    /// client, and the calls.
    fn served(reader: Blocks, text: &str) -> (String, String, Vec<(String, String)>) {
        let (reasoning, content) = whole(reader, text);
        let mut calls = Calls::default();
        let mut events = calls.push(&content);
        events.extend(calls.finish());
        let mut text = String::new();
        let mut found = Vec::new();
        for event in events {
            match event {
                CallEvent::Text(t) => text.push_str(&t),
                CallEvent::Call(c) => found.push((c.name, c.arguments)),
            }
        }
        (reasoning, text, found)
    }

    fn split() -> Blocks {
        Blocks::new(false, false, false)
    }

    fn with_tools() -> Blocks {
        Blocks::new(false, false, true)
    }

    /// Selected from the template text, as upstream selects it, with
    /// both markers required.
    ///
    /// Sabotage: drop the `<|content_image|>` half; the third assert
    /// goes red.
    #[test]
    fn the_template_text_selects_the_family() {
        let two =
            include_str!("../../../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja");
        let one = include_str!("../../../tests/llama_renders/thinkingmachines-Inkling.jinja");
        assert!(is_inkling_template(two));
        assert!(is_inkling_template(one));
        assert!(!is_inkling_template("{{ '<|message_user|>' + content }}"));
    }

    /// Reasoning then text, each in its own block: upstream's
    /// "Thinking block, then content block".
    ///
    /// Sabotage: send thinking to `content` regardless of
    /// `keep_thinking`; red.
    #[test]
    fn a_thinking_block_then_a_text_block_split() {
        let text = "<|message_model|><|content_thinking|>I'm thinking<|end_message|>\
                    <|message_model|><|content_text|>Hello, world!\nWhat's up?<|end_message|>";
        assert_eq!(
            whole(split(), text),
            ("I'm thinking".into(), "Hello, world!\nWhat's up?".into())
        );
        // Inkling 1: the prompt wrote the first header.
        assert_eq!(
            whole(Blocks::new(true, false, false), &text[HEADER.len()..]),
            ("I'm thinking".into(), "Hello, world!\nWhat's up?".into())
        );
    }

    /// `reasoning_format: "none"`: the thinking block goes to content
    /// with its two markers, the headers and the text markers do not.
    ///
    /// Sabotage: skip the closing `<|end_message|>` on a kept block;
    /// red.
    #[test]
    fn reasoning_format_none_keeps_the_thinking_block_in_content() {
        let text = "<|message_model|><|content_thinking|>I'm thinking<|end_message|>\
                    <|message_model|><|content_text|>Hello<|end_message|>";
        assert_eq!(
            whole(Blocks::new(false, true, false), text),
            (
                String::new(),
                "<|content_thinking|>I'm thinking<|end_message|>Hello".into()
            )
        );
    }

    /// What libllama returns for output the grammar does not take: the
    /// blocks before it, nothing after.
    ///
    /// Sabotage: make `stop` switch to `Mode::Text` instead of `Done`;
    /// red.
    #[test]
    fn output_the_grammar_does_not_take_is_dropped_as_upstream_drops_it() {
        assert_eq!(
            whole(split(), "Hello plain"),
            (String::new(), String::new())
        );
        assert_eq!(
            whole(
                split(),
                "<|message_model|><|content_text|>Hi<|end_message|>trailing junk"
            ),
            (String::new(), "Hi".into())
        );
        // Several blocks of each kind concatenate.
        assert_eq!(
            whole(
                split(),
                "<|message_model|><|content_thinking|>a<|end_message|>\
                 <|message_model|><|content_text|>b<|end_message|>\
                 <|message_model|><|content_thinking|>c<|end_message|>\
                 <|message_model|><|content_text|>d<|end_message|>"
            ),
            ("ac".into(), "bd".into())
        );
        // Cut off by the token limit, inside a block.
        assert_eq!(
            whole(split(), "<|message_model|><|content_thinking|>still"),
            ("still".into(), String::new())
        );
        assert_eq!(
            whole(split(), "<|message_model|><|content_text|>Hi<|end_mes"),
            (String::new(), "Hi<|end_mes".into())
        );
        // A call block with no tools in the request ends the grammar.
        assert_eq!(
            whole(
                split(),
                &format!(
                    "<|message_model|><|content_text|>x<|end_message|><|message_model|>{CALL}"
                )
            ),
            (String::new(), "x".into())
        );
    }

    /// A marker quoted inside a thinking block is thinking: only
    /// `<|end_message|>` closes it.
    ///
    /// Sabotage: end the body at the first `<|content_text|>` when one
    /// comes before `<|end_message|>`; red.
    #[test]
    fn a_quoted_marker_inside_reasoning_stays_reasoning() {
        let text = "<|message_model|><|content_thinking|>x <|content_text|> y \
                    <|content_invoke_tool_json|> z<|end_message|>\
                    <|message_model|><|content_text|>c<|end_message|>";
        assert_eq!(
            served(with_tools(), text),
            (
                "x <|content_text|> y <|content_invoke_tool_json|> z".into(),
                "c".into(),
                vec![]
            )
        );
    }

    /// One call, parallel calls, and what may and may not follow one.
    ///
    /// Sabotage: after a call, expect a header that may open any block
    /// (`Mode::Header { calls: false }`); the text block after it is
    /// delivered and the first assert goes red.
    #[test]
    fn calls_read_as_upstream_reads_them() {
        let h = HEADER;
        let second = "<|message_model|>special_function_with_opt<|content_invoke_tool_json|>\
                      {\"name\":\"special_function_with_opt\",\"args\":{\"arg1\":1,\"arg2\":2}}\
                      <|end_message|>";
        let (reasoning, content, calls) = served(
            with_tools(),
            &format!(
                "{h}<|content_thinking|>I should call it<|end_message|>\
                 {h}<|content_text|>On it.<|end_message|>{h}{CALL}{second}\
                 {h}<|content_text|>dropped<|end_message|>"
            ),
        );
        assert_eq!(reasoning, "I should call it");
        assert_eq!(content, "On it.");
        assert_eq!(
            calls,
            vec![
                ("special_function".into(), r#"{"arg1":1}"#.into()),
                (
                    "special_function_with_opt".into(),
                    r#"{"arg1":1,"arg2":2}"#.into()
                ),
            ]
        );
        // No name before the marker, spaces inside the JSON (kept as
        // written), a name that is not in the request, a marker inside
        // a string, and args that are not an object.
        let cases = [
            (
                "<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":1}}<|end_message|>",
                ("f", r#"{"a":1}"#),
            ),
            (
                "x<|content_invoke_tool_json|>{\"name\": \"unknown_tool\", \"args\": {\"arg1\": 1}}<|end_message|>",
                ("unknown_tool", r#"{"arg1": 1}"#),
            ),
            (
                "w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":{\"b\":\"<|end_message|>\"}}<|end_message|>",
                ("z", r#"{"b":"<|end_message|>"}"#),
            ),
            (
                "w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":5}<|end_message|>",
                ("z", "{}"),
            ),
            (
                "w<|content_invoke_tool_json|>{\"name\":\"z\\\"q\",\"args\":{}}<|end_message|>",
                ("z\\\"q", "{}"),
            ),
        ];
        for (call, (name, args)) in cases {
            assert_eq!(
                served(with_tools(), &format!("{h}{call}")).2,
                vec![(name.to_string(), args.to_string())],
                "{call}"
            );
        }
        // What upstream refuses: members out of order, an extra member,
        // a space before `{` or before the closing marker.
        for bad in [
            "w<|content_invoke_tool_json|>{\"args\":{},\"name\":\"z\"}<|end_message|>",
            "w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":{}, \"x\":1}<|end_message|>",
            "w<|content_invoke_tool_json|> {\"name\":\"z\",\"args\":{}}<|end_message|>",
            "w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":{}}\n<|end_message|>",
        ] {
            assert_eq!(
                served(with_tools(), &format!("{h}{bad}")),
                (String::new(), String::new(), vec![]),
                "{bad}"
            );
        }
        // Cut off by the token limit: args are what was written of them.
        assert_eq!(
            served(
                with_tools(),
                "<|message_model|>w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":{\"a\":1}}"
            )
            .2,
            vec![("z".to_string(), r#"{"a":1}"#.to_string())]
        );
        assert_eq!(
            served(
                with_tools(),
                "<|message_model|>w<|content_invoke_tool_json|>{\"name\":\"z\",\"args\":{\"a\":1"
            )
            .2,
            vec![("z".to_string(), r#"{"a":1"#.to_string())]
        );
    }

    /// A literal header in a text block is text to the tool stage.
    ///
    /// Sabotage: drop the header on `CallParse::Invalid` in `Calls`;
    /// red.
    #[test]
    fn a_header_written_in_a_text_block_is_text() {
        let text = "<|message_model|><|content_text|>see <|message_model|><|content_invoke_tool_json|>{oops} \
                    and <|message_model|> too<|end_message|>";
        assert_eq!(
            served(with_tools(), text),
            (
                String::new(),
                "see <|message_model|><|content_invoke_tool_json|>{oops} and <|message_model|> too"
                    .into(),
                vec![]
            )
        );
    }

    /// The stream equals the whole-text read at every cut, through both
    /// stages, markers split mid-way included.
    ///
    /// Sabotage: make `partial_suffix` return 0; every cut inside
    /// `<|end_message|>` goes red.
    #[test]
    fn the_stream_equals_the_whole_text_at_every_cut() {
        let h = HEADER;
        let fixtures = [
            (split(), format!("{h}<|content_thinking|>é think<|end_message|>{h}<|content_text|>ü ok<|end_message|>")),
            (Blocks::new(false, true, false), format!("{h}<|content_thinking|>t<|end_message|>{h}<|content_text|>c<|end_message|>")),
            (with_tools(), format!("{h}<|content_text|>x<|end_message|>{h}{CALL}{h}{CALL}")),
            (with_tools(), format!("{h}w<|content_invoke_tool_json|>{{\"name\":\"z\",\"args\":{{\"a\":12}}}}")),
            (split(), format!("{h}<|content_text|>Hi<|end_mes")),
            (split(), "junk".to_string()),
        ];
        for (reader, text) in fixtures {
            let want = served(reader.fresh(), &text);
            let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
            for &cut in &cuts {
                let (a, b) = text.split_at(cut);
                let (reasoning, content) = blocks(reader.fresh(), &[a, b]);
                let mut calls = Calls::default();
                let mut events = Vec::new();
                // The tool stage cut too, at the same place.
                let at = floor_char_boundary(&content, cut.min(content.len()));
                events.extend(calls.push(&content[..at]));
                events.extend(calls.push(&content[at..]));
                events.extend(calls.finish());
                let mut got_text = String::new();
                let mut got_calls = Vec::new();
                for event in events {
                    match event {
                        CallEvent::Text(t) => got_text.push_str(&t),
                        CallEvent::Call(c) => got_calls.push((c.name, c.arguments)),
                    }
                }
                assert_eq!(
                    (reasoning, got_text, got_calls),
                    want,
                    "cut at {cut}: {text}"
                );
            }
            let chars: Vec<String> = text.chars().map(String::from).collect();
            let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
            assert_eq!(
                blocks(reader.fresh(), &pieces),
                whole(reader.fresh(), &text),
                "one char per chunk: {text}"
            );
        }
    }
}
