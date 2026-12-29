//! Functionary v3.2's replies: parts that each begin with whom they are for
//! (`common/parsers/functionary-v3-2.cpp`).
//!
//! ```text
//! >>>all
//! TEXT>>>NAME
//! {…}>>>NAME
//! {…}
//! ```
//!
//! The prompt ends in the first `>>>`. Upstream's parser and grammar leave
//! out every other one, so there a call after text is text and a second call
//! fails the reply. This reads what the template writes.

use super::json_args::JsonArgs;
use super::tool_call::ToolCallEvent;

/// What opens the turn, at the end of the prompt.
pub(crate) const PROMPT: &str = "<|start_header_id|>assistant<|end_header_id|>\n\n>>>";
pub(crate) const OPEN: &str = ">>>";
/// The recipient of text.
pub(crate) const ALL: &str = "all\n";
/// The longest name a tool can have.
const LONGEST: usize = 64;

/// The templates upstream reads with this parser (`common/chat.cpp`).
pub(crate) fn is_recipient_template(source: &str) -> bool {
    source.contains(">>>all") && source.contains(">>>${recipient}")
}

#[derive(Debug, Default)]
enum Mode {
    /// Where a part begins: at the start, and after a call.
    #[default]
    Head,
    Text,
    Args(JsonArgs),
    /// After arguments that stopped being JSON. Nothing is text up to the
    /// next call.
    Broken,
}

/// What follows a `>>>`.
enum Head {
    /// A call: the name, and how long it is with its newline.
    Call(String, usize),
    /// More has to arrive.
    Open,
    Other,
}

/// The reader of one reply.
#[derive(Debug, Default)]
pub(crate) struct Parts {
    mode: Mode,
    buffer: String,
    next: usize,
}

fn is_name(text: &str) -> bool {
    let ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    text.len() <= LONGEST && text.chars().all(ok)
}

/// Reads `text` as the head of a call. The name of a tool that is offered
/// is one once its line ends. Any other is where the arguments follow and
/// `any` allows it.
fn head(text: &str, offered: impl Fn(&str) -> bool, any: bool) -> Head {
    let Some((name, rest)) = text.split_once('\n') else {
        return if is_name(text) {
            Head::Open
        } else {
            Head::Other
        };
    };
    if name.is_empty() || !is_name(name) {
        return Head::Other;
    }
    if offered(name) {
        return Head::Call(name.to_string(), name.len() + 1);
    }
    if !any {
        return Head::Other;
    }
    match rest.trim_start().chars().next() {
        None => Head::Open,
        Some('{') => Head::Call(name.to_string(), name.len() + 1),
        Some(_) => Head::Other,
    }
}

impl Parts {
    /// `any`: whether the request offered tools, so that a call to another
    /// is a call, for the caller to drop.
    pub(crate) fn push(
        &mut self,
        chunk: &str,
        any: bool,
        offered: impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) {
        self.buffer.push_str(chunk);
        while self.step(any, &offered, events) {}
    }

    /// The reply ended. `begins` says whether a text is the start of the
    /// name of a tool that is offered.
    pub(crate) fn finish(
        &mut self,
        begins: impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) {
        let held = std::mem::take(&mut self.buffer);
        match std::mem::take(&mut self.mode) {
            Mode::Head => {
                let part = held.trim_start();
                let part = part.strip_prefix(OPEN).unwrap_or(part);
                let cut = OPEN.starts_with(part) || ALL.starts_with(part) || begins(part);
                if !cut {
                    events.push(ToolCallEvent::Text(held));
                }
            }
            Mode::Text if !held.is_empty() => events.push(ToolCallEvent::Text(held)),
            Mode::Args(args) => events.push(ToolCallEvent::CallEnd {
                index: self.next - 1,
                arguments: args.arguments,
            }),
            Mode::Text | Mode::Broken => {}
        }
    }

    fn start(&mut self, name: String, events: &mut Vec<ToolCallEvent>) {
        let index = self.next;
        self.next += 1;
        events.push(ToolCallEvent::CallStart {
            index,
            name,
            id: None,
        });
        let fragment = "{".to_string();
        events.push(ToolCallEvent::CallArguments { index, fragment });
    }

    /// One decision. Returns whether to run again.
    fn step(
        &mut self,
        any: bool,
        offered: &impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) -> bool {
        match &mut self.mode {
            Mode::Head => {
                let part = self.buffer.trim_start();
                if part.len() < OPEN.len() && OPEN.starts_with(part) {
                    return false;
                }
                let part = part.strip_prefix(OPEN).unwrap_or(part);
                let before = self.buffer.len() - part.len();
                if part.starts_with(ALL) {
                    self.buffer.drain(..before + ALL.len());
                    self.mode = Mode::Text;
                    return true;
                }
                // A call to a tool the request did not offer is dropped by
                // the caller, as every family's is.
                match head(part, offered, any) {
                    Head::Open => false,
                    Head::Other => {
                        self.mode = Mode::Text;
                        true
                    }
                    Head::Call(name, len) => {
                        self.buffer.drain(..before + len);
                        self.start(name, events);
                        self.mode = Mode::Args(JsonArgs::default());
                        true
                    }
                }
            }
            Mode::Text | Mode::Broken => {
                let keep = matches!(self.mode, Mode::Text);
                let mut from = 0;
                let (split, call) = loop {
                    let Some(at) = self.buffer[from..].find(OPEN).map(|at| at + from) else {
                        // A `>` or two may still become the marker.
                        let tail = self.buffer.trim_end_matches('>').len();
                        break (
                            tail.max(self.buffer.len().saturating_sub(OPEN.len() - 1)),
                            None,
                        );
                    };
                    match head(&self.buffer[at + OPEN.len()..], offered, false) {
                        Head::Open => break (at, None),
                        Head::Call(name, len) => break (at, Some((name, OPEN.len() + len))),
                        // `>>>>name` has its marker one further on.
                        Head::Other => from = at + 1,
                    }
                };
                let text: String = self.buffer.drain(..split).collect();
                if keep && !text.is_empty() {
                    events.push(ToolCallEvent::Text(text));
                }
                let Some((name, len)) = call else {
                    return false;
                };
                self.buffer.drain(..len);
                self.start(name, events);
                self.mode = Mode::Args(JsonArgs::default());
                true
            }
            Mode::Args(args) => {
                let index = self.next - 1;
                if args.is_unfed() {
                    let blank = self.buffer.len() - self.buffer.trim_start().len();
                    self.buffer.drain(..blank);
                }
                let sent = args.arguments.len();
                let (read, end) = args.read(&self.buffer);
                self.buffer.drain(..read);
                let fragment = args.arguments[sent..].to_string();
                if !fragment.is_empty() {
                    events.push(ToolCallEvent::CallArguments { index, fragment });
                }
                let Some(whole) = end else {
                    return false;
                };
                let arguments = std::mem::take(&mut args.arguments);
                events.push(ToolCallEvent::CallEnd { index, arguments });
                self.mode = if whole { Mode::Head } else { Mode::Broken };
                true
            }
        }
    }
}
