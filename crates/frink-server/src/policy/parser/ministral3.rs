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

use super::json_args::JsonArgs;
use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// Opens a call.
pub(crate) const CALL_OPEN: &str = "[TOOL_CALLS]";
/// Between a call's name and its arguments.
pub(crate) const ARGS: &str = "[ARGS]";
/// The thought's two markers.
pub(crate) const THINK_OPEN: &str = "[THINK]";
pub(crate) const THINK_CLOSE: &str = "[/THINK]";

#[derive(Debug, Default)]
enum Mode {
    /// The answer, up to the first call.
    #[default]
    Text,
    /// Where a call may start: at the first opener, and right after a
    /// call.
    Call,
    /// Inside a call's arguments.
    Args(JsonArgs),
    /// The grammar ended; the rest of the reply is dropped.
    Done,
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
                        self.mode = Mode::Args(JsonArgs::default());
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
