//! Kimi K2's calls: a section of
//! `<|tool_call_begin|>functions.NAME:INDEX<|tool_call_argument_begin|>{…}<|tool_call_end|>`.
//!
//! llama.cpp reads them with `common_chat_params_init_kimi_k2`
//! (`common/parsers/kimi-k2.cpp`), chosen by the template's own text
//! ([`is_kimi_k2_template`]):
//!
//! ```text
//! ["<think>" REASONING ["</think>"]] CONTENT
//! [SECTION_OPEN] (CALL_OPEN ID ARGS JSON [CALL_CLOSE])* [SECTION_CLOSE]
//! ```
//!
//! The thought is [`super::ReasoningFormat::KimiK2`]'s; [`Calls`] reads the
//! rest. The section's markers and the call's closer may be left out. The
//! whole of `functions.NAME:INDEX` is the call's id: the template of a
//! later turn writes the call back from it.
//!
//! llama.cpp answers a reply that does not fit with an error. Here such a
//! reply is read for what is in it: text after a call is text, a call whose
//! arguments stop being JSON ends there with them open, and one to a tool
//! that was not offered is dropped.

use super::json_args::JsonArgs;
use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

pub(crate) const SECTION_OPEN: &str = "<|tool_calls_section_begin|>";
pub(crate) const SECTION_CLOSE: &str = "<|tool_calls_section_end|>";
/// Opens a call.
pub(crate) const CALL_OPEN: &str = "<|tool_call_begin|>";
pub(crate) const CALL_CLOSE: &str = "<|tool_call_end|>";
/// Between a call's id and its arguments.
pub(crate) const ARGS: &str = "<|tool_call_argument_begin|>";
/// Before the name in an id.
pub(crate) const NAMESPACE: &str = "functions.";

/// Every marker that is not text once a call has begun.
const MARKERS: [&str; 5] = [SECTION_OPEN, SECTION_CLOSE, CALL_OPEN, CALL_CLOSE, ARGS];

/// The templates upstream reads with its Kimi K2 parser
/// (`common/chat.cpp`).
pub(crate) fn is_kimi_k2_template(source: &str) -> bool {
    source.contains(SECTION_OPEN) && source.contains(CALL_OPEN)
}

#[derive(Debug, Default)]
enum Mode {
    /// Text, and the markers between calls.
    #[default]
    Between,
    /// Inside a call's arguments. `None` reads those of a call that is
    /// dropped.
    Args(JsonArgs, Option<usize>),
    /// After arguments that stopped being JSON: nothing is text up to the
    /// next marker.
    Broken,
}

/// The tool-stage reader of one reply.
#[derive(Debug, Default)]
pub(crate) struct Calls {
    buffer: String,
    mode: Mode,
    /// Whether the section or a call has begun, after which the closers
    /// are no text.
    begun: bool,
    /// The index of the next call.
    next: usize,
}

impl Calls {
    /// `offered` tells the tools a call may name.
    pub(crate) fn push(
        &mut self,
        chunk: &str,
        offered: impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) {
        self.buffer.push_str(chunk);
        while self.step(&offered, events) {}
    }

    /// The reply ended. A marker it ended inside of is no text once a call
    /// has begun, nor is a call without its id.
    pub(crate) fn finish(&mut self, events: &mut Vec<ToolCallEvent>) {
        let held = std::mem::take(&mut self.buffer);
        match std::mem::take(&mut self.mode) {
            Mode::Between => {
                let structure = held.starts_with(CALL_OPEN)
                    || self.begun && MARKERS.iter().any(|m| m.starts_with(held.trim_start()));
                if !structure {
                    events.push(ToolCallEvent::Text(held));
                }
            }
            Mode::Args(args, Some(index)) => events.push(ToolCallEvent::CallEnd {
                index,
                arguments: args.arguments,
            }),
            Mode::Args(_, None) | Mode::Broken => {}
        }
    }

    /// Whether a call has begun. Its id is whole by then.
    pub(crate) fn has_call(&self) -> bool {
        self.next > 0
    }

    /// Whether a call's arguments are still arriving.
    pub(crate) fn in_a_call(&self) -> bool {
        matches!(self.mode, Mode::Args(_, Some(_)))
    }

    /// One decision. Returns whether to run again.
    fn step(&mut self, offered: &impl Fn(&str) -> bool, events: &mut Vec<ToolCallEvent>) -> bool {
        match &mut self.mode {
            Mode::Between => self.step_between(offered, events),
            Mode::Args(args, index) => {
                if args.is_unfed() {
                    // Upstream's grammar has no space here.
                    let blank = self.buffer.len() - self.buffer.trim_start().len();
                    self.buffer.drain(..blank);
                }
                let sent = args.arguments.len();
                let (read, end) = args.read(&self.buffer);
                self.buffer.drain(..read);
                let fragment = args.arguments[sent..].to_string();
                let Some(whole) = end else {
                    if let (Some(index), false) = (*index, fragment.is_empty()) {
                        events.push(ToolCallEvent::CallArguments { index, fragment });
                    }
                    return false;
                };
                let mut fragment = fragment;
                if whole && !args.is_object() {
                    // Upstream's reading of arguments that are no object.
                    args.arguments.push('}');
                    fragment.push('}');
                }
                if let Some(index) = *index {
                    if !fragment.is_empty() {
                        events.push(ToolCallEvent::CallArguments { index, fragment });
                    }
                    let arguments = std::mem::take(&mut args.arguments);
                    events.push(ToolCallEvent::CallEnd { index, arguments });
                }
                self.mode = if whole { Mode::Between } else { Mode::Broken };
                true
            }
            Mode::Broken => {
                let next = MARKERS.iter().filter_map(|m| self.buffer.find(m)).min();
                let split = next.unwrap_or_else(|| self.decided(&MARKERS));
                self.buffer.drain(..split);
                if next.is_some() {
                    self.mode = Mode::Between;
                }
                next.is_some()
            }
        }
    }

    /// How much of the buffer can begin none of `markers`.
    fn decided(&self, markers: &[&str]) -> usize {
        let markers: Vec<String> = markers.iter().map(|m| m.to_string()).collect();
        let hold = stop_prefix_holdback(&self.buffer, &markers);
        floor_char_boundary(&self.buffer, self.buffer.len() - hold)
    }

    fn step_between(
        &mut self,
        offered: &impl Fn(&str) -> bool,
        events: &mut Vec<ToolCallEvent>,
    ) -> bool {
        // A closer with nothing open is text.
        let known: &[&str] = if self.begun {
            &MARKERS
        } else {
            &[SECTION_OPEN, CALL_OPEN]
        };
        let found = known
            .iter()
            .filter_map(|marker| Some((self.buffer.find(marker)?, *marker)))
            .min();
        let split = found.map_or_else(|| self.decided(known), |(at, _)| at);
        // Space between two markers is no text, and space that a marker may
        // still follow waits.
        let blank = self.begun && self.buffer[..split].trim().is_empty();
        if split > 0 && !blank {
            let text = self.buffer.drain(..split).collect();
            events.push(ToolCallEvent::Text(text));
        } else if found.is_some() {
            self.buffer.drain(..split);
        }
        let Some((_, marker)) = found else {
            return false;
        };
        self.begun = true;
        if marker != CALL_OPEN {
            self.buffer.drain(..marker.len());
            return true;
        }
        let head = &self.buffer[CALL_OPEN.len()..];
        let end = MARKERS
            .iter()
            .filter_map(|marker| Some((head.find(marker)?, *marker)))
            .min();
        let Some((at, end)) = end else {
            return false;
        };
        let id = head[..at].trim().to_string();
        self.buffer.drain(..CALL_OPEN.len() + at);
        if end != ARGS {
            // No arguments came: the call is dropped.
            return true;
        }
        self.buffer.drain(..ARGS.len());
        let name = name_in(&id).to_string();
        let index = offered(&name).then_some(self.next);
        if let Some(index) = index {
            self.next += 1;
            events.push(ToolCallEvent::CallStart {
                index,
                name,
                id: Some(id),
            });
            events.push(ToolCallEvent::CallArguments {
                index,
                fragment: "{".to_string(),
            });
        }
        self.mode = Mode::Args(JsonArgs::default(), index);
        true
    }
}

/// The tool an id names: `functions.NAME:INDEX` without what is around the
/// name.
fn name_in(id: &str) -> &str {
    let name = id.strip_prefix(NAMESPACE).unwrap_or(id);
    match name.rsplit_once(':') {
        Some((name, index)) if index.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream sends every text event, so space between the markers must
    /// not be one, wherever the reply is cut.
    ///
    /// Sabotage, red: in `step_between`, let nothing be blank.
    #[test]
    fn space_between_two_markers_is_no_text() {
        let call = |n: usize| format!("{CALL_OPEN}functions.put:{n}{ARGS}{{}}{CALL_CLOSE}");
        let reply = format!(
            "Ok.{SECTION_OPEN}\n{} {}\n{SECTION_CLOSE}\n",
            call(0),
            call(1)
        );
        for cut in 0..=reply.len() {
            let (mut calls, mut events) = (Calls::default(), Vec::new());
            for piece in [&reply[..cut], &reply[cut..]] {
                calls.push(piece, |_| true, &mut events);
            }
            calls.finish(&mut events);
            let text: String = events
                .iter()
                .filter_map(|event| match event {
                    ToolCallEvent::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(text, "Ok.", "cut at {cut}");
        }
    }
}
