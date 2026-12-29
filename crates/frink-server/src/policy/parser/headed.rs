//! Calls whose head is not JSON: a marker, a head with the name and maybe
//! the id, a second marker, and the arguments as JSON. [`super::kimi`] and
//! [`super::mistral_small`] each say how theirs are written, in a
//! [`Dialect`].
//!
//! llama.cpp answers a reply that does not fit with an error. Here such a
//! reply is read for what is in it: text after a call is text, a call whose
//! arguments stop being JSON ends there with them open, and one to a tool
//! that was not offered is dropped.

use super::json_args::JsonArgs;
use super::tool_call::ToolCallEvent;
use crate::policy::detokenize::{floor_char_boundary, stop_prefix_holdback};

/// How a family writes a call's head, and what stands around the calls.
pub(crate) struct Dialect {
    /// Every marker that is not text once a call has begun.
    pub(crate) markers: &'static [&'static str],
    /// The markers that begin the calls; before one, the others are text.
    pub(crate) openers: &'static [&'static str],
    pub(crate) call_open: &'static str,
    /// Between a call's head and its arguments.
    pub(crate) args: &'static str,
    /// The marker nothing is read after. Up to it there is no text: the
    /// calls have a channel of their own.
    pub(crate) last: Option<&'static str>,
    /// The name and the id in a head.
    pub(crate) read_head: fn(&str) -> (&str, Option<&str>),
}

impl std::fmt::Debug for Dialect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dialect({})", self.call_open)
    }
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
    /// next marker that ends a call or opens one.
    Broken,
    /// After [`Dialect::last`].
    Done,
}

/// The tool-stage reader of one reply.
#[derive(Debug)]
pub(crate) struct Calls {
    dialect: &'static Dialect,
    buffer: String,
    mode: Mode,
    /// Whether the section or a call has begun, after which the closers
    /// are no text.
    begun: bool,
    /// Whether nothing but space came since the last marker.
    after_marker: bool,
    /// The index of the next call.
    next: usize,
    /// Whether the last call brought an id.
    identified: bool,
}

impl Calls {
    pub(crate) fn new(dialect: &'static Dialect) -> Self {
        Calls {
            dialect,
            buffer: String::new(),
            mode: Mode::default(),
            begun: false,
            after_marker: false,
            next: 0,
            identified: false,
        }
    }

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
                let rest = held.trim_start();
                let markers = self.dialect.markers;
                let structure = held.starts_with(self.dialect.call_open)
                    || if rest.is_empty() {
                        self.after_marker
                    } else {
                        self.begun && markers.iter().any(|m| m.starts_with(rest))
                    };
                if !structure && !held.is_empty() {
                    events.push(ToolCallEvent::Text(held));
                }
            }
            Mode::Args(args, Some(index)) => events.push(ToolCallEvent::CallEnd {
                index,
                arguments: args.arguments,
            }),
            Mode::Args(_, None) | Mode::Broken | Mode::Done => {}
        }
    }

    /// Whether the last call brought its id, which is whole once the call
    /// has begun.
    pub(crate) fn last_has_id(&self) -> bool {
        self.identified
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
            Mode::Done => {
                self.buffer.clear();
                false
            }
            Mode::Broken => {
                let markers = self.dialect.markers;
                let next = markers
                    .iter()
                    .filter(|m| **m != self.dialect.args)
                    .filter_map(|m| self.buffer.find(m))
                    .min();
                let split = next.unwrap_or_else(|| self.decided(markers));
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
        let dialect = self.dialect;
        let known = if self.begun {
            dialect.markers
        } else {
            dialect.openers
        };
        let found = known
            .iter()
            .filter_map(|marker| Some((self.buffer.find(marker)?, *marker)))
            .min();
        let split = found.map_or_else(|| self.decided(known), |(at, _)| at);
        // Space between two markers is no text, and space that a marker may
        // still follow waits.
        let blank = self.after_marker && self.buffer[..split].trim().is_empty();
        if split > 0 && !blank {
            let text = self.buffer.drain(..split).collect();
            if !(self.begun && dialect.last.is_some()) {
                events.push(ToolCallEvent::Text(text));
            }
            self.after_marker = false;
        } else if found.is_some() {
            self.buffer.drain(..split);
        }
        let Some((_, marker)) = found else {
            return false;
        };
        self.begun = true;
        self.after_marker = true;
        if marker != dialect.call_open {
            self.buffer.drain(..marker.len());
            if dialect.last == Some(marker) {
                self.mode = Mode::Done;
            }
            return true;
        }
        let head = &self.buffer[marker.len()..];
        let end = dialect
            .markers
            .iter()
            .filter_map(|marker| Some((head.find(marker)?, *marker)))
            .min();
        let Some((at, end)) = end else {
            return false;
        };
        let head = head[..at].trim().to_string();
        self.buffer.drain(..marker.len() + at);
        if end != dialect.args {
            // No arguments came: the call is dropped.
            return true;
        }
        self.buffer.drain(..end.len());
        let (name, id) = (dialect.read_head)(&head);
        let index = offered(name).then_some(self.next);
        if let Some(index) = index {
            self.next += 1;
            self.identified = id.is_some();
            events.push(ToolCallEvent::CallStart {
                index,
                name: name.to_string(),
                id: id.map(str::to_string),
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

#[cfg(test)]
mod tests {
    use super::super::{kimi, mistral_small};
    use super::*;

    /// A stream sends every text event, so space between the markers must
    /// not be one, wherever the reply is cut.
    ///
    /// Sabotage, red: in `step_between`, let nothing be blank.
    #[test]
    fn space_between_two_markers_is_no_text() {
        let kimi = "Ok.<|tool_calls_section_begin|>\n\
                    <|tool_call_begin|>functions.put:0<|tool_call_argument_begin|>{}<|tool_call_end|> \
                    <|tool_call_begin|>functions.put:1<|tool_call_argument_begin|>{}<|tool_call_end|>\n\
                    <|tool_calls_section_end|>\n";
        let mistral = "Ok.[TOOL_CALLS]put[CALL_ID]a[ARGS] {}\n[TOOL_CALLS]put[CALL_ID]b[ARGS]{} ";
        let replies = [(&kimi::DIALECT, kimi), (&mistral_small::DIALECT, mistral)];
        let cuts = replies.iter().flat_map(|(dialect, reply)| {
            (0..=reply.len()).map(move |cut| (*dialect, reply.split_at(cut)))
        });
        for (dialect, (one, two)) in cuts {
            let (mut calls, mut events) = (Calls::new(dialect), Vec::new());
            for piece in [one, two] {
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
            assert_eq!(text, "Ok.", "{dialect:?} cut after {one:?}");
        }
    }
}
