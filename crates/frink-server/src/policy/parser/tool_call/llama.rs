//! Llama 3.x calls: a JSON object that names an offered tool, anywhere in
//! a reply, with `<|python_tag|>` before it or not.
//!
//! No marker says where one starts, so the object's keys do. llama.cpp's
//! rule for these templates takes `{"name": …, "parameters": …}` with
//! `"type": "function"` before it or not, and calls with commas between
//! them. This reader takes more, because a call may come from a model or a
//! request without that grammar: the keys in any order, `arguments` for
//! `parameters`, and `;` or nothing between two calls.

use super::cut::json_call;
use super::*;
use crate::policy::parser::json_list::USUAL_KEYS;

/// Where the reader is in the reply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Place {
    /// Only whitespace so far, which goes if a call follows it.
    #[default]
    Start,
    Text,
    /// Behind a call: what separates two is not text.
    AfterCall,
}

/// The first thing in a text that is a call, or may become one.
struct Found {
    /// Where the text before it ends.
    text: usize,
    /// Its object, whole or still open.
    object: std::ops::Range<usize>,
    read: Read,
}

enum Read {
    Whole(ToolCall),
    /// Cut off after its tool was named: the name, the arguments so far.
    Open(String, String),
    /// Cut off before that.
    Unnamed,
}

impl ToolCallParser {
    fn find_llama(&self, text: &str) -> Option<Found> {
        let marker = self.markers.open;
        let mut from = 0;
        while let Some(at) = text[from..].find('{').map(|i| i + from) {
            from = at + 1;
            let Ok(head) = json_call(&text[at..], USUAL_KEYS) else {
                continue;
            };
            let (end, read) = match (json_object_end(&text[at..]), head) {
                (Some(len), _) => {
                    from = at + len;
                    let Some(call) = self.call_from_json(&text[at..from], 0) else {
                        continue;
                    };
                    (from, Read::Whole(call))
                }
                (None, None) => (text.len(), Read::Unnamed),
                (None, Some((name, arguments, _))) if self.known(&name) => {
                    (text.len(), Read::Open(name, arguments))
                }
                (None, Some(_)) => continue,
            };
            let before = text[..at].trim_end();
            return Some(Found {
                text: before.strip_suffix(marker).map_or(at, str::len),
                object: at..end,
                read,
            });
        }
        None
    }

    /// Whether `text` holds a call or the start of one.
    pub(super) fn holds_llama_call(&self, text: &str) -> bool {
        self.find_llama(text).is_some()
    }

    /// Where a call starts that `text` ends in before its tool is named.
    pub(super) fn unnamed_llama_call(&self, text: &str) -> Option<usize> {
        let found = self.find_llama(text)?;
        matches!(found.read, Read::Unnamed).then_some(found.text)
    }

    /// Everything of the buffer that is decided, and all of it when the
    /// reply has `ended`.
    pub(super) fn drain_llama(&mut self, ended: bool, events: &mut Vec<ToolCallEvent>) {
        loop {
            if self.llama == Place::AfterCall {
                let between = |c: char| c.is_whitespace() || matches!(c, ',' | ';');
                let kept = self.buffer.trim_start_matches(between).len();
                self.buffer.drain(..self.buffer.len() - kept);
            }
            let Some(found) = self.find_llama(&self.buffer) else {
                let split = if ended {
                    self.buffer.len()
                } else {
                    self.undecided_llama()
                };
                return self.llama_text(split, false, events);
            };
            let whole = matches!(found.read, Read::Whole(_));
            self.llama_text(found.text, whole || ended, events);
            if !whole && !ended {
                return;
            }
            self.buffer.drain(..found.object.end - found.text);
            self.llama = Place::AfterCall;
            match found.read {
                Read::Whole(call) => self.emit_call(call, events),
                Read::Open(name, arguments) => {
                    let call = ToolCall {
                        index: self.emitted,
                        name,
                        arguments,
                        id: None,
                    };
                    self.emit_call(call, events);
                }
                Read::Unnamed => {}
            }
        }
    }

    /// How much of a buffer without a call in it is text whatever comes
    /// next: not the marker, whole or begun, nor what follows it blank.
    fn undecided_llama(&self) -> usize {
        let marker = self.markers.open;
        let blank = self.buffer.trim_end();
        if blank.is_empty() && self.llama == Place::Start {
            return 0;
        }
        if let Some(text) = blank.strip_suffix(marker) {
            return text.len();
        }
        let hold = stop_prefix_holdback(&self.buffer, &[marker.to_string()]);
        floor_char_boundary(&self.buffer, self.buffer.len() - hold)
    }

    /// The first `len` bytes of the buffer as text, before a call or not.
    fn llama_text(&mut self, len: usize, before_call: bool, events: &mut Vec<ToolCallEvent>) {
        if len == 0 {
            return;
        }
        let text: String = self.buffer.drain(..len).collect();
        if self.llama == Place::Start && before_call && text.trim().is_empty() {
            return;
        }
        self.llama = Place::Text;
        events.push(ToolCallEvent::Text(text));
    }
}
