//! One streamed chat choice's incremental parser state.
//!
//! What travels together per completion: the reader of its reply
//! ([`crate::reply_reader`]) and how many calls have already gone out on
//! the wire. They were locals in
//! `chat_completions_stream`, which made the route a ONE-CHOICE route
//! -- `index: 0` was written into every chunk it sent, and `n` > 1
//! with `stream` was refused partly for that reason.
//!
//! As a value there is one per choice, and the route indexes them. The
//! rules are unchanged; what changed is that there can be several.

use std::cell::Cell;

use crate::policy::parser::ToolCallEvent;
use crate::reply_reader::{Piece, ReplyReader};
use crate::{tool_call_deltas, ChatCompletionChunkChoice, ChatCompletionChunkDelta, ToolCallDelta};

/// The wire pieces one chunk of one choice carries.
pub(crate) struct Delta {
    pub(crate) reasoning: String,
    pub(crate) content: String,
    pub(crate) tool_calls: Vec<ToolCallDelta>,
}

impl Delta {
    /// Whether there is anything to send. Both parsers withhold
    /// partial markers, so a chunk can legitimately produce nothing at
    /// all this time round.
    pub(crate) fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }

    /// The wire choice, at `index`, announcing the role on the first
    /// chunk this choice sends.
    pub(crate) fn into_choice(self, index: usize, first: bool) -> ChatCompletionChunkChoice {
        ChatCompletionChunkChoice {
            index,
            delta: ChatCompletionChunkDelta {
                role: first.then_some("assistant"),
                content: (!self.content.is_empty()).then_some(self.content),
                reasoning_content: (!self.reasoning.is_empty()).then_some(self.reasoning),
                tool_calls: (!self.tool_calls.is_empty()).then_some(self.tool_calls),
            },
            finish_reason: None,
        }
    }
}

/// One choice's reader, and whether it has sent anything yet.
pub(crate) struct ChoiceEmitter {
    reader: ReplyReader,
    /// How many calls have been opened on the wire, so the terminal
    /// chunk knows whether to say `tool_calls` and does not repeat what
    /// already went out.
    calls: Cell<usize>,
    /// False until this choice has sent a chunk, which is what decides
    /// where its `role` goes. PER CHOICE: a client reading
    /// `choices[].index` gets a role on the first chunk of each, not
    /// one role for the whole stream.
    started: bool,
}

impl ChoiceEmitter {
    /// `offered` is empty when the request has no live tools.
    pub(crate) fn new(posture: &crate::output::OutputPosture, offered: &[crate::ToolDef]) -> Self {
        ChoiceEmitter {
            reader: ReplyReader::new(posture, offered),
            calls: Cell::new(0),
            started: false,
        }
    }

    /// Marks the role as sent, returning whether this call was the one
    /// that did it.
    pub(crate) fn start(&mut self) -> bool {
        let first = !self.started;
        self.started = true;
        first
    }

    /// How many calls the reply holds so far, with those of the message it
    /// continues.
    pub(crate) fn opened_calls(&self) -> usize {
        self.calls.get().max(self.reader.start().calls.len())
    }

    /// One generated chunk, split into what the wire carries.
    pub(crate) fn push(&mut self, chunk: &str) -> Delta {
        let piece = self.reader.push(chunk);
        self.delta(piece)
    }

    /// Whatever the reader is still withholding.
    pub(crate) fn flush(&mut self) -> Delta {
        let piece = self.reader.finish();
        self.delta(piece)
    }

    fn delta(&mut self, mut piece: Piece) -> Delta {
        // The message this goes on from has the id of its last call, so the
        // chunks after it need no name, as llama-server sends none. The
        // other routes open an item for it.
        let had = self.reader.start().calls.len();
        piece.events.retain(|event| {
            !matches!(event, ToolCallEvent::CallStart { index, id: Some(_), .. } if *index < had)
        });
        let (content, tool_calls) = tool_call_deltas(piece.events, &self.calls);
        Delta {
            reasoning: piece.reasoning,
            content,
            tool_calls,
        }
    }
}
