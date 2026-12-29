//! Turning a token stream back into an agent-shaped response.
//!
//! A coding agent does not read text: it reads a `content` field, a
//! `reasoning_content` field, and a list of tool calls with JSON
//! arguments. A model emits one undifferentiated stream of tokens with
//! markers in it. These two modules are the translation, and both of
//! them have to work *incrementally*, because the markers straddle
//! token boundaries and SSE cannot retract what it has sent.
//!
//! - [`reasoning`] cuts the chain of thought off the answer.
//! - [`tool_call`] recognizes a call in whichever of a dozen wire
//!   formats the checkpoint was trained on, and streams its arguments
//!   as prefix-stable JSON fragments.
//! - [`inkling`] is Inkling's block grammar, whose two halves run
//!   inside the other two.
//! - [`gemma`] holds Gemma 4's markers and how a call is spelled.
//! - [`cohere`] splits Cohere's blocks.
//! - [`muse`] splits Muse's messages and says how its calls begin.
//! - [`olala`] splits Olala's channels and says how its calls begin.
//! - [`recipient`] reads Functionary v3.2's parts, text and calls.
//! - [`harmony`] holds gpt-oss's message headers and reads its calls,
//!   for the other two.
//! - [`ministral3`] reads Ministral 3's `[TOOL_CALLS]name[ARGS]{...}`
//!   calls for [`tool_call`].
//!
//! They compose in that order: the reasoning parser runs first and
//! hands any tool-call text through verbatim, so the tool parser sees a
//! stream with the thinking already removed.

pub(crate) mod cohere;
pub(crate) mod functionary;
pub(crate) mod gemma;
pub(crate) mod harmony;
pub(crate) mod headed;
#[cfg(test)]
mod hostile;
pub(crate) mod inkling;
mod json_args;
pub(crate) mod json_list;
pub(crate) mod k2_horizon;
pub(crate) mod kimi;
pub(crate) mod lfm2;
pub(crate) mod minicpm5;
pub(crate) mod ministral3;
pub(crate) mod mistral_small;
pub(crate) mod muse;
pub(crate) mod olala;
pub mod reasoning;
#[cfg(test)]
mod reasoning_agreement;
pub(crate) mod recipient;
pub(crate) mod solar;
pub mod tool_call;
pub(crate) mod value_types;

pub use reasoning::{PromptBlock, ReasoningFormat, ReasoningParser};
pub use tool_call::{ToolCallEvent, ToolCallFormat, ToolCallParser};
