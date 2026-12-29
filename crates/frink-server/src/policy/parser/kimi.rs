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
//! The thought is [`super::ReasoningFormat::KimiK2`]'s; [`super::headed`]
//! reads the rest. The section's markers and the call's closer may be left
//! out. The whole of `functions.NAME:INDEX` is the call's id: the template
//! of a later turn writes the call back from it.

use super::headed::Dialect;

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

pub(crate) static DIALECT: Dialect = Dialect {
    markers: &MARKERS,
    openers: &[SECTION_OPEN, CALL_OPEN],
    call_open: CALL_OPEN,
    args: ARGS,
    last: None,
    read_head: |id| (name_in(id), Some(id)),
};

/// The tool an id names: `functions.NAME:INDEX` without what is around the
/// name.
fn name_in(id: &str) -> &str {
    let name = id.strip_prefix(NAMESPACE).unwrap_or(id);
    match name.rsplit_once(':') {
        Some((name, index)) if index.bytes().all(|b| b.is_ascii_digit()) => name,
        _ => name,
    }
}
