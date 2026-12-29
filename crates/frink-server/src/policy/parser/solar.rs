//! Solar Open's calls, read by [`super::headed`]: in a section,
//! `<|tool_call:begin|>ID<|tool_call:name|>NAME<|tool_call:args|>{…}<|tool_call:end|>`.
//!
//! llama.cpp derives its rule from the template, and at the pin takes the
//! id of its own probe, `call00001`, for a part of the marker: a call with
//! any other id is an error there. Here the id is any text without a `<`, which the
//! template asks for and writes back in a later turn.

use super::headed::Dialect;

pub(crate) const SECTION_OPEN: &str = "<|tool_calls|>";
pub(crate) const SECTION_CLOSE: &str = "<|calls|>";
pub(crate) const CALL_OPEN: &str = "<|tool_call:begin|>";
/// Between a call's id and its name.
pub(crate) const NAME: &str = "<|tool_call:name|>";
pub(crate) const ARGS: &str = "<|tool_call:args|>";
pub(crate) const CALL_CLOSE: &str = "<|tool_call:end|>";

pub(crate) fn is_solar_template(source: &str) -> bool {
    [SECTION_OPEN, CALL_OPEN, NAME, ARGS]
        .iter()
        .all(|marker| source.contains(marker))
}

pub(crate) static DIALECT: Dialect = Dialect {
    markers: &[SECTION_OPEN, SECTION_CLOSE, CALL_OPEN, CALL_CLOSE, ARGS],
    openers: &[SECTION_OPEN, CALL_OPEN],
    call_open: CALL_OPEN,
    args: ARGS,
    last: None,
    read_head: |head| match head.split_once(NAME) {
        Some((id, name)) => (name, Some(id).filter(|id| !id.is_empty())),
        None => (head, None),
    },
};
