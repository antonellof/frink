//! Mistral Small 3.2's calls: `[TOOL_CALLS]NAME[CALL_ID]ID[ARGS]{…}`, one
//! after the other, read by [`super::headed`].
//!
//! llama.cpp has no parser written for them. It derives one from the
//! template (`common/chat-diff-analyzer.cpp`), and at the pin that
//! derivation goes wrong when the template is given `</s>`, the end token
//! every checkpoint has: the rule then asks for `[ARGS]` before the id as
//! well as after it, and the calls the template writes are errors. Without
//! an end token, as in upstream's own test of this template, it derives the
//! rule above. The goldens are recorded that way.

use super::headed::Dialect;
use super::ministral3::{ARGS, CALL_OPEN};

/// Between a call's name and its id.
pub(crate) const CALL_ID: &str = "[CALL_ID]";

/// Ministral 3's markers with an id between the name and the arguments.
pub(crate) fn is_mistral_small_template(source: &str) -> bool {
    [CALL_OPEN, CALL_ID, ARGS]
        .iter()
        .all(|marker| source.contains(marker))
}

pub(crate) static DIALECT: Dialect = Dialect {
    markers: &[CALL_OPEN, ARGS],
    openers: &[CALL_OPEN],
    call_open: CALL_OPEN,
    args: ARGS,
    last: None,
    read_head: |head| match head.split_once(CALL_ID) {
        Some((name, id)) => (name, Some(id).filter(|id| !id.is_empty())),
        None => (head, None),
    },
};
