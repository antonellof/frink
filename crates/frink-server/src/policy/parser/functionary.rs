//! Functionary v3.1's calls: `<function=NAME>{…}</function>`, one after the
//! other, read by [`super::headed`]. llama.cpp derives the same rule from
//! the template.

use super::headed::Dialect;

pub(crate) const CALL_OPEN: &str = "<function=";
pub(crate) const ARGS: &str = ">";
pub(crate) const CALL_CLOSE: &str = "</function>";

/// The example the template shows the model. Qwen3-Coder's tags begin the
/// same way, and have no JSON after the name.
pub(crate) fn is_functionary_template(source: &str) -> bool {
    source.contains("<function=example_function_name>{")
}

pub(crate) static DIALECT: Dialect = Dialect {
    markers: &[CALL_OPEN, CALL_CLOSE, ARGS],
    openers: &[CALL_OPEN],
    call_open: CALL_OPEN,
    args: ARGS,
    last: None,
    read_head: |name| (name, None),
};
