//! How MiniCPM5 writes a tool call (`common/parsers/minicpm5.cpp`):
//! `<function name="NAME"><param name="KEY">VALUE</param></function>`, with
//! no block around the calls. A text value is bare, or in a CDATA block
//! where it holds markup, which may then have the closing tag in it. The
//! tags are read by the machinery every tagged family shares
//! ([`super::tool_call`]).

pub(crate) const CALL_OPEN: &str = "<function";
pub(crate) const CALL_CLOSE: &str = "</function>";
pub(crate) const PARAM_OPEN: &str = "<param";
pub(crate) const PARAM_CLOSE: &str = "</param>";
pub(crate) const CDATA_OPEN: &str = "<![CDATA[";
pub(crate) const CDATA_CLOSE: &str = "]]>";

/// Upstream's test for the template (`common/chat.cpp`).
pub(crate) fn is_minicpm5_template(source: &str) -> bool {
    [
        "Tool usage guidelines:",
        "<function name=\"",
        "<param name=\"",
    ]
    .iter()
    .all(|text| source.contains(text))
}

/// Where the closing tag of the value that starts `text` is, or `None`
/// while that is not certain.
pub(crate) fn value_end(text: &str) -> Option<usize> {
    if !text.starts_with(CDATA_OPEN) {
        return text.find(PARAM_CLOSE);
    }
    let mut from = CDATA_OPEN.len();
    loop {
        let at = from + text[from..].find(CDATA_CLOSE)? + CDATA_CLOSE.len();
        if text[at..].starts_with(PARAM_CLOSE) {
            return Some(at);
        }
        from = at;
    }
}

/// A value out of its CDATA block, if it has one. The block may not have
/// closed, and the closing tag may have begun after it.
pub(crate) fn unwrapped(value: &str) -> &str {
    let Some(inner) = value.strip_prefix(CDATA_OPEN) else {
        return value;
    };
    match inner.rsplit_once(CDATA_CLOSE) {
        Some((inner, rest)) if PARAM_CLOSE.starts_with(rest) => inner,
        _ => inner,
    }
}
