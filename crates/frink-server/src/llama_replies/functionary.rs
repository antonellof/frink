//! Functionary v3.1's replies, held to the pin's reading.

use super::*;

/// Where llama.cpp's parser fails a reply its own grammar would not have
/// let the model write, this server returns the text and the calls in it.
///
/// Sabotage, each red: in `functionary::is_functionary_template`, say
/// `false`; leave `CALL_CLOSE` out of the dialect's markers.
#[test]
fn a_functionary_reply_reads_as_llama_cpp_reads_it() {
    let read = |content: &str, calls: &[(&str, &str)]| Reply {
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(name, arguments)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                id: None,
            })
            .collect(),
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/meetkai-functionary-medium-v3.1.jinja"),
        "",
        include_str!("../../tests/llama_replies/functionary_cases.json"),
        include_str!("../../tests/llama_replies/meetkai-functionary-medium-v3.1.json"),
        &[
            (
                "text after",
                read("Done.", &[("get_weather", r#"{"city":"Rome"}"#)]),
            ),
            ("not offered", read("", &[])),
            ("not json", read("", &[("get_weather", "{")])),
        ],
    );
}
