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

/// v3.2 differs where llama.cpp's parser cannot read what its template
/// writes: a call after text, and every call after the first.
///
/// Sabotage, each red: in `recipient::Parts::step`, read no call in text,
/// hold the text from any `>>>` in it, or read no text after a call; in
/// `ToolCallFormat::heads_text`, say `false`.
#[test]
fn a_functionary_v32_reply_reads_as_its_template_writes_it() {
    const ROME: &str = r#"{"city":"Rome"}"#;
    const OSLO: &str = r#"{"city":"Oslo","days":3}"#;
    let read = |content: &str, calls: &[&str]| Reply {
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|arguments| Call {
                name: "get_weather".to_string(),
                arguments: arguments.to_string(),
                id: None,
            })
            .collect(),
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/meetkai-functionary-medium-v3.2.jinja"),
        crate::policy::parser::recipient::PROMPT,
        include_str!("../../tests/llama_replies/functionary_v32_cases.json"),
        include_str!("../../tests/llama_replies/meetkai-functionary-medium-v3.2.json"),
        &[
            ("text and call", read("Ok.", &[ROME])),
            ("text, two calls", read("Ok.", &[ROME, OSLO])),
            ("two", read("", &[ROME, OSLO])),
            ("marker in the text, then a call", read("a >>> b>", &[ROME])),
            ("two, no newline", read("", &[ROME, OSLO])),
            ("call, then text", read("Done.", &[ROME])),
            ("space after", read("", &[ROME])),
            ("text after", read("Done.", &[ROME])),
            ("no recipient", read("Hello.", &[])),
            ("not offered", read("", &[])),
            ("not json", read("", &["{"])),
            ("spaced arguments", read("", &[ROME])),
            ("python", read("python\nprint(1)", &[])),
            (
                "no tools, a call",
                read("get_weather\n{\"city\": \"Rome\"}", &[]),
            ),
        ],
    );
}
