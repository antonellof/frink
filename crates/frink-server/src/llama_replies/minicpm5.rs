//! MiniCPM5's replies, held to the pin's reading.

use super::*;
use crate::policy::parser::ToolCallFormat;

/// Where llama.cpp's parser fails a reply its own grammar would not have
/// let the model write, this server returns the text and the calls in it.
///
/// Sabotage, each red: in `minicpm5::is_minicpm5_template`, say `false`;
/// end a CDATA value at the first closing tag; keep the CDATA block in the
/// value; drop a malformed opener.
#[test]
fn a_minicpm5_reply_reads_as_llama_cpp_reads_it() {
    let read = |content: &str, calls: &[(&str, &str)]| Reply {
        reasoning: "Hm.".to_string(),
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(name, arguments)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                ..Call::default()
            })
            .collect(),
        error: None,
    };
    let rome = ("get_weather", r#"{"city":"Rome"}"#);
    check_replies(
        include_str!("../../tests/llama_grammars/openbmb-MiniCPM5-1B.jinja"),
        "<|im_start|>assistant\n<think>\n",
        include_str!("../../tests/llama_replies/minicpm5_cases.json"),
        include_str!("../../tests/llama_replies/openbmb-MiniCPM5-1B.json"),
        &[
            ("free cdata", read("", &[("put", r#"{"free":"hi"}"#)])),
            ("bad boolean", read("", &[("put", r#"{"ok":false}"#)])),
            ("text after", read("Done.", &[rome])),
            (
                "an undeclared argument",
                read("", &[("get_weather", r#"{"city":"Rome","zone":1}"#)]),
            ),
            ("not offered", read("", &[])),
            ("another tag", read("See <function foo> here.", &[])),
            ("two calls, one allowed", read("", &[rome])),
        ],
    );
}

/// The line its template puts between two calls is no text, and a client is
/// not sent it.
///
/// Sabotage: in `ToolCallParser::between_calls`, say `false` for MiniCPM5;
/// red.
#[test]
fn a_line_between_two_minicpm5_calls_is_no_text() {
    use crate::policy::parser::tool_call::{ToolCallEvent, ToolCallParser, ToolSchema};
    let call = r#"<function name="ping"></function>"#;
    let reply = format!("Ok.{call}\n{call}\n");
    for size in [1, reply.len()] {
        let mut parser =
            ToolCallParser::new(ToolCallFormat::MiniCpm5, vec![ToolSchema::new("ping")]);
        let mut events = Vec::new();
        for piece in reply.as_bytes().chunks(size) {
            events.extend(parser.push(std::str::from_utf8(piece).unwrap()));
        }
        events.extend(parser.finish());
        let text: String = events
            .iter()
            .filter_map(|event| match event {
                ToolCallEvent::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "Ok.", "in pieces of {size}");
    }
}
