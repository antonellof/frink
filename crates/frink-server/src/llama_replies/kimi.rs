//! Kimi K2's replies, held to the pin's reading. The served name says
//! nothing: the template picks the reader.

use super::*;

const ROME: &str = r#"{"city":"Rome"}"#;
const OSLO: &str = r#"{"city":"Oslo","days":3}"#;

fn read(content: &str, calls: &[(&str, &str)]) -> Reply {
    let call = |(id, arguments): &(&str, &str)| Call {
        name: "get_weather".to_string(),
        arguments: arguments.to_string(),
        id: Some(id.to_string()),
    };
    Reply {
        content: content.to_string(),
        calls: calls.iter().map(call).collect(),
        ..Reply::default()
    }
}

/// Where llama.cpp's parser fails a reply its own grammar would not have
/// let the model write, this server returns the text and the calls in it.
///
/// Sabotage, each red: in `kimi::Calls`, keep the space between two
/// markers; go back to `Mode::Between` after arguments that are no JSON;
/// take the name for the id; leave `CALL_OPEN` out of the thought's
/// `tool_starts`.
#[test]
fn a_kimi_k2_reply_reads_as_llama_cpp_reads_it() {
    let first = "functions.get_weather:0";
    let one = || read("", &[(first, ROME)]);
    check_replies(
        include_str!("../../tests/llama_grammars/Kimi-K2-Thinking.jinja"),
        "",
        include_str!("../../tests/llama_replies/kimi_cases.json"),
        include_str!("../../tests/llama_replies/Kimi-K2-Thinking.json"),
        &[
            ("text after the section", read("Done.", &[(first, ROME)])),
            ("text after a call", read("Done.", &[(first, ROME)])),
            ("no index", read("", &[("functions.get_weather", ROME)])),
            ("no functions prefix", read("", &[("get_weather:0", ROME)])),
            ("another id", read("", &[])),
            ("a tool not offered", read("", &[])),
            ("one offered, one not", one()),
            (
                "space between calls",
                read("", &[(first, ROME), ("functions.get_weather:1", OSLO)]),
            ),
            ("space inside the section", one()),
            ("space before the arguments", one()),
            ("space after the arguments", one()),
            ("space after the section", one()),
            ("arguments that are not json", read("", &[(first, "{")])),
            ("one call allowed", one()),
        ],
    );
}
