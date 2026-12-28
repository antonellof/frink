//! LFM2's and LFM2.5's replies, held to the pin's reading. The served name
//! says nothing: the template picks the reader.

use super::*;

const ROME: &str = r#"{"city":"Rome"}"#;

fn read(content: &str, calls: &[(&str, &str)]) -> Reply {
    let call = |(name, arguments): &(&str, &str)| Call {
        name: name.to_string(),
        arguments: arguments.to_string(),
        id: None,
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
/// Sabotage, each red: in `lfm2::PythonValue`, write `None` as it is, leave
/// a `"` between single quotes as it is, or take `\"` there; in
/// `lfm2::Calls`, drop a call to a tool that was not offered.
#[test]
fn an_lfm2_reply_reads_as_llama_cpp_reads_it() {
    let weather = |arguments| read("", &[("get_weather", arguments)]);
    let put = |arguments| read("", &[("put", arguments)]);
    let oslo = || weather(r#"{"city":"Oslo","days":3}"#);
    let mut own = vec![
        (
            "two blocks",
            read("", &[("get_weather", ROME), ("ping", "{}")]),
        ),
        ("text after a call", read("Done.", &[("get_weather", ROME)])),
        ("space after a call", weather(ROME)),
        ("newline before the list", weather(ROME)),
        ("no list", read("", &[])),
        ("space around the equals", weather(ROME)),
        ("space before the comma", oslo()),
        ("a trailing comma", weather(ROME)),
        ("a positional argument", weather("{")),
        ("escapes", put(r#"{"text":"it's "#)),
        ("an unknown escape", put(r#"{"text":""#)),
        ("a bare word", put(r#"{"ok":"#)),
        ("a dict with spaces", put(r#"{"obj":{"a":"x","b":[1,2]}}"#)),
        ("a trailing comma in a dict", put(r#"{"obj":{"a":1,"#)),
        ("a leading zero", weather(r#"{"days":0"#)),
        ("a tuple", put(r#"{"free":"#)),
        ("one call allowed", weather(ROME)),
        // Read as on every template with these tags.
        (
            "space before the thought",
            Reply {
                reasoning: "Hm.".to_string(),
                ..read("Hi.", &[])
            },
        ),
    ];
    let cases = include_str!("../../tests/llama_replies/lfm2_cases.json");
    check_replies(
        include_str!("../../tests/llama_grammars/LFM2.5-8B-A1B.jinja"),
        "",
        cases,
        include_str!("../../tests/llama_replies/LFM2.5-8B-A1B.json"),
        &own,
    );
    // LFM2 has no `<think>` in its template, so there it is text.
    own.pop();
    let text = read("<think>Hm.</think>Hi.", &[("get_weather", ROME)]);
    own.push(("a call inside the thought", text));
    check_replies(
        include_str!("../../tests/llama_grammars/LFM2-8B-A1B.jinja"),
        "",
        cases,
        include_str!("../../tests/llama_replies/LFM2-8B-A1B.json"),
        &own,
    );
}
