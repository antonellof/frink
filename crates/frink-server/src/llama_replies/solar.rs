//! Solar Open's replies. At the pin llama.cpp reads a call only when its id
//! is `call00001`, the one of its own probe: those cases are held to its
//! reading, and the same calls with an id of their own to the same answer.

use super::*;

const ROME: &str = r#"{"city":"Rome"}"#;
const OSLO: &str = r#"{"city":"Oslo","days":3}"#;
/// The calls of a reply: names and arguments.
type Named = &'static [(&'static str, &'static str)];

const THEIRS: &str = ", llama.cpp's id";

/// llama.cpp has no id to return, as it takes it for a marker's.
///
/// Sabotage, each red: in `solar::is_solar_template`, say `false`; in the
/// dialect, take the id for the name, or drop it.
#[test]
fn a_solar_reply_is_read_whatever_its_calls_ids_are() {
    let cases = include_str!("../../tests/llama_replies/solar_cases.json");
    let golden = include_str!("../../tests/llama_replies/upstage-Solar-Open-100B.json");
    let weather: Named = &[("get_weather", ROME)];
    let two: Named = &[("get_weather", ROME), ("get_weather", OSLO)];
    const NESTED: &str = r#"{"obj":{"a":"x"},"text":"a \"q\"\n</function"}"#;
    let calls: [(&str, &str, Named); 13] = [
        ("one", "", weather),
        ("text before", "Ok.", weather),
        ("two", "", two),
        ("two, newline", "", two),
        ("two blocks", "", two),
        ("text after", "Done.", weather),
        ("space after", "", weather),
        ("not offered", "", &[]),
        ("no arguments", "", &[("ping", "{}")]),
        ("space before the arguments", "", weather),
        ("not json", "", &[("get_weather", "{")]),
        ("nested", "", &[("put", NESTED)]),
        ("one call allowed", "", weather),
    ];
    let thought = (
        "thought, call",
        "<|think|>Hm.<|end|><|begin|>assistant",
        weather,
    );
    let mut own = Vec::new();
    for (name, content, calls) in calls.into_iter().chain([thought]) {
        for theirs in [false, true] {
            let id = |at: usize| match theirs {
                true => "call00001".to_string(),
                false => format!("abcdefgh{}", at + 1),
            };
            let reply = Reply {
                content: content.to_string(),
                calls: calls
                    .iter()
                    .enumerate()
                    .map(|(at, (name, arguments))| Call {
                        name: name.to_string(),
                        arguments: arguments.to_string(),
                        id: Some(id(at)),
                    })
                    .collect(),
                ..Reply::default()
            };
            own.push((format!("{name}{}", if theirs { THEIRS } else { "" }), reply));
        }
    }
    // What llama.cpp does read is what is read here, but for the id.
    let golden_replies: Map<String, Value> = serde_json::from_str(golden).unwrap();
    let mut agreed = 0;
    for (name, ours) in own.iter().filter(|(name, _)| name.ends_with(THEIRS)) {
        if golden_replies[name]["whole"]["error"].is_null() {
            let theirs = trimmed(expected(&golden_replies, name, "whole"));
            assert_eq!(ours.clone().without_ids(), theirs, "{name}");
            agreed += 1;
        }
    }
    assert_eq!(agreed, 9);
    let own: Vec<_> = own.iter().map(|(n, r)| (n.as_str(), r.clone())).collect();
    check_replies(
        include_str!("../../tests/llama_grammars/upstage-Solar-Open-100B.jinja"),
        "",
        cases,
        golden,
        &own,
    );
}
