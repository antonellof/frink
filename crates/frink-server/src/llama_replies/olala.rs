//! Olala's replies: three channels, of which the prompt opens the first.

use super::*;

const ROME: &str = r#"{"city":"Rome"}"#;

/// Where llama.cpp fails a reply its grammar would not have let the model
/// write, this server returns the text and the calls in it.
///
/// Sabotage, each red: in `olala::Channels::step`, send no header of the
/// tools channel on, or take any channel for a thought; in its `thought`,
/// keep nothing; in `headed`, read on after `last`; in `olala::DIALECT`,
/// open on `<toolcalls>`.
#[test]
fn an_olala_reply_reads_as_llama_cpp_reads_it() {
    let read = |reasoning: &str, content: &str, calls: &[(&str, &str, &str)]| Reply {
        reasoning: reasoning.to_string(),
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(name, arguments, id)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                id: Some(id.to_string()),
            })
            .collect(),
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/OVHaiLLM-Olala-v1.0-mini.jinja"),
        "<|im_start|>assistant<|channel_start|>analysis<|content|>",
        include_str!("../../tests/llama_replies/olala_cases.json"),
        include_str!("../../tests/llama_replies/OVHaiLLM-Olala-v1.0-mini.json"),
        &[
            ("two thoughts", read("Hm.More.", "Hello.", &[])),
            ("no channel", read("Hm.", "Hello.", &[])),
            ("another channel", read("Hm.", "Hello.", &[])),
            ("not offered", read("Hm.", "", &[])),
            ("no id", read("Hm.", "", &[])),
            ("not json", read("Hm.", "", &[("get_weather", "{", "a")])),
            (
                "no tools, a call",
                read(
                    "Hm.",
                    "<|channel_start|>tools<|content|><toolcalls><call id=\"call_1\">\
                     <name>get_weather</name><arguments>{\"city\": \"Rome\"}</arguments></call>\
                     </toolcalls><|channel_end|>",
                    &[],
                ),
            ),
            (
                "one offered, one not",
                read("Hm.", "", &[("get_weather", ROME, "call_1")]),
            ),
        ],
    );
}

/// `<|channel_end|>` closes the thought too, so a turn that stopped there
/// would hold no answer.
///
/// Sabotage: in `PromptTemplate::new`, leave `olala` out of the filter; red.
#[test]
fn an_olala_turn_does_not_stop_after_its_thought() {
    let source = include_str!("../../tests/llama_grammars/OVHaiLLM-Olala-v1.0-mini.jinja");
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    assert_eq!(template.end_of_turn(), None);
}
