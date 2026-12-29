//! The replies of the families whose calls are JSON in a wrapper of their
//! own (Apriel, Nemotron Nano v2, MiniMax-M1), held to the pin's reading.
//! The served name says nothing: the template picks the reader.

use super::*;

const ROME: (&str, &str) = ("get_weather", r#"{"city":"Rome"}"#);
const OSLO: (&str, &str) = ("get_weather", r#"{"city":"Oslo","days":3}"#);

/// Where llama.cpp's parser fails a reply its own grammar would not have
/// let the model write, this server returns the text and the calls in it.
/// `two` is how MiniMax-M1's own template writes two calls.
///
/// Sabotage, each red: in `ToolCallParser::parse_json_blocks`, leave out
/// `cut_list`; in `Wrapper::of_template`, look for `<tool_calls>` alone or
/// for no Nemotron; in `extract_tool_calls`, leave `JsonList` out.
#[test]
fn a_wrapped_json_reply_reads_as_llama_cpp_reads_it() {
    let families = [
        (
            include_str!("../../tests/llama_grammars/unsloth-Apriel-1.5.jinja"),
            include_str!("../../tests/llama_replies/apriel_cases.json"),
            include_str!("../../tests/llama_replies/unsloth-Apriel-1.5.json"),
            "",
        ),
        (
            include_str!("../../tests/llama_grammars/NVIDIA-Nemotron-Nano-v2.jinja"),
            include_str!("../../tests/llama_replies/nemotron_cases.json"),
            include_str!("../../tests/llama_replies/NVIDIA-Nemotron-Nano-v2.json"),
            "<think>\n",
        ),
        (
            include_str!("../../tests/llama_grammars/MiniMax-M1.jinja"),
            include_str!("../../tests/llama_replies/minimax_m1_cases.json"),
            include_str!("../../tests/llama_replies/MiniMax-M1.json"),
            "",
        ),
    ];
    for (template, cases, golden, prompt) in families {
        let nemotron = !prompt.is_empty();
        let read = |content: &str, calls: &[(&str, &str)]| Reply {
            reasoning: if nemotron { "Hm." } else { "" }.to_string(),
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
        let mut own = vec![
            ("two, no comma", read("", &[ROME, OSLO])),
            ("text after", read("Done.", &[ROME])),
            ("not offered", read("", &[])),
            ("one offered, one not", read("", &[ROME])),
            ("an id", read("", &[ROME])),
            ("arguments first", read("", &[ROME])),
            ("empty list", read("", &[])),
            ("not json", read("", &[])),
        ];
        if !nemotron {
            own.push(("two blocks", read("", &[ROME, OSLO])));
            own.push(("space after", read("", &[ROME])));
        }
        if cases.contains("<tool_calls>\\n") {
            own.push(("two", read("", &[ROME, OSLO])));
        }
        check_replies(template, prompt, cases, golden, &own);
    }
}

/// GigaChat 3 and 3.1, whose calls run to the end of the reply. llama.cpp's
/// parser for the first stops at the first call and drops what follows.
///
/// Sabotage, each red: in `Wrapper::of_template`, tell the two apart the
/// other way; in `parse_json_blocks`, look for an empty closer, or keep
/// GigaChat 3's second call; in `cut_list`, look for no second block.
#[test]
fn a_gigachat_reply_reads_as_llama_cpp_reads_it() {
    let read = |calls: &[(&str, &str)]| Reply {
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
        include_str!("../../tests/llama_grammars/GigaChat3-10B-A1.8B.jinja"),
        "",
        include_str!("../../tests/llama_replies/gigachat3_cases.json"),
        include_str!("../../tests/llama_replies/GigaChat3-10B-A1.8B.json"),
        &[("an id", read(&[ROME])), ("arguments first", read(&[ROME]))],
    );
    check_replies(
        include_str!("../../tests/llama_grammars/GigaChat3.1-10B-A1.8B.jinja"),
        "",
        include_str!("../../tests/llama_replies/gigachat3_1_cases.json"),
        include_str!("../../tests/llama_replies/GigaChat3.1-10B-A1.8B.json"),
        &[
            ("two, no comma", read(&[ROME, OSLO])),
            ("two blocks", read(&[ROME, OSLO])),
            ("text after", read(&[ROME])),
            ("not offered", read(&[])),
            ("one offered, one not", read(&[ROME])),
            ("an id", read(&[ROME])),
            ("arguments first", read(&[ROME])),
            ("not json", read(&[])),
        ],
    );
}

/// GigaChat 3 ends its answer with the marker that a call begins with, so a
/// turn that stopped there could not hold a call. 3.1's marker is its own.
///
/// Sabotage: in `Wrapper::opens_with_the_end_of_an_answer`, say `false`;
/// red.
#[test]
fn a_gigachat_3_turn_does_not_stop_before_its_call() {
    let end = |source: &str| {
        PromptTemplate::as_served(source, "<s>", "</s>", Map::new())
            .end_of_turn()
            .map(str::to_string)
    };
    let (three, newer) = (
        include_str!("../../tests/llama_grammars/GigaChat3-10B-A1.8B.jinja"),
        include_str!("../../tests/llama_grammars/GigaChat3.1-10B-A1.8B.jinja"),
    );
    assert_eq!(end(three), None);
    assert!(end(newer).is_some_and(|marker| marker.starts_with("<|message_sep|>")));
}

/// Apertus and Apertus 1.5, whose calls name the tool as a key. A thought
/// is read on the second alone. There llama.cpp keeps as text what is no
/// list of offered calls; on the first it fails.
///
/// Sabotage, each red: in `Wrapper::of_template`, tell the two apart the
/// other way; in `ToolCallParser::keeps_what_is_no_call`, say `false`; in
/// `whole_list`, leave out the calls that are none; in `chat_template`,
/// name no thought for the second.
#[test]
fn an_apertus_reply_reads_as_llama_cpp_reads_it() {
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
        include_str!("../../tests/llama_grammars/Apertus-8B-Instruct.jinja"),
        "",
        include_str!("../../tests/llama_replies/apertus_cases.json"),
        include_str!("../../tests/llama_replies/Apertus-8B-Instruct.json"),
        &[
            ("two, no comma", read("", &[ROME, OSLO])),
            ("two blocks", read("", &[ROME, OSLO])),
            ("text after", read("Done.", &[ROME])),
            ("space after", read("", &[ROME])),
            ("not offered", read("", &[])),
            ("one offered, one not", read("", &[ROME])),
            ("two keys", read("", &[])),
            ("a name key", read("", &[])),
            ("no list", read("", &[ROME])),
            ("empty list", read("", &[])),
            ("not json", read("", &[])),
        ],
    );
    check_replies(
        include_str!("../../tests/llama_grammars/swiss-ai-Apertus-v1.5.jinja"),
        "",
        include_str!("../../tests/llama_replies/apertus1_5_cases.json"),
        include_str!("../../tests/llama_replies/swiss-ai-Apertus-v1.5.json"),
        &[],
    );
}
