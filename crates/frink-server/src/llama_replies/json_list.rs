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
