//! Gemma 4's replies, held to the pin's reading of
//! `tests/llama_replies/gemma_cases.json`.

use super::*;

/// llama.cpp stops reading where its grammar does. This server keeps the
/// text, and a call whose arguments do not fit the schema, that it would
/// drop there. No such reply can be sampled under the grammar.
///
/// Sabotage, each red: in `gemma::call_end`, take the first closer; in
/// `gemma::key`, read no quotes; in `gemma::Thoughts::step`, leave the
/// call's opener out of what ends a thought; in `parse_gemma`, strip
/// every brace at the end.
#[test]
fn a_gemma_reply_reads_as_llama_cpp_reads_it_whole_and_at_every_cut() {
    let text = |content: &str| Reply {
        content: content.to_string(),
        ..Reply::default()
    };
    let calls = |calls: &[(&str, &str)]| Reply {
        calls: calls
            .iter()
            .map(|(name, arguments)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                ..Call::default()
            })
            .collect(),
        ..Reply::default()
    };
    let weather = |arguments: &str| calls(&[("get_weather", arguments)]);
    let twice = calls(&[("ping", "{}"), ("ping", "{}")]);
    check_replies(
        include_str!("../../tests/llama_grammars/google-gemma-4-31B-it.jinja"),
        "<|turn>model\n",
        include_str!("../../tests/llama_replies/gemma_cases.json"),
        include_str!("../../tests/llama_replies/google-gemma-4-31B-it.json"),
        &[
            ("unsorted", weather(r#"{"days":3,"city":"Rome"}"#)),
            ("missing required", weather(r#"{"days":3}"#)),
            ("undeclared", weather(r#"{"city":"Rome","zz":3}"#)),
            ("bare string", weather(r#"{"city":"Rome"}"#)),
            ("another channel", text("Hi.<|channel>final\nMore.")),
            ("another channel first", text("<|channel>final\nMore.")),
            ("close in the middle", text("Hi.Bye.")),
            ("call, text, call", twice.clone()),
            ("calls apart", twice),
        ],
    );
}
