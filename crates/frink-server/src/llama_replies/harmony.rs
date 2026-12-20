//! gpt-oss's replies, held to the pin's reading of
//! `tests/llama_replies/harmony_cases.json`. The served name says
//! nothing: the template picks both readers.

use super::*;

/// Where llama.cpp's parser fails the reply, this server returns its
/// text, and never a call.
///
/// Sabotage, each red: in `harmony::Header::read`, look for the function
/// in `own` alone; in `harmony_scan`, read on after the final message;
/// in `harmony::arguments`, end the body at the first `<|`.
#[test]
fn a_harmony_reply_reads_as_llama_cpp_reads_it_whole_and_at_every_cut() {
    let text = |content: &str| Reply {
        content: content.to_string(),
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/openai-gpt-oss-120b.jinja"),
        "<|start|>assistant",
        include_str!("../../tests/llama_replies/harmony_cases.json"),
        include_str!("../../tests/llama_replies/openai-gpt-oss-120b.json"),
        &[
            ("unknown tool", text("")),
            ("builtin", text(r#"{"q":1}"#)),
            ("no channel", text("Hello.")),
        ],
    );
}
