//! Mistral Nemo's replies, held to the pin's reading. The served name says
//! nothing: the list the template writes picks the reader.

use super::*;

/// Sabotage, each red: in `call_from_json`, do not take the comma; in
/// `parse_mistral`, drop what follows the list.
#[test]
fn a_mistral_nemo_reply_reads_as_llama_cpp_reads_it() {
    let read = |content: &str| Reply {
        content: content.to_string(),
        calls: vec![Call {
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Rome"}"#.to_string(),
        }],
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/mistralai-Mistral-Nemo-Instruct-2407.jinja"),
        "",
        include_str!("../../tests/llama_replies/mistral_cases.json"),
        include_str!("../../tests/llama_replies/mistralai-Mistral-Nemo-Instruct-2407.json"),
        // Its parser fails what its grammar would not have let through.
        &[("text after a call", read("Done.")), ("no id", read(""))],
    );
}
