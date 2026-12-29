//! The replies of the families whose arguments are elements, held to the
//! pin's reading. Every reply closes the thought its prompt opened, and
//! the served name says nothing: the template picks the reader.
//!
//! Where llama.cpp's parser fails a reply its own grammar would not have
//! let the model write, this server returns the text and the calls in it.

use super::*;

const OSLO: &str = r#"{"city":"Oslo","days":3}"#;
const ROME: &str = r#"{"city":"Rome"}"#;

fn read(content: &str, arguments: &[&str]) -> Reply {
    Reply {
        reasoning: "Hm.".to_string(),
        content: content.to_string(),
        calls: arguments
            .iter()
            .map(|arguments| Call {
                name: "get_weather".to_string(),
                arguments: arguments.to_string(),
                ..Call::default()
            })
            .collect(),
        error: None,
    }
}

/// The replies every family's parser fails, as this server reads them.
/// `zone` is what an undeclared `1` is worth.
fn failed_upstream(zone: &str) -> Vec<(&'static str, Reply)> {
    let undeclared = format!(r#"{{"city":"Rome","zone":{zone}}}"#);
    vec![
        ("text after a call", read("Done.", &[ROME])),
        ("an undeclared argument", read("", &[&undeclared])),
        ("a missing argument", read("", &[r#"{"days":1}"#])),
    ]
}

/// Sabotage: in `start_glm_call`, keep the space before the name; read a
/// string by `parameter_type` in `convert_value`; red.
#[test]
fn a_glm_4_7_reply_reads_as_llama_cpp_reads_it() {
    let mut differ = failed_upstream("1");
    differ.push(("space where the grammar takes it", read("", &[ROME])));
    check_replies(
        include_str!("../../tests/llama_renders/GLM-4.7-Flash.jinja"),
        "<|assistant|><think>",
        include_str!("../../tests/llama_replies/glm47_cases.json"),
        include_str!("../../tests/llama_replies/GLM-4.7-Flash.json"),
        &differ,
    );
}

#[test]
fn a_laguna_reply_reads_as_llama_cpp_reads_it() {
    check_replies(
        include_str!("../../tests/llama_grammars/poolside-Laguna-XS.2.jinja"),
        "<assistant>\n<think>",
        include_str!("../../tests/llama_replies/laguna_cases.json"),
        include_str!("../../tests/llama_replies/poolside-Laguna-XS.2.json"),
        &failed_upstream("1"),
    );
}

/// Sabotage: in `ToolCallParser::between_calls`, answer `false`; red.
#[test]
fn a_minimax_m2_reply_reads_as_llama_cpp_reads_it() {
    let mut differ = failed_upstream("1");
    // As its template writes them; its grammar wants a comma.
    differ.push((
        "two calls",
        read("", &[ROME, r#"{"city":"Oslo","days":3}"#]),
    ));
    check_replies(
        include_str!("../../tests/llama_renders/MiniMax-M2.jinja"),
        "]~b]ai\n<think>\n",
        include_str!("../../tests/llama_replies/minimax_cases.json"),
        include_str!("../../tests/llama_replies/MiniMax-M2.json"),
        &differ,
    );
}

/// Sabotage: let DeepSeek's invoke tag open a call in `invoke_opener`;
/// red.
#[test]
fn a_deepseek_v4_reply_reads_as_llama_cpp_reads_it() {
    let mut differ = failed_upstream(r#""1""#);
    differ.push(("tight", read("", &[r#"{"city":"Oslo","days":3}"#])));
    // The tag says string where the grammar would have it say JSON.
    let mut free = read("", &[r#"{"free":"{\"a\": 1}"}"#]);
    free.calls[0].name = "put".to_string();
    differ.push(("no declared type", free));
    check_replies(
        include_str!("../../tests/llama_renders/deepseek-ai-DeepSeek-V4.jinja"),
        "<｜Assistant｜><think>",
        include_str!("../../tests/llama_replies/dsml_cases.json"),
        include_str!("../../tests/llama_replies/deepseek-ai-DeepSeek-V4.json"),
        &differ,
    );
}

/// Sabotage: read its thought as `ReasoningFormat::Think`, or its values as
/// GLM's in `convert_value`; red.
#[test]
fn a_ling_3_reply_reads_as_llama_cpp_reads_it() {
    let mut differ = failed_upstream("1");
    // Text may follow its calls.
    differ.remove(0);
    differ.extend([
        ("space where the grammar takes it", read("", &[ROME])),
        ("a newline before the name", read("", &[ROME])),
        // A stop string ends the reply before it.
        (
            "the end of the turn spelled out",
            read("<|role_end|>", &[ROME]),
        ),
    ]);
    check_replies(
        include_str!("../../tests/llama_grammars/inclusionai-ling-3.0-flash.jinja"),
        "<role>ASSISTANT</role>\n<think>",
        include_str!("../../tests/llama_replies/ling3_cases.json"),
        include_str!("../../tests/llama_replies/inclusionai-ling-3.0-flash.json"),
        &differ,
    );
}

/// llama.cpp adds these as stop strings (`additional_stops`), for a model
/// that spells the token out. Here every template's own is one.
#[test]
fn a_spelled_out_end_of_turn_stops_the_reply() {
    for (source, end) in [
        (
            include_str!("../../tests/llama_grammars/inclusionai-ling-3.0-flash.jinja"),
            "<|role_end|>",
        ),
        (
            include_str!("../../tests/llama_grammars/poolside-Laguna-XS.2.jinja"),
            "</assistant>",
        ),
    ] {
        let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
        assert_eq!(template.end_of_turn(), Some(end));
    }
}

/// Sabotage, each red: in `chat_template`, read its thought as
/// `ReasoningFormat::Think`; in `convert_value`, leave `SeedOss` out.
#[test]
fn a_seed_oss_reply_reads_as_llama_cpp_reads_it() {
    let plain = |content: &str, arguments: &[&str]| Reply {
        reasoning: String::new(),
        ..read(content, arguments)
    };
    check_replies(
        include_str!("../../tests/llama_grammars/ByteDance-Seed-OSS.jinja"),
        "",
        include_str!("../../tests/llama_replies/seed_oss_cases.json"),
        include_str!("../../tests/llama_replies/ByteDance-Seed-OSS.json"),
        &[
            ("text after", plain("Done.", &[ROME])),
            ("not offered", plain("", &[])),
            ("one offered, one not", plain("", &[ROME])),
            ("unknown argument", plain("", &[r#"{"city":"Rome","x":1}"#])),
            ("missing argument", plain("", &[r#"{"days":3}"#])),
            ("one call allowed", plain("", &[ROME])),
        ],
    );
}

/// Sabotage, each red: in `chat_template`, read its thought as
/// `ReasoningFormat::Think`; in `convert_value`, leave `K2Horizon` out; in
/// `emit_text`, or `between_calls`, too.
#[test]
fn a_k2_horizon_reply_reads_as_llama_cpp_reads_it() {
    check_replies(
        include_str!("../../tests/llama_grammars/IFM-K2-Horizon.jinja"),
        "<|ifm|im_start|>assistant\n<ifm|think>\n",
        include_str!("../../tests/llama_replies/k2_horizon_cases.json"),
        include_str!("../../tests/llama_replies/IFM-K2-Horizon.json"),
        &[
            ("two calls, one allowed", read("", &[ROME])),
            ("two sections", read("", &[ROME, OSLO])),
            ("no newline after the name", read("", &[ROME])),
            // The prompt did not ask for the types, which only the parser
            // of `tool_call_format: "xml_typed"` reads.
            ("typed", read("", &[ROME])),
            ("order", read("", &[r#"{"days":3,"city":"Rome"}"#])),
            ("one offered, one not", read("", &[ROME])),
            ("unknown argument", read("", &[r#"{"city":"Rome","x":1}"#])),
            ("missing argument", read("", &[r#"{"days":3}"#])),
            (
                "text for number",
                read("", &[r#"{"city":"Rome","days":"three"}"#]),
            ),
            ("spaced number", read("", &[r#"{"city":"Rome","days":3}"#])),
        ],
    );
}
