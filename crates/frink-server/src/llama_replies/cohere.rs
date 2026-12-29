//! Cohere's replies: a thought, then text or calls, each in markers.

use super::*;

const ROME: (&str, &str) = (r#"{"city":"Rome"}"#, "0");
const OSLO: (&str, &str) = (r#"{"city":"Oslo"}"#, "1");

fn read(content: &str, calls: &[(&str, &str)]) -> Reply {
    Reply {
        reasoning: "Hm.".to_string(),
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(arguments, id)| Call {
                name: "get_weather".to_string(),
                arguments: arguments.to_string(),
                id: Some(id.to_string()).filter(|id| !id.is_empty()),
            })
            .collect(),
        error: None,
    }
}

/// The replies both parsers fail, as this server reads them, and `more`.
fn differ(more: Vec<(&'static str, Reply)>) -> Vec<(&'static str, Reply)> {
    // A call where there are no tools to call.
    let unread =
        "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \
                  \"parameters\": {\"city\": \"Rome\"}}\n]<|END_ACTION|>";
    let mut all = vec![
        ("newlines around", read("Hi.", &[])),
        ("no tools, call", read(unread, &[])),
        ("tools off", read(unread, &[])),
        ("bare text after thought", read("Hi.", &[])),
        ("two calls, one allowed", read("", &[ROME])),
        ("two actions", read("", &[ROME, OSLO])),
        ("call not wrapped in a list", read("", &[ROME])),
        ("empty list", read("", &[])),
        ("call then text", read("Done.", &[ROME])),
        ("no id", read("", &[(ROME.0, "")])),
        ("id last", read("", &[ROME])),
        ("not offered", read("", &[])),
        ("one offered, one not", read("", &[ROME])),
        // A call begun in an answer nothing closed, which both have as text.
        ("text open then call", read("I will look.", &[ROME])),
    ];
    all.extend(more);
    all
}

/// Sabotage, each red: in `cohere::Blocks::new`, let only its closer end a
/// thought; in `Blocks::step`, take an opened answer's call for text; in
/// `json_list::closer_at`, look in strings too; in `Wrapper::brings_an_id`,
/// say `false`; in `Wrapper::keys`, give the usual ones.
#[test]
fn a_cohere_reply_reads_as_llama_cpp_reads_it() {
    check_replies(
        include_str!("../../tests/llama_grammars/Cohere2MoE.jinja"),
        "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>",
        include_str!("../../tests/llama_replies/cohere2_cases.json"),
        include_str!("../../tests/llama_replies/Cohere2MoE.json"),
        &differ(vec![
            ("text then call", read("I will look.", &[ROME])),
            (
                "action named in thought",
                Reply {
                    reasoning: "Use".to_string(),
                    ..read(
                        "<|START_ACTION|> here.<|END_THINKING|><|START_TEXT|>Hi.<|END_TEXT|>",
                        &[],
                    )
                },
            ),
        ]),
    );
}

/// The pin fails every thought it is asked to leave in the text, since the
/// model writes the marker itself.
#[test]
fn a_command_r7b_reply_reads_as_llama_cpp_reads_it() {
    let kept = |text: &str, calls: &[(&str, &str)]| Reply {
        reasoning: String::new(),
        ..read(
            &format!("<|START_THINKING|>Hm.<|END_THINKING|>{text}"),
            calls,
        )
    };
    check_replies(
        include_str!(
            "../../tests/llama_grammars/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja"
        ),
        "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
        include_str!("../../tests/llama_replies/command_r7b_cases.json"),
        include_str!(
            "../../tests/llama_replies/CohereForAI-c4ai-command-r7b-12-2024-tool_use.json"
        ),
        &differ(vec![
            ("text, turn closed", read("Hi.", &[])),
            ("call, turn closed", read("", &[ROME])),
            ("kept: text", kept("Hi.", &[])),
            ("kept: call", kept("", &[ROME])),
        ]),
    );
}

/// A continued answer of Command R7B stands in no markers, in the pin's
/// prompt as in this one. The pin's parser then fails every reply.
///
/// Sabotage: in `cohere::Blocks::step`, drop the text between two blocks; red.
#[test]
fn a_command_r7b_answer_is_continued() {
    let source = include_str!(
        "../../tests/llama_grammars/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja"
    );
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": "Hm.", "content": "It is"},
        ],
        "continue_final_message": "content",
    }))
    .unwrap();
    let format = template.reasoning_format("served");
    let prompt = crate::continuation::prompt_continuing_final_message(
        &request.messages,
        &template,
        &[],
        Map::new(),
        format,
        request
            .continue_final_message
            .resolve(&request.messages)
            .unwrap()
            .0,
    )
    .unwrap_or_else(|(_, body)| panic!("{}", body.0));
    let tools = template.tool_call_format("served");
    let posture = request.posture_of(format, tools, &prompt);
    let parsed = parse_output(" 4.<|END_RESPONSE|>", &[], posture);
    assert_eq!(parsed.reasoning.as_deref(), Some("Hm."));
    assert_eq!(parsed.content, "It is 4.");
}
