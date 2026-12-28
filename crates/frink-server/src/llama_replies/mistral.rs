//! Mistral Nemo's replies, held to the pin's reading. The served name says
//! nothing: the list the template writes picks the reader.

use super::*;

/// Sabotage, each red: in `call_from_json`, do not take the comma; in
/// `parse_mistral`, drop what follows the list; in `written_id`, take no
/// number.
#[test]
fn a_mistral_nemo_reply_reads_as_llama_cpp_reads_it() {
    let read = |content: &str, id: Option<&str>| Reply {
        content: content.to_string(),
        calls: vec![Call {
            name: "get_weather".to_string(),
            arguments: r#"{"city":"Rome"}"#.to_string(),
            id: id.map(str::to_string),
        }],
        ..Reply::default()
    };
    check_replies(
        include_str!("../../tests/llama_grammars/mistralai-Mistral-Nemo-Instruct-2407.jinja"),
        "",
        include_str!("../../tests/llama_replies/mistral_cases.json"),
        include_str!("../../tests/llama_replies/mistralai-Mistral-Nemo-Instruct-2407.json"),
        // Its parser fails what its grammar would not have let through.
        &[
            ("text after a call", read("Done.", Some("call00001"))),
            ("no id", read("", None)),
        ],
    );
}

/// The template refuses a call whose id is not nine characters long, so a
/// client that sends a turn back as it got it needs the id the model wrote,
/// on every route.
///
/// Sabotage, each red: make up the id in `build_response_message`,
/// `ToolCallDelta::opening`, `ResponsesStream::open_call` or
/// `MessagesStream::open_tool`.
#[test]
fn a_call_can_be_sent_back_with_the_id_the_model_gave_it() {
    let source =
        include_str!("../../tests/llama_grammars/mistralai-Mistral-Nemo-Instruct-2407.jinja");
    let spec: Spec =
        serde_json::from_str(include_str!("../../tests/llama_replies/mistral_cases.json")).unwrap();
    let case = spec.cases.iter().find(|c| c.name == "one call").unwrap();
    let (posture, tools) = posture_of(source, "served", "", &spec, case);

    let (message, _) = crate::chat_prompt::build_response_message(
        case.output.clone(),
        &tools,
        posture.clone(),
        "stop",
    );
    let whole = serde_json::to_value(message).unwrap()["tool_calls"][0]["id"].clone();
    let sent = streamed(
        &(posture.clone(), tools.clone()),
        [case.output.as_str()].into_iter(),
    );
    let of = |frames: Vec<(&'static str, Value)>, item: &str, kind: &str, id: &str| {
        let found = frames.iter().find(|(_, data)| data[item]["type"] == kind);
        found.unwrap().1[item][id].clone()
    };
    let responses = crate::responses::frames_for(&case.output, &posture, &tools, "stop");
    let messages = crate::anthropic::frames_for(&case.output, &posture, &tools, "stop");
    for (route, id) in [
        ("chat", whole),
        ("chat stream", json!(sent.calls[0].id)),
        (
            "responses",
            of(responses, "item", "function_call", "call_id"),
        ),
        ("messages", of(messages, "content_block", "tool_use", "id")),
    ] {
        assert_eq!(id, "call00001", "{route}");
    }

    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let replayed = |id: &str| {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": spec.tools,
            "messages": [
                {"role": "user", "content": "Weather in Rome?"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": id, "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"},
                }]},
                {"role": "tool", "tool_call_id": id, "content": "Sunny"},
            ],
        }))
        .unwrap();
        crate::chat_prompt::prompt_from_messages(
            &request.messages,
            &template,
            &request.tools,
            Map::new(),
        )
    };
    assert!(replayed("call00001").is_ok());
    assert!(replayed("call_0").is_err());
}

/// Mistral Small 3.2, recorded without an end token
/// (`crate::policy::parser::mistral_small`). Where llama.cpp's parser fails
/// a reply its own grammar would not have let the model write, this server
/// returns the text and the calls in it.
///
/// Sabotage, each red: in `mistral_small::DIALECT`, return an empty id, or
/// split the head at nothing; in `headed::Calls`, let `[ARGS]` end broken
/// arguments.
#[test]
fn a_mistral_small_3_2_reply_reads_as_llama_cpp_reads_it() {
    let read = |content: &str, calls: &[(&str, Option<&str>)]| Reply {
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(arguments, id)| Call {
                name: "get_weather".to_string(),
                arguments: arguments.to_string(),
                id: id.map(str::to_string),
            })
            .collect(),
        ..Reply::default()
    };
    let (rome, id) = (r#"{"city":"Rome"}"#, Some("abcdefghi"));
    check_replies(
        include_str!("../../tests/llama_grammars/Mistral-Small-3.2-24B-Instruct-2506.jinja"),
        "",
        include_str!("../../tests/llama_replies/mistral_small_cases.json"),
        include_str!("../../tests/llama_replies/Mistral-Small-3.2-24B-Instruct-2506.json"),
        &[
            ("text after", read("Done.", &[(rome, id)])),
            ("not offered", read("", &[])),
            ("not json", read("", &[("{", id)])),
            ("bare json list", read("", &[])),
            ("args twice", read("", &[("{", None)])),
            ("args twice, no id", read("", &[("{", None)])),
            ("one call allowed", read("", &[(rome, id)])),
        ],
    );
}
