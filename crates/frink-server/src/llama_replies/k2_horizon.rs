//! What K2 Horizon's effort changes. The goldens (`super::tagged`,
//! `super::cuts`, `super::continued`) are all of its default, `high`; what
//! the other two do is read from `common/parsers/k2-horizon.cpp`.

use super::*;

const SOURCE: &str = include_str!("../../tests/llama_grammars/IFM-K2-Horizon.jinja");

/// What a request that ends with `last` renders to, and the reply `text`
/// to it.
fn asked(effort: &str, last: Value, text: &str) -> (String, Reply) {
    let template = PromptTemplate::as_served(SOURCE, "<s>", "</s>", Map::new());
    let mut body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {"reasoning_effort": effort},
    });
    let body_continues = !last.is_null();
    if body_continues {
        body["messages"].as_array_mut().unwrap().push(last);
        body["continue_final_message"] = json!("reasoning_content");
    }
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let kwargs = request.chat_template_kwargs.clone().unwrap();
    let format = template.reasoning_format("served");
    let continued = body_continues.then(|| {
        let mode = request.continue_final_message.resolve(&request.messages);
        mode.unwrap().0
    });
    let prompt = match continued {
        Some(mode) => crate::continuation::prompt_continuing_final_message(
            &request.messages,
            &template,
            &[],
            kwargs,
            format,
            mode,
        ),
        None => crate::prompt_from_messages(&request.messages, &template, &[], kwargs),
    }
    .unwrap_or_else(|(_, body)| panic!("{}", body.0));
    let tools = template.tool_call_format("served");
    let parsed = parse_output(text, &[], request.posture_of(format, tools, &prompt));
    let reply = Reply {
        reasoning: parsed.reasoning.unwrap_or_default(),
        content: parsed.content,
        ..Reply::default()
    };
    (prompt.into_text(), reply)
}

/// Each effort has a tag of its own, and the model may close any thought
/// with `high`'s. `high` itself takes no other.
///
/// Sabotage, each red: in `ReasoningFormat::in_prompt`, return `self`; in
/// `Effort::other_closer`, `None`.
#[test]
fn the_effort_names_the_thought() {
    for (effort, tag) in [("medium", "think_fast"), ("low", "think_faster")] {
        for close in [tag, "think"] {
            let text = format!("Hm.</ifm|{close}>Four.");
            let (prompt, reply) = asked(effort, Value::Null, &text);
            assert!(prompt.ends_with(&format!("<ifm|{tag}>\n")), "{prompt}");
            assert_eq!(
                (reply.reasoning.as_str(), reply.content.as_str()),
                ("Hm.", "Four."),
                "{effort}, {close}"
            );
        }
    }
    let (_, reply) = asked("high", Value::Null, "Hm.</ifm|think_fast>Four.");
    assert_eq!(reply.content, "");
}

/// A continued thought stands in the tag of the effort asked for.
///
/// Sabotage: in `prompt_continuing_final_message`, leave `in_prompt` out;
/// red.
#[test]
fn a_continued_thought_keeps_its_effort() {
    let last = json!({"role": "assistant", "reasoning_content": "Two and", "content": ""});
    let (prompt, reply) = asked("low", last, " two.</ifm|think_faster>Four.");
    assert!(
        prompt.ends_with("<|ifm|im_start|>assistant\n<ifm|think_faster>\nTwo and"),
        "{prompt}"
    );
    assert_eq!(reply.reasoning, "Two and two.");
    assert_eq!(reply.content, "Four.");
}

/// Calls asked for as JSON have no reader, so the request is refused. With
/// no tools there are none to read.
///
/// Sabotage: in `prompt_from_messages`, leave the check out; red.
#[test]
fn calls_as_json_are_refused_by_name() {
    let template = PromptTemplate::as_served(SOURCE, "<s>", "</s>", Map::new());
    let render = |format: &str, tools: Value| {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": tools,
        }))
        .unwrap();
        let kwargs = json!({"tool_call_format": format});
        let kwargs = kwargs.as_object().unwrap().clone();
        crate::prompt_from_messages(&request.messages, &template, &request.tools, kwargs)
    };
    let tools = json!([{"type": "function", "function": {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}},
    }}]);
    let (status, body) = render("json", tools.clone()).unwrap_err();
    assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
    assert!(body.0.to_string().contains("tool_call_format"));
    assert!(render("xml_typed", tools).is_ok());
    assert!(render("json", json!([])).is_ok());
}
