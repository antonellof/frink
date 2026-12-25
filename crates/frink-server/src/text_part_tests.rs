//! What each wire makes of several text parts in one message (#957): the
//! prompt a template that reads a string gets, and one that reads a list.
//!
//! `llama_renders` holds the chat route to llama.cpp for every template it
//! bundles; this holds the other wires to the parts llama-server's own
//! conversions make (`server-chat.cpp`).

use serde_json::{json, Value};

use crate::chat_template::PromptTemplate;
use crate::{ChatCompletionRequest, MessageContent};

/// Prints a string as it is, and a list as `[part][part]`.
const EITHER: &str = "{% for m in messages %}<{{ m.role }}>{% if m.content is string %}\
    {{ m.content }}{% else %}{% for p in m.content %}[{{ p.text }}]{% endfor %}{% endif %}\
    {% endfor %}";
const TEXT: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";

fn prompts(request: &ChatCompletionRequest) -> [String; 2] {
    [TEXT, EITHER].map(|source| {
        let template = PromptTemplate::as_served(source, "", "", Default::default());
        request
            .render_prompt(&request.messages, &template, &[], Default::default(), "m")
            .expect("the prompt renders")
            .into_text()
    })
}

fn chat(messages: Value) -> ChatCompletionRequest {
    serde_json::from_value(json!({"model": "m", "messages": messages})).unwrap()
}

fn texts(kind: &str, parts: &[&str]) -> Value {
    parts
        .iter()
        .map(|text| json!({"type": kind, "text": text}))
        .collect()
}

/// Sabotage: join with `""` in `content::join_parts`, or hand the template
/// `as_text` in `message_json`; red.
#[test]
fn chat_gives_a_template_the_parts_it_reads() {
    let request = chat(json!([
        {"role": "system", "content": texts("text", &["a", "b"])},
        {"role": "user", "content": texts("text", &["c", "", "d"])},
    ]));
    assert_eq!(
        prompts(&request),
        ["<system>a\nb<user>c\n\nd", "<system>[a][b]<user>[c][][d]"]
    );
}

/// `render_content`'s blank line.
///
/// Sabotage: `as_text` in `prompt_continuing_final_message`; red.
#[test]
fn a_continued_message_has_a_blank_line_between_its_parts() {
    let request = chat(json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": texts("text", &["a", "b"])},
    ]));
    for prompt in prompts(&request) {
        assert_eq!(prompt, "<user>qa\n\nb");
    }
}

/// Sabotage: `input_parts` for content with an image only; red.
#[test]
fn responses_keeps_an_items_parts() {
    let request = crate::responses::chat_request(json!({"model": "m", "input": [
        {"role": "developer", "content": texts("input_text", &["a", "b"])},
        {"role": "user", "content": texts("input_text", &["c", "d"])},
        {"type": "function_call", "call_id": "1", "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "1",
         "output": texts("input_text", &["e", "f"])},
        {"role": "user", "content": "g"},
    ]}));
    let [text, either] = prompts(&request);
    assert!(
        text.starts_with("<system>a\nb<user>c\nd<assistant>"),
        "{text}"
    );
    assert!(text.ends_with("<tool>e\nf<user>g"), "{text}");
    assert!(either.starts_with("<system>a\nb<user>[c][d]"), "{either}");
    assert!(either.ends_with("<tool>[e][f]<user>g"), "{either}");
}

/// Text blocks of a turn are parts; `system`, `tool_result` and `thinking`
/// blocks are concatenated.
///
/// Sabotage: keep parts only beside an image; red.
#[test]
fn messages_keeps_a_turns_text_blocks_and_concatenates_the_rest() {
    let request = crate::anthropic::chat_request(json!({
        "model": "m", "max_tokens": 4,
        "system": texts("text", &["a", "b"]),
        "messages": [
            {"role": "user", "content": texts("text", &["c", "", "d"])},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "x"}, {"type": "thinking", "thinking": "y"},
                {"type": "text", "text": "e"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1",
                "content": texts("text", &["f", "g"])}]},
        ],
    }));
    assert_eq!(
        prompts(&request),
        [
            "<system>ab<user>c\n\nd<assistant>e<tool>fg",
            "<system>ab<user>[c][][d]<assistant>e<tool>fg"
        ]
    );
    assert_eq!(request.messages[2].reasoning_content.as_deref(), Some("xy"));
}

/// Sabotage: drop the `Parts` arm of `inject_json_object_system_hint`; red.
#[test]
fn the_json_hint_reaches_a_system_message_in_parts() {
    let hinted = |content: Value| {
        let mut request = chat(json!([{"role": "system", "content": content}]));
        crate::inject_json_object_system_hint(&mut request.messages);
        let content = request.messages[0].content.as_ref();
        content.map(MessageContent::as_text).unwrap()
    };
    let text = hinted(json!("a\nb"));
    assert!(text.contains("valid JSON"), "{text}");
    assert_eq!(hinted(texts("text", &["a", "b"])), text);
}
