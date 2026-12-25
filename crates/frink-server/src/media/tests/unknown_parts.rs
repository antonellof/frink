//! A content part no prompt would show is refused by its type, on every
//! wire that takes parts, with or without an image beside it (#954).

use axum::http::StatusCode;
use serde_json::{json, Value};

use super::png_data_uri;
use crate::tests::{post_json_uri, test_app};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

/// One turn holding `parts`, as `route` spells it.
fn body(route: &str, parts: Value) -> Value {
    let turn = json!([{"role": "user", "content": parts}]);
    match route {
        RESPONSES => json!({"model": "m", "input": turn, "max_output_tokens": 2}),
        _ => json!({"model": "m", "messages": turn, "max_tokens": 2}),
    }
}

async fn refusal(body: Value, route: &str) -> (StatusCode, String) {
    let (status, answer) = post_json_uri(&test_app(), route, body).await;
    let message = answer["error"]["message"].as_str().unwrap_or_default();
    (status, message.to_string())
}

/// Sabotage: call neither `refuse_unknown_parts`; red without an image.
/// Check only the messages that hold an image; red on the part in another.
#[tokio::test]
async fn a_part_of_an_unknown_type_is_a_bad_request_with_or_without_an_image() {
    let uri = png_data_uri("small");
    let chat_image = json!({"type": "image_url", "image_url": {"url": uri}});
    let input_image = json!({"type": "input_image", "image_url": uri});
    for (route, text, image, unknown) in [
        (CHAT, "text", &chat_image, "file"),
        (CHAT, "text", &chat_image, "image"),
        (RESPONSES, "input_text", &input_image, "input_file"),
        (RESPONSES, "input_text", &input_image, "refusal"),
    ] {
        let text = json!({"type": text, "text": "hi"});
        let lost = json!({"type": unknown, "text": "lost"});
        for parts in [json!([text, lost]), json!([text, lost, image])] {
            let (status, message) = refusal(body(route, parts.clone()), route).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{route} {unknown}: {message}"
            );
            let want = format!("unsupported content[].type: {unknown}");
            assert!(message.contains(&want), "{route}: {message}");
        }
    }

    // In one message, the image in another; and before a stream's 200.
    let apart = json!({"model": "m", "max_tokens": 2, "stream": true, "messages": [
        {"role": "user", "content": [chat_image]},
        {"role": "user", "content": [{"type": "file", "file": {}}]},
    ]});
    let (status, message) = refusal(apart, CHAT).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
    assert!(message.contains("content[].type: file"), "{message}");

    let no_text = body(CHAT, json!([{"type": "text"}]));
    let (status, message) = refusal(no_text, CHAT).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
    assert!(message.contains("needs text"), "{message}");
}

/// A `function_call_output` is checked as a message is, and an image a
/// merged system text has no place for is refused, not lost.
#[tokio::test]
async fn responses_checks_tool_outputs_and_system_items() {
    let item = |item: Value| json!({"model": "m", "input": [item], "max_output_tokens": 2});
    let output = item(json!({"type": "function_call_output", "call_id": "c",
        "output": [{"type": "input_file", "file_id": "f"}]}));
    let (status, message) = refusal(output, RESPONSES).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
    assert!(message.contains("input_file"), "{message}");

    for role in ["system", "developer"] {
        let system = item(json!({"role": role, "content": [
            {"type": "input_image", "image_url": png_data_uri("small")}]}));
        let (status, message) = refusal(system, RESPONSES).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{message}");
        assert!(message.contains("input_image"), "{message}");
    }
}

/// A `tool_reference` names a tool whose definition a template writes in
/// its place (LFM3's). Refused where llama-server carries it: a chat part,
/// and a Messages `tool_result`.
///
/// Sabotage: drop the `tool_reference` arm of `tool_result_parts`; red.
#[tokio::test]
async fn a_tool_reference_is_refused_by_name() {
    let chat = body(CHAT, json!([{"type": "tool_reference", "name": "t"}]));
    let result = json!([{"type": "tool_result", "tool_use_id": "c",
        "content": [{"type": "tool_reference", "tool_name": "t"}]}]);
    for (route, body) in [(CHAT, chat), (MESSAGES, body(MESSAGES, result))] {
        let (status, message) = refusal(body, route).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{route}: {message}");
        assert!(message.contains("tool_reference"), "{route}: {message}");
    }
}

/// What llama-server's Messages conversion skips is skipped here too: an
/// opaque `redacted_thinking` block must not fail a replayed turn.
#[tokio::test]
async fn a_block_messages_does_not_know_is_still_skipped() {
    let blocks =
        json!([{"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": "hi"}]);
    let (status, message) = refusal(body(MESSAGES, blocks), MESSAGES).await;
    assert_eq!(status, StatusCode::OK, "{message}");
}
