//! Tool calls and reasoning in a reply, and what a stream says about
//! itself.

use super::*;

#[test]
fn tool_preamble_mentions_every_tool_name_and_description() {
    let preamble = tool_preamble(&[weather_tool_def()]);
    assert!(preamble.contains("get_weather"));
    assert!(preamble.contains("Get the current weather for a location."));
    assert!(preamble.contains("<tool_call>"));
    assert!(preamble.contains("</tool_call>"));
}

/// Sabotage: report `"tool_calls"` whatever ended the reply.
#[test]
fn a_call_cut_off_reports_length() {
    let cut = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Par";
    let (message, finish) = build_response_message(
        cut.to_string(),
        &[weather_tool_def()],
        output::OutputPosture::for_model("test-model"),
        "length",
    );
    assert_eq!(finish, "length");
    let calls = message
        .tool_calls
        .expect("the call is sent as far as it got");
    assert_eq!(calls[0].function.arguments, "{\"location\": \"Par");
}

#[test]
fn a_real_marker_becomes_a_structured_tool_call() {
    let text = "sure, let me check.<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}</tool_call>";
    let (message, finish) = build_response_message(
        text.to_string(),
        &[weather_tool_def()],
        output::OutputPosture::for_model("test-model"),
        "stop",
    );
    assert_eq!(finish, "tool_calls");
    let calls = message.tool_calls.expect("must carry a tool call");
    assert_eq!(calls[0].function.name, "get_weather");
    let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
    assert_eq!(parsed["location"], "Paris");
}

#[test]
fn a_plain_answer_is_not_promoted_to_a_tool_call() {
    let (message, finish) = build_response_message(
        "just an answer".to_string(),
        &[weather_tool_def()],
        output::OutputPosture::for_model("test-model"),
        "stop",
    );
    assert_eq!(finish, "stop");
    assert!(message.tool_calls.is_none());
    assert_eq!(message.content.as_deref(), Some("just an answer"));
}

/// Malformed JSON inside the marker is not a call. Returning it as
/// one would hand a client arguments it cannot parse.
#[test]
fn a_malformed_payload_is_not_a_tool_call() {
    let (message, finish) = build_response_message(
        "<tool_call>not valid json at all</tool_call>".to_string(),
        &[weather_tool_def()],
        output::OutputPosture::for_model("test-model"),
        "stop",
    );
    assert_eq!(finish, "stop");
    assert!(message.tool_calls.is_none());
}

/// A call to something the request never offered is refused: the
/// client would be asked to execute a tool it does not have.
#[test]
fn a_tool_that_was_never_offered_is_not_returned() {
    let (message, finish) = build_response_message(
        "<tool_call>{\"name\": \"ping\", \"arguments\": {}}</tool_call>".to_string(),
        &[weather_tool_def()],
        output::OutputPosture::for_model("test-model"),
        "stop",
    );
    assert_eq!(finish, "stop");
    assert!(message.tool_calls.is_none());
}

/// With no tools offered at all, marker text is just text.
#[test]
fn marker_text_with_no_tools_offered_stays_content() {
    let (message, finish) = build_response_message(
        "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>".to_string(),
        &[],
        output::OutputPosture::for_model("test-model"),
        "stop",
    );
    assert_eq!(finish, "stop");
    assert!(message.tool_calls.is_none());
    assert!(message.content.is_some());
}

/// The streaming contract a coding agent depends on: the call's
/// identity arrives first, then its arguments in pieces, and the
/// pieces concatenate to exactly the final arguments.
#[test]
fn a_streamed_call_opens_then_delivers_its_arguments_in_pieces() {
    let opened = std::cell::Cell::new(0usize);
    let mut parser = crate::policy::parser::ToolCallParser::new(
        crate::policy::parser::ToolCallFormat::Qwen3Coder,
        vec![
            crate::policy::parser::tool_call::ToolSchema::with_parameters(
                "write_file",
                serde_json::json!({"type": "object", "properties": {
                    "path": {"type": "string"},
                    "contents": {"type": "string"}
                }}),
            ),
        ],
    );
    let wire = "<tool_call><function=write_file>\
                    <parameter=path>\n/tmp/x\n</parameter>\
                    <parameter=contents>\nhello world\n</parameter>\
                    </function></tool_call>";

    let mut deltas = Vec::new();
    let mut text = String::new();
    for piece in wire.as_bytes().chunks(7) {
        let chunk = String::from_utf8_lossy(piece).into_owned();
        let (more_text, more) = tool_call_deltas(parser.push(&chunk), &opened);
        text.push_str(&more_text);
        deltas.extend(more);
    }
    let (more_text, more) = tool_call_deltas(parser.finish(), &opened);
    text.push_str(&more_text);
    deltas.extend(more);

    assert_eq!(opened.get(), 1, "one call opened");
    assert!(text.is_empty(), "the markers are not content: {text:?}");

    let first = &deltas[0];
    assert_eq!(first.index, 0);
    assert_eq!(first.id.as_deref(), Some("call_0"));
    assert_eq!(first.kind, Some("function"));
    assert_eq!(first.function.name.as_deref(), Some("write_file"));

    // Everything after the opening delta is argument text only,
    // and it parses once concatenated.
    let joined: String = deltas
        .iter()
        .filter_map(|d| d.function.arguments.clone())
        .collect();
    let parsed: serde_json::Value =
        serde_json::from_str(&joined).expect("the fragments concatenate to valid JSON");
    assert_eq!(parsed["path"], serde_json::json!("/tmp/x"));
    assert_eq!(parsed["contents"], serde_json::json!("hello world"));
    assert!(
        deltas.len() >= 3,
        "the arguments arrived in pieces, not whole: {}",
        deltas.len()
    );
    assert!(
        deltas[1..].iter().all(|d| d.function.name.is_none()),
        "only the opening delta carries identity"
    );
}

/// Text either side of a call still streams as content, in order.
#[test]
fn text_around_a_streamed_call_is_still_content() {
    let opened = std::cell::Cell::new(0usize);
    let mut parser = crate::policy::parser::ToolCallParser::new(
        crate::policy::parser::ToolCallFormat::Qwen25,
        vec![crate::policy::parser::tool_call::ToolSchema::new(
            "get_weather",
        )],
    );
    let wire = "let me check. <tool_call>{\"name\": \"get_weather\", \
                    \"arguments\": {}}</tool_call> done";
    let mut text = String::new();
    for piece in wire.as_bytes().chunks(5) {
        let chunk = String::from_utf8_lossy(piece).into_owned();
        let (more, _) = tool_call_deltas(parser.push(&chunk), &opened);
        text.push_str(&more);
    }
    let (more, _) = tool_call_deltas(parser.finish(), &opened);
    text.push_str(&more);

    assert_eq!(opened.get(), 1);
    assert!(text.starts_with("let me check. "), "{text:?}");
    assert!(text.ends_with(" done"), "{text:?}");
    assert!(!text.contains("<tool_call>"), "markers leaked: {text:?}");
}

/// A reasoning model's thinking must not be returned as its
/// answer.
#[test]
fn a_reasoning_block_is_split_out_of_the_answer() {
    let (message, finish) = build_response_message(
        "<think>weighing it up</think>The answer is 4.".to_string(),
        &[],
        output::OutputPosture::for_model("Qwen3-8B"),
        "stop",
    );
    assert_eq!(finish, "stop");
    assert_eq!(message.content.as_deref(), Some("The answer is 4."));
    assert_eq!(message.reasoning_content.as_deref(), Some("weighing it up"));
}

/// ... and a model with no reasoning format keeps its text intact,
/// markers and all.
#[test]
fn a_non_reasoning_model_keeps_a_literal_marker_in_its_answer() {
    let (message, _) = build_response_message(
        "Use the <think> tag like this.".to_string(),
        &[],
        output::OutputPosture::for_model("llama-3.1-8b"),
        "stop",
    );
    assert_eq!(
        message.content.as_deref(),
        Some("Use the <think> tag like this.")
    );
    assert!(message.reasoning_content.is_none());
}

/// Zero-regression proof: an ordinary request with no `tools`/
/// `session_id` produces the plain response shape -- `content` a
/// string, no `tool_calls` field -- with an honest finish reason:
/// this 4-token greedy request truncates at `max_tokens`, so
/// `finish_reason` must be "length" (an earlier version hardcoded
/// "stop" for every non-streaming response), and `usage` counts
/// exactly the generated tokens.
#[tokio::test]
async fn a_request_with_no_tools_or_session_behaves_exactly_as_before() {
    let app = test_app();
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
        "max_tokens": 4,
        "temperature": 0,
    });
    let resp = post_json(&app, body).await;
    let message = &resp["choices"][0]["message"];
    assert!(message["content"].is_string());
    assert!(message.get("tool_calls").is_none());
    assert_eq!(resp["choices"][0]["finish_reason"], "length");
    assert_eq!(resp["usage"]["completion_tokens"], 4);
    assert_eq!(
        resp["usage"]["total_tokens"],
        resp["usage"]["prompt_tokens"].as_u64().unwrap() + 4
    );
}

#[tokio::test]
async fn health_answers_a_capability_handshake_not_a_boolean() {
    let app = test_app();
    let (status, body) = get_json(&app, frink_api::routes::HEALTH).await;
    assert_eq!(status, StatusCode::OK);

    let health: frink_api::HealthResponse = serde_json::from_value(body).unwrap();
    assert_eq!(health.state, frink_api::HealthState::Ready);
    assert!(health.pid > 0);
    assert!(health.server_time_unix_ms > 0);
    // Nothing has been served yet: the field is absent rather than
    // claiming a request happened at time zero.
    assert_eq!(health.last_request_age_seconds, None);

    // Every control the UI might grey out has a code it can switch
    // on and a sentence it can show.
    for id in [
        frink_api::health::capability::CPU,
        frink_api::health::capability::METAL,
        frink_api::health::capability::CUDA,
        frink_api::health::capability::REAL_WEIGHTS,
        frink_api::health::capability::CONTINUOUS_BATCHING,
    ] {
        let cap = health
            .capability(id)
            .unwrap_or_else(|| panic!("{id} missing"));
        assert!(!cap.reason.is_empty(), "{cap:?}");
        assert!(!cap.detail.is_empty(), "{cap:?}");
    }
    // The test app serves synthetic random weights, and health must
    // say so: a UI that presents noise as a model invites a bug
    // report about "quality".
    let weights = health
        .capability(frink_api::health::capability::REAL_WEIGHTS)
        .unwrap();
    assert!(!weights.available);
    assert_eq!(weights.reason, frink_api::health::reason::MODEL_NOT_LOADED);
    assert!(health.model.as_ref().unwrap().synthetic_weights);
}

#[tokio::test]
async fn health_vouches_for_liveness_after_a_request_has_been_served() {
    let app = test_app();
    let _ = post_json(
        &app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}"}],
            "max_tokens": 1,
            "temperature": 0,
        }),
    )
    .await;
    let (_status, body) = get_json(&app, frink_api::routes::HEALTH).await;
    let health: frink_api::HealthResponse = serde_json::from_value(body).unwrap();
    let age = health
        .last_request_age_seconds
        .expect("a served request is evidence of liveness");
    assert!((0.0..5.0).contains(&age), "implausible age {age}");
}

#[tokio::test]
async fn a_stream_states_its_request_id_once_in_the_first_chunk() {
    let app = test_app();
    let chunks = post_sse_chunks(
        &app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "max_tokens": 4,
            "temperature": 0,
            "stream": true,
        }),
    )
    .await;

    assert!(!chunks.is_empty());
    let request_id = chunks[0]["request_id"]
        .as_str()
        .expect("the first chunk names the request")
        .to_string();
    assert!(request_id.starts_with("chatcmpl-"), "{request_id}");
    // Once, and before any content: a client that reads the id from
    // chunk zero never has to correlate by heuristic.
    for (i, chunk) in chunks.iter().enumerate().skip(1) {
        assert!(
            chunk.get("request_id").is_none(),
            "chunk {i} repeats request_id"
        );
    }
    // Every chunk of one stream carries the same `id`, and it is
    // that request id -- not a shared constant.
    for chunk in &chunks {
        assert_eq!(chunk["id"], serde_json::json!(request_id));
    }

    let other = post_sse_chunks(
        &app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "max_tokens": 4,
            "temperature": 0,
            "stream": true,
        }),
    )
    .await;
    assert_ne!(
        other[0]["request_id"].as_str().unwrap(),
        request_id,
        "two concurrent chats must not share an id"
    );
}

#[tokio::test]
async fn a_non_streamed_response_names_the_same_request_id_as_its_completion_id() {
    let app = test_app();
    let resp = post_json(
        &app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "max_tokens": 2,
            "temperature": 0,
        }),
    )
    .await;
    assert_eq!(resp["id"], resp["request_id"]);
    assert!(resp["request_id"]
        .as_str()
        .unwrap()
        .starts_with("chatcmpl-"));
}

/// The whole point of server-reported timings: a client can tell
/// prefill from decode without a stopwatch (see `frink_api::usage`).
#[tokio::test]
async fn usage_carries_separate_prefill_and_decode_timings() {
    let app = test_app();
    let resp = post_json(
        &app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "max_tokens": 4,
            "temperature": 0,
        }),
    )
    .await;
    let usage = &resp["usage"];
    assert!(usage["prompt_eval_duration_ms"].is_number(), "{usage}");
    assert!(usage["generation_duration_ms"].is_number(), "{usage}");
    assert!(usage["time_to_first_token_ms"].is_number(), "{usage}");
    assert!(usage["predicted_per_second"].is_number(), "{usage}");
    // No prefix cache in this app: the field must be absent, not 0.
    assert!(usage.get("cached_tokens").is_none(), "{usage}");
}

/// A real, deterministic small model with random weights will not
/// spontaneously produce a `<tool_call>{...}</tool_call>` marker
/// (whether a real deployed model does is a property of that
/// model, not of frink's plumbing) -- so the real, testable
/// end-to-end property here is that a `tools`-bearing request
/// whose output does NOT contain the marker falls through cleanly
/// to an ordinary text response instead of erroring or panicking.
#[tokio::test]
async fn a_tools_request_with_no_marker_in_the_output_falls_back_to_plain_content() {
    let app = test_app();
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
        "max_tokens": 4,
        "temperature": 0,
        "tools": [weather_tool()],
    });
    let resp = post_json(&app, body).await;
    let message = &resp["choices"][0]["message"];
    assert!(
        message["content"].is_string(),
        "must fall back to plain content when no real tool-call marker is present: {resp:?}"
    );
    assert!(message.get("tool_calls").is_none());
    // Truncated at max_tokens, so the honest finish reason is
    // "length" -- the point here is only that it is NOT
    // "tool_calls".
    assert_eq!(resp["choices"][0]["finish_reason"], "length");
}
