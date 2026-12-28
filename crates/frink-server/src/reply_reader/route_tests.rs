//! A continued message on the three chat routes: whole, streamed, and
//! streamed under `"echo": true`.

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::Router;
use serde_json::{json, Value};

use crate::output::OutputPosture;
use crate::response_cache::ResponseCache;
use crate::tests::{test_app_with_state, test_byte_model, test_state};
use crate::{AppState, ToolDef};

async fn post(app: &Router, uri: &str, body: &Value) -> String {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let request = axum::http::Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(status, StatusCode::OK, "{uri}: {text}");
    text
}

fn frames(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

fn app() -> (Arc<AppState>, Router) {
    let state = Arc::new(test_state(
        test_byte_model(None, false),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    (Arc::clone(&state), test_app_with_state(state))
}

/// Sabotage, each red: drop `echo` in either route's lowering to the chat
/// request; refuse it in `unimplemented_fields`; in `ResponsesStream`,
/// start an item empty.
#[tokio::test]
async fn the_three_routes_return_the_message_and_stream_what_is_new() {
    let (_, app) = app();
    let messages = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "abc"},
    ]);
    let base = json!({"model": "m", "temperature": 0, "max_tokens": 5});
    let chat = |frame: &Value| frame["choices"][0]["delta"]["content"].clone();
    let responses = |frame: &Value| match frame["type"] == "response.output_text.delta" {
        true => frame["delta"].clone(),
        false => Value::Null,
    };
    let anthropic = |frame: &Value| frame["delta"]["text"].clone();
    type Text<'a> = &'a dyn Fn(&Value) -> Value;
    let routes: [(&str, &str, Text, Text); 3] = [
        (
            frink_api::routes::V1_CHAT_COMPLETIONS,
            "messages",
            &|body| body["choices"][0]["message"]["content"].clone(),
            &chat,
        ),
        (
            crate::responses::ROUTE,
            "input",
            &|body| body["output"][0]["content"][0]["text"].clone(),
            &responses,
        ),
        (
            frink_api::routes::V1_MESSAGES,
            "messages",
            &|body| body["content"][0]["text"].clone(),
            &anthropic,
        ),
    ];
    for (uri, history, whole_of, delta_of) in routes {
        let mut body = base.clone();
        body[history] = messages.clone();
        if uri == crate::responses::ROUTE {
            body["max_output_tokens"] = json!(5);
        }
        let whole: Value = serde_json::from_str(&post(&app, uri, &body).await).unwrap();
        let whole = whole_of(&whole).as_str().unwrap().to_string();
        assert!(whole.starts_with("abc") && whole.len() > 3, "{uri} {whole}");

        body["stream"] = json!(true);
        for echo in [false, true] {
            body["echo"] = json!(echo);
            let frames = frames(&post(&app, uri, &body).await);
            let sent: String = frames
                .iter()
                .filter_map(|frame| delta_of(frame).as_str().map(str::to_string))
                .collect();
            let had = if echo { "" } else { "abc" };
            assert_eq!(format!("{had}{sent}"), whole, "{uri} echo {echo}");
            // Its closing event repeats the whole text.
            if uri == crate::responses::ROUTE {
                let done = frames
                    .iter()
                    .find(|frame| frame["type"] == "response.output_text.done")
                    .unwrap();
                assert_eq!(done["text"], whole, "echo {echo}");
            }
        }
    }
}

/// The finished reply holds the message it continued, so a session keeps
/// it in that message's place.
///
/// Sabotage: pass `false` to `store_reply` on either path; red.
#[tokio::test]
async fn a_session_keeps_one_message_for_a_continued_reply() {
    for stream in [false, true] {
        let (state, app) = app();
        let body = json!({
            "model": "m",
            "temperature": 0,
            "max_tokens": 5,
            "session_id": "s",
            "stream": stream,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "abc"},
            ],
        });
        post(&app, frink_api::routes::V1_CHAT_COMPLETIONS, &body).await;
        let history = state.sessions.extend_and_get("s", &[]);
        let roles: Vec<&str> = history.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant"], "stream {stream}");
        let text = history[1].content.as_ref().unwrap().as_text();
        assert!(text.starts_with("abc") && text.len() > 3, "{text}");
    }
}

fn tools() -> Vec<ToolDef> {
    serde_json::from_value(json!([{
        "type": "function",
        "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}},
        }},
    }]))
    .unwrap()
}

fn going_on_from(text: &str) -> OutputPosture {
    OutputPosture::resolve("Qwen3-8B", "<think>").continuing(Some(text), false)
}

/// A message that stopped inside a call: the Responses items are whole and
/// their deltas new, and the Messages stream opens the one block the model
/// wrote in.
///
/// Sabotage: in `ResponsesStream::open_call`, do not settle; red.
#[test]
fn a_call_that_was_begun_is_finished_on_the_other_two_streams() {
    let text =
        "Hm</think>Ok.<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Ro";
    let rest = "me\"}}\n</tool_call>";
    let whole = r#"{"city":"Rome"}"#;
    let posture = going_on_from(text);

    let frames = crate::responses::frames_for(rest, &posture, &tools(), "stop");
    let deltas: String = frames
        .iter()
        .filter(|(name, _)| *name == "response.function_call_arguments.delta")
        .map(|(_, data)| data["delta"].as_str().unwrap())
        .collect();
    assert_eq!(deltas, "me\"}");
    let (_, last) = frames.last().unwrap();
    let output = last["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 3, "{output:?}");
    assert_eq!(output[0]["content"][0]["text"], "Hm");
    assert_eq!(output[1]["content"][0]["text"], "Ok.");
    assert_eq!(output[2]["arguments"], whole);
    for (at, item) in output.iter().enumerate() {
        for kind in ["response.output_item.added", "response.output_item.done"] {
            let index = frames
                .iter()
                .filter(|(name, _)| *name == kind)
                .nth(at)
                .map(|(_, data)| (&data["output_index"], &data["item"]["type"]));
            assert_eq!(index, Some((&json!(at), &item["type"])), "{kind}");
        }
    }

    let frames = crate::anthropic::frames_for(rest, &posture, &tools(), "stop");
    let opened: Vec<&Value> = frames
        .iter()
        .filter(|(name, _)| *name == "content_block_start")
        .map(|(_, data)| data)
        .collect();
    assert_eq!(opened.len(), 1);
    assert_eq!(opened[0]["index"], 0);
    assert_eq!(opened[0]["content_block"]["name"], "get_weather");
    let deltas: String = frames
        .iter()
        .filter_map(|(_, data)| data["delta"]["partial_json"].as_str())
        .collect();
    assert_eq!(deltas, "me\"}");
    assert!(frames
        .iter()
        .any(|(_, data)| data["delta"]["stop_reason"] == "tool_use"));
}

/// Text that could have begun a marker is neither sent again nor missing
/// from the closing events.
///
/// Sabotage, each red: in `ReplyReader::new_in`, do not take what is held;
/// in `events_of`, leave `had` out.
#[test]
fn withheld_text_of_the_message_is_not_sent_again() {
    let posture = going_on_from("Hm</think>If a <");
    let frames = crate::responses::frames_for(" b", &posture, &tools(), "stop");
    let deltas: String = frames
        .iter()
        .filter(|(name, _)| *name == "response.output_text.delta")
        .map(|(_, data)| data["delta"].as_str().unwrap())
        .collect();
    assert_eq!(deltas, " b");
    let (_, last) = frames.last().unwrap();
    let output = &last["response"]["output"];
    assert_eq!(output[1]["content"][0]["text"], "If a < b");
}

/// A call whose arguments were all there is named again and nothing of it
/// is sent twice, whether the message closed it or the model does. The
/// closing item holds it whole.
///
/// Sabotage, each red: start the arguments empty in
/// `ResponsesStream::open_call` or in `MessagesStream::open_tool`.
#[test]
fn a_call_that_was_whole_is_not_sent_again() {
    let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Rome\"}}";
    let end = "\n</tool_call>";
    for (text, rest) in [(call.to_string(), end), (format!("{call}{end}"), "")] {
        let posture = going_on_from(&format!("Hm</think>{text}"));
        let frames = crate::responses::frames_for(rest, &posture, &tools(), "stop");
        assert!(frames
            .iter()
            .all(|(name, _)| *name != "response.function_call_arguments.delta"));
        let (_, last) = frames.last().unwrap();
        let output = last["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 2, "{output:?}");
        assert_eq!(output[1]["arguments"], r#"{"city":"Rome"}"#);

        let frames = crate::anthropic::frames_for(rest, &posture, &tools(), "stop");
        assert!(frames
            .iter()
            .all(|(_, data)| data["delta"]["partial_json"].is_null()));
        assert!(frames
            .iter()
            .any(|(_, data)| data["content_block"]["name"] == "get_weather"));
    }
}

/// The model adds nothing: the Responses items still hold the message.
///
/// Sabotage: in `ResponsesStream::push`, do not settle at `Done`; red.
#[test]
fn a_message_nothing_was_added_to_is_still_the_reply() {
    let posture = going_on_from("Hm</think>Ok.");
    let frames = crate::responses::frames_for("", &posture, &tools(), "stop");
    let (_, last) = frames.last().unwrap();
    let output = last["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 2, "{output:?}");
    assert_eq!(output[0]["content"][0]["text"], "Hm");
    assert_eq!(output[1]["content"][0]["text"], "Ok.");
}

/// A call whose id the message holds is not announced again, and is still
/// one of the reply's: in the Responses items, in the reason to stop, and
/// by the index of the next one.
///
/// Sabotage, each red: in `headed::Calls`, never say the last
/// call has an id; in `ToolCallFormat::calls_bring_an_id`, say `false`;
/// in `MessagesStream::push`, count only the calls opened; in
/// `ResponsesStream::settle`, stop before the last call.
#[test]
fn a_call_that_brought_its_id_is_not_named_again() {
    use crate::policy::parser::ToolCallFormat;
    let nemo = |city: &str, id: &str| {
        format!("{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{city}\"}}, \"id\": \"{id}\"}}")
    };
    let small = |city: &str, id: &str| {
        format!("[TOOL_CALLS]get_weather[CALL_ID]{id}[ARGS]{{\"city\": \"{city}\"}}")
    };
    let (rome, oslo) = (("Rome", "abcdefghi"), ("Oslo", "abcdefghj"));
    let cases = [
        (
            ToolCallFormat::Mistral,
            format!("[TOOL_CALLS][{}", nemo(rome.0, rome.1)),
            ["]".to_string(), format!(", {}]", nemo(oslo.0, oslo.1))],
        ),
        (
            ToolCallFormat::MistralSmall32,
            small(rome.0, rome.1),
            [" ".to_string(), small(oslo.0, oslo.1)],
        ),
    ];
    let each = cases.into_iter().flat_map(|(format, had, rests)| {
        let posture = OutputPosture::resolve_full(None, format, "").continuing(Some(&had), false);
        let rests = rests.into_iter().enumerate();
        rests.map(move |(new, rest)| (posture.clone(), rest, new))
    });
    for (posture, rest, new) in each {
        let frames = crate::responses::frames_for(&rest, &posture, &tools(), "stop");
        let (_, last) = frames.last().unwrap();
        let output = last["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1 + new, "{output:?}");
        let arguments = output[0]["arguments"].as_str().unwrap();
        let arguments: serde_json::Value = serde_json::from_str(arguments).unwrap();
        assert_eq!(arguments, serde_json::json!({"city": "Rome"}));

        let frames = crate::anthropic::frames_for(&rest, &posture, &tools(), "stop");
        let named = frames
            .iter()
            .filter(|(_, data)| data["content_block"]["name"] == "get_weather");
        assert_eq!(named.count(), new);
        assert!(frames
            .iter()
            .any(|(_, data)| data["delta"]["stop_reason"] == "tool_use"));

        let mut chat = crate::chat_stream_choice::ChoiceEmitter::new(&posture, &tools());
        let mut deltas = chat.push(&rest).tool_calls;
        deltas.extend(chat.flush().tool_calls);
        assert!(deltas.iter().all(|delta| delta.index == 1), "{rest}");
        assert_eq!(deltas.is_empty(), new == 0);
        assert_eq!(chat.opened_calls(), 1 + new);
    }
}

/// Kimi K2 writes a call's id before its arguments, so a message can stop
/// between them. The chat stream then sends the rest of the arguments alone,
/// and the other two open their item for the call, by the id it has.
///
/// Sabotage, each red: in `ReplyReader::new`, take a call with an id for a
/// whole one; in `ChoiceEmitter::delta`, keep the event that names it.
#[test]
fn a_call_stopped_after_its_id_goes_on_under_it() {
    use crate::policy::parser::{ReasoningFormat, ToolCallFormat};
    let id = "functions.get_weather:0";
    let had = format!("<|tool_call_begin|>{id}<|tool_call_argument_begin|>{{\"city\": \"Ro");
    let rest = "me\"}<|tool_call_end|><|tool_calls_section_end|>";
    let posture =
        OutputPosture::resolve_full(Some(ReasoningFormat::KimiK2), ToolCallFormat::KimiK2, "")
            .continuing(Some(&had), false);

    let mut chat = crate::chat_stream_choice::ChoiceEmitter::new(&posture, &tools());
    let mut deltas = chat.push(rest).tool_calls;
    deltas.extend(chat.flush().tool_calls);
    assert!(deltas
        .iter()
        .all(|d| d.id.is_none() && d.function.name.is_none()));
    let sent = deltas
        .iter()
        .filter_map(|d| d.function.arguments.as_deref());
    assert_eq!(sent.collect::<String>(), "me\"}");

    let frames = crate::responses::frames_for(rest, &posture, &tools(), "stop");
    let (_, last) = frames.last().unwrap();
    let output = last["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 1, "{output:?}");
    assert_eq!(output[0]["call_id"], id);
    assert_eq!(output[0]["arguments"], r#"{"city": "Rome"}"#);

    let frames = crate::anthropic::frames_for(rest, &posture, &tools(), "stop");
    let opened = frames
        .iter()
        .find(|(_, data)| data["content_block"]["type"] == "tool_use");
    assert_eq!(opened.unwrap().1["content_block"]["id"], id);
}
