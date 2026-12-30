//! The routes an image reaches other than as a chat message's part: a
//! Messages `tool_result`, a Responses `function_call_output`,
//! `/completion`'s `multimodal_data`, and the count `count_tokens` gives
//! of it. Every golden `media::tests::served` sends through the chat
//! routes comes through here too, on the CPU and on Metal.

use serde_json::Value;

use super::*;
use crate::media::server_marker;

fn base64(name: &str) -> String {
    let uri = png_data_uri(name);
    uri.trim_start_matches("data:image/png;base64,").to_string()
}

/// The golden's prompt as Messages blocks.
fn blocks(case: Case) -> Vec<Value> {
    let block = |p: &Part| match p {
        Part::Text(t) => json!({"type": "text", "text": t}),
        Part::Image(name) => json!({"type": "image", "source": {"type": "base64",
            "media_type": "image/png", "data": base64(name)}}),
    };
    parts(case).iter().map(block).collect()
}

/// The golden's prompt as `/completion` takes it.
fn raw_prompt(case: Case) -> Value {
    let (prompt, _, _) = golden(case);
    let data: Vec<String> = case.images.iter().map(|name| base64(name)).collect();
    json!({"prompt_string": prompt.replace("<__media__>", server_marker()),
        "multimodal_data": data})
}

/// Sabotage: each of these goes red. `tool_result_parts` and
/// `function_call_output`'s `parts` returning `None`; `prompt_size`
/// without BOS or with an image as one row; `raw_prompt` taking its
/// images in reverse (the two-image goldens).
pub(super) async fn answer_libmtmds_tokens(
    app: &axum::Router,
    case: Case,
    want: &str,
    rows: usize,
) {
    let tool_result = json!([{"type": "tool_result", "tool_use_id": "t",
        "content": blocks(case)}]);
    for content in [json!(blocks(case)), tool_result.clone()] {
        let (status, body) = post_json_uri(
            app,
            "/v1/messages/count_tokens",
            json!({"model": "m", "messages": [{"role": "user", "content": content}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body, json!({"input_tokens": rows}), "{}", case.golden);
    }

    let (status, body) = post_json_uri(
        app,
        "/v1/messages",
        json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
        "messages": [{"role": "user", "content": tool_result}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["content"][0]["text"], want, "{body}");
    assert_eq!(messages_rows(&body), rows as u64, "{body}");

    let output: Vec<Value> = parts(case)
        .iter()
        .map(|p| match p {
            Part::Text(t) => json!({"type": "input_text", "text": t}),
            Part::Image(name) => json!({"type": "input_image", "image_url": png_data_uri(name)}),
        })
        .collect();
    let (status, body) = post_json_uri(
        app,
        "/v1/responses",
        json!({"model": "m", "max_output_tokens": 32, "temperature": 0.0,
        "input": [{"type": "function_call_output", "call_id": "c", "output": output}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["output"][0]["content"][0]["text"], want, "{body}");
    assert_eq!(body["usage"]["input_tokens"], rows, "{body}");

    for route in ["/completion", "/completions"] {
        let (status, body) = post_json_uri(
            app,
            route,
            json!({"prompt": raw_prompt(case), "n_predict": 32, "temperature": 0.0,
                   "skip_special_tokens": false}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["content"], want, "{body}");
        assert_eq!(body["tokens_evaluated"], rows, "{body}");
        let echo = body["prompt"].as_str().unwrap();
        assert!(!echo.contains(server_marker()), "no token of it: {echo}");
    }
}

fn message_of(body: &Value) -> &str {
    body["error"]["message"].as_str().unwrap_or_default()
}

/// A marker for every image, else a 400 in the pin's words, before a
/// stream opens; and each entry raw base64 of an image.
///
/// Sabotage: drop `check_markers` from `raw_prompt`; the miscounts are
/// the tokenizer's 501.
#[tokio::test]
async fn a_raw_prompt_that_miscounts_or_holds_no_image_is_refused() {
    let (app, _) = app(ONE);
    let image = base64("small");
    let m = server_marker();
    let ask = |text: String, data: Value| {
        let app = app.clone();
        async move {
            let prompt = json!({"prompt_string": text, "multimodal_data": data});
            let body = json!({"prompt": prompt, "n_predict": 1, "stream": true});
            post_json_uri(&app, "/completion", body).await
        }
    };
    for (text, data, markers, images) in [
        (format!("a{m}b{m}"), json!([image]), 2, 1),
        ("a".to_string(), json!([image]), 0, 1),
        (format!("a{m}"), json!([]), 1, 0),
        (format!("a{m}"), Value::Null, 1, 0),
        // The chat routes' and llama-mtmd-cli's markers are text here.
        ("a<__media__>".to_string(), json!([image]), 0, 1),
    ] {
        let (status, body) = ask(text, data).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let want = format!(
            "number of media markers in the prompt ({markers}) does not match number of media \
             files ({images})"
        );
        assert_eq!(message_of(&body), want);
    }
    for (data, status) in [
        // No URL is read here: these bytes are `data`, up to the colon.
        (json!([png_data_uri("small")]), StatusCode::BAD_REQUEST),
        (json!(["malformed"]), StatusCode::BAD_REQUEST),
        (json!([""]), StatusCode::BAD_REQUEST),
        (json!([7]), StatusCode::BAD_REQUEST),
        (json!(["R0lGODlhAQABAAAAACw="]), StatusCode::NOT_IMPLEMENTED),
    ] {
        let (got, body) = ask(format!("a{m}"), data).await;
        assert_eq!(got, status, "{body}");
        assert!(
            message_of(&body).contains("prompt.multimodal_data"),
            "{body}"
        );
    }
}

/// Without a projector the key itself is refused, an empty list
/// included, as upstream refuses it; `prompt_string` alone is text.
#[tokio::test]
async fn multimodal_data_without_a_projector_is_a_501_naming_mmproj() {
    let app = crate::tests::test_app();
    for data in [json!([base64("small")]), json!([])] {
        let prompt = json!({"prompt_string": "a", "multimodal_data": data});
        let body = json!({"prompt": prompt, "n_predict": 1});
        let (status, body) = post_json_uri(&app, "/completion", body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(message_of(&body).contains("--mmproj"), "{body}");
    }
    let body = json!({"prompt": {"prompt_string": "a"}, "n_predict": 1});
    let (status, body) = post_json_uri(&app, "/completion", body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// `/v1/completions` takes a string at the pin: the object is a 400
/// naming `/completion`, with a projector or without, and a marker in
/// the string is one image too few.
///
/// Sabotage: drop `check_markers` from `openai_extra::completions`; the
/// marker is served as text.
#[tokio::test]
async fn the_openai_completions_route_refuses_multimodal_data_by_name() {
    let (with, _) = app(ONE);
    for app in [&with, &crate::tests::test_app()] {
        let body = json!({"model": "m", "prompt": raw_prompt(ONE), "max_tokens": 1});
        let (status, body) = post_json_uri(app, "/v1/completions", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(message_of(&body).contains("multimodal_data"), "{body}");
        assert!(message_of(&body).contains("/completion,"), "{body}");
    }
    for (prompt, want) in [
        (format!("a{}", server_marker()), StatusCode::BAD_REQUEST),
        ("a".to_string(), StatusCode::OK),
    ] {
        let body = json!({"model": "m", "prompt": prompt, "max_tokens": 1});
        let (status, body) = post_json_uri(&with, "/v1/completions", body).await;
        assert_eq!(status, want, "{body}");
    }
}

/// A chat template that repeats a message repeats its marker: a 400,
/// as upstream's `tokenize_chat_prompt` answers.
///
/// Sabotage: `with_media` in place of `attach`; a 501.
#[tokio::test]
async fn a_template_that_repeats_an_image_is_a_400() {
    let twice = "{% for m in messages %}{{ m['content'] }}{{ m['content'] }}{% endfor %}";
    let (app, _) = app_with(ONE, twice, None);
    let body = json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user",
        "content": [{"type": "image_url", "image_url": {"url": png_data_uri("small")}}]}]});
    let (status, body) = post_json_uri(&app, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(message_of(&body).contains("prompt (2)"), "{body}");
}

/// `n_predict: -1` is what the context has left after every image row,
/// and `count_tokens` counts a prompt the context cannot hold.
///
/// Sabotage: size the prompt by its text ids; the request then asks for
/// more than the context holds and is clamped or refused.
#[tokio::test]
async fn n_predict_minus_one_leaves_room_for_the_images_rows() {
    let (_, _, rows) = golden(TWO);
    let content = "{{ messages[0]['content'] }}";
    let (app, _) = app_with(TWO, content, Some(rows + 5));
    let body = json!({"prompt": raw_prompt(TWO), "n_predict": -1, "temperature": 0.0});
    let (status, body) = post_json_uri(&app, "/completion", body).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["tokens_predicted"], 5, "{body}");
    assert_eq!(
        body["generation_settings"]["n_predict"], 5,
        "what was asked, not what a ceiling cut it to: {body}"
    );

    let (app, _) = app_with(TWO, content, Some(rows - 1));
    let messages = json!([{"role": "user", "content": blocks(TWO)}]);
    let count = json!({"model": "m", "messages": messages});
    let (status, body) = post_json_uri(&app, "/v1/messages/count_tokens", count).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["input_tokens"], rows);
}

/// A prompt with an image is not cut: its rows are not tokens to count.
/// Refused before the image is encoded, on chat and on `/completion`.
///
/// Sabotage: drop the check in `run_generation_emit`; red.
#[tokio::test]
async fn a_prompt_with_an_image_refuses_truncation_by_name() {
    let (app, _) = app_with(TWO, "{{ messages[0]['content'] }}", None);
    let image = json!({"type": "image_url", "image_url": {"url": png_data_uri("small")}});
    let messages = json!([{"role": "user", "content": [image]}]);
    for (uri, body) in [
        (
            "/completion",
            json!({"prompt": raw_prompt(TWO), "n_predict": 2}),
        ),
        (
            "/v1/chat/completions",
            json!({"model": "m", "messages": messages, "max_tokens": 2}),
        ),
    ] {
        let mut body = body;
        body["truncate_prompt_tokens"] = json!(3);
        let (status, answer) = post_json_uri(&app, uri, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{uri}: {answer}");
        let message = answer["error"]["message"].as_str().unwrap();
        assert!(message.contains("truncate_prompt_tokens"), "{message}");
    }
}

/// A text prompt's count holds the BOS its generation puts first, on a
/// model whose vocabulary adds one.
///
/// Sabotage: count `model.encode(text)` again; one short.
#[tokio::test]
async fn count_tokens_counts_the_bos_a_generation_adds() {
    let loaded = crate::model::load_from_path(&fixture("gemma3_text_tiny.gguf")).unwrap();
    let crate::model::LoadedModel::Gguf(g) = loaded.model else {
        panic!("the text fixture loads on the generic decoder");
    };
    assert!(g.bos_id.is_some(), "this vocabulary adds a BOS");
    let text = "a count";
    let want = g
        .tokenizer
        .encode(text, frink_models::tokenizer::SpecialTokens::Parse)
        .len()
        + 1;

    let (app, _) = app(GEMMA3);
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": text}]});
    let (status, count) = post_json_uri(&app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], want);
    body["max_tokens"] = json!(1);
    let (status, reply) = post_json_uri(&app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{reply}");
    assert_eq!(reply["usage"]["input_tokens"], want, "{reply}");
}

/// `/props` names the marker `/completion` reads, and
/// `LLAMA_MEDIA_MARKER` fixes it unless it is empty.
#[tokio::test]
async fn the_servers_marker_is_one_per_process_or_the_environments() {
    let (app, _) = app(ONE);
    let (_, props) = get_json_uri(&app, "/props").await;
    assert_eq!(props["media_marker"], server_marker());

    let drawn = |given: Option<&str>| crate::media::marker_or_new(given.map(str::to_string));
    assert_eq!(drawn(Some("<__media__>")), "<__media__>");
    assert!(drawn(None).starts_with("<__media_"));
    assert!(drawn(Some("")).starts_with("<__media_"));
    assert_ne!(drawn(None), drawn(None));
}
