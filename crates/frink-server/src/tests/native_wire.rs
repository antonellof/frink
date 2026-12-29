//! llama-server's own routes and spellings.

use super::*;

#[tokio::test]
async fn the_native_completion_wire_is_not_the_openai_one() {
    let app = test_app();

    let (status, native) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        serde_json::json!({"prompt": "hi", "n_predict": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{native}");
    assert!(native["content"].is_string(), "{native}");
    assert_eq!(native["stop"], true);
    assert_eq!(native["stop_type"], "limit");
    assert_eq!(native["stopping_word"], "");
    assert_eq!(native["truncated"], false);
    assert_eq!(native["id_slot"], -1);
    assert!(native["timings"]["prompt_n"].is_number(), "{native}");
    assert!(native["generation_settings"]["n_predict"] == 4, "{native}");
    assert!(
        native.get("choices").is_none(),
        "the native shape has no `choices`: {native}"
    );

    let (status, openai) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({"prompt": "hi", "max_tokens": 4}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(openai["choices"][0]["text"].is_string(), "{openai}");
    assert!(
        openai.get("content").is_none(),
        "the OpenAI shape has no top-level `content`: {openai}"
    );
}

/// llama.cpp mounts the native endpoint under both spellings
/// (`server.cpp:240-241`), and its own web UI uses the plural. One
/// handler, so the two cannot answer differently.
#[tokio::test]
async fn both_native_spellings_reach_the_same_handler() {
    let app = test_app();
    for route in [
        frink_api::routes::COMPLETION,
        frink_api::routes::COMPLETIONS,
    ] {
        let (status, body) = post_json_uri(
            &app,
            route,
            serde_json::json!({"prompt": "hi", "n_predict": 2, "seed": 1}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{route}: {body}");
        assert_eq!(body["stop"], true, "{route}");
        assert!(body["content"].is_string(), "{route}");
    }

    // And the ring records which one was called, so the split
    // between clients stays visible.
    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let routes: Vec<&str> = stats["recent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["route"].as_str().unwrap())
        .collect();
    assert!(
        routes.contains(&frink_api::routes::COMPLETION),
        "{routes:?}"
    );
    assert!(
        routes.contains(&frink_api::routes::COMPLETIONS),
        "{routes:?}"
    );
}

/// The native stream is not OpenAI's. Frames are bare objects with
/// `content` and `stop`, the last one carries `stop: true` and the
/// whole terminal body, and there is **no `[DONE]`** -- a client
/// waiting for one would hang, and one that got it would try to
/// parse it as JSON.
#[tokio::test]
async fn a_native_stream_ends_on_a_stop_frame_with_no_done_sentinel() {
    let app = streaming_test_app();
    let raw = post_sse_raw_uri(
        &app,
        frink_api::routes::COMPLETION,
        serde_json::json!({"prompt": "hi", "n_predict": 6, "stream": true, "seed": 7}),
    )
    .await;

    assert!(
        !raw.contains("[DONE]"),
        "llama.cpp's native stream has no sentinel: {raw}"
    );
    let frames: Vec<serde_json::Value> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|json| serde_json::from_str(json).expect("every frame is one JSON object"))
        .collect();
    assert!(frames.len() >= 2, "expected partials then a final: {raw}");

    let (last, partials) = frames.split_last().unwrap();
    assert_eq!(last["stop"], true, "the last frame closes the stream");
    assert!(last["timings"].is_object(), "{last}");
    assert!(last["stop_type"].is_string(), "{last}");
    for partial in partials {
        assert_eq!(partial["stop"], false, "{partial}");
        assert!(partial["content"].is_string(), "{partial}");
        // Upstream's documented partial carries content/tokens/stop
        // and nothing else; the terminal fields belong to the last
        // frame only.
        assert!(partial.get("timings").is_none(), "{partial}");
        assert!(partial.get("generation_settings").is_none(), "{partial}");
    }
    // The concatenated partials are the answer, so a client that
    // streams sees what a client that buffers would get.
    let streamed: String = partials
        .iter()
        .filter_map(|p| p["content"].as_str())
        .collect();
    assert_eq!(last["content"].as_str().unwrap(), streamed);
}

/// `n_predict: -1` is llama.cpp's default AND its "until the
/// context is full". With no derived ceiling there is no context to
/// be full of, and quietly substituting a small budget would hand a
/// caller a truncated answer it never asked for.
#[tokio::test]
async fn an_unbounded_n_predict_is_refused_rather_than_quietly_shrunk() {
    let app = test_app();
    for body in [
        serde_json::json!({"prompt": "hi"}),
        serde_json::json!({"prompt": "hi", "n_predict": -1}),
    ] {
        let (status, refusal) =
            post_json_uri(&app, frink_api::routes::COMPLETION, body.clone()).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}: {refusal}");
        assert!(
            refusal["error"]["message"]
                .as_str()
                .unwrap()
                .contains("n_predict"),
            "{refusal}"
        );
    }
    // An explicit budget is served, so the refusal is about the
    // unbounded case and not about the endpoint.
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::COMPLETION,
        serde_json::json!({"prompt": "hi", "n_predict": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

/// A caller's `stop` must actually reach the sampler, and be named
/// back in llama.cpp's own vocabulary. Dropping it is the dangerous
/// silent failure: the caller believes generation halts at its
/// sentinel and instead gets the whole budget of text past it.
///
/// Deterministic without depending on what random weights say:
/// generate once with no stop, then take a character out of that
/// answer and demand the second run halt before it.
#[tokio::test]
async fn a_stop_string_halts_the_answer_and_is_named_back() {
    let app = streaming_test_app();
    let ask = |stop: serde_json::Value| {
        let app = app.clone();
        async move {
            post_json_uri(
                &app,
                frink_api::routes::COMPLETION,
                serde_json::json!({
                    "prompt": "hi",
                    "n_predict": 64,
                    "ignore_eos": true,
                    "stop": stop,
                }),
            )
            .await
            .1
        }
    };

    let baseline = ask(serde_json::json!([])).await;
    assert_eq!(baseline["stop_type"], "limit");
    assert_eq!(baseline["stopping_word"], "");
    let text = baseline["content"].as_str().unwrap().to_string();
    // Two characters, so the sentinel is more than one token in
    // this vocabulary and goes through the output-suffix layer that
    // reports WHICH string matched. A single-token stop is caught
    // by the token layer, which does not carry the string back --
    // see `stop_type`'s note and docs/API.md.
    let sentinel: String = text.chars().skip(1).take(2).collect();
    assert_eq!(
        sentinel.chars().count(),
        2,
        "the fixture must produce enough output to cut: {text:?}"
    );
    let cut = text.find(&sentinel).expect("it came out of this text");

    let stopped = ask(serde_json::json!([sentinel])).await;
    assert_eq!(stopped["stop_type"], "word", "{stopped}");
    assert_eq!(stopped["stopping_word"], sentinel);
    assert_eq!(
        stopped["content"].as_str().unwrap(),
        &text[..cut],
        "the answer must be cut at the sentinel, not run past it"
    );
}

/// llama.cpp mounts these two unprefixed and sends `content`, not
/// `prompt`. frink mounted only the `/v1/` spelling it invented,
/// so every llama.cpp client got a 404 that named nothing. The
/// alias must reach the SAME handler -- identical ids for identical
/// text -- rather than a second implementation of it.
#[tokio::test]
async fn the_llama_cpp_spelling_of_tokenize_reaches_the_same_handler() {
    let app = test_app();

    let (v1_status, v1) = post_json_uri(
        &app,
        frink_api::routes::V1_TOKENIZE,
        serde_json::json!({"prompt": "hello"}),
    )
    .await;
    let (alias_status, alias) = post_json_uri(
        &app,
        frink_api::routes::TOKENIZE,
        serde_json::json!({"content": "hello"}),
    )
    .await;
    assert_eq!(v1_status, StatusCode::OK);
    assert_eq!(alias_status, StatusCode::OK, "{alias}");
    assert_eq!(v1["tokens"], alias["tokens"]);
    assert!(!alias["tokens"].as_array().unwrap().is_empty());

    // And the reverse: frink's own field still works on llama.cpp's
    // path, so a client that switches URLs need not switch dialects.
    let (status, both_ways) = post_json_uri(
        &app,
        frink_api::routes::TOKENIZE,
        serde_json::json!({"prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(both_ways["tokens"], v1["tokens"]);
}

/// `/apply-template` answers the prompt `/v1/chat/completions`
/// would decode, for the same body, and generates nothing.
#[tokio::test]
async fn apply_template_returns_the_prompt_the_chat_route_renders() {
    let state = Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let body = serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hello"},
        ],
    });
    let (status, answer) =
        post_json_uri(&app, frink_api::routes::APPLY_TEMPLATE, body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{answer}");

    let req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let active = state.require_active().unwrap();
    let template = active.generative().unwrap().chat_template();
    let kwargs = req.resolve_template_kwargs(&template).unwrap();
    let want = req
        .render_prompt(&req.messages, &template, &req.tools, kwargs, active.name())
        .unwrap()
        .into_text();
    assert_eq!(answer["prompt"], want);
    assert!(
        want.contains("hello") && want.contains("Be brief."),
        "{want}"
    );
    assert_eq!(
        state.stats.tokens_generated_total(),
        0,
        "nothing is generated"
    );
}

/// llama.cpp answers detokenize under `content`
/// (`server-context.cpp:4970`); frink has always answered under
/// `text`. Both keys carry the same string, so neither dialect's
/// client reads a null.
#[tokio::test]
async fn detokenize_answers_under_both_dialects_keys() {
    let app = test_app();
    for route in [
        frink_api::routes::DETOKENIZE,
        frink_api::routes::V1_DETOKENIZE,
    ] {
        let (status, body) =
            post_json_uri(&app, route, serde_json::json!({"tokens": [104, 105]})).await;
        assert_eq!(status, StatusCode::OK, "{route}");
        assert_eq!(body["text"], "hi", "{route}");
        assert_eq!(body["content"], body["text"], "{route}");
    }
}

/// The alias is one handler, so the ring must not attribute a
/// llama.cpp client's traffic to the frink spelling: the row
/// carries the path that was actually matched.
#[tokio::test]
async fn the_alias_is_recorded_under_the_path_the_client_called() {
    let app = test_app();
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::TOKENIZE,
        serde_json::json!({"content": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let routes: Vec<&str> = stats["recent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["route"].as_str().unwrap())
        .collect();
    assert!(
        routes.contains(&frink_api::routes::TOKENIZE),
        "the alias must be its own row: {routes:?}"
    );
    assert!(
        !routes.contains(&frink_api::routes::V1_TOKENIZE),
        "nothing called /v1/tokenize: {routes:?}"
    );
}

/// `add_special` is llama.cpp's "prepend BOS". Honoured, and with
/// the id the generation path itself would prepend -- a tokenize
/// endpoint that disagrees with the decoder about the prompt is
/// worse than one that has no such option.
#[tokio::test]
async fn add_special_prepends_the_same_bos_the_decoder_would() {
    let mut cfg = test_dense_fixture();
    cfg.vocab_size = 256;
    let model = Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 256)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: Some(7),
        facts: model::GgufFacts::default(),
        is_synthetic: true,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    });
    let app = test_app_with_state(Arc::new(test_state(
        model,
        ResponseCache::new(1000, Duration::from_secs(3600)),
    )));

    let (_, plain) = post_json_uri(
        &app,
        frink_api::routes::TOKENIZE,
        serde_json::json!({"content": "hi"}),
    )
    .await;
    let (_, special) = post_json_uri(
        &app,
        frink_api::routes::TOKENIZE,
        serde_json::json!({"content": "hi", "add_special": true}),
    )
    .await;

    assert_eq!(plain["tokens"], serde_json::json!([104, 105]));
    assert_eq!(special["tokens"], serde_json::json!([7, 104, 105]));
    assert_eq!(special["count"], 3);
}

/// A failed small-endpoint call is still traffic. A 400 that leaves
/// no row is indistinguishable from a request that was never sent.
#[tokio::test]
async fn a_rejected_embeddings_request_is_recorded_with_its_status() {
    let app = test_app();
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::V1_EMBEDDINGS,
        serde_json::json!({"input": "hi", "encoding_format": "base64"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let recent = stats["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0]["route"], frink_api::routes::V1_EMBEDDINGS);
    assert_eq!(recent[0]["status"], 400);
    assert_eq!(
        recent[0]["prompt_tokens"], 0,
        "a rejected call embedded nothing"
    );
}

/// Attribution: which key served a request, and what the caller
/// says it is. The key itself must never appear.
#[tokio::test]
async fn a_row_names_the_key_that_served_it_without_carrying_the_key() {
    let app = test_app();
    let key = "sk-monitor-secret";
    let (status, _) = post_json_with_headers(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        }),
        &[
            ("authorization", &format!("Bearer {key}")),
            ("x-frink-client", "frink-studio"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let row = stats["recent"].as_array().unwrap()[0].clone();
    let fingerprint = row["via_api_key"]
        .as_str()
        .expect("the row names the key that served it")
        .to_string();
    assert_eq!(fingerprint, attribution::key_fingerprint(key));
    assert!(!fingerprint.contains(key));
    assert!(
        !serde_json::to_string(&stats).unwrap().contains(key),
        "the stats payload must not carry the key in any form"
    );
    assert_eq!(row["client"], "frink-studio");
}

/// Two different keys are two different callers, and no key at all
/// is a third answer -- not a copy of either.
#[tokio::test]
async fn different_keys_are_different_callers_and_no_key_is_null() {
    let app = test_app();
    let body = serde_json::json!({
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1
    });
    for headers in [
        vec![("authorization", "Bearer key-one")],
        vec![("authorization", "Bearer key-two")],
        vec![],
    ] {
        let (status, _) =
            post_json_with_headers(&app, "/v1/chat/completions", body.clone(), &headers).await;
        assert_eq!(status, StatusCode::OK);
    }

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let recent = stats["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 3);
    let one = recent[0]["via_api_key"].as_str().unwrap();
    let two = recent[1]["via_api_key"].as_str().unwrap();
    assert_ne!(one, two, "two keys must not collapse into one caller");
    assert!(
        recent[2]["via_api_key"].is_null(),
        "an unauthenticated call is null, not a fingerprint of nothing"
    );
    assert!(recent[2]["client"].is_null());
}

/// The row names the model that SERVED the request. `req.model` is
/// ignored by this server -- it decodes against whatever is loaded
/// -- so echoing that string back would make the log agree with the
/// caller's belief instead of with what happened.
#[tokio::test]
async fn a_row_names_the_model_that_served_it_not_the_one_requested() {
    let state = Arc::new(test_state(
        named_test_model("really-loaded", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));

    let (status, _) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "gpt-4-turbo-that-is-not-here",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    assert_eq!(stats["recent"][0]["model"], "really-loaded");

    // Nothing loaded: nothing served it, and the row says so rather
    // than repeating what the request asked for.
    state.swap_active(None);
    let (status, _) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "gpt-4-turbo-that-is-not-here",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let recent = stats["recent"].as_array().unwrap();
    assert!(recent[recent.len() - 1]["model"].is_null());
}

/// A streamed request names its model too, and names the handle it
/// decoded against rather than whatever a swap made current while it
/// was running.
#[tokio::test]
async fn a_streamed_row_names_the_model_it_decoded_against() {
    let state = Arc::new(test_state(
        named_test_model("model-before", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let _ = post_sse_raw(&app, resumable_request()).await;
    // The stream has finished; a swap now must not rewrite history.
    active_model(&state, "model-after");

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    assert_eq!(stats["recent"][0]["model"], "model-before");
}

/// The queue gauge reports a queue that exists or says there is
/// none. `0` would claim an empty queue was measured.
#[tokio::test]
async fn the_queue_gauge_is_null_when_nothing_can_queue() {
    let app = test_app();
    let (status, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        stats["queue_depth"].is_null(),
        "without continuous batching nothing queues, so there is nothing to measure"
    );
    assert!(stats["queue_rejected_total"].is_null());
    assert_eq!(
        stats["generating_now"], 0,
        "work in progress is measured and really is zero here"
    );
}

/// llama-server puts `meta->model_name` in every generation's reply and
/// never reads the request's `model`: absent, wrong or not a string, it is
/// answered by what is loaded, under that name.
#[tokio::test]
async fn a_reply_names_the_loaded_model_whatever_the_request_says() {
    use tower::ServiceExt;
    let state = Arc::new(test_state(
        named_test_model("really-loaded", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);
    let messages = serde_json::json!([{"role": "user", "content": "hi"}]);
    for (route, body) in [
        (
            "/v1/chat/completions",
            serde_json::json!({"messages": messages, "max_tokens": 2}),
        ),
        (
            "/v1/completions",
            serde_json::json!({"prompt": "hi", "max_tokens": 2}),
        ),
        (
            "/v1/responses",
            serde_json::json!({"input": "hi", "max_output_tokens": 2}),
        ),
        (
            "/v1/messages",
            serde_json::json!({"messages": messages, "max_tokens": 2}),
        ),
    ] {
        for asked in [None, Some("not-loaded".into()), Some(serde_json::json!(7))] {
            for stream in [false, true] {
                if stream && route == "/v1/completions" {
                    continue; // refused there
                }
                let mut body = body.clone();
                if let Some(asked) = &asked {
                    body["model"] = asked.clone();
                }
                body["stream"] = stream.into();
                let response = app
                    .clone()
                    .oneshot(
                        axum::http::Request::builder()
                            .method("POST")
                            .uri(route)
                            .header("content-type", "application/json")
                            .body(axum::body::Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK, "{route} {body}");
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(
                    text.contains(r#""model":"really-loaded""#),
                    "{route}: {text}"
                );
                assert!(!text.contains("not-loaded"), "{route}: {text}");
            }
        }
    }
}
