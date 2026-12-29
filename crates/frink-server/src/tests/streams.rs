//! Resumable streams, cancellation and the stats a live server reports.

use super::*;

/// The wire half of the replay contract: every event is numbered,
/// the numbers are qualified by the request so a `Last-Event-ID`
/// cannot be mistaken for a position in another stream, and the
/// reconnect delay is stated once.
#[tokio::test]
async fn a_resumable_stream_numbers_every_event_and_states_retry_once() {
    let app = test_app();
    let body = post_sse_raw(&app, resumable_request()).await;

    let request_id = body
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok())
        .and_then(|v| v["request_id"].as_str().map(str::to_string))
        .expect("the first chunk names the request");

    let ids = sse_field(&body, "id:");
    let datas = sse_field(&body, "data:");
    assert_eq!(
        ids.len(),
        datas.len(),
        "every event carries an id, or a reconnect cannot name where it stopped"
    );
    for (i, id) in ids.iter().enumerate() {
        assert_eq!(*id, format!("{request_id}:{i}"));
    }
    let retries = sse_field(&body, "retry:");
    assert_eq!(
        retries.len(),
        1,
        "the reconnect delay is stated once, not on every event"
    );
    assert_eq!(retries[0], "1500");
    assert!(
        body.contains("data: [DONE]"),
        "the end of stream is still stated"
    );
}

/// The refusal this feature was written around: an `id:` with no
/// replay buffer behind it tells a client it may reconnect into
/// something that does not exist.
#[tokio::test]
async fn a_plain_stream_carries_no_id_because_nothing_could_replay_it() {
    let app = test_app();
    let mut request = resumable_request();
    request["stream_resumable"] = serde_json::json!(false);
    let body = post_sse_raw(&app, request).await;
    assert!(!sse_field(&body, "data:").is_empty(), "it still streams");
    assert!(
        sse_field(&body, "id:").is_empty(),
        "an id promises a replay this stream cannot serve"
    );
    assert!(sse_field(&body, "retry:").is_empty());
}

/// The polling fallback, which is the answer to the proxy that
/// buffers `text/event-stream`: the same events, over a short JSON
/// response nothing can hold back.
#[tokio::test]
async fn the_polling_fallback_serves_exactly_what_the_stream_delivered() {
    let app = test_app();
    let body = post_sse_raw(&app, resumable_request()).await;
    let request_id = sse_field(&body, "id:")[0]
        .rsplit_once(':')
        .unwrap()
        .0
        .to_string();
    let streamed: Vec<String> = sse_field(&body, "data:")
        .iter()
        .map(|d| d.to_string())
        .collect();

    let (status, polled) = get_json(
        &app,
        &format!("{}?from=0", frink_api::routes::v1_stream_poll(&request_id)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events: Vec<String> = polled["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["data"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        events, streamed,
        "the fallback must deliver the same answer, not a re-run of it"
    );
    assert_eq!(polled["request_id"], request_id);
    assert_eq!(
        polled["done"], false,
        "events were still being handed out, so the client must ask again"
    );

    // Drained: only now is it done, so a client that stops on
    // `done` never discards events it was not given.
    let next = polled["next_index"].as_u64().unwrap();
    let (_, drained) = get_json(
        &app,
        &format!(
            "{}?from={next}",
            frink_api::routes::v1_stream_poll(&request_id)
        ),
    )
    .await;
    assert_eq!(drained["done"], true);
    assert_eq!(drained["events"].as_array().unwrap().len(), 0);
}

/// A resume returns what was missed and not what was already
/// rendered -- repeating delivered tokens would make replay worse
/// than starting over.
#[tokio::test]
async fn a_resume_continues_after_the_last_event_id_rather_than_repeating() {
    let app = test_app();
    let body = post_sse_raw(&app, resumable_request()).await;
    let ids = sse_field(&body, "id:");
    let datas: Vec<String> = sse_field(&body, "data:")
        .iter()
        .map(|d| d.to_string())
        .collect();
    assert!(
        ids.len() >= 3,
        "need a few events to resume into the middle"
    );
    let request_id = ids[0].rsplit_once(':').unwrap().0.to_string();

    let (status, resumed) = get_json_with_headers(
        &app,
        &format!("{}/poll", frink_api::routes::v1_stream(&request_id)),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(resumed["events"].as_array().unwrap().len(), datas.len());

    // Now from the middle, the way a reconnect would.
    let (_, tail) = get_json(
        &app,
        &format!("{}?from=2", frink_api::routes::v1_stream_poll(&request_id)),
    )
    .await;
    let tail_events: Vec<String> = tail["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["data"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(tail_events, datas[2..].to_vec());
}

/// Reconnecting over SSE picks up where the last id left off, with
/// the ids still attached so a second drop can be resumed too.
#[tokio::test]
async fn an_sse_reconnect_resumes_from_the_last_event_id() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let app = test_app();
    let body = post_sse_raw(&app, resumable_request()).await;
    let ids = sse_field(&body, "id:");
    let datas: Vec<String> = sse_field(&body, "data:")
        .iter()
        .map(|d| d.to_string())
        .collect();
    let request_id = ids[0].rsplit_once(':').unwrap().0.to_string();

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("GET")
                .uri(frink_api::routes::v1_stream(&request_id))
                .header("last-event-id", format!("{request_id}:0"))
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no"),
        "the reconnect needs the same anti-buffering header as the stream"
    );
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let resumed = String::from_utf8(bytes.to_vec()).unwrap();
    assert_eq!(
        sse_field(&resumed, "data:")
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>(),
        datas[1..].to_vec()
    );
    assert_eq!(sse_field(&resumed, "id:")[0], format!("{request_id}:1"));
}

/// A `Last-Event-ID` from another stream is refused rather than
/// rounded down to zero: replaying a whole different answer would
/// be a silent, confident lie.
#[tokio::test]
async fn a_last_event_id_from_another_stream_is_refused() {
    let app = test_app();
    let body = post_sse_raw(&app, resumable_request()).await;
    let request_id = sse_field(&body, "id:")[0]
        .rsplit_once(':')
        .unwrap()
        .0
        .to_string();

    let (status, err) = get_json_with_headers(
        &app,
        &frink_api::routes::v1_stream(&request_id),
        &[("last-event-id", "chatcmpl-someone-else:3")],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "bad_last_event_id");
}

/// A stream that was never resumable, or has been forgotten, is a
/// 404 that says which -- not an empty stream that reads as an
/// answer with no tokens in it.
#[tokio::test]
async fn resuming_a_stream_that_was_never_resumable_is_a_404_that_says_why() {
    let app = test_app();
    let mut request = resumable_request();
    request["stream_resumable"] = serde_json::json!(false);
    let body = post_sse_raw(&app, request).await;
    let request_id = body
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok())
        .and_then(|v| v["request_id"].as_str().map(str::to_string))
        .unwrap();

    let (status, err) = get_json(&app, &frink_api::routes::v1_stream_poll(&request_id)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["code"], "stream_not_found");
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("stream_resumable"));
}

/// The published template and the router's pattern must describe
/// the same path, or a client built from `frink_api::routes` asks
/// for something this server does not serve.
#[test]
fn the_axum_stream_patterns_match_the_published_templates() {
    assert_eq!(
        axum_path(frink_api::routes::V1_STREAM),
        "/v1/stream/:request_id"
    );
    assert_eq!(
        axum_path(frink_api::routes::V1_STREAM_POLL),
        "/v1/stream/:request_id/poll"
    );
    assert_eq!(
        frink_api::routes::v1_stream("abc"),
        axum_path(frink_api::routes::V1_STREAM).replace(":request_id", "abc")
    );
}

/// Every published template goes through the converter, and what
/// comes out has no braces left in it.
///
/// The two Responses routes were mounted raw, so axum matched the
/// literal segment `{response_id}` and a real id fell through to a
/// bodiless 404. The test router had the same two lines, which is
/// why nothing caught it. This walks the templates instead of
/// naming them, so the next one added is covered without anybody
/// remembering to come back here.
#[test]
fn no_published_template_reaches_the_router_with_its_braces() {
    for template in [
        frink_api::routes::V1_STREAM,
        frink_api::routes::V1_STREAM_POLL,
        frink_api::routes::V1_RESPONSE,
        frink_api::routes::V1_RESPONSE_CANCEL,
        frink_api::routes::ADMIN_TASK_CANCEL,
    ] {
        assert!(
            template.contains('{'),
            "{template} is in the template list but has no placeholder"
        );
        let mounted = axum_path(template);
        assert!(
                !mounted.contains('{') && !mounted.contains('}'),
                "{template} would be mounted as {mounted}, whose braces axum reads as a literal segment"
            );
        assert!(
            mounted.contains(':'),
            "{template} lost its placeholder entirely and would match one path only"
        );
    }
}

/// A real id must reach the handler, not axum's catch-all 404.
///
/// The distinction is the whole point: axum answers an unmatched
/// path with an empty body, while the handler answers an unknown id
/// with a reasoned JSON error. Asserting on the body rather than
/// the status is what separates "the route is missing" from "the
/// response is not here".
#[tokio::test]
async fn an_unknown_response_id_gets_the_handler_not_a_bare_404() {
    let app = test_app();
    let (status, body) = get_json(&app, "/v1/responses/resp_nonexistent").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(
        !body.is_null(),
        "empty body means axum never matched the route, so the id was read as a literal segment"
    );
}

/// An empty task list is a list, not a missing key -- the UI renders
/// "no jobs" from it rather than from an error.
#[tokio::test]
async fn the_task_list_starts_empty_rather_than_absent() {
    let app = test_app();
    let (status, body) = get_json(&app, frink_api::routes::ADMIN_TASKS).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["tasks"].as_array().unwrap().len(), 0);
}

/// The slots route exists, is reachable, and refuses by naming the
/// flag that would turn it on -- rather than 404ing, which is what
/// an unregistered route would do and is indistinguishable from
/// "this build has no slots".
///
/// The condition is reachable by default: `FRINK_SLOT_SAVE_PATH`
/// is unset unless an operator passes `--slot-save-path`, so this
/// is the answer every stock server gives.
#[tokio::test]
async fn the_slots_route_is_registered_and_refuses_by_naming_slot_save_path() {
    assert!(
        std::env::var("FRINK_SLOT_SAVE_PATH").is_err(),
        "this test asserts the unconfigured behaviour"
    );
    let app = test_app();
    let (status, body) = post_json_uri(
        &app,
        &format!("{}?action=save", frink_api::routes::slots_id(0)),
        serde_json::json!({"filename": "sys.fslot", "prompt": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--slot-save-path"),
        "{body}"
    );
}

/// The engine's live footprint, beside the budget it was sized
/// against. Two things are asserted rather than the number itself,
/// which is a property of the host: it is never a ZERO (an engine
/// using no memory is not a thing that happens, so a zero would be
/// a failed read presented as a fact), and it always says WHICH
/// quantity it is -- a caller comparing a PSS figure with an RSS
/// one is comparing two different things and will read the
/// difference as a leak.
#[tokio::test]
async fn stats_says_what_the_engine_is_using_and_which_quantity_that_is() {
    let app = test_app();
    let (status, body) = get_json(&app, frink_api::routes::V1_STATS).await;
    assert_eq!(status, StatusCode::OK);

    let memory = &body["memory"];
    if memory.is_null() {
        // No `/proc`: absent is the honest answer, and the point of
        // this branch is that it is absent rather than zero.
        return;
    }
    assert!(
        memory["bytes"].as_u64().is_some_and(|b| b > 0),
        "a read that produced a zero is a broken read, not an idle \
             engine: {memory}"
    );
    assert!(
        ["pss", "rss"].contains(&memory["kind"].as_str().unwrap_or("")),
        "the quantity must travel with the number: {memory}"
    );
}

/// A pool this deployment does not have is reported `null`, never
/// as a zero row. "No window pool" and "a window pool with nothing
/// in it" are different facts, and an operator shown the second for
/// the first sizes against a pool that does not exist. The test
/// state runs with no shared KV pool, so all three are absent here.
#[tokio::test]
async fn stats_reports_a_pool_it_does_not_have_as_absent_and_not_as_zero() {
    let app = test_app();
    let (status, body) = get_json(&app, frink_api::routes::V1_STATS).await;
    assert_eq!(status, StatusCode::OK);
    for pool in ["kv_pages", "window_slots", "state_slots"] {
        assert!(
            body["pools"][pool].is_null(),
            "{pool} must be null rather than a zero row: {}",
            body["pools"]
        );
    }
}

/// A streamed `/v1/messages` can be cancelled only if the client
/// can learn the id, and the Anthropic protocol has no field for
/// it -- the `message_start` `msg_...` is a different identifier
/// the cancel registry has never seen. So the header carries it,
/// on the success path and on the error path alike, because a
/// client that logs one id per call should not lose it exactly
/// when something went wrong.
#[tokio::test]
async fn a_messages_response_states_the_id_that_v1_cancel_takes() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let app = test_app();
    let send = |body: serde_json::Value| {
        let app = app.clone();
        async move {
            app.oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri(frink_api::routes::V1_MESSAGES)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap()
        }
    };

    let ok = send(serde_json::json!({
        "model": "test",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .await;
    assert_eq!(ok.status(), StatusCode::OK);
    let id = ok
        .headers()
        .get("request-id")
        .expect("a served message names its id")
        .to_str()
        .unwrap()
        .to_string();
    assert!(!id.is_empty());

    // A rejected body still gets one, and a different one: two calls
    // must never collide in the ring.
    let bad = send(serde_json::json!({"model": "test"})).await;
    assert!(bad.status().is_client_error());
    let other = bad.headers().get("request-id").expect("errors too");
    assert_ne!(other.to_str().unwrap(), id);
    let _ = bad.into_body().collect().await.unwrap();
}

/// The gate is the point of the rebuild endpoint: a request that
/// arrives while the KV pool is being re-split must be refused,
/// because admitting it would let a decode allocate out of a pool
/// whose block count is about to change under it. `503` and not
/// `500` -- the caller should retry in a moment, and the body says
/// which of the four closed states it hit so a client can tell
/// "not yet" from "not ever".
#[tokio::test]
async fn a_request_that_arrives_mid_rebuild_is_refused_and_admitted_again_after() {
    let state = Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let body = serde_json::json!({
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
    });

    state
        .maintenance
        .lock()
        .unwrap()
        .begin_rebuild()
        .expect("a fresh server is serving, so the rebuild starts");
    let (status, refused) = post_json_uri(&app, "/v1/chat/completions", body.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(refused["error"]["type"], "cache_rebuilding");

    state.maintenance.lock().unwrap().finish_rebuild();
    let (status, _) = post_json_uri(&app, "/v1/chat/completions", body).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the gate reopens; a rebuild is not a latch"
    );
}

/// Cancelling an id that is not generating must not answer `200`.
/// A UI told "ok" for an already-finished request would report that
/// it stopped work it did not stop, and the two outcomes are the
/// only thing this endpoint exists to distinguish.
#[tokio::test]
async fn cancelling_an_id_that_is_not_generating_is_a_404_that_says_so() {
    let app = test_app();
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_CANCEL,
        serde_json::json!({ "request_id": "chatcmpl-never-issued" }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["cancelled"], serde_json::json!(false));
    assert_eq!(body["request_id"], "chatcmpl-never-issued");
    assert!(
        body["detail"].as_str().is_some_and(|d| !d.is_empty()),
        "the verdict must carry a human reason: {body}"
    );
}

/// The endpoint reaches the registry the streaming path registers
/// into -- not a second, parallel one. Registered by hand here
/// because a `oneshot` router cannot hold a stream open.
#[tokio::test]
async fn cancelling_a_live_generation_signals_its_token_and_answers_200() {
    let state = Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let (token, _guard) = state.cancels.register("chatcmpl-live");

    let (status, before) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(before["generating_now"], serde_json::json!(1));

    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_CANCEL,
        serde_json::json!({ "request_id": "chatcmpl-live" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["cancelled"], serde_json::json!(true));
    assert!(
        token.is_cancelled(),
        "the endpoint answered ok without setting the flag the decode loop reads"
    );
}

/// llama.cpp's control route: what is wrong with the request is a 400, and
/// a completion it cannot act on is a 200 that says why.
#[tokio::test]
async fn a_thought_is_ended_through_the_control_route() {
    let state = Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let (token, _guard) = state.cancels.register("chatcmpl-live");
    let ask = |id: &str, action: &str| {
        let body = serde_json::json!({ "id": id, "action": action });
        let app = app.clone();
        async move { post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS_CONTROL, body).await }
    };
    for (id, action, param) in [
        ("", "reasoning_end", "id"),
        ("chatcmpl-live", "stop", "action"),
    ] {
        let (status, body) = ask(id, action).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], param, "{body}");
    }
    for (id, why) in [
        ("chatcmpl-gone", "no active completion for this id"),
        (
            "chatcmpl-live",
            "reasoning control not enabled for this completion",
        ),
    ] {
        let (status, body) = ask(id, "reasoning_end").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            serde_json::json!({ "success": false, "message": why })
        );
    }
    token.allow_thought_control();
    let (status, body) = ask("chatcmpl-live", "reasoning_end").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, serde_json::json!({ "success": true }));
    assert!(token.take_end_thought());
}

#[tokio::test]
async fn tokenize_detokenize_roundtrip_and_embeddings_mean() {
    let app = test_app();
    let (status, tok) =
        post_json_uri(&app, "/v1/tokenize", serde_json::json!({ "prompt": "Hi" })).await;
    assert_eq!(status, StatusCode::OK);
    let tokens = tok["tokens"].as_array().unwrap();
    assert_eq!(tok["count"], tokens.len());
    assert!(!tokens.is_empty());

    let (status, detok) = post_json_uri(
        &app,
        "/v1/detokenize",
        serde_json::json!({ "tokens": tokens }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(detok["text"], "Hi");

    let (status, emb) = post_json_uri(
        &app,
        "/v1/embeddings",
        serde_json::json!({
            "input": "Hi",
            "embedding_type": "mean"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let vec = emb["data"][0]["embedding"].as_array().unwrap();
    assert!(!vec.is_empty());
    assert!(vec.iter().all(|v| v.as_f64().is_some()));
}

/// The decoder path's accepted `embedding_type` set must not have
/// widened when the encoder path arrived: `cls` is row 0 of a
/// decoder's hidden states, which is its BOS position and means
/// nothing, so it stays refused here and the refusal names what is
/// accepted.
#[tokio::test]
async fn the_decoder_path_still_refuses_a_pooling_it_cannot_mean() {
    let app = test_app();
    let (status, body) = post_json_uri(
        &app,
        "/v1/embeddings",
        serde_json::json!({ "input": "Hi", "embedding_type": "cls" }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let msg = body["error"]["message"].as_str().unwrap();
    assert!(msg.contains("mean") && msg.contains("last"), "{msg}");
}

/// A real BGE checkpoint served through the route: CLS by default
/// because the file says `pooling_type = 2`, 384 dims, unit norm,
/// and `usage.prompt_tokens` counting the `[CLS]`/`[SEP]` the model
/// actually saw.
#[tokio::test]
#[ignore = "needs models/bge-small-en-v1.5-q8_0.gguf"]
async fn a_real_embedding_model_serves_v1_embeddings() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/bge-small-en-v1.5-q8_0.gguf");
    if !path.exists() {
        eprintln!("SKIP: {} not present", path.display());
        return;
    }
    let encoder = frink_models::EmbeddingModel::from_gguf_path(&path).expect("load bge");
    let mut state = test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    );
    state.embedding = Some(Arc::new(encoder));
    let app = test_app_with_state(Arc::new(state));

    let (status, body) = post_json_uri(
        &app,
        "/v1/embeddings",
        serde_json::json!({ "input": ["Hello world", "a second input"] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], "bge-small-en-v1.5");
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    for (i, row) in data.iter().enumerate() {
        assert_eq!(row["index"], i);
        let v: Vec<f64> = row["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(v.len(), 384, "the encoder\'s width, not the decoder\'s");
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "not L2-normalized: {norm}");
    }
    // "Hello world" is [CLS] hello world [SEP] = 4, and the second
    // input adds its own two specials.
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap() >= 4 + 2);

    // The default came from the file. Asking for MEAN must give a
    // different vector, which is what proves CLS was not a
    // coincidence of this input.
    let (status, mean) = post_json_uri(
        &app,
        "/v1/embeddings",
        serde_json::json!({ "input": "Hello world", "embedding_type": "mean" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_ne!(mean["data"][0]["embedding"], data[0]["embedding"]);
}

/// The same BGE checkpoint as `FRINK_MODEL_PATH` -- the *loaded*
/// model, not a side-car.
///
/// Four claims, and the third is the one this whole seam exists
/// for: the loader routes an encoder-only GGUF away from every
/// decoder path, `/v1/embeddings` serves it, `/v1/chat/completions`
/// refuses it NAMING IT AS AN EMBEDDING MODEL (before this, the
/// same file died in `tokenizer_from_gguf` with a message about
/// WordPiece being unreadable -- true, and the wrong thing to send
/// a user after), and `/v1/models` says which endpoint it is for so
/// a client need not send a request to find out.
#[tokio::test]
#[ignore = "needs models/bge-small-en-v1.5-q8_0.gguf"]
async fn an_encoder_can_be_the_loaded_model() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/bge-small-en-v1.5-q8_0.gguf");
    if !path.exists() {
        eprintln!("SKIP: {} not present", path.display());
        return;
    }

    // Through the real `FRINK_MODEL_PATH` loader, not by
    // constructing an `EmbeddingModel` directly: the routing
    // decision is half of what is under test.
    let loaded = model::load_from_path(path.to_str().unwrap())
        .expect("load bge as the model")
        .model;
    assert!(
        matches!(loaded, model::LoadedModel::Encoder(_)),
        "an encoder-only GGUF reached a decoder loader"
    );
    let (loaded, batcher, ceiling) = activate_loaded_model(loaded, true, None, None, None, None);
    assert!(
        matches!(loaded, Loaded::Encoder(_)),
        "the encoder did not stay an encoder through activation"
    );
    assert!(
        batcher.is_none() && ceiling.is_none(),
        "an encoder was given a decode batcher or a KV ceiling it has no use for"
    );

    let state = test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    );
    state.swap_active(Some(Arc::new(ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: None,
        loaded,
        batcher,
        ceiling,
        checkpoint_path: None,
        sampling: Default::default(),
    })));
    let app = test_app_with_state(Arc::new(state));

    // 1. It embeds.
    let (status, body) = post_json_uri(
        &app,
        "/v1/embeddings",
        serde_json::json!({ "input": "Hello world" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["model"], "bge-small-en-v1.5");
    let v = body["data"][0]["embedding"].as_array().unwrap();
    assert_eq!(v.len(), 384, "the encoder's width, not the decoder's");

    // 2. It refuses to chat, by name.
    let (status, body) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "bge-small-en-v1.5",
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    let msg = body["error"]["message"].as_str().unwrap();
    for fact in [
        "bge-small-en-v1.5",
        "bert",
        "embedding model",
        "/v1/embeddings",
    ] {
        assert!(msg.contains(fact), "the refusal does not say {fact}: {msg}");
    }

    // 3. `/v1/models` lists it as what it is.
    let (status, models) = get_json(&app, frink_api::routes::V1_MODELS).await;
    assert_eq!(status, StatusCode::OK);
    let entry = &models["data"][0];
    assert_eq!(entry["id"], "bge-small-en-v1.5");
    assert_eq!(entry["frink_model_kind"], "embedding");
    assert_eq!(entry["frink_tokenizer"], "gguf-wordpiece");
    assert_eq!(entry["frink_n_embd"], 384);
    assert_eq!(entry["frink_pooling"], "CLS");
    assert_eq!(
        entry["frink_endpoints"],
        serde_json::json!(["/v1/embeddings"])
    );
    // A reasoning-gear field here would be an invented answer about
    // a template the checkpoint does not have.
    assert!(entry.get("supported_reasoning_efforts").is_none());

    // 4. `/health` is ready, and says which endpoint is ready.
    let (status, health) = get_json(&app, frink_api::routes::HEALTH).await;
    assert_eq!(status, StatusCode::OK, "an encoder is a loaded model");
    assert_eq!(health["model"]["id"], "bge-small-en-v1.5");
    assert_eq!(health["model"]["synthetic_weights"], false);
    let weights = health["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == frink_api::health::capability::REAL_WEIGHTS)
        .expect("a real-weights capability row");
    let detail = weights["detail"].as_str().unwrap_or_default();
    assert!(detail.contains("ENCODER"), "{detail}");
    // 5. It tokenizes, and round-trips. An embedding model's whole
    // contract is the vector it returns for a string, so when that
    // vector surprises you the first question is what tokens it
    // actually saw. These routes used to go through
    // `generative()?` and answer 501 "not a generative model",
    // which left no way to ask without loading the checkpoint in a
    // second tool (issue #28).
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_TOKENIZE,
        serde_json::json!({ "content": "hello world" }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "an encoder has a real tokenizer: {body}"
    );
    let tokens = body["tokens"].as_array().expect("tokens array").clone();
    assert!(!tokens.is_empty(), "WordPiece produced nothing: {body}");

    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_DETOKENIZE,
        serde_json::json!({ "tokens": tokens }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let round_tripped = body["content"].as_str().expect("content").to_string();
    assert!(
        round_tripped.contains("hello") && round_tripped.contains("world"),
        "the ids did not decode back through the encoder's own vocabulary: {round_tripped}"
    );

    // And the refusal that must NOT have been weakened: a decode is
    // still a decode, and this checkpoint still cannot do one.
    let (status, _) = post_json_uri(
        &app,
        "/v1/completions",
        serde_json::json!({ "model": "m", "prompt": "hi", "max_tokens": 1 }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::NOT_IMPLEMENTED,
        "tokenizing an encoder must not have opened a path to generating with one"
    );
}

/// The /metrics endpoint must expose the bounded expert cache's
/// counters when the model streams routed experts, and the
/// counters must reflect real decode activity (a forward pass
/// through store-backed MoE layers produces misses/hits).
#[tokio::test]
async fn metrics_exposes_expert_store_counters_when_streaming_is_active() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let fixture = concat!(
        "../frink-models/tests/fixtures/",
        "frink_real_moe_test.gguf"
    );
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
    let decoder = Decoder::from_gguf_with_expert_cache(
        &fixture,
        frink_models::config::test_moe_fixture(),
        Some(1024 * 1024),
    )
    .expect("MoE fixture must load store-backed");

    // Drive one real forward pass so the store sees decode
    // activity (the fixture's tiny vocab can't survive the HTTP
    // path's template text, so decode directly).
    let mut caches: Vec<frink_core::cache::KvCache> = decoder.config.new_kv_caches();
    decoder.forward_token(1, 0, &mut caches);

    let model = Model::Gguf(GgufModel {
        decoder: Arc::new(decoder),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: false,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    });
    let state = Arc::new(test_state(
        model,
        ResponseCache::new(16, Duration::from_secs(60)),
    ));
    let app = Router::new()
        .route("/metrics", axum::routing::get(metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state);

    let fetch_metrics = |app: Router| async move {
        let resp = app
            .oneshot(
                axum::http::Request::builder()
                    .method("GET")
                    .uri("/metrics")
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    };

    let after = fetch_metrics(app.clone()).await;
    assert!(
        after.contains("frink_expert_cache_misses_total"),
        "streaming model must expose expert-cache metrics: {after}"
    );
    for outcome in ["used", "wasted", "cancelled"] {
        let line = format!("frink_expert_reads_predicted_total{{outcome=\"{outcome}\"}} 0");
        assert!(after.contains(&line), "gate-ahead is off: {after}");
    }
    let misses: u64 = after
        .lines()
        .find(|l| l.starts_with("frink_expert_cache_misses_total"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
        .expect("misses metric line must parse");
    assert!(
        misses > 0,
        "decode must have read experts through the store: {after}"
    );
    // The request families are on every deployment, not only one
    // that streams experts or batches.
    for family in [
        "frink_prompt_tokens_cached_total",
        "frink_time_to_first_token_seconds_bucket",
        "frink_time_per_output_token_seconds_count",
        "frink_request_duration_seconds_sum",
    ] {
        assert!(
            after.contains(family),
            "/metrics must expose {family}: {after}"
        );
    }
}
