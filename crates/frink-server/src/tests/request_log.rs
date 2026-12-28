//! What a finished or refused request leaves in the stats ring, and the
//! logprobs, sleep and salt rules beside it.

use super::*;

/// The API-monitor contract: a finished request lands in the ring
/// buffer keyed by the id the response carried, with the two
/// durations reported separately.
#[tokio::test]
async fn a_finished_request_lands_in_the_stats_ring_with_both_durations() {
    let app = test_app();

    let (status, completion) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let request_id = completion["request_id"].as_str().unwrap().to_string();

    let (status, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    assert_eq!(status, StatusCode::OK);
    let recent = stats["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 1);
    let row = &recent[0];
    assert_eq!(row["request_id"], request_id);
    assert_eq!(row["route"], frink_api::routes::V1_CHAT_COMPLETIONS);
    assert_eq!(row["status"], 200);
    assert_eq!(row["stream"], false);
    // Separate fields, and the decode phase is a real measurement
    // rather than a copy of the total.
    assert!(row["duration_ms"].is_number());
    assert!(row["decode_ms"].is_number());
    assert!(stats["tokens_generated_total"].as_u64().unwrap() > 0);
    assert_eq!(
        stats["tokens_prompt_total"].as_u64().unwrap(),
        row["prompt_tokens"].as_u64().unwrap()
    );
}

/// A rejected request is still a request the monitor should show;
/// otherwise the screen quietly omits exactly the traffic someone
/// is debugging.
#[tokio::test]
async fn a_rejected_request_is_recorded_too() {
    let state = Arc::new(test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    state.swap_active(None);

    let (status, _) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({"model": "x", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

    let (_, stats) = get_json(&app, frink_api::routes::ADMIN_STATS).await;
    let recent = stats["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0]["status"], 503);
    assert_eq!(recent[0]["completion_tokens"], 0);
    assert!(recent[0]["decode_ms"].is_null());
    assert_eq!(stats["errors_total"], 1);
}

/// The three small endpoints used to be served and never recorded,
/// which made the monitor wrong rather than incomplete: an editor
/// hammering `/v1/embeddings` showed up as an idle server.
#[tokio::test]
async fn tokenize_detokenize_and_embeddings_all_land_in_the_ring() {
    let app = test_app();

    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::V1_TOKENIZE,
        serde_json::json!({"prompt": "hello"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::V1_DETOKENIZE,
        serde_json::json!({"tokens": [104, 105]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::V1_EMBEDDINGS,
        serde_json::json!({"input": "hello"}),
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
    for expected in [
        frink_api::routes::V1_TOKENIZE,
        frink_api::routes::V1_DETOKENIZE,
        frink_api::routes::V1_EMBEDDINGS,
    ] {
        assert!(
            routes.contains(&expected),
            "{expected} is missing: {routes:?}"
        );
    }

    let row = |route: &str| {
        stats["recent"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["route"] == route)
            .cloned()
            .unwrap()
    };
    // Embeddings run a forward pass, so their prompt tokens are
    // real prompt tokens. There is no decode loop, so `decode_ms`
    // stays null instead of borrowing the total.
    let embed = row(frink_api::routes::V1_EMBEDDINGS);
    assert!(embed["prompt_tokens"].as_u64().unwrap() > 0);
    assert!(embed["decode_ms"].is_null());
    assert_eq!(embed["completion_tokens"], 0);
    // Tokenizing runs the tokenizer and not the model, so it
    // contributes nothing to the token counters those counters
    // claim to measure.
    assert_eq!(row(frink_api::routes::V1_TOKENIZE)["prompt_tokens"], 0);
    assert_eq!(
        stats["tokens_prompt_total"].as_u64().unwrap(),
        embed["prompt_tokens"].as_u64().unwrap(),
        "only the forward pass counted"
    );
}

/// llama.cpp's native endpoint is a different WIRE, not a shorter
/// path to the OpenAI one. If this ever starts answering `choices`,
/// every llama.cpp client reading `content` breaks silently.
/// Chat logprobs: the CHAT shape (`content[]` with `token`,
/// `logprob`, `bytes` and a nested `top_logprobs`), not the
/// completions wire's parallel arrays, and a request that asks for
/// them must MISS the response cache -- which stores text and
/// finish reasons, never distributions.
#[tokio::test]
async fn chat_logprobs_are_rendered_and_are_never_served_from_cache() {
    let app = test_app();
    let body = |logprobs: Option<(bool, Option<u32>)>| {
        let mut b = serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4
        });
        if let Some((on, top)) = logprobs {
            b["logprobs"] = serde_json::json!(on);
            if let Some(n) = top {
                b["top_logprobs"] = serde_json::json!(n);
            }
        }
        b
    };

    // Without: absent, not an empty object.
    let (status, plain) =
        post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS, body(None)).await;
    assert_eq!(status, StatusCode::OK, "{plain}");
    assert!(plain["choices"][0]["logprobs"].is_null(), "{plain}");

    // With: the chat object, and never a cache hit -- twice in a
    // row, because the second is exactly when a cacheable request
    // would replay.
    for attempt in 0..2 {
        let (status, with) = post_json_uri(
            &app,
            frink_api::routes::V1_CHAT_COMPLETIONS,
            body(Some((true, Some(2)))),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{with}");
        assert_ne!(
            with["frink_cache"], "hit",
            "attempt {attempt} replayed a cached answer for a logprobs request: {with}"
        );
        let lp = &with["choices"][0]["logprobs"];
        assert!(lp.is_object(), "attempt {attempt}: {with}");
        let content = lp["content"].as_array().expect("content");
        // It is the CHAT shape, so there are no parallel arrays.
        assert!(lp["tokens"].is_null(), "completions shape leaked: {lp}");
        for entry in content {
            assert!(entry["token"].is_string(), "{entry}");
            assert!(entry["bytes"].is_array(), "{entry}");
            let v = entry["logprob"].as_f64().expect("a real number");
            assert!(v <= 0.0 && v.is_finite(), "{entry}");
            let top = entry["top_logprobs"].as_array().expect("top_logprobs");
            assert!(top.len() <= 2, "asked for 2, got {}", top.len());
        }
    }
}

/// `top_logprobs` without `logprobs: true` is not a valid request
/// upstream, and is refused here rather than read as an implied
/// `true` -- guessing which of two fields the caller meant is how
/// a server answers a question nobody asked. A count above the cap
/// is a 400 on the VALUE, not a 501 on the field.
#[tokio::test]
async fn the_chat_logprobs_pair_is_validated() {
    let app = test_app();
    for (extra, why) in [
        (serde_json::json!({"top_logprobs": 3}), "without logprobs"),
        (
            serde_json::json!({"logprobs": true, "top_logprobs": 21}),
            "above the cap",
        ),
    ] {
        let mut body = serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        });
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, answer) =
            post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{why}: {answer}");
        assert!(
            answer["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("top_logprobs")),
            "{why}: {answer}"
        );
    }
}

/// **Sleep refuses a model it could not bring back.**
///
/// A checkpoint with no path on record -- the synthetic fixture,
/// and any model loaded from something this server cannot replay
/// -- would be a one-way door dressed as a round trip. Refusing is
/// the honest answer, and the test server is exactly that case,
/// which is why the state machine below is driven over a state
/// carrying a path instead.
#[tokio::test]
async fn sleep_refuses_a_model_it_could_not_bring_back() {
    let app = test_app();
    let (status, answer) =
        post_json_uri(&app, frink_api::routes::SLEEP, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{answer}");
    assert_eq!(answer["error"]["type"], "not_reloadable", "{answer}");
    // And it stays awake: a refused sleep must not leave the server
    // in a state where nothing is loaded.
    let (_, still) = get_json_uri(&app, frink_api::routes::IS_SLEEPING).await;
    assert_eq!(still["is_sleeping"], false, "{still}");
    let (status, _) = post_json_uri(
        &app,
        frink_api::routes::V1_CHAT_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "a refused sleep unloaded the model");
}

/// **Sleep is an unload that REMEMBERS**, and that is the whole
/// difference from `/admin/models/unload`: a slept server can wake
/// itself, where an unloaded one needs a client that knows the id.
///
/// The state a caller can observe is pinned end to end: asleep is
/// reported by `GET /is_sleeping`, a generation refused while
/// asleep says so with its own error `type` rather than
/// `model_not_loaded`, and sleeping twice is not an error.
#[tokio::test]
async fn sleep_remembers_what_unload_forgets() {
    // A path on record is what makes a model sleepable; the plain
    // fixture has none and `sleep` refuses that case above.
    let state = Arc::new(test_state_at(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
        Some(std::path::PathBuf::from("/nonexistent/fixture.gguf")),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let ask = || {
        let app = app.clone();
        async move {
            post_json_uri(
                &app,
                frink_api::routes::V1_CHAT_COMPLETIONS,
                serde_json::json!({
                    "model": "x",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2
                }),
            )
            .await
        }
    };

    let (status, _) = ask().await;
    assert_eq!(status, StatusCode::OK, "the fixture server serves");
    let (_, awake) = get_json_uri(&app, frink_api::routes::IS_SLEEPING).await;
    assert_eq!(awake["is_sleeping"], false, "{awake}");

    let (status, slept) =
        post_json_uri(&app, frink_api::routes::SLEEP, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::OK, "{slept}");
    assert_eq!(slept["is_sleeping"], true, "{slept}");
    let (_, now) = get_json_uri(&app, frink_api::routes::IS_SLEEPING).await;
    assert_eq!(now["is_sleeping"], true, "{now}");

    // A generation while asleep names the state, so a client can
    // tell "wake me" from "load something".
    let (status, refused) = ask().await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{refused}");
    assert_eq!(
        refused["error"]["type"], "server_sleeping",
        "an asleep server reported itself as empty: {refused}"
    );

    // Sleeping twice is not an error and must not lose the record.
    let (status, again) =
        post_json_uri(&app, frink_api::routes::SLEEP, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::OK, "{again}");
    assert_eq!(again["is_sleeping"], true, "{again}");
}

/// Waking a server that is not asleep is a conflict rather than a
/// silent no-op: a scheduler that lost track of the state should
/// find out, not be told everything is fine.
#[tokio::test]
async fn waking_a_server_that_is_awake_is_refused() {
    let app = test_app();
    let (status, answer) =
        post_json_uri(&app, frink_api::routes::WAKE_UP, serde_json::json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{answer}");
    assert_eq!(answer["error"]["type"], "not_sleeping", "{answer}");
}

/// **`cache_salt` isolates one caller's cached prefixes from
/// another's**, end to end: two requests with the same prompt and
/// different salts must not be served each other's answer.
///
/// The response cache is the visible half -- a hit is reported in
/// `frink_cache`, so a leak is observable from the wire.
#[tokio::test]
async fn a_salt_keeps_one_callers_cached_answer_from_another() {
    let app = test_app();
    let body = |salt: Option<&str>| {
        let mut b = serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "the same prompt"}],
            "max_tokens": 4,
            "seed": 1
        });
        if let Some(s) = salt {
            b["cache_salt"] = serde_json::json!(s);
        }
        b
    };
    let post = |b: serde_json::Value| {
        let app = app.clone();
        async move { post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS, b).await }
    };

    // Caller A warms the cache, then hits it.
    let (status, _) = post(body(Some("tenant-a"))).await;
    assert_eq!(status, StatusCode::OK);
    let (_, again) = post(body(Some("tenant-a"))).await;
    assert_eq!(
        again["frink_cache"], "hit",
        "the owner did not get its own entry back: {again}"
    );

    // Caller B, same prompt, must NOT.
    let (_, other) = post(body(Some("tenant-b"))).await;
    assert_ne!(
        other["frink_cache"], "hit",
        "a different caller was served tenant-a's answer: {other}"
    );

    // And the shared namespace is its own too.
    let (_, shared) = post(body(None)).await;
    assert_ne!(
        shared["frink_cache"], "hit",
        "an unsalted request was served a salted answer: {shared}"
    );
}

/// `n` on the chat route: several choices from one prefill, each
/// parsed for tool calls and reasoning in its own right.
#[tokio::test]
async fn chat_serves_several_choices_from_one_prefill() {
    let app = test_app();
    let body = |n: u32, stream: bool| {
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 4,
            "temperature": 1.0,
            "n": n,
            "stream": stream
        })
    };

    let (status, one) =
        post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS, body(1, false)).await;
    assert_eq!(status, StatusCode::OK, "{one}");

    let (status, three) =
        post_json_uri(&app, frink_api::routes::V1_CHAT_COMPLETIONS, body(3, false)).await;
    assert_eq!(status, StatusCode::OK, "{three}");
    let choices = three["choices"].as_array().expect("an array");
    assert_eq!(choices.len(), 3, "{three}");
    for (i, c) in choices.iter().enumerate() {
        assert_eq!(c["index"], i);
        assert!(c["message"]["role"].is_string(), "{c}");
        assert!(c["finish_reason"].is_string(), "{c}");
    }
    // One prompt, billed once: the prefill was shared.
    assert_eq!(
        three["usage"]["prompt_tokens"], one["usage"]["prompt_tokens"],
        "n = 3 billed the prompt more than once"
    );
}

/// **A streamed `n` INTERLEAVES its choices.**
///
/// The property the route refused for, and the only one that says
/// the schedule is right: a client reading `choices[].index` is
/// handed the choices together. Emitting choice 0 to its end and
/// then choice 1 would satisfy "three indices appear" and satisfy
/// nothing else, so what is asserted is that the FIRST chunk of
/// choice 2 arrives before the LAST chunk of choice 0.
///
/// Also pinned: exactly one terminal chunk per choice, and exactly
/// one usage block for the request.
#[tokio::test]
async fn a_streamed_n_interleaves_its_choices() {
    let app = streaming_test_app();
    let raw = post_sse_raw(
        &app,
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 6,
            "temperature": 1.0,
            "n": 3,
            "stream": true
        }),
    )
    .await;

    // The index carried by each chunk, in wire order.
    let mut order: Vec<usize> = Vec::new();
    let mut finished: Vec<usize> = Vec::new();
    let mut usage_blocks = 0usize;
    for line in raw.lines() {
        let Some(rest) = line.strip_prefix("data: ") else {
            continue;
        };
        if rest.trim() == "[DONE]" {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(rest).expect(rest);
        if v.get("usage").is_some_and(|u| !u.is_null()) {
            usage_blocks += 1;
        }
        let Some(choice) = v["choices"].as_array().and_then(|c| c.first()) else {
            continue;
        };
        let index = choice["index"].as_u64().expect("an index") as usize;
        if choice["finish_reason"].is_string() {
            finished.push(index);
            continue;
        }
        order.push(index);
    }

    assert_eq!(
        finished,
        vec![0, 1, 2],
        "one terminal chunk per choice, in index order: {raw}"
    );
    assert_eq!(usage_blocks, 1, "the usage block is the request's: {raw}");
    assert!(
        order.contains(&0) && order.contains(&2),
        "not every choice streamed: {order:?}"
    );
    let last_of_zero = order
        .iter()
        .rposition(|i| *i == 0)
        .expect("choice 0 streamed");
    let first_of_two = order
        .iter()
        .position(|i| *i == 2)
        .expect("choice 2 streamed");
    assert!(
        first_of_two < last_of_zero,
        "the choices arrived one after another rather than interleaved: {order:?}"
    );
}

/// **`/v1/score` refuses a generative model by NAME**, and on both
/// spellings.
///
/// The mirror of the refusal an encoder gets on a generation
/// route: same status, same rule that it names the checkpoint
/// rather than blaming a tensor. Checked on both mounts because
/// two spellings on one handler is exactly the shape that drifts.
#[tokio::test]
async fn score_refuses_a_generative_model_on_both_spellings() {
    let app = test_app();
    for uri in [frink_api::routes::V1_SCORE, frink_api::routes::SCORE] {
        let (status, body) = post_json_uri(
            &app,
            uri,
            serde_json::json!({"text_1": "a", "text_2": ["b", "c"]}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{uri}: {body}");
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains("encoder"),
            "{uri}: the refusal must say what it needs: {message}"
        );
    }
}

/// Two lists of different lengths are a 400 at the HTTP layer, not
/// just in the unit test: the check runs BEFORE the encoder is
/// required, so a caller gets the real reason rather than "not an
/// encoder".
#[tokio::test]
async fn score_refuses_mismatched_lists_before_it_needs_a_model() {
    let app = test_app();
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_SCORE,
        serde_json::json!({"text_1": ["a", "b", "c"], "text_2": ["x", "y"]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains('3') && message.contains('2'),
        "the refusal must name both counts: {message}"
    );
}
