//! Loading, swapping, sleeping and what `/v1/models` says.

use super::*;

/// ADR 0005: `--cont-batching` beside a store that keeps the private
/// loop, or on a dedicated engine, used to be accepted and only
/// warned about. It is refused at startup, naming the conflict.
#[test]
fn continuous_batching_asked_for_and_unservable_is_refused() {
    // (asked, gguf, kv_pool, prefix_cache, paged_kv) -> refused?
    for (args, refused) in [
        ((false, true, true, true, false), false),
        ((true, true, false, false, false), false),
        ((true, true, true, false, true), false),
        ((true, true, false, true, true), false),
        ((true, true, true, false, false), true),
        ((true, true, false, true, false), true),
        ((true, false, false, false, false), true),
    ] {
        let (asked, gguf, pool, prefix, paged) = args;
        let got = continuous_batching_refusal(asked, gguf, pool, prefix, paged);
        assert_eq!(got.is_some(), refused, "{args:?}: {got:?}");
        if let Some(msg) = got {
            assert!(msg.contains("--cont-batching"), "{msg}");
        }
    }
}

#[test]
fn the_ready_line_round_trips_through_a_parent_reading_stdout() {
    let addr: SocketAddr = "127.0.0.1:51999".parse().unwrap();
    let ready = frink_api::ServerReady::new(addr, "http", "0.5.0", std::process::id());
    let parsed = frink_api::ServerReady::from_line(&ready.to_line()).unwrap();
    assert_eq!(parsed.port, 51999);
    assert_eq!(parsed.base_url(), "http://127.0.0.1:51999");
    // A parent reads stdout line by line; tracing shares the stream.
    assert!(frink_api::ServerReady::from_line("INFO frink-server listening").is_none());
}

/// `docs/API.md`: `reasoning_tokens` is present whenever the
/// reasoning split ran. It was set on the private loop only, so a
/// `--cont-batching` server answered a thinking model with the field
/// absent (#681). The prompt opens the block, so every generated
/// byte that does not close it is thinking, and the batched path has
/// to price it exactly as the private one does.
#[test]
fn the_batched_path_prices_thinking_like_the_private_loop() {
    let model = test_byte_model(None, false);
    let Model::Gguf(m) = &model else {
        unreachable!()
    };
    let tok = Arc::clone(&m.tokenizer);
    let batcher = serving::batch::ContinuousBatcher::spawn_with_config(
        Arc::clone(&m.decoder),
        Arc::new(move |ids: &[usize]| tok.decode_bytes(ids)),
        serving::batch::BatcherConfig::default(),
    );
    let mut params = greedy_params(6);
    params.reasoning = Some(policy::parser::ReasoningFormat::Think);
    let prompt = "q<think>";
    let run = |batcher| {
        run_generation(
            &model, prompt, &params, None, None, None, batcher, None, None, None,
        )
        .unwrap()
        .usage
    };
    let private = run(None);
    let batched = run(Some(&batcher));
    let reasoning = |u: &generate::Usage| {
        u.completion_tokens_details
            .as_ref()
            .map(|d| d.reasoning_tokens)
    };
    assert!(reasoning(&private).is_some(), "{private:?}");
    assert_eq!(batched.completion_tokens, private.completion_tokens);
    assert_eq!(reasoning(&batched), reasoning(&private), "{batched:?}");
}

/// Once a `200` and `text/event-stream` are on the wire, a
/// rejection can only ride *in* the stream, where several agents
/// render it as an empty response. So the prompt is rendered before
/// the stream is committed, and a template that rejects this
/// particular conversation is an ordinary 400 with a body.
///
/// Fails if `prompt_from_messages` moves back inside the spawned
/// generation task.
#[tokio::test]
async fn a_template_that_rejects_the_conversation_is_a_400_on_the_streaming_path() {
    // Raises on a second user turn, the way a real strict template
    // rejects an ordering it was never trained on.
    let strict = "{% if messages | length > 1 %}\
             {{ raise_exception('this template takes one turn') }}\
             {% endif %}{{ messages[0].content }}";
    let state = Arc::new(test_state(
        model_with_template("strict", strict),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);

    let (status, body) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "strict",
            "stream": true,
            "messages": [
                {"role": "user", "content": "one"},
                {"role": "user", "content": "two"},
            ],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], serde_json::json!("messages"));
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("one turn"),
        "the template's own message must reach the caller: {body}"
    );

    // And the same template serves a conversation it accepts.
    let (status, _) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "strict",
            "stream": true,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "one"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

/// A client should not have to guess which gears a checkpoint has.
#[tokio::test]
async fn models_advertises_the_gears_this_checkpoint_actually_has() {
    let reasoning = "{% if enable_thinking %}<think>{% endif %}\
             {% if reasoning_effort %}\
               {% if reasoning_effort not in ['low','medium','high'] %}\
                 {{ raise_exception('bad effort') }}\
               {% endif %}[{{ reasoning_effort }}]\
             {% endif %}{{ messages[0].content }}";
    let state = Arc::new(test_state(
        model_with_template("thinker", reasoning),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);
    let (status, models) = get_json(&app, frink_api::routes::V1_MODELS).await;
    assert_eq!(status, StatusCode::OK);
    let entry = &models["data"][0];
    assert_eq!(
        entry["supported_reasoning_efforts"],
        // `on`: thinking at the template's own effort, which no
        // level renders.
        serde_json::json!(["off", "on", "low", "medium", "high"])
    );
    assert_eq!(entry["default_reasoning_effort"], serde_json::json!("off"));
}

/// The other half of the acceptance criterion: neither field, not
/// an empty one. An empty list would say the question was asked and
/// the answer was "no gears"; absence says it is not that kind of
/// model.
#[tokio::test]
async fn a_checkpoint_with_no_thinking_controls_advertises_neither_field() {
    let app = test_app();
    let (_, models) = get_json(&app, frink_api::routes::V1_MODELS).await;
    let entry = &models["data"][0];
    assert!(entry.get("supported_reasoning_efforts").is_none());
    assert!(entry.get("default_reasoning_effort").is_none());
}

/// The load-order guarantee the whole swap design exists to make:
/// a request that has already taken its handle finishes against the
/// weights it started on, even though a different model has since
/// been published. Anything else would splice two checkpoints into
/// one completion.
#[test]
fn an_in_flight_request_keeps_the_model_it_started_on() {
    let state = test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    );

    // A request that has begun: it has cloned the handle and is
    // about to decode against it.
    let in_flight = state.active().expect("a model is loaded");
    assert_eq!(in_flight.name(), "model-a");

    active_model(&state, "model-b");

    // The swap is visible to anything that asks *now*...
    assert_eq!(state.active().unwrap().name(), "model-b");
    // ...and completely invisible to the request already running.
    assert_eq!(in_flight.name(), "model-a");
    let produced = run_generation(
        in_flight.generative().unwrap(),
        "hi",
        &greedy_params(3),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("the old model must still decode after being swapped out");
    assert!(matches!(
        produced.choices[0].finish,
        FinishReason::Length | FinishReason::Stop
    ));
}

/// The other half of the same guarantee: the old model is not freed
/// at swap time, it is freed when the last holder lets go. A design
/// that dropped it eagerly would free weights out from under a
/// decode loop.
#[test]
fn a_swapped_out_model_lives_until_its_last_holder_releases_it() {
    let state = test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    );
    let in_flight = state.active().expect("a model is loaded");
    let weights = Arc::clone(in_flight.generative().unwrap());
    assert!(Arc::strong_count(&weights) >= 2);

    let previous = state.swap_active(Some(Arc::new(ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: Some("model-b".to_string()),
        loaded: Loaded::Generative(Arc::new(named_test_model("model-b", 256))),
        batcher: None,
        ceiling: None,
        checkpoint_path: None,
        sampling: Default::default(),
    })));
    drop(previous);
    // The registry has let go; the in-flight request has not.
    assert!(Arc::strong_count(&weights) >= 2);
    drop(in_flight);
    assert_eq!(Arc::strong_count(&weights), 1);
}

/// A swapped-out model's prefixes can match nothing again, and each
/// is a whole copy of a KV.
///
/// Sabotage: leave the cache alone in `swap_active`; red.
#[test]
fn a_model_swap_empties_the_prefix_cache() {
    let mut state = test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    );
    let cache = Arc::new(Mutex::new(PrefixCache::new(2)));
    state.prefix_cache = Some(Arc::clone(&cache));
    cache.lock().unwrap().store(vec![1, 2], vec![], vec![0.5]);
    assert_eq!(cache.lock().unwrap().stats().entries, 1);
    state.swap_active(None);
    assert_eq!(cache.lock().unwrap().stats().entries, 0);
}

/// Unload is not "keep serving the last thing loaded". A request
/// that arrives afterwards must be told there is no model, not
/// quietly served by a checkpoint the operator dropped.
#[tokio::test]
async fn unloading_answers_503_instead_of_serving_the_dropped_model() {
    let state = Arc::new(test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));

    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::ADMIN_MODELS_UNLOAD,
        serde_json::json!({}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], true);
    assert!(body["active"].is_null());
    assert!(state.active().is_none());

    let (status, _) = get_json(&app, frink_api::routes::V1_MODELS).await;
    assert_eq!(status, StatusCode::OK);
    let (_, models) = get_json(&app, frink_api::routes::V1_MODELS).await;
    assert_eq!(models["data"].as_array().unwrap().len(), 0);

    let (status, body) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"]["type"], "model_not_loaded");
}

/// `/health` must keep answering with nothing loaded -- a supervisor
/// polls it to decide whether to kill the process, and "no model"
/// is not "no server".
#[tokio::test]
async fn health_reports_the_unloaded_state_rather_than_going_silent() {
    let state = Arc::new(test_state(
        named_test_model("model-a", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    state.swap_active(None);

    let (status, body) = get_json(&app, frink_api::routes::HEALTH).await;
    // Not `ready`: a supervisor reading 200 here would route traffic
    // that is guaranteed to 503 on arrival.
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "unavailable");
    assert_eq!(body["reason"], "model_not_loaded");
    assert!(body["model"].is_null());
    let real_weights = body["capabilities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "real_weights")
        .cloned()
        .expect("real_weights is always reported");
    assert_eq!(real_weights["available"], false);
    assert_eq!(real_weights["reason"], "model_not_loaded");
}
