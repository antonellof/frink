//! The response cache's key and the turns a session keeps.

use super::*;

/// A whole-response cache hit must be indistinguishable from
/// recomputing: same content, same (honest) finish_reason, same
/// usage counts -- only the `frink_cache` marker may differ.
#[tokio::test]
async fn a_cache_hit_reports_the_original_finish_reason_and_usage() {
    let app = test_app();
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}"}],
        "max_tokens": 3,
        "temperature": 0,
    });
    let first = post_json(&app, body.clone()).await;
    assert_eq!(first["frink_cache"], "miss");
    let second = post_json(&app, body).await;
    assert_eq!(second["frink_cache"], "hit");
    assert_eq!(
        first["choices"][0]["message"]["content"],
        second["choices"][0]["message"]["content"]
    );
    assert_eq!(
        first["choices"][0]["finish_reason"],
        second["choices"][0]["finish_reason"]
    );
    assert_eq!(first["usage"], second["usage"]);
    assert_eq!(second["usage"]["completion_tokens"], 3);
}

/// The whole of #35 through the real router: a request that adds a
/// GRAMMAR to a body already answered without one must be generated
/// afresh, under that grammar.
///
/// The cache used to be consulted before
/// `generation_params_for_template` had even compiled the grammar,
/// and the key held no trace of it, so the constrained request was
/// handed the previous caller's unconstrained prose with a 200. The
/// answer is asserted, not the key: a key that differs proves
/// nothing if the lookup uses something else.
#[tokio::test]
async fn a_grammar_request_is_not_answered_from_an_unconstrained_cache_entry() {
    let app = test_app();
    let plain = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}"}],
        "max_tokens": 3,
        "temperature": 0,
    });

    let first = post_json(&app, plain.clone()).await;
    assert_eq!(first["frink_cache"], "miss");
    let unconstrained = first["choices"][0]["message"]["content"]
        .as_str()
        .expect("content")
        .to_string();

    let mut constrained = plain.clone();
    constrained["grammar"] = serde_json::json!("root ::= \"yes\"");
    let second = post_json(&app, constrained).await;
    assert_eq!(
        second["frink_cache"], "miss",
        "a grammar is part of the key, so this body has never been answered"
    );
    // The synthetic demo model wraps its decode in a banner, so the
    // assertion is on the decoded text inside it: `yes` is the only
    // string this grammar admits, and it is there.
    let constrained_answer = second["choices"][0]["message"]["content"]
        .as_str()
        .expect("content")
        .to_string();
    assert!(
        constrained_answer.contains("-> \"yes\"]"),
        "the grammar must have been compiled AND applied, not skipped \
             by a cache hit: {constrained_answer}"
    );
    assert_ne!(
        constrained_answer, unconstrained,
        "the constrained request was served the unconstrained answer"
    );

    // And the entry the first request made is still the first
    // request's: the miss above is the grammar, not a key that
    // fails to repeat.
    let third = post_json(&app, plain).await;
    assert_eq!(third["frink_cache"], "hit");
    assert_eq!(third["choices"][0]["message"]["content"], unconstrained);
}

/// The third of #35's fields, and the one whose old failure was
/// LOUD: `validate_json_object_output` runs against whatever came
/// back, so a `json_object` request answered from a cached prose
/// entry got a hard 400 for a body that had never been generated
/// under the JSON mask at all.
///
/// The system message is what makes this reproducible, and it is the
/// repo's own bug shape underneath. `inject_json_object_system_hint`
/// usually leaves a fingerprint in the PROMPT, which happened to
/// split the two keys apart -- a correctness property nothing stated
/// or enforced, resting on a string edit made for a different
/// reason. Its `!s.contains("JSON")` arm is the hole: a caller who
/// already says "JSON" in their own system message gets NO hint
/// appended, so the two requests render byte-identical prompts and
/// the old key could not tell them apart.
///
/// The synthetic model emits its demo banner under either mask, so
/// the 400 is the same on both sides of this fix and cannot be the
/// assertion; the cache-level twin in `response_cache` asserts the
/// answer. What is asserted here is that the answer did not come
/// from the other request's entry.
#[tokio::test]
async fn a_json_object_request_does_not_reuse_the_unconstrained_cache_entry() {
    let state = Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    ));
    let app = test_app_with_state(state.clone());
    let plain = serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "Answer in JSON when it helps."},
            {"role": "user", "content": "\u{1}\u{2}"},
        ],
        "max_tokens": 3,
        "temperature": 0,
    });

    let first = post_json(&app, plain.clone()).await;
    assert_eq!(first["frink_cache"], "miss");
    assert_eq!(state.cache_stats().entries, 1);

    let mut as_json = plain.clone();
    as_json["response_format"] = serde_json::json!({"type": "json_object"});
    let (status, _) = post_json_uri(&app, "/v1/chat/completions", as_json).await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "the demo banner is not a JSON object, whoever generated it"
    );
    assert_eq!(
        state.cache_stats().hits,
        0,
        "a json_object request must not be answered from an entry the \
             JSON mask never produced"
    );
    assert_eq!(
        state.cache_stats().entries,
        2,
        "json_object must key its own entry, not reuse the unconstrained \
             one it happens to render the same prompt as"
    );
}

/// The same failure for `ignore_eos`, whose whole purpose is that a
/// benchmarking run produces EXACTLY `max_tokens`. Answered from a
/// cache entry the model's own EOS had cut short, it produced the
/// short answer instead -- the one outcome the field exists to rule
/// out (#35).
///
/// `0x77` is the id this model greedily emits SECOND for the prompt
/// below, so with it as the EOS the plain request stops after one
/// token and the `ignore_eos` one runs the whole budget. Asserted on
/// the token count and the finish reason, which is where a replayed
/// answer shows.
#[tokio::test]
async fn an_ignore_eos_request_is_not_answered_from_a_cache_entry_that_stopped_at_eos() {
    let app = test_app_with_state(Arc::new(test_state(
        test_model_full_byte_vocab_with_eos(Some(0x77)),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    )));
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}"}],
        "max_tokens": 6,
        "temperature": 0,
    });

    let stopped = post_json(&app, body.clone()).await;
    assert_eq!(stopped["frink_cache"], "miss");
    assert_eq!(
        stopped["choices"][0]["finish_reason"], "stop",
        "the fixture is only meaningful if the model's EOS really fires here"
    );
    assert_eq!(stopped["usage"]["completion_tokens"], 1);

    let mut ignoring = body.clone();
    ignoring["ignore_eos"] = serde_json::json!(true);
    let ran_on = post_json(&app, ignoring).await;
    assert_eq!(
        ran_on["frink_cache"], "miss",
        "ignore_eos is part of the key, so this body has never been answered"
    );
    assert_eq!(
        ran_on["usage"]["completion_tokens"], 6,
        "ignore_eos must run the full budget, not replay the EOS-terminated answer"
    );
    assert_eq!(ran_on["choices"][0]["finish_reason"], "length");
    assert_ne!(
        ran_on["choices"][0]["message"]["content"],
        stopped["choices"][0]["message"]["content"]
    );
}

/// A session stores the assistant turn SPLIT, the way the response
/// returned it, on the buffered route and on the stream (#681). The
/// prompt opens a `<think>` block and the budget runs out inside
/// it, so the reply is a thought cut off mid-way: it belongs in
/// `reasoning_content`, and `content` is the empty answer. Storing
/// the raw generation put the thought in `content`, where the next
/// turn replayed it whatever `preserve_reasoning` said.
#[tokio::test]
async fn a_session_stores_the_reply_split_as_it_was_returned() {
    let template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}\
             {% if add_generation_prompt %}<assistant><think>{% endif %}";
    for stream in [false, true] {
        let mut model = model_with_template("qwen3-session", template);
        if let Model::Gguf(m) = &mut model {
            m.is_synthetic = false;
        }
        let state = Arc::new(test_state(
            model,
            ResponseCache::new(4, Duration::from_secs(60)),
        ));
        let app = test_app_with_state(Arc::clone(&state));
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "session_id": "s",
            "max_tokens": 6,
            "temperature": 0,
            "stream": stream,
        });
        let returned = if stream {
            post_sse_raw(&app, body).await;
            None
        } else {
            Some(post_json(&app, body).await["choices"][0]["message"].clone())
        };
        let history = state.sessions.extend_and_get("s", &[]);
        let turn = history.last().expect("the reply was stored");
        assert_eq!(turn.role, "assistant");
        let content = turn.content.as_ref().map(MessageContent::as_text);
        assert_eq!(content.as_deref(), Some(""), "stream={stream}: {turn:?}");
        let thought = turn.reasoning_content.as_deref().unwrap_or_default();
        assert!(!thought.is_empty(), "stream={stream}: {turn:?}");
        if let Some(message) = returned {
            assert_eq!(message["reasoning_content"], thought);
            assert_eq!(message["content"], "");
        }
    }
}

/// A client's next request carries the call its last reply was cut
/// off in. A template that reads the arguments' members refuses it by
/// name, as at the pin, and one that takes the string prints it as it
/// was sent.
///
/// Sabotage: in `reshape::parse_arguments`, read a string that does
/// not parse as `{}`; or leave the call out of the error.
#[tokio::test]
async fn a_replayed_call_with_open_arguments_is_refused_by_name_or_printed_as_sent() {
    let open = r#"{"city": "Ro"#;
    let template = |arguments: &str| {
        format!(
            "{{% for m in messages %}}{{% for c in m.tool_calls %}}\
                 {arguments}{{% endfor %}}{{% endfor %}}tools:{{{{ tools | length }}}}"
        )
    };
    let members = "{% for k, v in c.function.arguments.items() %}{{ k }}={{ v }}{% endfor %}";
    let string = "{{ '>>>' + c.function.name + c.function.arguments }}";
    let parameters = serde_json::json!({"type": "object", "properties": {}});
    let chat = serde_json::json!({
        "model": "m", "max_tokens": 2, "temperature": 0,
        "tools": [weather_tool()],
        "messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_7", "type": "function",
                "function": {"name": "get_weather", "arguments": open},
            }]},
            {"role": "user", "content": "Go on."},
        ],
    });
    let responses = serde_json::json!({
        "model": "m", "max_output_tokens": 2, "temperature": 0,
        "tools": [{"type": "function", "name": "get_weather", "parameters": parameters}],
        "input": [
            {"role": "user", "content": "Weather?"},
            {"type": "function_call", "call_id": "call_7", "name": "get_weather",
             "arguments": open},
            {"role": "user", "content": "Go on."},
        ],
    });
    for (reads, refused) in [(members, true), (string, false)] {
        let app = test_app_with_state(Arc::new(test_state(
            model_with_template("open-arguments", &template(reads)),
            ResponseCache::new(4, Duration::from_secs(60)),
        )));
        for (uri, body) in [
            ("/v1/chat/completions", &chat),
            ("/v1/responses", &responses),
        ] {
            let (status, answer) = post_json_uri(&app, uri, body.clone()).await;
            if refused {
                assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {answer}");
                let why = answer["error"]["message"].as_str().unwrap();
                assert!(why.contains("as JSON"), "{uri}: {why}");
                assert!(why.contains(r#""call_7" of "get_weather""#), "{uri}: {why}");
            } else {
                assert_eq!(status, StatusCode::OK, "{uri}: {answer}");
            }
        }
        if !refused {
            let uri = frink_api::routes::APPLY_TEMPLATE;
            let (_, answer) = post_json_uri(&app, uri, chat.clone()).await;
            let want = format!(">>>get_weather{open}tools:1");
            assert_eq!(answer["prompt"], want.as_str());
        }
    }
}

/// Sabotage: store every call in `session_turn`.
#[test]
fn a_session_keeps_whole_calls_and_not_the_one_a_reply_was_cut_off_in() {
    let call = |location: &str| {
        format!(
            "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"location\": \"{location}"
        )
    };
    let stored = |text: String| {
        let posture = output::OutputPosture::for_model("test-model");
        build_response_message(text, &[weather_tool_def()], posture, "length")
            .0
            .session_turn()
            .tool_calls
    };
    assert!(stored(call("Par")).is_none());
    let two = format!("{}\"}}}}\n</tool_call>\n{}", call("Paris"), call("Ro"));
    let calls = stored(two).expect("the whole call is kept");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.arguments, r#"{"location":"Paris"}"#);
}

/// The real proof for session reuse:
/// a two-request session where the second request sends only its
/// new message must produce exactly the same output as manually
/// resending the full history (built from the *real* first reply,
/// not an assumed one) with no `session_id` at all.
#[tokio::test]
async fn session_reuse_produces_the_same_output_as_manually_resending_full_history() {
    let session_app = test_app();
    let manual_app = test_app();

    // Turn 1, via session.
    let turn1 = post_json(
        &session_app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "session_id": "s1",
            "max_tokens": 5,
            "temperature": 0,
        }),
    )
    .await;
    let reply1 = turn1["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // Turn 1, manually, for comparison -- must match exactly
    // (trivially, since it's the literal same single-turn
    // request), confirming the session path's first turn isn't
    // doing anything different from a plain request.
    let manual_turn1 = post_json(
        &manual_app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
            "max_tokens": 5,
            "temperature": 0,
        }),
    )
    .await;
    assert_eq!(
        manual_turn1["choices"][0]["message"]["content"]
            .as_str()
            .unwrap(),
        reply1
    );

    // Turn 2, via session: sends ONLY the new message.
    let turn2 = post_json(
        &session_app,
        serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "\u{4}\u{5}"}],
            "session_id": "s1",
            "max_tokens": 5,
            "temperature": 0,
        }),
    )
    .await;
    let reply2 = turn2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    // Turn 2, manually: the full three-message history
    // reconstructed using the REAL reply1 text, with no
    // session_id -- must produce byte-identical output.
    let manual_turn2 = post_json(
        &manual_app,
        serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "\u{1}\u{2}\u{3}"},
                {"role": "assistant", "content": reply1},
                {"role": "user", "content": "\u{4}\u{5}"},
            ],
            "max_tokens": 5,
            "temperature": 0,
        }),
    )
    .await;
    assert_eq!(
        manual_turn2["choices"][0]["message"]["content"]
            .as_str()
            .unwrap(),
        reply2,
        "resuming a session must produce identical output to manually resending the full history"
    );
}

/// `lock_cache` must return a usable guard even after the mutex was
/// poisoned by a panic elsewhere.
#[test]
fn lock_cache_recovers_from_a_poisoned_mutex() {
    let cache = Arc::new(Mutex::new(ResponseCache::new(10, Duration::from_secs(60))));

    let poison_cache = Arc::clone(&cache);
    let _ = std::thread::spawn(move || {
        let _guard = poison_cache.lock().unwrap();
        panic!("simulated panic while holding the lock");
    })
    .join();

    // A plain `.lock().unwrap()` would panic here; lock_cache must not.
    let recovered = lock_cache(&cache);
    assert_eq!(recovered.stats().entries, 0);
}

#[test]
fn is_cacheable_true_for_greedy_or_seeded_requests() {
    let cacheable = |body: &serde_json::Value, model: crate::sampling_knobs::SamplerModel| {
        let req: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let params = req
            .generation_params(
                crate::off_worker::OffWorker::TEST,
                model,
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        req.is_cacheable(&params, model.request.fixed_seed(req.seed))
    };
    let absent = crate::sampling_knobs::SamplerModel::absent;
    let mut req_body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    });
    assert!(
        cacheable(&req_body, absent()),
        "default (temperature 0) must be cacheable"
    );

    // A server-wide `--temp` (or a GGUF's `general.sampling.temp`)
    // samples a request that names no temperature: the resolved
    // temperature decides, not the field.
    let warm = crate::sampling_defaults::SamplingDefaults {
        temperature: Some(0.8),
        ..Default::default()
    }
    .knobs()
    .expect("valid");
    let under_temp = crate::sampling_knobs::SamplerModel {
        defaults: &warm,
        ..absent()
    };
    assert!(
        !cacheable(&req_body, under_temp),
        "a default temperature samples, so an unseeded request must not be cached"
    );
    // `-s` fixes the seed, which makes that draw reproducible.
    let seeded = crate::request_defaults::RequestDefaults::from_defaults(
        &crate::sampling_defaults::SamplingDefaults {
            seed: Some(42),
            ..Default::default()
        },
    )
    .expect("valid");
    assert!(cacheable(
        &req_body,
        crate::sampling_knobs::SamplerModel {
            request: &seeded,
            ..under_temp
        }
    ));

    req_body["temperature"] = serde_json::json!(0.8);
    assert!(
        !cacheable(&req_body, absent()),
        "unseeded sampling must never be cacheable"
    );

    req_body["seed"] = serde_json::json!(42);
    assert!(
        cacheable(&req_body, absent()),
        "sampling with an explicit seed is deterministic and must be cacheable"
    );
}

/// A cached answer belongs to the weights that made it. The name says
/// nothing: here both loads have one name and the request gives another.
#[tokio::test]
async fn a_cached_answer_does_not_outlive_its_model() {
    let state = Arc::new(test_state(
        named_test_model("one-name", 256),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(Arc::clone(&state));
    let body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}"}],
        "max_tokens": 3,
        "temperature": 0,
    });
    assert_eq!(post_json(&app, body.clone()).await["frink_cache"], "miss");
    assert_eq!(post_json(&app, body.clone()).await["frink_cache"], "hit");
    active_model(&state, "one-name");
    assert_eq!(post_json(&app, body).await["frink_cache"], "miss");
}
