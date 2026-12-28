//! The request fields that act on tokens: biases, bans, echo and
//! truncation.

use super::*;

/// **`logit_bias` moves the draw, on both wires.**
///
/// Byte tokenizer, so a token id IS a byte: bias `A` hard enough
/// and every character of a greedy answer is `A`. A server that
/// dropped the field answers ordinary text and a 200, which is the
/// silence the refusal existed to avoid.
#[tokio::test]
async fn logit_bias_moves_the_draw() {
    let app = streaming_test_app();
    let ask = |bias: Option<serde_json::Value>| {
        let mut b = serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 8,
            "temperature": 0
        });
        if let Some(v) = bias {
            b["logit_bias"] = v;
        }
        b
    };

    let (status, plain) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(None)).await;
    assert_eq!(status, StatusCode::OK, "{plain}");
    let free = plain["choices"][0]["text"].as_str().unwrap_or_default();

    // 'A' is 65.
    let (status, biased) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        ask(Some(serde_json::json!({"65": 100.0}))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{biased}");
    let text = biased["choices"][0]["text"].as_str().expect("text");
    assert!(!text.is_empty(), "nothing was generated: {biased}");
    assert!(
        text.chars().all(|c| c == 'A'),
        "the bias did not reach the sampler: {text:?}"
    );
    assert!(
        !free.chars().all(|c| c == 'A'),
        "the unbiased answer was already all As, so this proved nothing: {free:?}"
    );

    // The chat wire declares the field too, and used to disagree
    // with this one about it.
    let (status, chat) = post_json_uri(
        &app,
        frink_api::routes::V1_CHAT_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 8,
            "temperature": 0,
            "logit_bias": {"65": 100.0}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{chat}");
    let content = chat["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    assert!(
        !content.is_empty() && content.chars().all(|c| c == 'A'),
        "the chat wire ignored the bias: {content:?}"
    );
}

/// **A bias cannot lift a token a constraint forbade.**
///
/// A bias is finite and a mask is `-f32::INFINITY`, so the
/// intersection holds whichever runs first -- which is worth a
/// test rather than an assertion, because the first draft of
/// `crate::logit_bias` claimed the ORDER was what made it so and a
/// sabotage that reversed the order left every test green.
#[tokio::test]
async fn a_bias_cannot_beat_allowed_token_ids() {
    let app = streaming_test_app();
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 8,
            "temperature": 0,
            // 'A' is forced by the bias and forbidden by the set.
            "logit_bias": {"65": 100.0},
            "allowed_token_ids": [66, 67]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let text = body["choices"][0]["text"].as_str().expect("text");
    assert!(!text.is_empty(), "nothing was generated: {body}");
    assert!(
        !text.contains('A'),
        "a bias produced a token the constraint forbade: {text:?}"
    );
    assert!(
        text.chars().all(|c| c == 'B' || c == 'C'),
        "the allowed set was not honoured: {text:?}"
    );
}

/// A bias outside upstream's range is a 400 rather than a clamp:
/// clamping answers a question the caller did not ask.
#[tokio::test]
async fn a_bias_outside_the_range_is_a_bad_request() {
    let app = streaming_test_app();
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 2,
            "logit_bias": {"65": 1000.0}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("logit_bias"),
        "{body}"
    );
}

/// **`skip_special_tokens: false` keeps the marker that ended the
/// answer.**
///
/// It still ENDS the answer -- the field is about what comes
/// back, not about when to stop -- so both halves are checked: the
/// end token's text is in the string, and the finish reason is
/// still `stop`.
///
/// `0x77` is the id this model greedily emits SECOND for the
/// prompt below, so the EOS really fires rather than the budget
/// running out, which is the only case the field is about.
#[tokio::test]
async fn skip_special_tokens_false_keeps_the_end_marker() {
    // Which id this model emits SECOND is a property of random
    // weights, so it is MEASURED rather than hard-coded: a
    // constant tuned on one route silently stops firing on
    // another, and a test whose EOS never fires passes for the
    // wrong reason. `return_tokens_as_token_ids` is what makes the
    // ids readable over HTTP, which is the other field in this PR.
    let probe = test_app_with_state(Arc::new(test_state(
        test_byte_model(None, /* synthetic = */ false),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    )));
    let (_, seen) = post_json_uri(
        &probe,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "prompt": "\u{1}\u{2}",
            "max_tokens": 6,
            "temperature": 0,
            "logprobs": 1,
            "return_tokens_as_token_ids": true
        }),
    )
    .await;
    let eos: usize = seen["choices"][0]["logprobs"]["tokens"][1]
        .as_str()
        .and_then(|s| s.strip_prefix("token_id:"))
        .and_then(|s| s.parse().ok())
        .expect("a second generated token");

    let app = test_app_with_state(Arc::new(test_state(
        test_byte_model(Some(eos), /* synthetic = */ false),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    )));
    let ask = |skip: bool| {
        serde_json::json!({
            "model": "x",
            "prompt": "\u{1}\u{2}",
            "max_tokens": 6,
            "temperature": 0,
            "skip_special_tokens": skip
        })
    };

    let (status, kept) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(false)).await;
    assert_eq!(status, StatusCode::OK, "{kept}");
    let (status, skipped) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(true)).await;
    assert_eq!(status, StatusCode::OK, "{skipped}");

    // The model has to have ENDED the turn, or neither answer
    // carries a marker and this proves nothing.
    assert_eq!(
        kept["choices"][0]["finish_reason"], "stop",
        "the model did not end the turn: {kept}"
    );
    assert_eq!(
        skipped["choices"][0]["finish_reason"], "stop",
        "keeping the marker must not change WHEN it stops: {skipped}"
    );

    let with = kept["choices"][0]["text"].as_str().expect("text");
    let without = skipped["choices"][0]["text"].as_str().expect("text");
    // A byte tokenizer: the id IS the byte.
    let marker = char::from(eos as u8);
    assert!(
        with.ends_with(marker),
        "the end marker was dropped: {with:?}"
    );
    assert!(
        !without.ends_with(marker),
        "the default must still skip it: {without:?}"
    );
    assert_eq!(
        with.len(),
        without.len() + marker.len_utf8(),
        "the two answers differ by more than the marker"
    );
    // Counted as well as rendered: it is a token the model
    // produced.
    assert_eq!(
        kept["usage"]["completion_tokens"].as_u64().unwrap(),
        skipped["usage"]["completion_tokens"].as_u64().unwrap() + 1,
        "the kept marker was not counted"
    );
}

/// **`return_tokens_as_token_ids` spells a REPORTED token by id.**
///
/// The completion's own `text` is unchanged: it is the answer
/// rather than a report about it, and a caller who wants the ids
/// of the answer asks `/v1/tokenize`.
#[tokio::test]
async fn return_tokens_as_token_ids_renames_reported_tokens_only() {
    let app = streaming_test_app();
    let ask = |as_ids: bool| {
        serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 4,
            "temperature": 0,
            "logprobs": 2,
            "return_tokens_as_token_ids": as_ids
        })
    };

    let (status, plain) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(false)).await;
    assert_eq!(status, StatusCode::OK, "{plain}");
    let (status, by_id) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(true)).await;
    assert_eq!(status, StatusCode::OK, "{by_id}");

    let tokens = by_id["choices"][0]["logprobs"]["tokens"]
        .as_array()
        .expect("tokens");
    assert!(!tokens.is_empty(), "nothing was reported: {by_id}");
    for t in tokens {
        let s = t.as_str().expect("a piece");
        assert!(
            s.starts_with("token_id:") && s["token_id:".len()..].parse::<usize>().is_ok(),
            "reported as text rather than by id: {s:?}"
        );
    }
    // The alternatives are keyed the same way, which is the point:
    // two ids can detokenize to one string and a map keyed by text
    // loses one of them.
    let top = &by_id["choices"][0]["logprobs"]["top_logprobs"][0];
    for key in top.as_object().expect("a map").keys() {
        assert!(key.starts_with("token_id:"), "{key:?}");
    }
    // The ANSWER is untouched.
    assert_eq!(
        by_id["choices"][0]["text"], plain["choices"][0]["text"],
        "the completion's text changed, which the field does not do"
    );
    assert!(
        !plain["choices"][0]["logprobs"]["tokens"][0]
            .as_str()
            .unwrap_or_default()
            .starts_with("token_id:"),
        "the default already reported ids, so this proved nothing"
    );
}

/// **`echo` returns the prompt and the completion as one string,
/// and the logprobs arrays cover both.**
///
/// The half that is easy to get wrong is `text_offset`: a client
/// slices `text` with it, so an offset computed over the
/// completion alone points into the middle of the echoed prompt.
/// Checked by SLICING the returned text at each offset and
/// comparing it against the token it names.
#[tokio::test]
async fn echo_returns_the_prompt_with_offsets_that_index_it() {
    let app = streaming_test_app();
    let prompt = "hello";
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "prompt": prompt,
            "max_tokens": 6,
            "temperature": 0,
            "echo": true,
            "logprobs": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let text = body["choices"][0]["text"].as_str().expect("text");
    assert!(
        text.starts_with(prompt),
        "the prompt was not echoed: {text:?}"
    );
    assert!(
        text.len() > prompt.len(),
        "nothing was generated after the echo: {text:?}"
    );

    let lp = &body["choices"][0]["logprobs"];
    let tokens = lp["tokens"].as_array().expect("tokens");
    let offsets = lp["text_offset"].as_array().expect("text_offset");
    let scores = lp["token_logprobs"].as_array().expect("token_logprobs");
    assert_eq!(tokens.len(), offsets.len());
    assert_eq!(tokens.len(), scores.len());
    assert!(
        tokens.len() > 6,
        "the arrays cover only the completion: {}",
        tokens.len()
    );
    // Nothing predicted the first prompt token.
    assert!(scores[0].is_null(), "{lp}");
    // Every offset names the token that starts there.
    for (i, (tok, off)) in tokens.iter().zip(offsets).enumerate() {
        let (piece, at) = (
            tok.as_str().expect("a piece"),
            off.as_u64().unwrap() as usize,
        );
        assert!(
            text[at..].starts_with(piece),
            "entry {i}: offset {at} does not start {piece:?} in {text:?}"
        );
    }
}

/// **`truncate_prompt_tokens` answers the prompt it kept, and
/// `echo` says so.**
///
/// The field was the most dangerous refusal in the table because
/// IGNORING it answers a different prompt with no error. Serving
/// it has the mirror risk: echoing the caller's full string after
/// truncating would report a prompt the model never saw. Both are
/// pinned here -- the usage counts the kept tokens, and the echo
/// is the kept tokens.
#[tokio::test]
async fn truncate_prompt_tokens_keeps_the_last_k_and_echo_reports_them() {
    let app = streaming_test_app();
    let prompt = "abcdefghij";
    let ask = |k: Option<u32>| {
        let mut b = serde_json::json!({
            "model": "x",
            "prompt": prompt,
            "max_tokens": 2,
            "temperature": 0,
            "echo": true
        });
        if let Some(k) = k {
            b["truncate_prompt_tokens"] = serde_json::json!(k);
        }
        b
    };

    let (status, full) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(None)).await;
    assert_eq!(status, StatusCode::OK, "{full}");
    let full_prompt_tokens = full["usage"]["prompt_tokens"].as_u64().expect("usage");
    assert!(full_prompt_tokens > 4, "the prompt is too short to cut");

    let (status, cut) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(Some(4))).await;
    assert_eq!(status, StatusCode::OK, "{cut}");
    assert_eq!(
        cut["usage"]["prompt_tokens"].as_u64(),
        Some(4),
        "the prompt was not truncated: {cut}"
    );
    // A byte tokenizer, so four tokens are the last four bytes.
    let text = cut["choices"][0]["text"].as_str().expect("text");
    assert!(
        text.starts_with("ghij"),
        "echo reported a prompt the model never saw: {text:?}"
    );
    assert!(
        !text.starts_with(prompt),
        "the full prompt was echoed after a truncation: {text:?}"
    );
}

/// Zero and negative counts are a 400: the field IS implemented,
/// and asking to keep none of the prompt is not a request any
/// server can serve.
#[tokio::test]
async fn a_truncation_below_one_is_a_bad_request() {
    let app = streaming_test_app();
    for k in [0i64, -1] {
        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::V1_COMPLETIONS,
            serde_json::json!({
                "model": "x",
                "prompt": "hi",
                "max_tokens": 2,
                "truncate_prompt_tokens": k
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "k = {k}: {body}");
    }
}

/// **`allowed_token_ids` restricts what can come back.**
///
/// Byte tokenizer, so a token id IS a byte and the answer can be
/// read directly: restrict to `A` and `B` and every character of
/// the completion must be one of them. A server that dropped the
/// field answers ordinary text and a 200, which is exactly the
/// failure the refusal existed to avoid.
#[tokio::test]
async fn allowed_token_ids_restricts_the_draw() {
    let app = streaming_test_app();
    let body = |allowed: Option<serde_json::Value>| {
        let mut b = serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 16,
            "temperature": 1.0,
            "seed": 3
        });
        if let Some(ids) = allowed {
            b["allowed_token_ids"] = ids;
        }
        b
    };

    // Unrestricted first, so the restriction below is measured
    // against what this model actually says.
    let (status, free) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, body(None)).await;
    assert_eq!(status, StatusCode::OK, "{free}");
    let free_text = free["choices"][0]["text"].as_str().unwrap_or_default();

    let (status, restricted) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        // 'A' and 'B'.
        body(Some(serde_json::json!([65, 66]))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{restricted}");
    let text = restricted["choices"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(!text.is_empty(), "nothing was generated: {restricted}");
    assert!(
        text.chars().all(|c| c == 'A' || c == 'B'),
        "a token outside `allowed_token_ids` was drawn: {text:?}"
    );
    // The premise: an unrestricted draw is not already all As and
    // Bs, or the assertion above holds for free.
    assert!(
        !free_text.chars().all(|c| c == 'A' || c == 'B'),
        "the unrestricted answer was already inside the allowed set: {free_text:?}"
    );
}

/// **An empty `allowed_token_ids` is a 400, not a 501.**
///
/// The field IS implemented; asking to draw from nothing is not a
/// request any server can serve, and honouring it would produce a
/// row of `-inf` and a token that is an artefact of argmax over
/// negative infinity.
#[tokio::test]
async fn an_empty_allowed_token_ids_is_a_bad_request() {
    let app = streaming_test_app();
    let (status, body) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 4,
            "allowed_token_ids": []
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("allowed_token_ids"),
        "{body}"
    );
}

/// **`bad_words` steers around a token without ending the answer.**
///
/// The distinction from `stop`, stated as behaviour: the forbidden
/// byte must not appear, AND the generation must run to its budget
/// rather than stopping the first time the model wanted it.
#[tokio::test]
async fn bad_words_removes_a_token_without_ending_the_generation() {
    let app = streaming_test_app();
    let ask = |bad: Option<serde_json::Value>| {
        let mut b = serde_json::json!({
            "model": "x",
            "prompt": "hi",
            "max_tokens": 24,
            "temperature": 1.0,
            "seed": 11
        });
        if let Some(words) = bad {
            b["bad_words"] = words;
        }
        b
    };

    let (status, free) = post_json_uri(&app, frink_api::routes::V1_COMPLETIONS, ask(None)).await;
    assert_eq!(status, StatusCode::OK, "{free}");
    let free_text = free["choices"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    // Forbid a character the unrestricted answer really produced,
    // or the test proves nothing.
    let target = free_text
        .chars()
        .find(|c| c.is_ascii() && !c.is_control())
        .expect("the model produced some ascii");

    let (status, steered) = post_json_uri(
        &app,
        frink_api::routes::V1_COMPLETIONS,
        ask(Some(serde_json::json!([target.to_string()]))),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{steered}");
    let text = steered["choices"][0]["text"].as_str().unwrap_or_default();
    assert!(
        !text.contains(target),
        "the forbidden {target:?} came back anyway: {text:?}"
    );
    // Steered, not stopped: `stop` would have ended the answer at
    // the first occurrence.
    assert_eq!(
        steered["usage"]["completion_tokens"], free["usage"]["completion_tokens"],
        "the generation ended early, so `bad_words` acted like `stop`: {steered}"
    );
}

/// The three generation routes must agree about every field this
/// server does not implement. They did not: `n: 3` was a 501 on
/// `/v1/chat/completions` and a 200 on `/v1/completions`, measured
/// on a running server, because the chat route hand-wrote its own
/// check and the other two never learned it.
///
/// This is the test that would have caught that, and it is driven
/// from one list so a field added to `unimplemented_fields` is
/// checked on all three wires at once.
#[tokio::test]
async fn every_route_refuses_the_same_unimplemented_fields() {
    let app = test_app();
    let fields = [
        ("n", serde_json::json!(3)),
        ("best_of", serde_json::json!(2)),
        ("prompt_logprobs", serde_json::json!(1)),
        ("echo", serde_json::json!(true)),
        ("use_beam_search", serde_json::json!(true)),
        ("truncate_prompt_tokens", serde_json::json!(8)),
        ("prompt_embeds", serde_json::json!("AA==")),
        ("skip_special_tokens", serde_json::json!(false)),
        ("return_tokens_as_token_ids", serde_json::json!(true)),
        ("priority", serde_json::json!(5)),
    ];
    for (field, value) in fields {
        for (uri, base) in [
            (
                frink_api::routes::V1_CHAT_COMPLETIONS,
                serde_json::json!({
                    "model": "x",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2
                }),
            ),
            (
                frink_api::routes::V1_COMPLETIONS,
                serde_json::json!({"prompt": "hi", "max_tokens": 2}),
            ),
            (
                frink_api::routes::COMPLETION,
                serde_json::json!({"prompt": "hi", "n_predict": 2}),
            ),
        ] {
            let mut body = base;
            body[field] = value.clone();
            // `n` is SERVED where the response has a `choices`
            // array to carry the answers, which is the one
            // per-route exception in the table
            // (`unimplemented_fields::SERVES_SEVERAL_CHOICES`).
            // `prompt_logprobs` is served on the one wire with a
            // field for it, and is not a choices-array question.
            if field == "prompt_logprobs" && uri == frink_api::routes::V1_COMPLETIONS {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(status, StatusCode::OK, "{uri} refused it: {answer}");
                assert!(
                    answer["prompt_logprobs"].is_array(),
                    "served without the field: {answer}"
                );
                continue;
            }
            // On the chat wire `echo` is about a continued message,
            // and this body has none.
            if field == "echo" && uri == frink_api::routes::V1_CHAT_COMPLETIONS {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(status, StatusCode::OK, "{uri} refused `echo`: {answer}");
                continue;
            }
            // `/v1/completions` returns the prompt before the text.
            if field == "echo" && uri == frink_api::routes::V1_COMPLETIONS {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(status, StatusCode::OK, "{uri} refused `echo`: {answer}");
                assert!(
                    answer["choices"][0]["text"]
                        .as_str()
                        .unwrap_or_default()
                        .starts_with("hi"),
                    "served without echoing the prompt: {answer}"
                );
                continue;
            }
            // Both rendering fields are served on every wire that
            // takes them: one changes the text, the other how a
            // reported token is spelled.
            if field == "skip_special_tokens" || field == "return_tokens_as_token_ids" {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(status, StatusCode::OK, "{uri} refused `{field}`: {answer}");
                continue;
            }
            // `truncate_prompt_tokens` and `priority` are served on
            // every generation wire.
            if field == "truncate_prompt_tokens" || field == "priority" {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(status, StatusCode::OK, "{uri} refused `{field}`: {answer}");
                continue;
            }
            if (field == "n" || field == "best_of")
                && (uri == frink_api::routes::V1_COMPLETIONS
                    || uri == frink_api::routes::V1_CHAT_COMPLETIONS)
            {
                let (status, answer) = post_json_uri(&app, uri, body).await;
                assert_eq!(
                    status,
                    StatusCode::OK,
                    "{uri} refused a served `{field}`: {answer}"
                );
                // `n: 3` returns three; `best_of: 2` generates two
                // and returns the best ONE, which is the whole
                // difference between the two fields.
                let want = if field == "n" { 3 } else { 1 };
                assert_eq!(
                    answer["choices"].as_array().map(Vec::len),
                    Some(want),
                    "{field}: {answer}"
                );
                continue;
            }
            let (status, answer) = post_json_uri(&app, uri, body).await;
            assert_eq!(
                status,
                StatusCode::NOT_IMPLEMENTED,
                "{uri} served `{field}` instead of refusing it: {answer}"
            );
            assert!(
                answer["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains(field)),
                "{uri} refused `{field}` without naming it: {answer}"
            );
        }
    }
}

/// Out-of-range and non-integer `priority` values are rejected with
/// 400 naming `priority` on all three generation wires (ADR 0002),
/// while valid values are accepted and never change the answer.
#[tokio::test]
async fn priority_validation_agrees_across_all_three_wires() {
    let app = test_app();
    let routes = [
        (
            frink_api::routes::V1_CHAT_COMPLETIONS,
            serde_json::json!({
                "model": "x",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2
            }),
        ),
        (
            frink_api::routes::V1_COMPLETIONS,
            serde_json::json!({"prompt": "hi", "max_tokens": 2}),
        ),
        (
            frink_api::routes::COMPLETION,
            serde_json::json!({"prompt": "hi", "n_predict": 2}),
        ),
    ];
    for (uri, base) in routes {
        let (base_status, base_answer) = post_json_uri(&app, uri, base.clone()).await;
        assert_eq!(base_status, StatusCode::OK, "{uri} baseline failed");

        let mut with_prio = base.clone();
        with_prio["priority"] = serde_json::json!(7);
        let (ok_status, prio_answer) = post_json_uri(&app, uri, with_prio).await;
        assert_eq!(
            ok_status,
            StatusCode::OK,
            "{uri} rejected valid priority: {prio_answer}"
        );
        if uri == frink_api::routes::COMPLETION {
            assert_eq!(prio_answer["content"], base_answer["content"]);
        } else if uri == frink_api::routes::V1_COMPLETIONS {
            assert_eq!(
                prio_answer["choices"][0]["text"],
                base_answer["choices"][0]["text"]
            );
        } else {
            assert_eq!(
                prio_answer["choices"][0]["message"]["content"],
                base_answer["choices"][0]["message"]["content"]
            );
        }

        for bad in [
            serde_json::json!(i64::from(i32::MAX) + 1),
            serde_json::json!(i64::from(i32::MIN) - 1),
            serde_json::json!(1.5),
            serde_json::json!("high"),
        ] {
            let mut body = base.clone();
            body["priority"] = bad.clone();
            let (status, answer) = post_json_uri(&app, uri, body).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{uri} did not return 400 for priority={bad}: {answer}"
            );
            assert!(
                answer["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("priority")),
                "{uri} 400 for priority={bad} did not name `priority`: {answer}"
            );
        }
    }
}
