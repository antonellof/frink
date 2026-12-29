//! What a chat stream says about itself while it runs.

use super::*;
use std::sync::Mutex;

fn chunks(body: &str) -> Vec<serde_json::Value> {
    sse_field(body, "data:")
        .iter()
        .filter_map(|d| serde_json::from_str(d.trim()).ok())
        .collect()
}

/// `return_progress`: the prompt's frames come first, open the message and
/// name the request, and the last one says it is done.
/// `timings_per_token`: every chunk with text counts its tokens, and the
/// last one agrees with `usage`. Neither is there unless it was asked for.
#[tokio::test]
async fn a_stream_reports_its_prompt_and_its_speed_when_asked() {
    let app = test_app();
    let mut request = resumable_request();
    for field in ["return_progress", "timings_per_token"] {
        request[field] = serde_json::json!(true);
    }
    let all = chunks(&post_sse_raw(&app, request).await);
    let progress: Vec<_> = all.iter().map_while(|c| c.get("prompt_progress")).collect();
    assert_eq!(progress.len(), 2, "{all:?}");
    let total = progress[0]["total"].as_u64().expect("a count");
    assert!(total > 0);
    assert_eq!(progress[0]["processed"], 0);
    assert_eq!(progress[1]["processed"], total);
    assert_eq!(all[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(all[0]["request_id"], all[0]["id"]);
    let answer = &all[progress.len()..];
    assert!(answer.iter().all(|c| c.get("prompt_progress").is_none()));
    assert!(answer.iter().all(|c| c.get("request_id").is_none()));
    let counts: Vec<u64> = answer
        .iter()
        .filter_map(|c| c["timings"]["predicted_n"].as_u64())
        .collect();
    assert!(counts.len() > 1 && counts.is_sorted(), "{counts:?}");
    let last = answer.last().expect("a last chunk");
    assert_eq!(
        last["timings"]["predicted_n"],
        last["usage"]["completion_tokens"]
    );
    assert_eq!(last["timings"]["prompt_n"], total);

    let plain = chunks(&post_sse_raw(&app, resumable_request()).await);
    for field in ["prompt_progress", "timings"] {
        assert!(plain.iter().all(|c| c.get(field).is_none()), "{field}");
    }
}

/// The batch worker reports each chunk of the prompt, and counts the same
/// tokens as the private loop.
#[test]
fn the_batch_worker_reports_each_chunk_of_a_prompt() {
    let model = test_byte_model(None, false);
    let Model::Gguf(m) = &model else {
        unreachable!()
    };
    let tok = Arc::clone(&m.tokenizer);
    let batcher = serving::batch::ContinuousBatcher::spawn_with_config(
        Arc::clone(&m.decoder),
        Arc::new(move |ids: &[usize]| tok.decode_bytes(ids)),
        serving::batch::BatcherConfig {
            prefill_chunk: 16,
            ..Default::default()
        },
    );
    let run = |batcher| {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let live = crate::live::LiveHandle::new(Some(Box::new(move |p| {
            sink.lock().unwrap().push((p.processed, p.total));
        })));
        let mut params = greedy_params(5);
        params.live = Some(live.clone());
        let usage = run_generation(
            &model,
            &"ten bytes.".repeat(4),
            &params,
            None,
            None,
            None,
            batcher,
            None,
            None,
            None,
        )
        .unwrap()
        .usage;
        let counted = live.usage().expect("tokens were kept");
        assert_eq!(counted.completion_tokens, usage.completion_tokens);
        assert_eq!(counted.prompt_tokens, usage.prompt_tokens);
        let seen = seen.lock().unwrap().clone();
        seen
    };
    assert_eq!(run(None), [(0, 40), (40, 40)]);
    assert_eq!(run(Some(&batcher)), [(0, 40), (16, 40), (32, 40), (40, 40)]);
}

/// Each answer of an `n` counts its own tokens.
#[test]
fn the_parameters_of_a_choice_count_for_that_choice() {
    let mut params = greedy_params(5);
    let live = crate::live::LiveHandle::new(None);
    live.prompt(1, None, 1);
    params.live = Some(live.clone());
    params.for_choice(1).live.expect("kept").token();
    assert!(live.usage().is_none());
    assert_eq!(live.for_choice(1).usage().unwrap().completion_tokens, 1);
}

/// A client learns what the machine is and what it could run there.
#[tokio::test]
async fn the_host_route_describes_the_machine() {
    let (status, body) = get_json(&test_app(), frink_api::routes::ADMIN_HOST).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body["architectures"]
        .as_array()
        .is_some_and(|a| a.len() > 100));
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    assert!(
        body["memory_bytes"].as_u64().is_some_and(|n| n > 1 << 28),
        "{body}"
    );
}

/// A request refused before its first token has the refusal's status, on
/// both streams. A 200 with the error in the text read as an answer.
#[tokio::test]
async fn a_refused_stream_answers_with_the_refusals_status() {
    let mut state = test_state(
        test_byte_model(None, false),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    );
    // One block, and more layers than that: nothing can be served.
    state.kv_pool = Some(generate::KvPoolConfig {
        pool: Arc::new(Mutex::new(frink_core::cache::KvBlockPool::new(64, 1))),
        queue_wait: Duration::ZERO,
        byte_budget: None,
    });
    let state = Arc::new(state);
    let app = test_app_with_state(Arc::clone(&state));
    for (uri, body) in [
        (
            frink_api::routes::V1_CHAT_COMPLETIONS,
            serde_json::json!({"model": "m", "stream": true, "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            frink_api::routes::COMPLETION,
            serde_json::json!({"prompt": "hi", "stream": true, "n_predict": 4}),
        ),
    ] {
        let (status, body) = post_json_uri(&app, uri, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        assert!(body["error"]["message"].is_string(), "{uri}: {body}");
    }
}
