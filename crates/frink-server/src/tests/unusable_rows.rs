//! What a client gets where the model's numbers leave their range (#1205):
//! an error, and never text drawn from them or a `null` in a vector.

use super::embedding_routes::{app_over, fixture};
use super::*;
use frink_api::routes;

#[path = "../../../frink-models/tests/common/poison.rs"]
mod poison;
use poison::poisoned;

fn assert_named(status: StatusCode, body: &serde_json::Value, what: &str) {
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{what}: {body}");
    let why = body["error"]["message"].as_str().unwrap();
    assert!(why.contains("left their range"), "{what}: {why}");
}

/// Sabotage: drop `UnusableVector::check` from `EmbeddingModel::pool`, from
/// `embed`, from `rerank_score` or from `decoder_embeddings`; red each time.
#[tokio::test]
async fn no_vector_and_no_score_is_made_of_a_nan() {
    const TEXT: &str = "ab c";
    let pair = serde_json::json!({ "text_1": TEXT, "text_2": ["d e ab"] });
    let input = serde_json::json!({ "input": TEXT });
    let asked = serde_json::json!({ "query": TEXT, "documents": ["d e ab"] });
    for (name, route, ask) in [
        ("modern_bert_mean", routes::V1_EMBEDDINGS, &input),
        ("modern_bert_mean", routes::SCORE, &pair),
        ("modern_bert_rank", routes::SCORE, &pair),
        ("modern_bert_rank", routes::V1_RERANK, &asked),
        // A decoder's hidden states, pooled.
        ("llama_suppress", routes::V1_EMBEDDINGS, &input),
    ] {
        let what = format!("{name} {route}");
        let clean = app_over(&fixture(name), true);
        let (status, body) = post_json_uri(&clean, route, ask.clone()).await;
        assert_eq!(status, StatusCode::OK, "{what}: {body}");
        let bad = poisoned(&fixture(name), None);
        let (status, body) = post_json_uri(&app_over(bad.path(), true), route, ask.clone()).await;
        assert_named(status, &body, &what);
    }
}

/// The batch, the private loop, and two dedicated engines, whose routed
/// experts a NaN reaches first: a status where nothing was sent, an error
/// event after what was.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[tokio::test]
async fn an_answer_ends_in_an_error_where_its_scores_do() {
    for (name, batching) in [
        ("llama_suppress", true),
        ("llama_suppress", false),
        ("qwen4exp_mtp", false),
        ("inkling2", false),
    ] {
        let ask = |stream: bool| {
            serde_json::json!({
                "prompt": "ab", "n_predict": 12, "temperature": 0.0, "stream": stream,
                "ignore_eos": true,
            })
        };
        let clean = app_over(&fixture(name), batching);
        let told = serde_json::json!({
            "model": "m", "prompt": "ab", "max_tokens": 12, "temperature": 0.0,
            "logprobs": 1, "return_tokens_as_token_ids": true, "ignore_eos": true,
        });
        let (status, body) = post_json_uri(&clean, routes::V1_COMPLETIONS, told).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let named = body["choices"][0]["logprobs"]["tokens"].as_array().unwrap();
        let ids: Vec<usize> = named
            .iter()
            .map(|t| t.as_str().unwrap().strip_prefix("token_id:").unwrap())
            .map(|id| id.parse().unwrap())
            .collect();
        // The answer reads its token `at` only after sending it.
        let (at, id) = ids
            .iter()
            .enumerate()
            .skip(1)
            .find(|&(i, id)| i + 1 < ids.len() && !ids[..i].contains(id))
            .expect("a second token");
        let bad = poisoned(&fixture(name), Some(*id));
        let app = app_over(bad.path(), batching);
        let (status, body) = post_json_uri(&app, "/completion", ask(false)).await;
        assert_named(status, &body, name);
        let events = post_sse_raw_uri(&app, "/completion", ask(true)).await;
        assert!(events.contains("left their range"), "{name}: {events}");
        let sent = events.matches("\"content\"").count();
        assert_eq!(sent, at + 1, "{name}: {events}");
    }
}

/// Sabotage: drop the check of the prompt's rows from `generate::decode`;
/// red, since no token is drawn from a row before the last.
#[tokio::test]
async fn a_prompts_logprobs_are_not_made_of_a_nan() {
    let bad = poisoned(&fixture("llama_suppress"), None);
    let ask = serde_json::json!({
        "model": "m", "prompt": "ab", "max_tokens": 0, "echo": true, "logprobs": 1,
    });
    let (status, body) =
        post_json_uri(&app_over(bad.path(), false), routes::V1_COMPLETIONS, ask).await;
    assert_named(status, &body, "echo");
}
