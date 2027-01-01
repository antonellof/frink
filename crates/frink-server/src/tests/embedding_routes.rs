//! The routes an embedding model answers, over the synthetic
//! `llama-embed` and `gemma-embedding` files: no download, so they run
//! everywhere. The vectors themselves are held to llama.cpp's in
//! `frink-models/tests/{llama_embed,gemma_embedding,gemma_embedding2}_graphs.rs`.

use super::*;
use frink_api::routes;
use frink_models::pooling::{l2_normalize, pool, PoolingType};

pub(super) fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// A server whose loaded model is the fixture `name`, through the
/// `FRINK_MODEL_PATH` loader.
pub(super) fn app(name: &str) -> Router {
    app_over(&fixture(name), true)
}

/// [`app`] over the file at `path`, with continuous batching or without.
pub(super) fn app_over(path: &str, batching: bool) -> Router {
    let loaded = model::load_from_path(path).expect("loads").model;
    let (loaded, batcher, ceiling) =
        activate_loaded_model(loaded, batching, None, None, None, None);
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
    test_app_with_state(Arc::new(state))
}

pub(super) fn vector(body: &serde_json::Value, i: usize) -> Vec<f32> {
    serde_json::from_value(body["data"][i]["embedding"].clone()).expect("a vector")
}

pub(super) fn far(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0, |w, (x, y)| f32::max(w, (x - y).abs()))
}

#[tokio::test]
async fn embeddings_pool_as_the_file_says_and_have_length_one() {
    let app = app("llama_embed_mean");
    let ask = |extra: serde_json::Value| {
        let mut body = serde_json::json!({ "input": ["l t p u", "a"] });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        body
    };
    let (status, body) =
        post_json_uri(&app, routes::V1_EMBEDDINGS, ask(serde_json::json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // BOS, the letters and the EOS of each text.
    assert_eq!(body["usage"]["prompt_tokens"], 6 + 3);
    let got = vector(&body, 0);
    let length: f32 = got.iter().map(|x| x * x).sum();
    assert!((length - 1.0).abs() < 1e-5, "{length}");
    let encoder =
        frink_models::EmbeddingModel::from_gguf_path(fixture("llama_embed_mean")).unwrap();
    let raw = encoder.hidden_states("l t p u").unwrap();
    let mut mean = pool(&raw, encoder.n_embd(), PoolingType::Mean).unwrap();
    l2_normalize(&mut mean);
    assert!(far(&got, &mean) < 1e-6);

    for other in ["cls", "last"] {
        let (status, body) = post_json_uri(
            &app,
            routes::V1_EMBEDDINGS,
            ask(serde_json::json!({ "embedding_type": other })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(far(&vector(&body, 0), &got) > 1e-2, "{other}");
    }
}

/// llama-server answers its OpenAI route the same way when the model
/// pools nothing: a row for every token is not the text's vector.
#[tokio::test]
async fn a_model_that_pools_nothing_needs_the_pooling_named() {
    let app = app("llama_embed_none");
    let input = serde_json::json!({ "input": "l t p u" });
    let (status, body) = post_json_uri(&app, routes::V1_EMBEDDINGS, input).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let why = body["error"]["message"].as_str().unwrap();
    assert!(
        why.contains("no pooling") && why.contains("embedding_type"),
        "{why}"
    );

    let named = serde_json::json!({ "input": "l t p u", "embedding_type": "cls" });
    let (status, body) = post_json_uri(&app, routes::V1_EMBEDDINGS, named).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(vector(&body, 0).len(), 32);

    let pair = serde_json::json!({ "text_1": "a", "text_2": "b" });
    let (status, body) = post_json_uri(&app, routes::V1_SCORE, pair).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn the_other_routes_treat_it_as_an_embedding_model() {
    let app = app("llama_embed_mean");
    let pair = serde_json::json!({ "text_1": "l t", "text_2": ["l t", "p u"] });
    let (status, body) = post_json_uri(&app, routes::V1_SCORE, pair).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["frink_score_kind"], "cosine_similarity");
    assert!((body["data"][0]["score"].as_f64().unwrap() - 1.0).abs() < 1e-5);

    let rerank = serde_json::json!({ "query": "l", "documents": ["t"] });
    let (status, body) = post_json_uri(&app, routes::V1_RERANK, rerank).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");

    let chat = serde_json::json!({ "messages": [{"role": "user", "content": "l"}] });
    let (status, body) = post_json_uri(&app, "/v1/chat/completions", chat).await;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
    let why = body["error"]["message"].as_str().unwrap();
    assert!(
        why.contains("embedding model") && why.contains("llama-embed"),
        "{why}"
    );

    let (_, models) = get_json(&app, routes::V1_MODELS).await;
    let entry = &models["data"][0];
    assert_eq!(entry["frink_model_kind"], "embedding");
    assert_eq!(entry["frink_tokenizer"], "gguf-spm");
    assert_eq!(entry["frink_pooling"], "MEAN");

    let content = serde_json::json!({ "content": "l t" });
    let (_, body) = post_json_uri(&app, routes::V1_TOKENIZE, content).await;
    assert_eq!(body["tokens"], serde_json::json!([1, 15, 23, 2]), "{body}");
    let ids = serde_json::json!({ "tokens": [15, 23] });
    let (_, body) = post_json_uri(&app, routes::V1_DETOKENIZE, ids).await;
    assert_eq!(body["content"], " l t", "{body}");
}

/// Each file's own pooling on the route is the library's vector, which
/// `frink-models` holds to libllama's: the window on either side, the
/// dense layers after the pooling and the width of the answer with it. A
/// pooling the request names takes the same way.
#[tokio::test]
async fn both_gemma_embeddings_answer_with_the_librarys_vectors() {
    const TEXT: &str = "l t p u a k m b";
    let last = ("gemma_embedding_last", Some("last"));
    let last2 = ("gemma_embedding2_last", Some("last"));
    for (served, named, same) in [
        ("gemma_embedding_mean", None, "gemma_embedding_mean"),
        ("gemma_embedding_cls", None, "gemma_embedding_cls"),
        (last.0, None, last.0),
        ("gemma_embedding_none", last.1, last.0),
        ("gemma_embedding_dense", None, "gemma_embedding_dense"),
        (
            "gemma_embedding_dense",
            Some("mean"),
            "gemma_embedding_dense",
        ),
        ("gemma_embedding2_mean", None, "gemma_embedding2_mean"),
        ("gemma_embedding2_cls", None, "gemma_embedding2_cls"),
        (last2.0, None, last2.0),
        ("gemma_embedding2_none", last2.1, last2.0),
    ] {
        let mut ask = serde_json::json!({ "input": TEXT });
        if let Some(named) = named {
            ask["embedding_type"] = named.into();
        }
        let (status, body) = post_json_uri(&app(served), routes::V1_EMBEDDINGS, ask).await;
        assert_eq!(status, StatusCode::OK, "{served}: {body}");
        let library = frink_models::EmbeddingModel::from_gguf_path(fixture(same)).unwrap();
        let want = library.embed(TEXT, true).unwrap();
        let off = far(&vector(&body, 0), &want);
        assert!(off < 1e-6, "{served} {named:?}: {off}");
    }
}
