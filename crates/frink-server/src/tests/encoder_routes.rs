//! `/v1/embeddings` and `/v1/rerank` over the encoders whose vocabulary is
//! not WordPiece. The vectors and the scores are the library's, which
//! `frink-models/tests/{modern_bert,nomic_bert_moe,t5}_graphs.rs` hold to
//! llama.cpp's.

use super::embedding_routes::{app, far, fixture, vector};
use super::*;
use frink_api::routes;
use frink_models::EmbeddingModel;

#[tokio::test]
async fn each_pooling_answers_with_the_librarys_vector() {
    const TEXT: &str = "ab c d ab  e";
    for (served, named, same) in [
        ("modern_bert_mean", None, "modern_bert_mean"),
        ("modern_bert_cls", None, "modern_bert_cls"),
        ("modern_bert_last", None, "modern_bert_last"),
        ("modern_bert_mmbert", None, "modern_bert_mmbert"),
        ("nomic_bert_moe_mean", None, "nomic_bert_moe_mean"),
        ("nomic_bert_moe_cls", None, "nomic_bert_moe_cls"),
        ("nomic_bert_moe_last", None, "nomic_bert_moe_last"),
        ("nomic_bert_moe_none", Some("last"), "nomic_bert_moe_last"),
        ("bert_xlmr_mean", None, "bert_xlmr_mean"),
        ("t5encoder_mean", None, "t5encoder_mean"),
        ("t5encoder_cls", None, "t5encoder_cls"),
        ("t5encoder_last", None, "t5encoder_last"),
        ("t5encoder_none", Some("mean"), "t5encoder_mean"),
    ] {
        let mut ask = serde_json::json!({ "input": TEXT });
        if let Some(named) = named {
            ask["embedding_type"] = named.into();
        }
        let (status, body) = post_json_uri(&app(served), routes::V1_EMBEDDINGS, ask).await;
        assert_eq!(status, StatusCode::OK, "{served}: {body}");
        let library = EmbeddingModel::from_gguf_path(fixture(same)).unwrap();
        let off = far(&vector(&body, 0), &library.embed(TEXT, true).unwrap());
        assert!(off < 1e-6, "{served} {named:?}: {off}");
    }
}

#[tokio::test]
async fn a_reranker_scores_each_document_with_its_head() {
    let documents = ["d e ab", "k", "q r"];
    for name in ["modern_bert_rank", "modern_bert_rank_cls", "bert_xlmr_rank"] {
        let app = app(name);
        let ask = serde_json::json!({ "query": "ab c", "documents": documents });
        let (status, body) = post_json_uri(&app, routes::V1_RERANK, ask).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        let m = EmbeddingModel::from_gguf_path(fixture(name)).unwrap();
        for i in 0..3 {
            let hit = &body["results"][i];
            let at = hit["index"].as_u64().unwrap() as usize;
            let pair = m.rerank_input("ab c", documents[at]).unwrap();
            let off =
                hit["relevance_score"].as_f64().unwrap() as f32 - m.rerank_score(&pair).unwrap();
            assert!(off.abs() < 1e-6, "{name} {at}: {off}");
        }
        let input = serde_json::json!({ "input": "ab c" });
        let (status, body) = post_json_uri(&app, routes::V1_EMBEDDINGS, input).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {body}");
    }
}

/// llama-server starts over a T5 file and answers without its prompt.
#[test]
fn an_encoder_decoder_is_refused_by_name() {
    let Err(err) = crate::model::load_gguf_file(&fixture("t5")) else {
        panic!("served")
    };
    let err = err.to_string();
    assert!(err.contains("is an encoder-decoder"), "{err}");
}
