//! `-c` on the dedicated engines (#1129), through the activation `main`
//! runs: the limit is in `/props`, a prompt past it is refused before it
//! is read, and a request that fits is answered with the room left.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;

use crate::loaded::{ActiveModel, LoadId};
use crate::response_cache::ResponseCache;
use crate::tests::{
    get_json_uri, post_json_uri, test_app_with_state, test_model_full_byte_vocab, test_state,
};

#[tokio::test]
async fn every_dedicated_engine_holds_a_request_to_its_context() {
    for name in ["qwen4exp_q8", "deepseek4_q8", "glm5_next_q8", "inkling2"] {
        let path = format!(
            "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let loaded = crate::model::load_from_path(&path).expect("the fixture loads");
        let file = frink_gguf::ShardedGguf::open(&path).unwrap();
        let arch = file.metadata_str("general.architecture").unwrap();
        let trained = file.metadata_u64(&format!("{arch}.context_length"));
        let trained = trained.expect("the file says its context") as usize;
        let (loaded, batcher, ceiling) =
            crate::activate_loaded_model(loaded.model, true, Some(&path), None, None, None);
        assert_eq!(
            ceiling.as_ref().and_then(|c| c.limit()),
            Some(trained),
            "{name}"
        );

        let state = test_state(
            test_model_full_byte_vocab(),
            ResponseCache::new(4, Duration::from_secs(60)),
        );
        state.swap_active(Some(Arc::new(ActiveModel {
            load: LoadId::next(),
            id: None,
            loaded,
            batcher,
            ceiling,
            checkpoint_path: Some(PathBuf::from(&path)),
            sampling: Default::default(),
        })));
        let app = test_app_with_state(Arc::new(state));

        let (_, props) = get_json_uri(&app, "/props").await;
        assert_eq!(
            props["default_generation_settings"]["n_ctx"], trained,
            "{name}"
        );

        let ask = |prompt: String, max_tokens: usize| {
            serde_json::json!({"model": "m", "prompt": prompt, "max_tokens": max_tokens,
                               "temperature": 0.0, "ignore_eos": true})
        };
        let (status, body) =
            post_json_uri(&app, "/v1/completions", ask("a b ".repeat(trained), 1)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {body}");
        assert_eq!(
            body["error"]["code"], "context_length_exceeded",
            "{name}: {body}"
        );

        let (status, body) =
            post_json_uri(&app, "/v1/completions", ask("hi".into(), 10 * trained)).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(body["usage"]["total_tokens"], trained, "{name}: {body}");
    }
}
