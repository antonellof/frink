//! A projector that arrives with `/admin/models/load`, not at startup.

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use serde_json::json;

use super::{fixture, image_backend_refusal, png_data_uri};
use crate::tests::{get_json_uri, post_json_uri, test_app_with_state, test_state};

fn state() -> Arc<crate::AppState> {
    Arc::new(test_state(
        crate::tests::test_model_full_byte_vocab(),
        crate::ResponseCache::new(4, Duration::from_secs(60)),
    ))
}

fn load(state: &Arc<crate::AppState>, name: &str, mmproj: Option<&str>) {
    let task = state.tasks.create(frink_api::TaskKind::Load, name);
    crate::admin::run_load_task(
        Arc::clone(state),
        task,
        name.into(),
        fixture(name),
        mmproj.map(fixture),
    );
}

fn sees(state: &crate::AppState) -> Option<bool> {
    let active = state.active()?;
    Some(active.generative_opt()?.has_vision())
}

/// A load that names a projector serves images, and one that does not
/// serves none, whatever was loaded before it.
#[test]
fn a_load_that_names_a_projector_reads_images() {
    if image_backend_refusal().is_some() {
        return;
    }
    let state = state();
    load(
        &state,
        "qwen3vl_text_tiny.gguf",
        Some("qwen3vl_mmproj_tiny.gguf"),
    );
    assert!(
        state.last_load_error().is_none(),
        "{:?}",
        state.last_load_error()
    );
    assert_eq!(sees(&state), Some(true));
    load(&state, "qwen3vl_text_tiny.gguf", None);
    assert_eq!(sees(&state), Some(false));
}

/// Another model's projector refuses the whole load, as it refuses to
/// start the server, and the model that was serving goes on.
#[test]
fn a_load_with_another_models_projector_is_refused() {
    if image_backend_refusal().is_some() {
        return;
    }
    let state = state();
    let before = state.active().unwrap();
    load(
        &state,
        "qwen3vl_text_tiny.gguf",
        Some("qwen2vl_mmproj_tiny.gguf"),
    );
    let (_, why) = state.last_load_error().expect("refused");
    assert!(why.contains("not this model's"), "{why}");
    assert!(Arc::ptr_eq(&before, &state.active().unwrap()));
}

/// A model put to sleep wakes with the projector it was loaded with.
#[tokio::test]
async fn a_model_wakes_with_its_projector() {
    if image_backend_refusal().is_some() {
        return;
    }
    let state = state();
    load(
        &state,
        "qwen3vl_text_tiny.gguf",
        Some("qwen3vl_mmproj_tiny.gguf"),
    );
    let app = test_app_with_state(Arc::clone(&state));
    let (status, body) = post_json_uri(&app, frink_api::routes::SLEEP, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(sees(&state), None);
    let (status, body) = post_json_uri(&app, frink_api::routes::WAKE_UP, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    for _ in 0..600 {
        if state.active().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(sees(&state), Some(true), "{:?}", state.last_load_error());
    let (_, props) = get_json_uri(&app, frink_api::routes::PROPS).await;
    assert_eq!(props["modalities"]["vision"], true, "{props}");
}

/// A photo in a request is more than axum's own 2 MB body limit;
/// llama-server takes 100 MB.
#[tokio::test]
async fn a_request_of_several_megabytes_is_read() {
    let app = crate::tests::test_app();
    let image = png_data_uri("small");
    let padding = "a".repeat(3 << 20);
    let body = json!({"model": "m", "user": padding, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image}},
    ]}]});
    let (status, body) = post_json_uri(&app, "/v1/chat/completions", body).await;
    // The refusal of an image with no projector: the body was read.
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
}
