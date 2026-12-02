//! The final check on a `response_format: {"type": "json_object"}`
//! answer: the text must parse as a JSON object.
//!
//! The constraint itself is a grammar, the one llama.cpp builds for the
//! schema `{"type": "object"}` (`crate::grammar_request`), so a
//! generation that ran to its own end is an object by construction.
//! What this still catches is an answer cut short of that end, by
//! `max_tokens` or a stop string, which is a 400 here rather than a
//! truncated object served with a 200.

use axum::http::StatusCode;
use axum::Json;

use crate::ApiError;

pub(crate) fn validate_json_object_output(text: &str) -> Result<(), ApiError> {
    let trimmed = text.trim();
    let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": format!(
                        "response_format json_object: model output is not valid JSON ({e})"
                    )
                }
            })),
        )
    })?;
    if !value.is_object() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": "response_format json_object: model output must be a JSON object"
                }
            })),
        ));
    }
    Ok(())
}
