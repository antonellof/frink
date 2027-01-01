//! Every failure as an HTTP answer.

use super::*;

pub(crate) type ApiError = (StatusCode, Json<serde_json::Value>);

/// A field the server understands but this value of which it cannot
/// serve. Distinct from [`unsupported_feature`] (501, "frink does not
/// implement this") -- a 400 says the request itself is wrong, which is
/// the difference between a client retrying elsewhere and a client
/// fixing its own body.
pub(crate) fn invalid_request(message: &str, param: &str) -> ApiError {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({"error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": null,
        }})),
    )
}

pub(crate) fn unsupported_feature(message: &str) -> ApiError {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(serde_json::json!({"error": {"message": message, "type": "unsupported"}})),
    )
}

pub(crate) fn decode_error_response(e: generate::DecodeError) -> ApiError {
    let status = match e {
        generate::DecodeError::TokenOutOfVocab { .. }
        | generate::DecodeError::TooManyChoices { .. } => StatusCode::BAD_REQUEST,
        // Well-formed, and this deployment cannot serve it: 501, the
        // same answer `crate::unimplemented_fields` gives a field this
        // server does not implement.
        generate::DecodeError::Unsupported(_) => StatusCode::NOT_IMPLEMENTED,
        // The request is bigger than the server can ever serve. That
        // is a property of the request, so it is the client's 400 --
        // answering 503 would send it into a retry loop that cannot
        // succeed.
        generate::DecodeError::KvBudgetExceeded { .. } => StatusCode::BAD_REQUEST,
        // Not the client's fault, and true of the exact same request a
        // moment later once capacity frees up -- 503, not 400. The
        // `Retry-After` header these need is stamped centrally by
        // `limits::retry_after`; see that function for why it lives in a
        // layer rather than here.
        generate::DecodeError::KvPoolExhausted
        | generate::DecodeError::PrefixEvicted
        | generate::DecodeError::QueueFull { .. } => StatusCode::SERVICE_UNAVAILABLE,
        // The caller's grammar against this model's vocabulary, and
        // nothing about the server's load: the same body fails the same
        // way on an idle box, so 400 rather than 503.
        generate::DecodeError::GrammarConstraint { .. } => StatusCode::BAD_REQUEST,
        // Meant to be unreachable -- the route refuses the family with
        // a 501 before rendering -- and a 500 when it is not, because
        // then it is this server's decode path that skipped a seam.
        generate::DecodeError::ReasoningBudget { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        generate::DecodeError::DeviceFailed(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    tracing::warn!("decode error: {e}");
    let mut body = serde_json::json!({"error": {"message": e.to_string()}});
    // A refusal against a ceiling names the ceiling and both sides of
    // the arithmetic. "Out of memory" (or a bare 400) tells a caller
    // that something did not fit; it does not tell them whether to
    // shorten the prompt or to run a bigger box, and those are the only
    // two actions available.
    if let generate::DecodeError::KvBudgetExceeded {
        binding,
        estimated_bytes,
        limit_bytes,
        positions,
        positions_limit,
        ..
    } = &e
    {
        body["error"]["type"] = serde_json::json!("invalid_request_error");
        body["error"]["code"] = serde_json::json!(binding);
        body["error"]["binding"] = serde_json::json!(binding);
        body["error"]["estimated_bytes"] = serde_json::json!(estimated_bytes);
        body["error"]["limit_bytes"] = serde_json::json!(limit_bytes);
        body["error"]["positions"] = serde_json::json!(positions);
        body["error"]["positions_limit"] = serde_json::json!(positions_limit);
    }
    // The header carries the same hint (stamped by `limits::retry_after`);
    // repeating it in the body is for clients that read JSON and never
    // look at headers, which is most of them.
    if let Some(secs) = e.retry_after_secs() {
        body["error"]["retry_after_seconds"] = serde_json::json!(secs);
    }
    (status, Json(body))
}

/// An encoder's error: the model's fault where its numbers left their range
/// (#1205), and otherwise whatever `request` makes of it.
pub(crate) fn embed_error_response(
    e: frink_models::EmbedError,
    request: impl FnOnce(String) -> ApiError,
) -> ApiError {
    match e {
        frink_models::EmbedError::Unusable(why) => unusable_vector(why),
        other => request(other.to_string()),
    }
}

pub(crate) fn unusable_vector(why: frink_models::sampling::usable_row::UnusableVector) -> ApiError {
    tracing::warn!("{why}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({"error": {"message": why.to_string(), "type": "server_error"}})),
    )
}

pub(crate) fn join_error_response(e: tokio::task::JoinError) -> ApiError {
    tracing::error!("generation task panicked: {e}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({"error": {"message": "internal error during generation"}})),
    )
}
