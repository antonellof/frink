//! The routes behind the API key.

use super::*;

/// The axum pattern for one of the published path templates.
///
/// `frink_api::routes` writes placeholders in the OpenAPI style
/// because it is imported by clients that have never heard of this
/// server's router; axum 0.7 wants `:name`. Converting here keeps one
/// published spelling and one router spelling, and the test below fails
/// if they ever stop describing the same path.
///
/// This rewrites EVERY `{name}` it finds rather than one known
/// placeholder. The narrow version took `{request_id}` only, so the two
/// Responses templates were mounted with their braces intact and axum
/// read `{response_id}` as a literal segment: `GET /v1/responses/abc`
/// matched no route and got axum's bodiless 404 instead of the
/// handler's, and the one path that did match would have panicked on
/// `MissingPathParams`. Anything with a placeholder must go through
/// here.
/// Every route that sits behind `FRINK_API_KEY`, as ONE list.
///
/// Extracted because there were two of these: this one and a
/// hand-written copy in the test module, which had already drifted --
/// the test router was missing `/metrics`, `/cache/stats`, both rerank
/// spellings and half of `/admin`, so an HTTP test could pass against a
/// route the real server does not serve, or 404 on one it does. That is
/// this repo's dominant bug shape (two structures that must agree, with
/// nothing enforcing it) sitting inside the test harness, where it is
/// worst: it makes the tests agree with themselves.
///
/// `/health` is deliberately NOT here. It is the one route that must
/// stay reachable without a key, and it is registered separately for
/// that reason.
pub(crate) fn protected_routes(state: &Arc<AppState>) -> Router<Arc<AppState>> {
    use frink_api::routes;

    Router::new()
        .route(routes::V1_MODELS, get(list_models))
        // The Responses surface decodes tokens, so it sits behind the
        // same key as `/v1/chat/completions`: it must cost what
        // decoding tokens costs.
        .route(routes::V1_RESPONSES, post(responses::responses))
        .route(
            &axum_path(routes::V1_RESPONSE),
            get(responses::responses_get),
        )
        .route(
            &axum_path(routes::V1_RESPONSE_CANCEL),
            post(responses::responses_cancel),
        )
        .route(&axum_path(routes::SLOTS_ID), post(slots::post_slot))
        // llama-server's live listing and global properties. Behind the
        // key, as upstream puts every route but `/health` behind its
        // `--api-key`.
        .route(routes::SLOTS, get(slots::listing::get_slots))
        .route(routes::PROPS, get(props::get_props).post(props::post_props))
        .route(routes::V1_STATS, get(serving_stats))
        .route(routes::V1_REQUESTS, get(recent_requests))
        .route(routes::V1_CACHE_STATUS, get(cache_admin::cache_status))
        .route(routes::V1_CACHE_REBUILD, post(cache_admin::cache_rebuild))
        .route(routes::ADMIN_PREPARE_STOP, post(cache_admin::prepare_stop))
        .route(
            routes::LORA_ADAPTERS,
            get(lora::get_lora_adapters).post(lora::post_lora_adapters),
        )
        .route(routes::V1_CHAT_COMPLETIONS, post(chat_completions))
        // Behind the same key as the endpoint that started the work:
        // an unauthenticated caller must not be able to stop someone
        // else's generation by guessing at request ids.
        .route(routes::V1_CANCEL, post(cancel_generation))
        .route(
            routes::V1_CHAT_COMPLETIONS_CONTROL,
            post(control_generation),
        )
        // Reconnect and the polling fallback, both behind the same key
        // as the request that filled the buffer: the replay window holds
        // the model's output, so reading it must cost what producing it
        // cost.
        .route(&axum_path(routes::V1_STREAM), get(resume::resume))
        .route(&axum_path(routes::V1_STREAM_POLL), get(resume::poll))
        .route(routes::V1_MESSAGES, post(anthropic::messages))
        .route(
            routes::V1_MESSAGES_COUNT_TOKENS,
            post(anthropic::count_tokens),
        )
        .route(routes::V1_COMPLETIONS, post(openai_extra::completions))
        // llama.cpp's NATIVE completion endpoint, under both spellings
        // it mounts. Not an alias of the line above: different request
        // fields, a different response object, and a stream that ends
        // without `[DONE]`. See `crate::completion`.
        .route(routes::COMPLETION, post(completion::completion))
        .route(routes::COMPLETIONS, post(completion::completion))
        // llama.cpp's fill-in-the-middle, on the same serving path as
        // `/completion` once its prompt is assembled.
        .route(routes::INFILL, post(completion::infill::infill))
        .route(routes::V1_TOKENIZE, post(openai_extra::tokenize))
        .route(routes::V1_DETOKENIZE, post(openai_extra::detokenize))
        // llama.cpp's unprefixed spelling of the same two, on the SAME
        // handlers -- not copies. The `/v1/` prefix was frink's
        // invention (OpenAI has no tokenize endpoint), so every
        // llama.cpp client was getting a 404 that named nothing. Behind
        // the key with their twins: they read the loaded vocabulary.
        .route(routes::TOKENIZE, post(openai_extra::tokenize))
        .route(routes::APPLY_TEMPLATE, post(apply_template::apply_template))
        .route(routes::DETOKENIZE, post(openai_extra::detokenize))
        .route(routes::V1_EMBEDDINGS, post(embeddings::embeddings))
        // Cross-encoder reranking, under the `/v1` spelling Cohere and
        // Jina clients use and the unprefixed one llama.cpp mounts.
        // Same handler: this really is an alias, not a second dialect.
        .route(routes::V1_RERANK, post(rerank::rerank))
        // Both spellings on one handler, as `/tokenize` is.
        .route(routes::V1_SCORE, post(score::score))
        .route(routes::SCORE, post(score::score))
        .route(routes::RERANK, post(rerank::rerank))
        .route(routes::CACHE_STATS, get(cache_stats))
        .route(routes::METRICS, get(metrics))
        // The control surface. Registered inside `protected` on
        // purpose: these routes change what the server serves and write
        // to disk, so they get the same FRINK_API_KEY gate as /v1/*
        // and never the unauthenticated treatment /health has.
        .route(routes::ADMIN_MODELS, get(admin::models))
        .route(routes::ADMIN_MODELS_LOAD, post(admin::load_model))
        .route(routes::ADMIN_MODELS_UNLOAD, post(admin::unload_model))
        .route(
            routes::ADMIN_MODELS_DELETE,
            post(admin::delete::delete_model),
        )
        // Not under `/admin`: a scheduler that puts a server to sleep
        // between jobs is not administering it, and the clients that
        // call these routes expect them at the root.
        .route(routes::SLEEP, post(admin::sleep))
        .route(routes::WAKE_UP, post(admin::wake_up))
        .route(routes::IS_SLEEPING, get(admin::is_sleeping))
        .route(routes::ADMIN_DOWNLOAD, post(admin::download::download))
        .route(routes::ADMIN_TASKS, get(admin::tasks))
        .route(&admin::cancel_route(), post(admin::cancel_task))
        .route(routes::ADMIN_HOST, get(host::host))
        .route(routes::ADMIN_EXPERTS, get(admin::experts::experts))
        .route(routes::ADMIN_STATS, get(admin::stats))
        // Server-side conversation storage, mounted here so it inherits
        // the same key gate as the endpoint that generated the text it
        // stores. Routes and store both live in `conversations`.
        .merge(conversations::router())
        .merge(agent_sessions::routes(state))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BYTES))
}

/// The largest request body, llama-server's: it leaves cpp-httplib's
/// `CPPHTTPLIB_PAYLOAD_MAX_LENGTH` as it is. axum's own default is 2 MB,
/// which one photo in an `image_url` part passes.
pub(crate) const MAX_REQUEST_BYTES: usize = 100 * 1024 * 1024;

pub(crate) fn axum_path(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}').map(|c| open + c) else {
            break;
        };
        out.push_str(&rest[..open]);
        out.push(':');
        out.push_str(&rest[open + 1..close]);
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

/// llama.cpp's `POST /v1/chat/completions/control`: a chat stream that is
/// still thinking goes on to its answer.
pub(crate) async fn control_generation(
    State(state): State<Arc<AppState>>,
    Json(req): Json<frink_api::ChatControlRequest>,
) -> Response {
    if req.id.is_empty() {
        return invalid_request("missing completion id", "id").into_response();
    }
    if req.action != "reasoning_end" {
        let why = "unknown control action: the only one is `reasoning_end`";
        return invalid_request(why, "action").into_response();
    }
    let message = match state.cancels.end_thought(&req.id) {
        cancel::EndThought::Asked => "",
        cancel::EndThought::NotRunning => "no active completion for this id",
        cancel::EndThought::NotControlled => "reasoning control not enabled for this completion",
    };
    Json(frink_api::ChatControlResponse {
        success: message.is_empty(),
        message: message.to_string(),
    })
    .into_response()
}

/// `POST /v1/cancel` -- the explicit half of two-tier cancellation.
///
/// Answers `200` when a live generation was signalled and `404` when
/// the id names nothing that is running. That difference is the whole
/// point of the endpoint returning a body at all: "already finished"
/// and "stopped it" are both fine outcomes, but only one of them saved
/// any work, and a UI told `ok: true` for both will claim it stopped
/// something it did not.
pub(crate) async fn cancel_generation(
    State(state): State<Arc<AppState>>,
    Json(req): Json<frink_api::CancelGenerationRequest>,
) -> Response {
    let cancelled = state.cancels.cancel(&req.request_id);
    let status = if cancelled {
        StatusCode::OK
    } else {
        StatusCode::NOT_FOUND
    };
    let detail = if cancelled {
        "the generation was asked to stop; it ends at its next token".to_string()
    } else {
        "no generation with that request_id is running -- it has already \
         finished, was never issued, or was served by a path that does \
         not register for cancellation"
            .to_string()
    };
    (
        status,
        Json(frink_api::CancelGenerationResponse {
            request_id: req.request_id,
            cancelled,
            detail,
        }),
    )
        .into_response()
}
