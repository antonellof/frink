//! The routes that report on the server: health, models, stats, caches.

use super::*;

/// Liveness, readiness and capabilities in one cheap answer (see the
/// `health` module for why detection is a visible state rather than a
/// gap). Never behind auth or rate limiting, and never blocking: this is
/// the endpoint a supervisor asks when it is deciding whether to kill
/// the process.
pub(crate) async fn health(State(state): State<Arc<AppState>>) -> Response {
    let snapshot = state.detection.snapshot();
    let mut capabilities = snapshot.capabilities;
    let active = state.active();

    // Model-derived capabilities need no probing, so they are answered
    // even while backend detection is still running.
    capabilities.push(match active.as_deref() {
        // `unavailable` was defined in Phase 1 but unreachable, because
        // the server only bound the port after a successful load. With
        // `/admin/models/unload` it is a state a client can actually
        // observe, and it must not read as "loaded but synthetic".
        None => frink_api::Capability::unavailable(
            frink_api::health::capability::REAL_WEIGHTS,
            frink_api::health::reason::MODEL_NOT_LOADED,
            "No model is loaded. POST /admin/models/load with an id from GET /admin/models.",
        ),
        Some(active) if active.is_synthetic() => frink_api::Capability::unavailable(
            frink_api::health::capability::REAL_WEIGHTS,
            frink_api::health::reason::MODEL_NOT_LOADED,
            "Serving synthetic random weights: set FRINK_MODEL_PATH (or -m) to a real \
             checkpoint. Output from this model is noise.",
        ),
        // An encoder is real weights and is genuinely serving, so this
        // is `available` -- but a supervisor reading "serving X" and
        // then getting 501 from /v1/chat/completions learned nothing.
        // The detail says which endpoint this checkpoint is for.
        // NOT a hard-coded /v1/embeddings any more: a reranker is an
        // encoder too, and its pooling_type is RANK, which
        // /v1/embeddings refuses and /v1/rerank is for. See
        // `rerank::encoder_endpoints`, which `/v1/models` reads as well
        // so the two cannot disagree.
        Some(active) if active.encoder().is_some() => {
            let endpoints = active
                .encoder()
                .map(|e| encoder_endpoints(e))
                .unwrap_or_default();
            let served_by = match endpoints.is_empty() {
                true => "no endpoint in this build serves it".to_string(),
                false => format!("served by {}", endpoints.join(" and ")),
            };
            frink_api::Capability::available(
                frink_api::health::capability::REAL_WEIGHTS,
                format!(
                    "Serving the real embedding checkpoint '{}'. This is an ENCODER, \
                     {served_by}; generation endpoints refuse it.",
                    active.name(),
                ),
            )
        }
        Some(active) => frink_api::Capability::available(
            frink_api::health::capability::REAL_WEIGHTS,
            format!("Serving the real checkpoint '{}'.", active.name()),
        ),
    });
    capabilities.push(if active.as_ref().is_some_and(|a| a.batcher.is_some()) {
        frink_api::Capability::available(
            frink_api::health::capability::CONTINUOUS_BATCHING,
            "Concurrent requests share one batched decode step.",
        )
    } else if state.metal_private_decode_gate.is_some() {
        frink_api::Capability::unavailable(
            frink_api::health::capability::CONTINUOUS_BATCHING,
            frink_api::health::reason::DISABLED,
            "Off; private Metal decodes serialize (one at a time). Set --parallel N, --cont-batching or FRINK_CONTINUOUS_BATCHING=1 for parallel serving.",
        )
    } else {
        frink_api::Capability::unavailable(
            frink_api::health::capability::CONTINUOUS_BATCHING,
            frink_api::health::reason::DISABLED,
            "Off; set FRINK_CONTINUOUS_BATCHING=1 (incompatible with a KV pool or prefix cache).",
        )
    });

    let last_request_ms = state
        .last_request_ms
        .load(std::sync::atomic::Ordering::Relaxed);
    let uptime = state.started_at.elapsed();
    // Readiness is "can this server generate", and with nothing loaded
    // it cannot -- so `unavailable` (503) wins over whatever the backend
    // probe concluded. Phase 1 defined this state but nothing could
    // reach it, because the process only bound the port after a
    // successful load; `/admin/models/unload` makes it reachable, and a
    // 200 `ready` here would tell a supervisor to send traffic that is
    // guaranteed to 503.
    let health_state = if active.is_none() {
        frink_api::HealthState::Unavailable
    } else {
        snapshot.state
    };
    let body = frink_api::HealthResponse {
        state: health_state,
        reason: match health_state {
            frink_api::HealthState::Ready => None,
            frink_api::HealthState::Unavailable => {
                Some(frink_api::health::reason::MODEL_NOT_LOADED.to_string())
            }
            frink_api::HealthState::Detecting => {
                Some(frink_api::health::reason::DETECTING.to_string())
            }
        },
        detail: match health_state {
            frink_api::HealthState::Ready => None,
            frink_api::HealthState::Unavailable => Some(
                "No model is loaded. POST /admin/models/load with an id from GET /admin/models."
                    .to_string(),
            ),
            frink_api::HealthState::Detecting => {
                Some("Probing available compute backends.".to_string())
            }
        },
        model: active
            .as_deref()
            .map(|active| frink_api::health::ModelSummary {
                id: active.name().to_string(),
                tokenizer: active.tokenizer_kind().to_string(),
                synthetic_weights: active.is_synthetic(),
            }),
        capabilities,
        version: env!("CARGO_PKG_VERSION").to_string(),
        pid: std::process::id(),
        uptime_seconds: uptime.as_secs_f64(),
        server_time_unix_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis().min(u64::MAX as u128) as u64)
            .unwrap_or(0),
        last_request_age_seconds: (last_request_ms > 0)
            .then_some(uptime.as_secs_f64() - (last_request_ms as f64 / 1000.0))
            .map(|age| age.max(0.0)),
    };

    let status =
        StatusCode::from_u16(body.state.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(body)).into_response()
}

pub(crate) async fn list_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    // OpenAI's `/v1/models` lists what can be *used* right now, which
    // after an unload is nothing. The inventory of what is on disk is a
    // different question and lives at `/admin/models`.
    let Some(active) = state.active() else {
        return Json(serde_json::json!({ "object": "list", "data": [] }));
    };
    let mut model_entry = serde_json::json!({
        "id": active.name(),
        "object": "model",
        "frink_synthetic_weights": active.is_synthetic(),
        "frink_tokenizer": active.tokenizer_kind(),
    });
    // An encoder is listed -- it IS what is loaded, and a client asking
    // "what can I use" must be told about it -- but it is listed as
    // what it is. `frink_endpoints` is the machine-readable half of
    // the 501 a generation route would answer with: a client that reads
    // it never has to send the request to find out.
    if let Some(encoder) = active.encoder() {
        model_entry["frink_model_kind"] = serde_json::json!("embedding");
        model_entry["frink_endpoints"] = serde_json::json!(encoder_endpoints(encoder));
        model_entry["frink_n_embd"] = serde_json::json!(encoder.n_embd());
        model_entry["frink_pooling"] = serde_json::json!(encoder.pooling_type().name());
        model_entry["frink_context_length"] = serde_json::json!(encoder.n_ctx_train());
    }
    // Which reasoning gears this checkpoint really has, learned by
    // probing its own template at load. A checkpoint that says nothing
    // about thinking carries NEITHER field rather than an empty list:
    // an empty list reads as "asked, and it has no gears", which is a
    // different claim from "this is not a reasoning model". An encoder
    // is not asked at all, for the same reason -- it has no template to
    // probe, and `ThinkGears::default()` would be an invented answer.
    if let Some(model) = active.generative_opt() {
        let parser_configured = active.reasoning_format().is_some();
        let gears = model.chat_template().think_gears(parser_configured);
        if !gears.is_empty() {
            model_entry["supported_reasoning_efforts"] = serde_json::json!(gears.supported);
            if let Some(default) = &gears.default {
                model_entry["default_reasoning_effort"] = serde_json::json!(default);
            }
            // What to SEND for each gear, so a client selects one without
            // knowing that "off" is two booleans and "high" is a string.
            model_entry["reasoning_effort_kwargs"] = serde_json::json!(gears.kwargs);
            // Whether any gear really turns thinking off. Without a
            // switch, `none` is the template's lowest effort and the
            // model may still think at it (Inkling, #745).
            model_entry["thinking_off_switch"] = serde_json::json!(gears.off_switch);
        }
    }
    if let Some(mcp) = &state.mcp {
        model_entry["frink_mcp"] = mcp.models_metadata();
    }
    Json(serde_json::json!({
        "object": "list",
        "data": [model_entry]
    }))
}

/// `GET /v1/stats`: what is happening *now*.
///
/// Distinct from `/admin/stats`, which is the historical ring. The two
/// throughput figures come from sliding windows, so an idle server
/// reports 0 rather than the rate it managed while it was busy -- a
/// cumulative average never comes back down, and a status bar showing
/// one is reporting the past as the present. Both decode paths feed
/// them (`crate::stats::ServingFeed`): prompt tokens computed, stamped
/// at the start of the work, and completion tokens as each is committed.
///
/// `active`, `completed` and `aborted` are the live counters, kept at
/// `run_generation_emit` for every generation, streamed or not: in
/// flight, answered, answered after a cancel. A generation that ended in
/// an error is none of them. The token totals are the ring's, summed
/// from each finished request's usage.
///
/// Latency is the ring's p95, nearest-rank, so it names a request that
/// really took that long. Both it and the mean time-to-first-token are
/// `null` rather than `0` when nothing can be said: a non-streamed
/// request has no TTFT, and averaging those in as zero would make the
/// server look faster the fewer clients stream.
pub(crate) async fn serving_stats(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let now_ms = state.serving.now_ms();
    // Read out and released at once: every decode path takes this lock
    // per committed token, and nothing below should hold it while it
    // takes the pool and footprint locks.
    let (decode_tps, prefill_tps, in_flight, completed, aborted) = {
        let mut serving = state.serving.lock();
        (
            serving.decode_tokens_per_second(now_ms),
            serving.prefill_tokens_per_second(now_ms),
            serving.active(),
            serving.completed(),
            serving.aborted(),
        )
    };
    let active = state.active();
    Json(serde_json::json!({
        "model": active.as_ref().map(|a| a.name()),
        "state": state
            .maintenance
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .state()
            .as_str(),
        "uptime_s": state.uptime().as_secs(),
        "throughput": {
            "decode_tps": (decode_tps * 10.0).round() / 10.0,
            "prefill_tps": (prefill_tps * 10.0).round() / 10.0,
        },
        "requests": {
            "active": in_flight,
            "completed": completed,
            "aborted": aborted,
            "p95_ms": state.stats.p95_duration_ms(),
            "ttft_mean_ms": state.stats.ttft_mean_ms(),
            "prompt_tokens_total": state.stats.tokens_prompt_total(),
            "completion_tokens_total": state.stats.tokens_generated_total(),
        },
        // Served here so a status bar tracking throughput and pressure
        // makes ONE request rather than two. Upstream stamps the same
        // gauges on every reply of the batch; frink does not, because
        // the reply shapes here are OpenAI's and Anthropic's and a pool
        // gauge on a `chat.completion` is a field no client asked for.
        "pools": cache_admin::pool_gauges(&state),
        // What the engine is REALLY using, beside the budget it was
        // sized against. `null` when no live figure can be read.
        "memory": cache_admin::footprint_json(&state),
    }))
}

#[derive(Deserialize)]
pub(crate) struct RequestsQuery {
    #[serde(default)]
    pub(crate) since: u64,
    #[serde(default = "default_requests_limit")]
    pub(crate) limit: usize,
}

pub(crate) fn default_requests_limit() -> usize {
    stats::MAX_PAGE
}

/// `GET /v1/requests?since=&limit=`: an incremental page of the ring.
///
/// The cursor is all-time, so a poller that keeps up reads each row
/// exactly once and never re-reads. `missed` is the honest half: rows
/// that existed and were evicted before this poll could see them. A
/// client polling slower than the server finishes requests needs to
/// know that, rather than have it hidden by a shorter page.
pub(crate) async fn recent_requests(
    State(state): State<Arc<AppState>>,
    axum::extract::Query(q): axum::extract::Query<RequestsQuery>,
) -> Json<serde_json::Value> {
    let (rows, cursor, missed) = state.stats.page(q.since, q.limit);
    Json(serde_json::json!({
        "requests": rows,
        "next_cursor": cursor,
        "missed": missed,
        "total": state.stats.recorded_total(),
    }))
}

#[derive(Serialize)]
pub(crate) struct CombinedCacheStats {
    pub(crate) response_cache: response_cache::CacheStats,
    /// `None` when `FRINK_PREFIX_CACHE_ENTRIES` isn't set.
    pub(crate) prefix_cache: Option<frink_models::PrefixCacheStats>,
}

pub(crate) async fn cache_stats(State(state): State<Arc<AppState>>) -> Json<CombinedCacheStats> {
    Json(CombinedCacheStats {
        response_cache: lock_cache(&state.response_cache).stats(),
        prefix_cache: state
            .prefix_cache
            .as_ref()
            .map(|pc| pc.lock().unwrap_or_else(|p| p.into_inner()).stats()),
    })
}
