//! LoRA adapters in the server: the two routes, the per-request `lora`
//! field, and the one rule that keeps a scale change from racing a
//! generation that is reading the scales.
//!
//! **What llama.cpp does.** The server holds one list of adapters with
//! a scale each (`params_base.lora_adapters`); `POST /lora-adapters`
//! replaces the scales (`server-context.cpp:2705-2711`); a request may
//! carry its own `lora: [{id, scale}]`, which becomes THAT request's
//! list with every unnamed adapter at 0 (`construct_lora_list`,
//! `:1721-1732`); and the scheduler never co-batches two slots whose
//! lists differ (`are_lora_equal`, `:425`), setting the batch's list on
//! the context once per batch (`:2838`).
//!
//! **What frink does.** An adapter's scale is one atomic shared by
//! every projection it decorates (`frink_core::weight_matrix::
//! LoraScale`), read at apply time. So "the scales" are process state
//! rather than a per-slot list, and the equivalent of not co-batching
//! is a reader/writer gate: every generation holds a read lease for
//! its whole run, a `POST /lora-adapters` takes the write side, and a
//! request whose `lora` field asks for scales that differ from the
//! current ones takes the write side too -- waits for the generations
//! in flight, sets the scales, runs alone, and restores them. A
//! request whose `lora` field names exactly the current scales is an
//! ordinary reader, which is the common case for a client that always
//! sends the field.
//!
//! The gate is a `std::sync::RwLock` because both sides are taken on a
//! blocking thread (`run_generation_emit` runs under `spawn_blocking`;
//! the POST handler moves onto one), and a process-wide static rather
//! than a field because the server serves one model at a time and a
//! lease restores through the `Arc<Decoder>` it captured, so a swap
//! during a lease cannot restore the wrong decoder's scales.
//!
//! **Configuration.** `--lora` / `--lora-scaled` are lowered to
//! `FRINK_LORA` (comma-separated `path:scale`) by `cli.rs`, as every
//! server flag is, and `--lora-init-without-apply` to
//! `FRINK_LORA_INIT_WITHOUT_APPLY=1`, which loads every adapter at
//! scale 0 until a `POST` says otherwise. The env is read at every
//! model load, so `/admin/models/load` attaches the same adapters to
//! the next checkpoint or refuses it by name.

use std::sync::{Arc, RwLock};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use frink_api::{LoraAdapterInfo, LoraApplyResponse, LoraScaleRequest};
use frink_gguf::TensorSource;
use frink_models::lora_attach::LoraSpec;
use frink_models::Decoder;

use crate::{invalid_request, unsupported_feature, ApiError, AppState, Model};

/// Comma-separated `path:scale` specs, what `--lora` / `--lora-scaled`
/// lower to.
pub(crate) const ENV_SPECS: &str = "FRINK_LORA";

/// `1` to load every adapter at scale 0 (`--lora-init-without-apply`).
pub(crate) const ENV_INIT_WITHOUT_APPLY: &str = "FRINK_LORA_INIT_WITHOUT_APPLY";

/// The specs the environment names, in order.
pub(crate) fn specs_from_env() -> anyhow::Result<Vec<LoraSpec>> {
    match std::env::var(ENV_SPECS) {
        Ok(raw) => parse_specs(&raw),
        Err(_) => Ok(Vec::new()),
    }
}

/// `FRINK_LORA`'s value: comma-separated `path:scale`.
fn parse_specs(raw: &str) -> anyhow::Result<Vec<LoraSpec>> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| LoraSpec::parse_scaled(s).map_err(|e| anyhow::anyhow!("{ENV_SPECS}: {e}")))
        .collect()
}

fn init_without_apply() -> bool {
    std::env::var(ENV_INIT_WITHOUT_APPLY).is_ok_and(|v| v == "1")
}

/// Attaches the environment's adapters to a freshly loaded decoder.
/// Called by `model.rs` right after `Decoder::from_gguf*`, so a
/// checkpoint the adapters do not fit never becomes the active model.
pub(crate) fn attach_from_env(
    decoder: &mut Decoder,
    base: &impl TensorSource,
) -> anyhow::Result<()> {
    let specs = specs_from_env()?;
    if specs.is_empty() {
        return Ok(());
    }
    decoder
        .attach_lora_specs(base, &specs)
        .map_err(|e| anyhow::anyhow!("lora: {e}"))?;
    if init_without_apply() {
        decoder
            .set_lora_scales(&[])
            .map_err(|e| anyhow::anyhow!("lora: {e}"))?;
        tracing::info!(
            "{} adapter(s) loaded at scale 0 ({ENV_INIT_WITHOUT_APPLY}); apply them with \
             POST /lora-adapters",
            specs.len()
        );
    }
    Ok(())
}

/// The dedicated engines do not go through `Decoder`, and a flag that
/// is accepted must reach the thing it names.
pub(crate) fn refuse_env_for_engine(engine: &str) -> anyhow::Result<()> {
    if specs_from_env()?.is_empty() {
        return Ok(());
    }
    anyhow::bail!(
        "{ENV_SPECS} (--lora) is not implemented for the {engine} engine: only the generic \
         decoder attaches adapters; refusing rather than serving the base weights"
    )
}

// --- the gate --------------------------------------------------------

static GATE: RwLock<()> = RwLock::new(());

/// Held, never read: the guard IS the lease.
enum Guard {
    Read(
        #[expect(dead_code, reason = "held for its drop")] std::sync::RwLockReadGuard<'static, ()>,
    ),
    Write(
        #[expect(dead_code, reason = "held for its drop")] std::sync::RwLockWriteGuard<'static, ()>,
    ),
}

/// Held for the whole of one generation (or one `POST`). Dropping it
/// releases the gate and, for a request that overrode the scales,
/// puts the previous ones back.
pub(crate) struct LoraLease {
    _guard: Guard,
    restore: Option<(Arc<Decoder>, Vec<f32>)>,
}

impl Drop for LoraLease {
    fn drop(&mut self) {
        if let Some((decoder, previous)) = self.restore.take() {
            let scales: Vec<(usize, f32)> = previous.into_iter().enumerate().collect();
            // The ids were this decoder's own a moment ago, so the only
            // way this fails is a decoder with fewer adapters than the
            // lease captured, which cannot happen: adapters are attached
            // at load and never removed.
            let _ = decoder.set_lora_scales(&scales);
        }
    }
}

/// Take the gate for one generation. `scales`, when present, is the
/// FULL per-id vector the generation must run under
/// ([`resolve_request`]). When it is what is already applied the lease
/// is shared; otherwise it is exclusive, sets the scales, and restores
/// them on drop. Blocking: call it on the generation's own thread.
pub(crate) fn lease(model: &Model, scales: Option<&[f32]>) -> LoraLease {
    let shared = || LoraLease {
        _guard: Guard::Read(GATE.read().unwrap_or_else(|e| e.into_inner())),
        restore: None,
    };
    let Some(want) = scales else {
        return shared();
    };
    let Model::Gguf(g) = model else {
        // `resolve_request` refused this combination before the
        // generation started.
        return shared();
    };
    // Read under the shared side first: the common case is a request
    // that names what is already applied, and it must not queue behind
    // the readers it could have joined.
    let read = GATE.read().unwrap_or_else(|e| e.into_inner());
    if g.decoder.lora_scales() == want {
        return LoraLease {
            _guard: Guard::Read(read),
            restore: None,
        };
    }
    drop(read);
    let guard = GATE.write().unwrap_or_else(|e| e.into_inner());
    let previous = g.decoder.lora_scales();
    let scales: Vec<(usize, f32)> = want.iter().copied().enumerate().collect();
    // Validated against this decoder by `resolve_request`.
    let _ = g.decoder.set_lora_scales(&scales);
    LoraLease {
        _guard: Guard::Write(guard),
        restore: Some((Arc::clone(&g.decoder), previous)),
    }
}

/// The scales in force between requests that override them, or `None` for
/// a model with no adapter. Waits for such a request to end.
pub(crate) fn applied(model: &Model) -> Option<Vec<f32>> {
    let _read = GATE.read().unwrap_or_else(|e| e.into_inner());
    let scales = model.gguf_decoder()?.lora_scales();
    (!scales.is_empty()).then_some(scales)
}

/// Resolves a request's `lora` field against the model into the FULL
/// per-id scale vector the generation runs under: the request's own
/// (unnamed adapters at 0) when it sent one, else the scales currently
/// applied. `None` only when the model holds no adapter at all.
///
/// Always the effective vector rather than "only when it differs",
/// because the response cache keys on it: a `POST /lora-adapters`
/// between two identical requests changes the answer, and a key that
/// could not see the current scales would serve the first answer to
/// the second request.
///
/// Refuses, rather than ignoring as upstream does, an id no loaded
/// adapter has; and refuses the field on a model that holds no
/// adapters at all, because a client naming an adapter deserves to
/// hear there is none.
pub(crate) fn resolve_request(
    model: &Model,
    requested: Option<&[LoraScaleRequest]>,
) -> Result<Option<Vec<f32>>, ApiError> {
    let Model::Gguf(g) = model else {
        return match requested {
            Some(_) => Err(unsupported_feature(
                "`lora` is only served by the generic decoder; this checkpoint runs on a \
                 dedicated engine that attaches no adapters",
            )),
            None => Ok(None),
        };
    };
    let n = g.decoder.lora_adapters.len();
    let current = || (n > 0).then(|| g.decoder.lora_scales());
    let Some(requested) = requested else {
        return Ok(current());
    };
    if requested.is_empty() {
        // `"lora": []` is what a stock llama.cpp client sends when it
        // has nothing to say, and upstream reads it as "the server's
        // own list" (`launch_slot_with_task`, `server-context.cpp:
        // 1736-1750`: only a NON-empty list builds a per-request one).
        return Ok(current());
    }
    if n == 0 {
        return Err(invalid_request(
            "`lora` names an adapter but none is loaded (start the server with --lora)",
            "lora",
        ));
    }
    let mut want = vec![0f32; n];
    for entry in requested {
        if entry.id >= n {
            return Err(invalid_request(
                &format!(
                    "lora adapter id {} is out of range: {n} adapter(s) loaded",
                    entry.id
                ),
                "lora",
            ));
        }
        want[entry.id] = entry.scale;
    }
    Ok(Some(want))
}

// --- the routes ------------------------------------------------------

/// The adapters the active model carries, one entry per id.
pub(crate) fn list(model: &Model) -> Vec<LoraAdapterInfo> {
    let Model::Gguf(g) = model else {
        return Vec::new();
    };
    g.decoder
        .lora_adapters
        .iter()
        .enumerate()
        .map(|(id, a)| LoraAdapterInfo {
            id,
            path: a.path.display().to_string(),
            scale: a.scale(),
            task_name: a.task_name.clone(),
            prompt_prefix: a.prompt_prefix.clone(),
        })
        .collect()
}

/// `GET /lora-adapters`.
pub(crate) async fn get_lora_adapters(State(state): State<Arc<AppState>>) -> Response {
    let active = match state.require_active() {
        Ok(a) => a,
        Err(e) => return e.into_response(),
    };
    let model = match active.generative() {
        Ok(m) => m,
        Err(_) => return Json(Vec::<LoraAdapterInfo>::new()).into_response(),
    };
    Json(list(model)).into_response()
}

/// `POST /lora-adapters`: the body is the `[{id, scale}]` array; every
/// adapter not named goes to 0. Waits for the generations in flight,
/// as upstream's task queue orders it after the batch that is running.
pub(crate) async fn post_lora_adapters(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Vec<LoraScaleRequest>>,
) -> Response {
    let active = match state.require_active() {
        Ok(a) => a,
        Err(e) => return e.into_response(),
    };
    let model = match active.generative() {
        Ok(m) => Arc::clone(m),
        Err(e) => return e.into_response(),
    };
    let Model::Gguf(_) = &*model else {
        return unsupported_feature(
            "this checkpoint runs on a dedicated engine that attaches no adapters",
        )
        .into_response();
    };
    let scales: Vec<(usize, f32)> = body.iter().map(|e| (e.id, e.scale)).collect();
    let result = tokio::task::spawn_blocking(move || {
        let _gate = GATE.write().unwrap_or_else(|e| e.into_inner());
        let Model::Gguf(g) = &*model else {
            unreachable!("checked above");
        };
        g.decoder.set_lora_scales(&scales)
    })
    .await;
    match result {
        Ok(Ok(())) => Json(LoraApplyResponse { success: true }).into_response(),
        Ok(Err(msg)) => invalid_request(&msg, "id").into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": format!("lora apply task failed: {e}")}})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_specs_parse_in_order_and_refuse_a_bad_scale() {
        let specs = parse_specs("a.gguf:1, b.gguf:0.5 ,").unwrap();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[1].scale, 0.5);
        assert!(parse_specs("a.gguf")
            .unwrap_err()
            .to_string()
            .contains("FNAME:SCALE"));
        assert!(parse_specs("").unwrap().is_empty());
    }

    #[test]
    fn a_lease_without_an_override_is_shared_and_restores_nothing() {
        // Two shared leases coexist: the gate is a reader lock. Never a
        // blocking second read on this thread: another test's writer
        // queued between the two would wait for the first guard and the
        // second read for the writer, and every test on the gate with them.
        let lease = |guard| LoraLease {
            _guard: Guard::Read(guard),
            restore: None,
        };
        let (a, b) = loop {
            let first = GATE.read().unwrap();
            if let Ok(second) = GATE.try_read() {
                break (lease(first), lease(second));
            }
            drop(first);
            std::thread::yield_now();
        };
        // While either is held, the write side is not available.
        assert!(GATE.try_write().is_err());
        drop(a);
        drop(b);
        // And the write side is free afterwards. A BLOCKING acquire,
        // not `try_write`: `GATE` is process-wide and the `http_tests`
        // module takes read leases on it from other test threads, so
        // `try_write` here failed whenever one of those happened to be
        // in flight (red on `main` twice on 2026-09-18 with nothing
        // changed near it). What this test proves is that its own two
        // guards were released; a leaked guard would hang this line,
        // and another test's transient lease merely delays it.
        drop(GATE.write().unwrap());
    }
}

#[cfg(test)]
pub(crate) mod http_tests {
    use std::sync::Arc;
    use std::time::Duration;

    use axum::http::StatusCode;
    use frink_core::weight_matrix::{LoraDelta, LoraScale};
    use frink_models::lora_attach::LoraAttached;
    use frink_models::Decoder;

    use crate::response_cache::ResponseCache;
    use crate::tests::{get_json, post_json_uri, test_app_with_state, test_state};
    use crate::{chat_template, GgufModel, Model, ServerTokenizer, StopTokens};

    /// A byte-vocab random decoder with `n` hand-attached adapters on
    /// the output head, each at scale 1: enough to exercise the routes
    /// and the lease without a fixture file. On the head, so that a
    /// scale change is visible in the greedy pick: adapter `i` pushes
    /// logit `10 + i` by `scale * 4 * sum(normed hidden)`.
    fn model_with_adapters(n: usize) -> (Model, Arc<Decoder>) {
        let mut cfg = frink_models::config::test_dense_fixture();
        cfg.vocab_size = 256;
        let mut d = Decoder::new_random_small(cfg, 2, 256);
        for i in 0..n {
            let head = &mut d.output_head;
            let (rows, cols) = (head.rows(), head.cols());
            let scale = LoraScale::new(1.0);
            // A = ones (rank 1), so `A x` is the sum of the normed
            // hidden state; B is one entry of 4 at token `10 + i`.
            let mut b = vec![0.0; rows];
            b[10 + i] = 4.0;
            head.attach_lora(
                LoraDelta::new(vec![1.0; cols], b, 1, rows, cols, 0.0, scale.clone()).unwrap(),
            );
            d.lora_adapters.push(LoraAttached {
                path: format!("adapter_{i}.gguf").into(),
                alpha: 0.0,
                task_name: String::new(),
                prompt_prefix: String::new(),
                scale,
                n_tensors: 1,
            });
        }
        let decoder = Arc::new(d);
        let model = Model::Gguf(GgufModel {
            decoder: Arc::clone(&decoder),
            tokenizer: Arc::new(ServerTokenizer::Byte),
            stop_tokens: StopTokens::default(),
            bos_id: None,
            facts: crate::model::GgufFacts::default(),
            is_synthetic: true,
            chat_template: chat_template::PromptTemplate::plain(),
            draft: None,
            mmproj: None,
        });
        (model, decoder)
    }

    fn app(model: Model) -> axum::Router {
        test_app_with_state(Arc::new(test_state(
            model,
            ResponseCache::new(16, Duration::from_secs(60)),
        )))
    }

    /// A model whose first layer writes other values into the KV by
    /// `delta`: as an adapter `lora` can scale, or as weights of its own.
    pub(crate) fn model_with_values(delta: f32, adapter: Option<&std::path::Path>) -> Model {
        let mut cfg = frink_models::config::test_dense_fixture();
        cfg.vocab_size = 256;
        let mut d = Decoder::new_random_small(cfg, 2, 256);
        let values = &mut d.layers[0].attn.v_proj;
        let (rows, cols) = (values.rows(), values.cols());
        let scale = LoraScale::new(1.0);
        let a = (0..cols).map(|i| (i as f32 * 0.7).cos()).collect();
        let b = (0..rows).map(|i| delta * (i as f32).sin()).collect();
        values.attach_lora(LoraDelta::new(a, b, 1, rows, cols, 0.0, scale.clone()).unwrap());
        if let Some(path) = adapter {
            d.lora_adapters.push(LoraAttached {
                path: path.into(),
                alpha: 0.0,
                task_name: String::new(),
                prompt_prefix: String::new(),
                scale,
                n_tensors: 1,
            });
        }
        Model::Gguf(GgufModel {
            decoder: Arc::new(d),
            tokenizer: Arc::new(ServerTokenizer::Byte),
            stop_tokens: StopTokens::default(),
            bos_id: None,
            facts: crate::model::GgufFacts::default(),
            is_synthetic: true,
            chat_template: chat_template::PromptTemplate::plain(),
            draft: None,
            mmproj: None,
        })
    }

    fn state_with_prefix_cache(model: Model) -> Arc<crate::AppState> {
        let mut state = test_state(model, ResponseCache::new(16, Duration::from_secs(60)));
        let cache = frink_models::PrefixCache::new(4);
        state.prefix_cache = Some(Arc::new(std::sync::Mutex::new(cache)));
        Arc::new(state)
    }

    /// The same over a paged store and its radix tree.
    fn state_with_paged_store(model: Model) -> Arc<crate::AppState> {
        let store = model.gguf_decoder().unwrap().config.new_paged_kv(4, 256);
        let mut state = test_state(model, ResponseCache::new(16, Duration::from_secs(60)));
        state.paged_kv = Some(crate::generate::PagedKvConfig {
            store: Arc::new(store),
            queue_wait: Duration::ZERO,
            radix: Some(Arc::new(std::sync::Mutex::new(
                crate::policy::radix::SaltedRadix::new(4),
            ))),
            slide_interval: 1,
            anchor_token: None,
        });
        Arc::new(state)
    }

    /// The same served by the batch scheduler.
    fn state_with_batched_store(model: Model) -> Arc<crate::AppState> {
        let state = state_with_paged_store(model);
        let model = Arc::clone(state.active().unwrap().generative().unwrap());
        let batched = active(model, state.paged_kv.clone());
        *state.active.write().unwrap() = Some(Arc::new(batched));
        state
    }

    /// `model` on the private loop, or with `paged` on a batch scheduler
    /// over that store.
    fn active(
        model: Arc<Model>,
        paged: Option<crate::generate::PagedKvConfig>,
    ) -> crate::ActiveModel {
        use crate::serving::batch::{BatcherConfig, ContinuousBatcher};
        let batcher = paged.map(|paged| {
            ContinuousBatcher::spawn_with_config_paged(
                Arc::clone(model.gguf_decoder().unwrap()),
                Arc::new(|ids: &[usize]| ids.iter().map(|&id| id as u8).collect()),
                BatcherConfig::default(),
                Some(paged),
            )
        });
        crate::ActiveModel {
            load: crate::loaded::LoadId::next(),
            id: None,
            loaded: crate::Loaded::Generative(model),
            batcher,
            ceiling: None,
            checkpoint_path: None,
            sampling: Default::default(),
        }
    }

    /// A chat request's answer and the prompt tokens it reused.
    async fn chat(state: &Arc<crate::AppState>, text: &str, scale: Option<f32>) -> (String, u64) {
        let mut body = serde_json::json!({
            "model": "m", "max_tokens": 16, "temperature": 0.0,
            "messages": [{"role": "user", "content": text}],
        });
        if let Some(scale) = scale {
            body["lora"] = serde_json::json!([{"id": 0, "scale": scale}]);
        }
        let app = test_app_with_state(Arc::clone(state));
        let (status, body) = post_json_uri(&app, "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let content = body["choices"][0]["message"]["content"].as_str().unwrap();
        let cached = body["usage"]["cached_tokens"].as_u64().unwrap();
        (content.into(), cached)
    }

    const FIRST: &str = "the quick brown fox jumps over";
    const THEN: &str = "the quick brown fox jumps over the lazy dog";

    /// Sabotage: leave `lora` out of `frink_models::Scope::of`; red.
    #[tokio::test]
    async fn a_request_under_other_lora_scales_reuses_no_stored_prefix() {
        other_scales(state_with_prefix_cache).await;
        other_scales(state_with_paged_store).await;
        other_scales(state_with_batched_store).await;
    }

    async fn other_scales(state: fn(Model) -> Arc<crate::AppState>) {
        let served = state(model_with_values(40.0, Some("values.gguf".as_ref())));
        chat(&served, FIRST, Some(1.0)).await;
        let (same, reused) = chat(&served, THEN, Some(1.0)).await;
        assert!(reused > 0, "the same scales share a prefix");

        let served = state(model_with_values(40.0, Some("values.gguf".as_ref())));
        chat(&served, FIRST, Some(1.0)).await;
        let got = chat(&served, THEN, Some(-1.0)).await;
        let fresh = state(model_with_values(40.0, Some("values.gguf".as_ref())));
        let want = chat(&fresh, THEN, Some(-1.0)).await;
        assert_ne!(want.0, same, "the scales change the answer");
        assert_eq!(got, want, "(answer, cached tokens)");
        assert_eq!(got.1, 0);
    }

    /// The swap `/admin/models/load` ends in.
    ///
    /// Sabotage: leave the cache and the store alone in `swap_active` and
    /// `model` out of `frink_models::Scope::of`; red.
    #[tokio::test]
    async fn a_request_after_a_model_swap_reuses_no_stored_prefix() {
        model_swap(state_with_prefix_cache).await;
        model_swap(state_with_paged_store).await;
        model_swap(state_with_batched_store).await;
    }

    async fn model_swap(state: fn(Model) -> Arc<crate::AppState>) {
        let served = state(model_with_values(40.0, None));
        let (old, _) = chat(&served, THEN, None).await;
        let batched = served.active().unwrap().batcher.is_some();
        let paged = served.paged_kv.clone().filter(|_| batched);
        let next = active(Arc::new(model_with_values(-40.0, None)), paged);
        served.swap_active(Some(Arc::new(next)));
        let text = format!("{THEN} again");
        let got = chat(&served, &text, None).await;
        let fresh = state(model_with_values(-40.0, None));
        let want = chat(&fresh, &text, None).await;
        assert_ne!(chat(&fresh, THEN, None).await.0, old, "the models differ");
        assert_eq!(got, want, "(answer, cached tokens)");
        assert_eq!(got.1, 0);
    }

    #[tokio::test]
    async fn a_model_without_adapters_lists_none_and_refuses_the_field_by_name() {
        let (model, _) = model_with_adapters(0);
        let app = app(model);
        let (status, body) = get_json(&app, frink_api::routes::LORA_ADAPTERS).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!([]));

        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::COMPLETION,
            serde_json::json!({"prompt": "hi", "n_predict": 1, "lora": [{"id": 0, "scale": 0.5}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("none is loaded"),
            "{body}"
        );

        // An empty list asks for nothing, as upstream reads it.
        let (status, _) = post_json_uri(
            &app,
            frink_api::routes::COMPLETION,
            serde_json::json!({"prompt": "hi", "n_predict": 1, "lora": []}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn get_lists_every_adapter_and_post_sets_the_scales_zeroing_the_unnamed() {
        let (model, decoder) = model_with_adapters(2);
        let app = app(model);
        let (status, body) = get_json(&app, frink_api::routes::LORA_ADAPTERS).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            serde_json::json!([
                {"id": 0, "path": "adapter_0.gguf", "scale": 1.0, "task_name": "", "prompt_prefix": ""},
                {"id": 1, "path": "adapter_1.gguf", "scale": 1.0, "task_name": "", "prompt_prefix": ""},
            ])
        );

        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::LORA_ADAPTERS,
            serde_json::json!([{"id": 1, "scale": 0.25}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body, serde_json::json!({"success": true}));
        assert_eq!(
            decoder.lora_scales(),
            vec![0.0, 0.25],
            "unnamed adapter 0 went to 0"
        );
        let (_, body) = get_json(&app, frink_api::routes::LORA_ADAPTERS).await;
        assert_eq!(body[0]["scale"], 0.0);
        assert_eq!(body[1]["scale"], 0.25);

        // An id no adapter has is refused and changes nothing.
        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::LORA_ADAPTERS,
            serde_json::json!([{"id": 2, "scale": 1.0}]),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("out of range"));
        assert_eq!(decoder.lora_scales(), vec![0.0, 0.25]);

        // `scale` absent reads 0, as upstream's json_value default.
        let (status, _) = post_json_uri(
            &app,
            frink_api::routes::LORA_ADAPTERS,
            serde_json::json!([{"id": 0}]),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(decoder.lora_scales(), vec![0.0, 0.0]);
    }

    #[tokio::test]
    async fn a_per_request_override_runs_alone_and_restores_the_scales_after() {
        let (model, decoder) = model_with_adapters(2);
        let app = app(model);
        assert_eq!(decoder.lora_scales(), vec![1.0, 1.0]);

        let run = |lora: serde_json::Value| {
            let app = app.clone();
            async move {
                post_json_uri(
                    &app,
                    frink_api::routes::COMPLETION,
                    serde_json::json!({
                        "prompt": "abc", "n_predict": 3, "temperature": 0.0, "lora": lora
                    }),
                )
                .await
            }
        };
        let (status, plain) =
            run(serde_json::json!([{"id": 0, "scale": 1.0}, {"id": 1, "scale": 1.0}])).await;
        assert_eq!(status, StatusCode::OK, "{plain}");
        // Adapter 1 alone at a scale that dominates every logit: the
        // greedy pick becomes its token (byte 0x0b) at every step
        // where the hidden state's sum has the sign the scale needs,
        // and one of the two signs has it at the first step.
        let content = |b: &serde_json::Value| b["content"].as_str().unwrap().to_string();
        let mut hit = false;
        for sign in [1000.0, -1000.0] {
            let (status, overridden) = run(serde_json::json!([{"id": 1, "scale": sign}])).await;
            assert_eq!(status, StatusCode::OK, "{overridden}");
            assert_eq!(
                decoder.lora_scales(),
                vec![1.0, 1.0],
                "the override lasted exactly one generation"
            );
            // The synthetic demo banner renders the decoded text with
            // `{:?}`, so byte 0x0b shows as the six characters `\u{b}`.
            hit |= content(&overridden).contains("\\u{b}");
        }
        assert!(hit, "the override must have reached the weights: {plain}");
        assert!(!content(&plain).contains("\\u{b}"));

        // Out of range is refused before anything runs.
        let (status, body) = run(serde_json::json!([{"id": 5, "scale": 1.0}])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(decoder.lora_scales(), vec![1.0, 1.0]);
    }

    #[test]
    fn a_lease_sets_the_scales_for_its_lifetime_and_the_head_sees_them() {
        let (model, decoder) = model_with_adapters(2);
        let mut kv = decoder.config.new_kv_caches();
        let before = decoder.forward_token(3, 0, &mut kv);
        {
            let _lease = super::lease(&model, Some(&[0.0, 1000.0]));
            assert_eq!(decoder.lora_scales(), vec![0.0, 1000.0]);
            let mut kv = decoder.config.new_kv_caches();
            let during = decoder.forward_token(3, 0, &mut kv);
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0
            };
            assert_ne!(before, during, "the head must see the scale");
            drop(_lease);
            // A second exclusive lease after the first is released (one
            // thread cannot hold two: the gate is a real lock).
            let _neg = super::lease(&model, Some(&[0.0, -1000.0]));
            let mut kv = decoder.config.new_kv_caches();
            let neg = decoder.forward_token(3, 0, &mut kv);
            assert!(
                argmax(&during) == 11 || argmax(&neg) == 11,
                "one sign must make token 11 the greedy pick: {} / {}",
                argmax(&during),
                argmax(&neg)
            );
        }
        assert_eq!(decoder.lora_scales(), vec![1.0, 1.0], "restored on drop");
    }

    /// The same override on `/v1/completions` and `/v1/chat/completions`:
    /// all three routes resolve through one function.
    #[tokio::test]
    async fn the_openai_routes_take_the_same_field() {
        let (model, decoder) = model_with_adapters(1);
        let app = app(model);
        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::V1_COMPLETIONS,
            serde_json::json!({"model": "m", "prompt": "hi", "max_tokens": 1, "lora": [{"id": 3}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let (status, body) = post_json_uri(
            &app,
            frink_api::routes::V1_CHAT_COMPLETIONS,
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1, "lora": [{"id": 0, "scale": 0.5}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            decoder.lora_scales(),
            vec![1.0],
            "restored after the chat turn"
        );
    }
}
