//! Putting a loaded checkpoint into service: which decode path serves
//! it, and what that path refuses.

use super::*;

/// What a freshly loaded checkpoint becomes when it is published as the
/// active model: the model itself, its optional continuous-batching
/// worker, and the context ceiling both decode paths admit on.
pub(crate) type Activated = (
    Loaded,
    Option<serving::batch::ContinuousBatcher>,
    Option<Arc<budget::ContextCeiling>>,
);

/// The scheduler config for a freshly loaded GGUF, with the ceilings an
/// operator did not configure *derived* from the checkpoint instead of
/// left absent.
///
/// This is the server half of `mem-preload-kv-budget`: `frink run`
/// already priced weights + `n_ctx * per_token_kv` + headroom against
/// the device budget before loading, while `frink-server` admitted on
/// whatever `FRINK_CB_*` happened to be set and otherwise on nothing.
///
/// Precedence is one-directional and deliberate: an explicit
/// `FRINK_CB_MAX_CONTEXT` / `FRINK_CB_KV_BLOCKS` is never overridden,
/// because an operator who names a number has information this
/// arithmetic does not. Derivation only ever fills an *absent* ceiling,
/// where the alternative is no ceiling at all.
///
/// `path` is `None` for the synthetic-weights fallback, which has no
/// checkpoint on disk to price.
pub(crate) fn price_batcher_config(path: Option<&str>) -> serving::batch::BatcherConfig {
    let mut batcher = serving::batch::BatcherConfig::from_env();
    if batcher.max_context.is_some() && batcher.kv_blocks.is_some() {
        // Nothing left to derive, and pricing the checkpoint would only
        // print arithmetic that decides nothing.
        return batcher;
    }
    let Some(path) = path else {
        return batcher;
    };
    // The HOST store's width, `budget::server_host_kv_types` -- the same
    // call `model.rs` sets the caches from -- even under Metal attention,
    // where the device also holds a copy at its own wire. Budgeting the
    // host store is the conservative reading.
    // A pair the backend refuses is refused at load, with its reason;
    // here it prices nothing. A mixed pair is priced at its wider half.
    let Ok(kv_types) = budget::server_host_kv_types() else {
        return batcher;
    };
    let priced = budget::price_gguf(path, frink_models::KvElem::from(kv_types.wider()), 1);
    let Some((priced, gguf_ctx, source)) = priced else {
        return batcher;
    };
    let Some(derived) = budget::derive_limits(&priced, gguf_ctx, batcher.kv_block_size) else {
        // See `budget`'s module doc: a fit of zero tokens is not a
        // ceiling of zero, it is an estimate saying this model should
        // not have loaded -- and it did. Say so and admit as before.
        tracing::warn!(
            "this checkpoint's weights leave no room for KV inside the {source}: {} weight \
             bytes against a {} byte budget. Serving with no derived context ceiling -- set \
             FRINK_DEVICE_BUDGET_BYTES if the probe is wrong, or FRINK_CB_MAX_CONTEXT to \
             admit on a number you choose.",
            priced.weights_bytes,
            priced.device_budget_bytes,
        );
        return batcher;
    };
    tracing::info!("{source}");
    tracing::info!("{}", derived.fit);
    let adopted = budget::apply_derived(&mut batcher, &derived);
    if adopted.max_context {
        tracing::info!(
            "derived per-request context ceiling: {} token positions (prompt + max_tokens); \
             override with FRINK_CB_MAX_CONTEXT",
            derived.max_context
        );
    }
    if adopted.kv_blocks {
        tracing::info!(
            "derived KV block budget: {} blocks x {} positions; override with FRINK_CB_KV_BLOCKS",
            derived.kv_blocks,
            batcher.kv_block_size
        );
    }
    if let Some(narrowed) = adopted.max_context_narrowed {
        tracing::info!(
            "per-request context ceiling narrowed to {narrowed} token positions: the whole KV              ledger is {} blocks x {} positions, so a longer request could never be admitted",
            batcher.kv_blocks.unwrap_or_default(),
            batcher.kv_block_size
        );
    }
    batcher
}

/// Turns a freshly loaded checkpoint into the parts that get published
/// as the active model.
///
/// Extracted from `build_app_state` so `/admin/models/load` builds its
/// replacement exactly the way startup builds the first one -- a second
/// copy of this match would be a second place for a new engine variant
/// to be forgotten, and the difference would only show up as a model
/// that silently loses continuous batching after a swap.
pub(crate) fn activate_loaded_model(
    mut loaded: model::LoadedModel,
    enable_continuous_batching: bool,
    path: Option<&str>,
    paged_kv: Option<&generate::PagedKvConfig>,
    draft: Option<&server_draft::ServerDraft>,
    mmproj: Option<Arc<media::ImageEncoder>>,
) -> Activated {
    // `-c` as it was asked for: a ledger may admit less, but llama.cpp
    // picks by its `n_ctx`.
    let asked = budget::asked_context();
    if let Some(ctx) = asked {
        loaded.apply_runtime_context(ctx);
    }
    let (loaded, batcher, ceiling) = match loaded {
        model::LoadedModel::Gguf(mut g) => {
            let config = price_batcher_config(path);
            if let (None, Some(ctx)) = (asked, config.max_context) {
                g.decoder.config.apply_runtime_context(ctx);
            }
            let decoder = Arc::new(g.decoder);
            let tokenizer = Arc::new(g.tokenizer);
            // Prefill is still a per-token `forward_token` loop on both
            // paths (see `sched-chunked-prefill`: chunking bought
            // fairness, not a batched prefill kernel), so a sliding
            // layer really does need only `window + 1 - 1` positions
            // live. `chunk = 1` here is the truth, not a simplification.
            let shape = frink_models::KvShape::host(&decoder.config);
            let ceiling = Arc::new(budget::ContextCeiling::new(config.max_context, shape));
            let batcher = if enable_continuous_batching {
                tracing::info!(
                    "continuous batching enabled: decode steps share Decoder::forward_multi_seq \
                     (stop sequences use the same pending-buffer trim as the private generate loop)"
                );
                let tok = Arc::clone(&tokenizer);
                let decode = Arc::new(move |ids: &[usize]| tok.decode_bytes(ids));
                Some(serving::batch::ContinuousBatcher::spawn_with_ceiling(
                    Arc::clone(&decoder),
                    decode,
                    config,
                    Arc::clone(&ceiling),
                    paged_kv.cloned(),
                    draft.cloned(),
                ))
            } else {
                None
            };
            (
                Loaded::Generative(Arc::new(Model::Gguf(GgufModel {
                    decoder,
                    tokenizer,
                    stop_tokens: g.stop_tokens,
                    bos_id: g.bos_id,
                    facts: g.facts,
                    is_synthetic: g.is_synthetic,
                    chat_template: g.chat_template,
                    draft: draft.cloned(),
                    mmproj,
                }))),
                batcher,
                Some(ceiling),
            )
        }
        model::LoadedModel::Kimi(k) => (
            Loaded::Generative(Arc::new(Model::Kimi(KimiModel {
                engine: k.engine,
                tokenizer: k.tokenizer,
                stop_tokens: k.stop_tokens,
                chat_template: k.chat_template,
            }))),
            None,
            None,
        ),
        // The dedicated engines serve one request at a time, each from a
        // fresh state: no batcher to share decode steps with. Their
        // ceiling is one for all of them, below.
        model::LoadedModel::Mla(m) => (Loaded::Generative(Arc::new(Model::Mla(m))), None, None),
        model::LoadedModel::Gemma4(m) => {
            (Loaded::Generative(Arc::new(Model::Gemma4(m))), None, None)
        }
        model::LoadedModel::MlaDsa(m) => {
            (Loaded::Generative(Arc::new(Model::MlaDsa(m))), None, None)
        }
        model::LoadedModel::Inkling2(m) => {
            (Loaded::Generative(Arc::new(Model::Inkling2(m))), None, None)
        }
        model::LoadedModel::Deepseek4(m) => (
            Loaded::Generative(Arc::new(Model::Deepseek4(m))),
            None,
            None,
        ),
        model::LoadedModel::Zaya1(m) => (Loaded::Generative(Arc::new(Model::Zaya1(m))), None, None),
        model::LoadedModel::Metis16(m) => {
            (Loaded::Generative(Arc::new(Model::Metis16(m))), None, None)
        }
        model::LoadedModel::Rwkv(m) => (Loaded::Generative(Arc::new(Model::Rwkv(m))), None, None),
        model::LoadedModel::Nemochonk(m) => (
            Loaded::Generative(Arc::new(Model::Nemochonk(m))),
            None,
            None,
        ),
        model::LoadedModel::Qwen4exp(loaded) => {
            let draft = draft.cloned();
            let model = Model::Qwen4exp(Qwen4expModel {
                loaded,
                draft,
                mmproj,
            });
            (Loaded::Generative(Arc::new(model)), None, None)
        }
        model::LoadedModel::Glm5Next(m) => {
            (Loaded::Generative(Arc::new(Model::Glm5Next(m))), None, None)
        }
        // No batcher and no ceiling, and neither is an omission: an
        // encoder has no decode step to share between requests and no
        // KV cache to price a context against. Handing it either would
        // be pricing a cost it does not have.
        model::LoadedModel::Encoder(e) => (Loaded::Encoder(e), None, None),
    };
    // `-c` holds for every engine, not the `Decoder` alone (#1129).
    let ceiling = match &loaded {
        Loaded::Generative(_) => {
            ceiling.or_else(|| budget::ContextCeiling::of_engine(path).map(Arc::new))
        }
        Loaded::Encoder(_) => None,
    };
    (loaded, batcher, ceiling)
}

/// The models a server starts with: the generation model, and the
/// embedding model when `FRINK_EMBEDDING_MODEL_PATH` names one.
///
/// One struct rather than two parameters because they are chosen
/// together at startup and are the only two things `build_app_state`
/// takes that are a *model*.
pub(crate) struct StartupModels {
    pub(crate) loaded: model::LoadedModel,
    pub(crate) embedding: Option<Arc<frink_models::EmbeddingModel>>,
    /// `--model-draft`, already checked against `loaded`.
    pub(crate) draft: Option<server_draft::ServerDraft>,
    /// The sampler defaults `loaded` is served with
    /// (`model::Checkpoint::sampling`).
    pub(crate) sampling: sampling_defaults::ServedDefaults,
}

pub(crate) fn continuous_batching_env() -> Option<bool> {
    match std::env::var("FRINK_CONTINUOUS_BATCHING")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        None => None,
        Some("1" | "true" | "yes" | "on") => Some(true),
        Some("0" | "false" | "no" | "off") => Some(false),
        _ => None,
    }
}

pub(crate) fn metal_private_decode_active() -> bool {
    #[cfg(feature = "metal")]
    {
        BUILT_WITH_METAL
            && frink_metal::attn::metal_attn_enabled()
            && std::env::var("FRINK_METAL").ok().as_deref() != Some("0")
    }
    #[cfg(not(feature = "metal"))]
    {
        false
    }
}

pub(crate) fn continuous_batching_compatible(
    loaded: &model::LoadedModel,
    kv_pool: &Option<generate::KvPoolConfig>,
    prefix_cache: &Option<Arc<Mutex<PrefixCache>>>,
    paged_kv: &Option<generate::PagedKvConfig>,
) -> bool {
    matches!(loaded, model::LoadedModel::Gguf(_))
        && (paged_kv.is_some() || (kv_pool.is_none() && prefix_cache.is_none()))
}

/// Why continuous batching, asked for (`--cont-batching`, `--parallel`
/// or `FRINK_CONTINUOUS_BATCHING=1`), cannot serve this configuration.
/// `None` when it was not asked for or can serve it; the same rule as
/// [`continuous_batching_compatible`], stated as the refusal text.
/// The dedicated engine a loaded model runs on, by name, or `None` for
/// the generic decoder and an encoder.
pub(crate) fn dedicated_engine_name(loaded: &model::LoadedModel) -> Option<&'static str> {
    match loaded {
        model::LoadedModel::Gguf(_) | model::LoadedModel::Encoder(_) => None,
        model::LoadedModel::Kimi(_) => Some("Kimi K3"),
        model::LoadedModel::Mla(_) => Some("MLA"),
        model::LoadedModel::Gemma4(m) => Some(m.engine.hp.family()),
        model::LoadedModel::MlaDsa(m) => Some(m.engine.hp.name),
        model::LoadedModel::Inkling2(_) => Some("Inkling 2"),
        model::LoadedModel::Deepseek4(_) => Some("DeepSeek-V4"),
        model::LoadedModel::Nemochonk(_) => Some("NemoChonk"),
        model::LoadedModel::Zaya1(_) => Some("ZAYA1"),
        model::LoadedModel::Metis16(_) => Some("Metis 1.6"),
        model::LoadedModel::Rwkv(_) => Some("RWKV"),
        model::LoadedModel::Qwen4exp(_) => Some("Qwen4"),
        model::LoadedModel::Glm5Next(_) => Some("GLM-5.3-Flash"),
    }
}

/// `FRINK_KV_POOL_BLOCKS` and `FRINK_PREFIX_CACHE_ENTRIES` on a model a
/// dedicated engine serves: refused, because neither is consulted there
/// (each request builds the engine's own state from nothing, in a shape
/// that is not the `Decoder`'s KV). ADR 0005: a setting accepted but not
/// honoured is an error.
pub(crate) fn dedicated_engine_kv_refusal(
    loaded: &model::LoadedModel,
    kv_pool: bool,
    prefix_cache: bool,
) -> Option<String> {
    let engine = dedicated_engine_name(loaded)?;
    let setting = match (kv_pool, prefix_cache) {
        (false, false) => return None,
        (true, false) => "FRINK_KV_POOL_BLOCKS",
        (false, true) => "FRINK_PREFIX_CACHE_ENTRIES",
        (true, true) => "FRINK_KV_POOL_BLOCKS and FRINK_PREFIX_CACHE_ENTRIES",
    };
    Some(format!(
        "{setting}: these shape the generic decoder's KV cache, and the loaded model runs \
         on the {engine} engine, which builds its own state for every request and consults \
         neither. Unset {setting}."
    ))
}

pub(crate) fn continuous_batching_refusal(
    asked: bool,
    gguf_decoder: bool,
    kv_pool: bool,
    prefix_cache: bool,
    paged_kv: bool,
) -> Option<String> {
    if !asked {
        return None;
    }
    if !gguf_decoder {
        return Some(
            "continuous batching (--cont-batching / --parallel / FRINK_CONTINUOUS_BATCHING) \
             serves the generic GGUF decoder only; the loaded model runs on a dedicated \
             engine (Kimi, MLA, Gemma-4, GLM-5.2 or Inkling 2). Drop the flag."
                .to_string(),
        );
    }
    if !paged_kv && (kv_pool || prefix_cache) {
        return Some(
            "continuous batching (--cont-batching / --parallel / FRINK_CONTINUOUS_BATCHING) \
             cannot run beside FRINK_KV_POOL_BLOCKS or FRINK_PREFIX_CACHE_ENTRIES: those \
             keep the private decode loop. Unset them, or set FRINK_PAGED_KV_BLOCKS for \
             the batcher's own prefix reuse."
                .to_string(),
        );
    }
    None
}

pub(crate) fn resolve_continuous_batching_enabled(
    loaded: &model::LoadedModel,
    kv_pool: &Option<generate::KvPoolConfig>,
    prefix_cache: &Option<Arc<Mutex<PrefixCache>>>,
    paged_kv: &Option<generate::PagedKvConfig>,
) -> bool {
    if !continuous_batching_compatible(loaded, kv_pool, prefix_cache, paged_kv) {
        return false;
    }
    // Off unless asked for (`--cont-batching`, `--parallel` or the
    // env var). On Metal the batch decodes on the device only for a model
    // whose whole stack runs there (`Decoder::batch_decodes_on_device`),
    // and nobody has measured that against the private loop.
    continuous_batching_env() == Some(true)
}

pub(crate) fn acquire_metal_private_decode_gate(
    gate: Option<&std::sync::Mutex<()>>,
    used_batcher: bool,
) -> Option<std::sync::MutexGuard<'_, ()>> {
    if used_batcher {
        None
    } else {
        gate.map(|g| g.lock().unwrap_or_else(|p| p.into_inner()))
    }
}

pub(crate) fn build_app_state(
    models: StartupModels,
    kv_pool: Option<generate::KvPoolConfig>,
    paged_kv: Option<generate::PagedKvConfig>,
    prefix_cache: Option<Arc<Mutex<PrefixCache>>>,
    enable_continuous_batching: bool,
    mcp: Option<mcp::LoadedMcpConfig>,
    detection: Arc<health::Detection>,
) -> AppState {
    let StartupModels {
        loaded,
        embedding,
        draft,
        sampling,
    } = models;
    let configured_path = std::env::var("FRINK_MODEL_PATH").ok();
    let (loaded, batcher, ceiling) = activate_loaded_model(
        loaded,
        enable_continuous_batching,
        configured_path.as_deref(),
        paged_kv.as_ref(),
        draft.as_ref(),
        media::projector_for(configured_path.as_deref()),
    );
    // The startup model's admin id is whichever discovered entry sits
    // at the configured path; `None` when it was not discovered (the
    // synthetic fallback, or a path outside the scanned directories),
    // in which case `/admin/models` reports nothing as active rather
    // than inventing an id no `load` request could name.
    let id = startup_model_id();
    let metal_private_decode_gate = if enable_continuous_batching || !metal_private_decode_active()
    {
        None
    } else {
        tracing::info!(
            "Metal private-loop decode will serialize concurrent requests until \
             continuous batching is enabled (--parallel N, --cont-batching or FRINK_CONTINUOUS_BATCHING=1)"
        );
        Some(Arc::new(std::sync::Mutex::new(())))
    };
    AppState {
        slept: Mutex::new(None),
        embedding,
        active: std::sync::RwLock::new(Some(Arc::new(ActiveModel {
            load: crate::loaded::LoadId::next(),
            id,
            loaded,
            batcher,
            ceiling,
            checkpoint_path: configured_path.as_deref().map(PathBuf::from),
            sampling,
        }))),
        paged_kv,
        load_in_progress: std::sync::atomic::AtomicBool::new(false),
        tasks: Arc::new(tasks::TaskRegistry::new()),
        cancels: Arc::new(cancel::CancelRegistry::new()),
        stats: stats::Stats::new(),
        streams: resume::StreamRegistry::new(),
        model_dir: admin::model_dirs().into_iter().next(),
        response_cache: Mutex::new(ResponseCache::new(1000, Duration::from_secs(3600))),
        kv_pool,
        prefix_cache,
        sessions: session::SessionStore::new(),
        requests_total: std::sync::atomic::AtomicU64::new(0),
        request_errors_total: std::sync::atomic::AtomicU64::new(0),
        started_at: std::time::Instant::now(),
        last_request_ms: std::sync::atomic::AtomicU64::new(0),
        detection,
        mcp,
        continuous_batching_enabled: enable_continuous_batching,
        draft,
        metal_private_decode_gate,
        loading_model: Mutex::new(None),
        last_load_error: Mutex::new(None),
        serving: crate::stats::ServingFeed::default(),
        maintenance: Mutex::new(crate::policy::maintenance::MaintenanceGate::serving()),
        footprint: Mutex::new(crate::policy::footprint::ProbeCache::new(FOOTPRINT_TTL_MS)),
        started_unix: unix_now(),
        slot_records: slots::SlotRecords::default(),
        expert_watchers: Default::default(),
        // `run` sets the server's, read before the model loads.
        api_keys: None,
        agents: None,
    }
}

/// Builds the `/v1/embeddings` encoder from
/// `FRINK_EMBEDDING_MODEL_PATH`, or `None` when the variable is unset.
///
/// A failure here is fatal rather than deferred: a server that starts
/// with a misspelt path and then answers embedding requests out of the
/// *decoder* would be handing back vectors from the wrong model with
/// nothing in the response saying so.
pub(crate) fn load_embedding_model() -> anyhow::Result<Option<Arc<frink_models::EmbeddingModel>>> {
    let Ok(path) = std::env::var("FRINK_EMBEDDING_MODEL_PATH") else {
        return Ok(None);
    };
    let model = frink_models::EmbeddingModel::from_gguf_path(&path)
        .map_err(|e| anyhow::anyhow!("FRINK_EMBEDDING_MODEL_PATH={path}: {e}"))?;
    tracing::info!(
        "loaded embedding model '{}' ({}, {} dims, pooling {}, max {} tokens)",
        model.name(),
        model.architecture(),
        model.n_embd(),
        model.pooling_type().name(),
        model.n_ctx_train(),
    );
    Ok(Some(Arc::new(model)))
}

/// Seconds since the epoch, or zero on a machine whose clock is set
/// before it. Only ever used to make an id distinct between process
/// generations, so a nonsense clock costs distinctness and nothing
/// else.
pub(crate) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
