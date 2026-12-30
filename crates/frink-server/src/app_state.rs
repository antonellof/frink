//! What every handler shares.

use super::*;

pub(crate) struct AppState {
    /// A **side-car** embedding model (`FRINK_EMBEDDING_MODEL_PATH`),
    /// served by `/v1/embeddings` in preference to pooling a decoder's
    /// hidden states.
    ///
    /// This is now the *second* way an encoder gets here. The first is
    /// [`AppState::active`]: an encoder-only checkpoint at
    /// `FRINK_MODEL_PATH` (or swapped in through
    /// `/admin/models/load`) is the loaded model, as
    /// [`crate::loaded::Loaded::Encoder`]. This field is what a
    /// deployment uses when it wants a generative model active *and*
    /// embeddings from a real encoder at the same time -- one process,
    /// two checkpoints, which the active-model slot alone cannot
    /// express. See [`AppState::embedding_model`] for which wins.
    pub(crate) embedding: Option<Arc<frink_models::EmbeddingModel>>,
    /// The swappable active model.
    ///
    /// **A reader clones the `Arc` under the read lock and then runs;
    /// the lock is never held across a decode.** That is the whole
    /// design: `RwLock` guards the *pointer*, not the model, so
    /// `/admin/models/load` swapping in a new `Arc` cannot stall a
    /// request that is already generating, and a request that started
    /// against the old model keeps decoding against the exact weights
    /// it began with until it finishes -- the old `ActiveModel` (and
    /// its batcher thread) is dropped only when the last in-flight
    /// holder releases it, not when the swap happens. Requests that
    /// arrive after the swap see the new model. There is deliberately
    /// no attempt to migrate an in-flight request: half a completion
    /// from one checkpoint and half from another is worse than either.
    ///
    /// `None` means nothing is loaded (after `/admin/models/unload`, or
    /// a failed startup load): generation endpoints answer 503 rather
    /// than pretending, and `/health` reports `unavailable`.
    pub(crate) active: std::sync::RwLock<Option<Arc<ActiveModel>>>,
    /// Set while a load task is in flight, so a second load request is
    /// rejected instead of racing the first. A load is not cheap and
    /// two concurrent ones would fight for the same memory.
    pub(crate) load_in_progress: std::sync::atomic::AtomicBool,
    /// The model a `POST /sleep` put away, so `POST /wake_up` can put
    /// it back.
    ///
    /// Sleep is an UNLOAD THAT REMEMBERS. That is the whole difference
    /// from `/admin/models/unload`, which leaves the server with
    /// nothing to serve and no idea what it used to serve, so only a
    /// client that already knows the id can recover. A sleeping server
    /// can wake itself, which is what makes the pair usable from a
    /// scheduler that does not know the deployment.
    pub(crate) slept: Mutex<Option<SleptModel>>,
    /// Long-running jobs (download, load) -- see the `tasks` module.
    pub(crate) tasks: Arc<tasks::TaskRegistry>,
    /// Generations that can currently be stopped by `POST /v1/cancel`
    /// -- see the `cancel` module for why a dropped socket alone is not
    /// enough.
    pub(crate) cancels: Arc<cancel::CancelRegistry>,
    /// Recent-request ring buffer and the counters behind
    /// `/admin/stats` -- see the `stats` module.
    pub(crate) stats: stats::Stats,
    /// Replay buffers for streams started with `stream_resumable`.
    /// See the `resume` module.
    pub(crate) streams: resume::StreamRegistry,
    /// The directory `/admin/models` scans, when one is configured.
    pub(crate) model_dir: Option<PathBuf>,
    /// The only shared *mutable* state in the server. Locked only for
    /// the brief get/put around a cache lookup, never held across a
    /// decode -- see the module doc comment.
    pub(crate) response_cache: Mutex<ResponseCache>,
    /// `Some` when `FRINK_KV_POOL_BLOCKS`/`FRINK_KV_POOL_BLOCK_SIZE`
    /// are set: every request's per-layer KV caches then draw from
    /// this one shared, bounded pool instead of each growing
    /// unboundedly. A request whose caches can't get their first block
    /// retries for up to `FRINK_KV_POOL_QUEUE_TIMEOUT_MS` (zero by
    /// default -- reject immediately) before being rejected with 503,
    /// rather than being admitted regardless of how many other
    /// requests are already decoding -- see
    /// `frink_core::cache::KvBlockPool` and `generate::KvPoolConfig`.
    /// `None` (the default) preserves the
    /// original unbounded-per-request behavior exactly.
    pub(crate) kv_pool: Option<generate::KvPoolConfig>,
    /// `Some` when `FRINK_PAGED_KV_BLOCKS` is set: per-layer paged KV
    /// storage every request draws pages from, rather than each request
    /// owning a private contiguous buffer.
    ///
    /// Mutually exclusive with BOTH `kv_pool` and `prefix_cache`, and
    /// refused at startup rather than silently preferred. Against
    /// `kv_pool` because they are two answers to the same question.
    /// Against `prefix_cache` because `PrefixCache` stores
    /// `Vec<KvCache>` snapshots, which a paged request has none of, so
    /// enabling both would give a cache that can never hit. Paged KV
    /// shares prefixes through its own radix tree
    /// (`generate::publish_to_radix`) instead.
    pub(crate) paged_kv: Option<generate::PagedKvConfig>,
    /// `Some` when `FRINK_PREFIX_CACHE_ENTRIES` is set: a shared,
    /// LRU-bounded store of previously processed prompt+KV-state
    /// snapshots (see `frink_models::PrefixCache`), consulted so a
    /// request that *extends* an earlier one -- the common multi-turn-
    /// chat case -- can skip recomputing the shared part. Mutually
    /// exclusive with `kv_pool` (see `generate::generate`'s doc
    /// comment for why); `None` (the default) means every request
    /// processes its full prompt from scratch, exactly as before this
    /// existed.
    pub(crate) prefix_cache: Option<Arc<Mutex<PrefixCache>>>,
    /// Server-side per-session conversation history -- see
    /// `session::SessionStore`'s doc comment.
    /// Always present (unlike `kv_pool`/`prefix_cache`, it's not
    /// opt-in): a request that never sends `session_id` simply never
    /// touches it, at negligible cost (one empty `HashMap`).
    pub(crate) sessions: session::SessionStore,
    pub(crate) requests_total: std::sync::atomic::AtomicU64,
    pub(crate) request_errors_total: std::sync::atomic::AtomicU64,
    pub(crate) started_at: std::time::Instant,
    /// Milliseconds after `started_at` at which the last request
    /// finished; 0 means none has. Reported by `/health` as an age, so a
    /// client that sees a slow health poll from a GPU-saturated server
    /// has positive evidence of liveness instead of declaring it dead.
    pub(crate) last_request_ms: std::sync::atomic::AtomicU64,
    /// Backend capability probe behind `/health` (see `health` module).
    pub(crate) detection: Arc<health::Detection>,
    /// Loaded MCP config (`--mcp-config`); tool invocation not wired yet.
    pub(crate) mcp: Option<mcp::LoadedMcpConfig>,
    /// Whether a swapped-in GGUF model should get a continuous-batching
    /// worker, decided once at startup from the same env var and
    /// exclusions as the initial load.
    pub(crate) continuous_batching_enabled: bool,
    /// `--model-draft`, loaded at startup. A swapped-in model is
    /// checked against it before it is published (`admin`).
    pub(crate) draft: Option<server_draft::ServerDraft>,
    /// Serializes private-loop Metal decodes when continuous batching is
    /// off, so that one generation at a time holds a device KV, which no
    /// budget prices. A ration and not what makes the answers right: each
    /// sequence owns its device state (#875), and `/v1/embeddings` and a
    /// slot save run beside a generation without taking this.
    pub(crate) metal_private_decode_gate: Option<Arc<std::sync::Mutex<()>>>,
    /// The model id a load task is currently working on, so
    /// `/admin/models` can report `loading` for it. Separate from
    /// `load_in_progress` because that is a gate and this is a label.
    pub(crate) loading_model: Mutex<Option<String>>,
    /// The last failed load, as `(model id, message)`. Sticky until the
    /// next successful load so `/admin/models` can say *why* an entry
    /// is in `error` without the user retrying to find out.
    pub(crate) last_load_error: Mutex<Option<(String, String)>>,
    /// Live serving counters and the two sliding-window rates behind
    /// `/v1/stats`, and the feed both decode paths write them through --
    /// see `crate::stats::ServingFeed`. Distinct from
    /// `stats`, which is the historical ring: this is what is happening
    /// *now*, and it decays to zero when nothing is.
    pub(crate) serving: crate::stats::ServingFeed,
    /// The gate every request, cache rebuild and shutdown passes
    /// through -- see `crate::policy::maintenance::MaintenanceGate`. Held across none
    /// of them: each operation takes it, reads or moves the state, and
    /// releases before doing any work.
    pub(crate) maintenance: Mutex<crate::policy::maintenance::MaintenanceGate>,
    /// The live memory reading behind `/v1/stats`, re-probed at most
    /// once per [`FOOTPRINT_TTL_MS`] -- see
    /// `cache_admin::footprint_json`. A `Mutex` and not an atomic
    /// because holding it across the probe is what collapses concurrent
    /// pollers onto ONE VMA walk.
    pub(crate) footprint:
        Mutex<crate::policy::footprint::ProbeCache<crate::policy::footprint::Footprint>>,
    /// Wall-clock second this process started serving.
    ///
    /// Distinct from `started_at`, which is an `Instant` and has no
    /// wall clock at all. This exists so an accounting receipt's id can
    /// be derived from something stable for the life of THIS process
    /// and different in the next one: a pid alone is reused across
    /// restarts, and a restarted engine reusing a previous
    /// generation's receipt id would have its own receipt silently
    /// skipped as already written.
    pub(crate) started_unix: u64,
    /// The prompt each slot id last saved or restored, so
    /// `action=erase` can empty that slot and no other
    /// ([`slots::SlotRecords`]).
    pub(crate) slot_records: slots::SlotRecords,
    /// Who watches the experts, and the word that ends their streams when
    /// the server stops.
    pub(crate) expert_watchers: Arc<admin::experts::Watchers>,
    /// The keys a request must present one of, the same ring
    /// [`limits::require_api_key`] checks. `None`: no key is needed.
    pub(crate) api_keys: Option<Arc<api_keys::KeyRing>>,
    /// The coding agents of a server started with `--agent-dir`.
    pub(crate) agents: Option<Arc<agent_sessions::AgentSessions>>,
}

/// How long a memory reading is served before it is taken again.
///
/// Two seconds: long enough that a dashboard polling once a second
/// costs one probe rather than one per poll, short enough that an
/// operator watching a load ramp sees it move.
pub(crate) const FOOTPRINT_TTL_MS: u64 = 2_000;

impl AppState {
    /// Clones the active model's `Arc` and releases the lock before
    /// returning. Every caller then runs against its own handle, so no
    /// decode ever holds this lock -- see [`AppState::active`].
    pub(crate) fn active(&self) -> Option<Arc<ActiveModel>> {
        self.active
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// [`AppState::active`] for a request that cannot proceed without a
    /// model. 503 with a `Retry-After`-shaped explanation is the honest
    /// answer while nothing is loaded; the alternative -- keeping a
    /// stale model around so the endpoint never fails -- would serve
    /// tokens from a checkpoint the operator explicitly unloaded.
    /// True while a `POST /sleep` is in effect.
    pub(crate) fn is_sleeping(&self) -> bool {
        self.slept
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    /// What `GET /props` answers while asleep: the snapshot `POST /sleep`
    /// took of the model it dropped ([`props::snapshot`]).
    pub(crate) fn slept_props(&self) -> Option<serde_json::Value> {
        self.slept
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|slept| slept.props.clone())
    }

    pub(crate) fn require_active(&self) -> Result<Arc<ActiveModel>, ApiError> {
        if let Some(active) = self.active() {
            return Ok(active);
        }
        // Asleep is not the same as empty, and telling a caller to
        // load a model they never chose would send them to the wrong
        // knob. Distinct `type` so a client can branch on it.
        if self.is_sleeping() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({"error": {
                    "message": "this server is asleep; POST /wake_up to reload the model it put \
                                away",
                    "type": "server_sleeping"
                }})),
            ));
        }
        Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"error": {
                "message": "no model is loaded; POST /admin/models/load with an id from \
                            GET /admin/models",
                "type": "model_not_loaded"
            }})),
        ))
    }

    /// [`AppState::active`]'s *generation* model only, for the many
    /// call sites that do not care about the batcher.
    ///
    /// Two refusals live behind this one `?`: nothing loaded (503, from
    /// [`AppState::require_active`]) and an encoder loaded (501, from
    /// [`ActiveModel::generative`]). They are different answers to
    /// different questions and neither may be given for the other.
    pub(crate) fn require_model(&self) -> Result<Arc<Model>, ApiError> {
        Ok(Arc::clone(self.require_active()?.generative()?))
    }

    /// Publishes a new active model (or `None` to unload) and returns
    /// the previous one.
    ///
    /// The write lock is held only for the pointer swap. The returned
    /// value is the caller's to drop *outside* the lock: dropping a
    /// multi-gigabyte model can take a moment, and doing it under the
    /// lock would block every reader for exactly as long.
    pub(crate) fn swap_active(&self, next: Option<Arc<ActiveModel>>) -> Option<Arc<ActiveModel>> {
        let mut guard = self.active.write().unwrap_or_else(|p| p.into_inner());
        let previous = std::mem::replace(&mut *guard, next);
        drop(guard);
        // Nothing can use the old model's prefixes (`Scope` names the
        // model), so they would only hold memory. A request still running
        // on it stores one more when it ends: matched by nothing, it goes
        // when the cache needs the room or at the next swap.
        if let Some(pc) = &self.prefix_cache {
            pc.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
        // The paged store's pages are counted, so there a late one is
        // not taken at all (`generate::PagedKvConfig::retire`).
        let old = previous.as_ref().and_then(|p| p.generative().ok());
        if let (Some(paged), Some(old)) = (&self.paged_kv, old.and_then(|m| m.gguf_decoder())) {
            paged.retire(old);
        }
        previous
    }

    /// Stamps "a request just finished" for `/health`'s liveness
    /// vouching. Relaxed: this is a freshness hint, not a
    /// synchronization point.
    pub(crate) fn mark_request_finished(&self) {
        let ms = self.started_at.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_request_ms
            .store(ms, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn uptime(&self) -> Duration {
        self.started_at.elapsed()
    }

    pub(crate) fn requests_total(&self) -> u64 {
        self.requests_total
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn errors_total(&self) -> u64 {
        self.request_errors_total
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn cache_stats(&self) -> response_cache::CacheStats {
        lock_cache(&self.response_cache).stats()
    }

    /// Seconds since the last request finished, or `None` when none
    /// has. Same derivation `/health` uses, so the two agree.
    pub(crate) fn last_request_age_seconds(&self) -> Option<f64> {
        let last = self
            .last_request_ms
            .load(std::sync::atomic::Ordering::Relaxed);
        (last > 0)
            .then(|| self.uptime().as_secs_f64() - (last as f64 / 1000.0))
            .map(|age| age.max(0.0))
    }

    pub(crate) fn loading_model_id(&self) -> Option<String> {
        self.loading_model
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub(crate) fn set_loading_model(&self, id: Option<String>) {
        *self.loading_model.lock().unwrap_or_else(|p| p.into_inner()) = id;
    }

    pub(crate) fn last_load_error(&self) -> Option<(String, String)> {
        self.last_load_error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub(crate) fn set_last_load_error(&self, error: Option<(String, String)>) {
        *self
            .last_load_error
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = error;
    }

    /// Records one finished request in the `/admin/stats` ring buffer.
    ///
    /// `attribution` is threaded from the request's own headers rather
    /// than looked up here: by the time a generation task finishes, the
    /// request parts are long gone, and reconstructing "who was that"
    /// afterwards is exactly the guessing the monitor exists to avoid.
    /// The model that would serve a request right now, as `/v1/models`
    /// names it. `None` when nothing is loaded.
    pub(crate) fn active_model_name(&self) -> Option<String> {
        self.active().map(|a| a.name().to_string())
    }

    /// The encoder `/v1/embeddings` should use, from either of the two
    /// ways one gets here.
    ///
    /// `FRINK_EMBEDDING_MODEL_PATH` wins over an encoder loaded as the
    /// active model, and it has to: a deployment that names both has
    /// asked for the side-car explicitly, while the active model may
    /// have been swapped in by `/admin/models/load` since. Only one of
    /// the two is ever set in practice -- the side-car exists so a
    /// *generative* model can be active at the same time.
    pub(crate) fn embedding_model(&self) -> Option<Arc<frink_models::EmbeddingModel>> {
        self.embedding
            .clone()
            .or_else(|| self.active().and_then(|a| a.encoder().map(Arc::clone)))
    }

    /// What `/v1/embeddings` is actually charging against, for the
    /// `/admin/stats` ring: the embedding model when one is serving,
    /// otherwise whichever decoder is active.
    pub(crate) fn embedding_model_name(&self) -> Option<String> {
        match self.embedding_model() {
            Some(e) => Some(e.name().to_string()),
            None => self.active_model_name(),
        }
    }

    pub(crate) fn record_request(&self, record: stats::Record<'_>) {
        self.stats.record(stats::entry(record));
    }
}

/// Defense in depth: if a panic ever happened while this lock was held
/// (none of the CPU-bound decode work runs under it, so this should be
/// very unlikely), recovering the inner state on poison rather than
/// `.unwrap()`ing keeps the cache from permanently bricking the server.
pub(crate) fn lock_cache(cache: &Mutex<ResponseCache>) -> MutexGuard<'_, ResponseCache> {
    cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
