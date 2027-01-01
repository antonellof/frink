//! `POST /slots/{id_slot}?action=save|restore|erase`: persist a
//! prompt's KV state to disk and read it back, so a long system prompt
//! survives a restart, and empty a slot again. `GET /slots`, the live
//! listing, is [`listing`].
//!
//! # llama.cpp's shape, and where frink's differs
//!
//! The route, the query parameter, the gate and the response fields are
//! llama.cpp's, so a client written against `llama-server` works
//! unchanged: `tools/server/server.cpp:273` registers
//! `POST /slots/:id_slot`, `server-context.cpp:4536-4567` dispatches on
//! `action` and refuses everything when `--slot-save-path` is unset, and
//! `server-task.cpp:1570-1592` is the `n_saved`/`n_written` /
//! `n_restored`/`n_read` response body reproduced here, beside
//! `server-task.cpp`'s `id_slot`/`n_erased` for an erase.
//!
//! Two things genuinely differ, and both are said out loud rather than
//! emulated:
//!
//! - **`id_slot` is bookkeeping.** llama.cpp has N fixed slots, each
//!   owning a KV region for the whole process lifetime, and `-np` sets
//!   N. frink builds a request's KV per request and shares prefixes
//!   through ONE `PrefixCache`, so there is no per-slot region for an
//!   id to select. The id is validated and echoed so llama.cpp clients
//!   and their logs keep working; what it does not do is pick between
//!   independent caches, because there are not any.
//! - **`save` names its prompt.** llama.cpp saves whatever the slot was
//!   last serving. Nothing here is "last serving" anything, so the save
//!   body carries the `prompt` to prefill and store. That is also the
//!   operation an operator actually wants: warm a specific system
//!   prompt, not whichever request happened to land on slot 3.
//!
//! `action=erase` empties ONE slot, as upstream's does: see
//! [`SlotRecords`] for how a slot id finds its state in a cache that
//! every slot shares.
//!
//! # Where the state goes
//!
//! Into the server's existing [`PrefixCache`], which the private decode
//! path already consults on every request. That is the whole point of
//! not inventing a second store: a restored slot is found by the same
//! lookup that finds a warm prefix, so there is no second code path to
//! keep in agreement with the first, and no way for a slot to be
//! present-but-unused. It also means slots require
//! `FRINK_PREFIX_CACHE_ENTRIES`, and say so when it is unset.
//!
//! # Safety of a restore
//!
//! A slot file is raw attention state. Restoring it under different
//! weights produces confident wrong tokens, not an error, so identity
//! is checked before anything is stored: see [`identity`] for what is
//! hashed and why the obvious keys (path, size, decoder config) are all
//! insufficient.

mod file;
mod identity;
pub(crate) mod listing;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::Json;
use serde::Deserialize;

use frink_core::cache::KvCache;
use frink_models::{Decoder, PrefixCache, Scope};

use crate::lora::{self, LoraLease};
use crate::{ActiveModel, ApiError, AppState};

use file::SlotPayload;
use identity::SlotIdentity;

/// Directory slot files live in: llama.cpp's `--slot-save-path`.
///
/// Read per request rather than cached, because the refusal when it is
/// unset is the documented behaviour and a cached `None` would be
/// indistinguishable from a cached path in the error.
fn slot_dir() -> Option<PathBuf> {
    std::env::var("FRINK_SLOT_SAVE_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

#[derive(Debug, Deserialize)]
pub(crate) struct SlotQuery {
    #[serde(default)]
    action: String,
}

#[derive(Debug, Deserialize)]
struct SlotBody {
    filename: Option<String>,
    /// The prompt whose KV this slot holds. Required for `save`; see
    /// the module note for why llama.cpp does not need one.
    prompt: Option<String>,
}

/// The crate's small error pair, not a built `Response`: a `Response`
/// carries an `axum::body::Body` and makes every `Result` in this module
/// enormous on its Err side, which clippy's `result_large_err` is right
/// about.
fn error(status: StatusCode, message: String, kind: &str) -> ApiError {
    (
        status,
        Json(serde_json::json!({
            "error": {"message": message, "type": kind, "code": status.as_u16()}
        })),
    )
}

/// The prompt each slot id last saved or restored.
///
/// llama.cpp's erase drops one slot's tokens (`SERVER_TASK_TYPE_SLOT_ERASE`
/// in `server-context.cpp`) and answers with how many it held. frink's
/// slots share one [`PrefixCache`], so what makes a slot erasable is
/// knowing which entry is its: this record, written by every save and
/// restore. An erase forgets the record and drops the cache entry for
/// exactly those tokens, unless another slot id still records the same
/// prompt: that entry is the other slot's state too, and an erase of
/// one slot must not empty it. A longer entry that merely starts with the
/// prompt is a request's continuation and stays.
#[derive(Default)]
pub(crate) struct SlotRecords(Mutex<HashMap<u32, Vec<usize>>>);

impl SlotRecords {
    fn record(&self, id_slot: u32, tokens: Vec<usize>) {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id_slot, tokens);
    }

    /// Empties `id_slot`, and returns upstream's `n_erased`: the tokens
    /// the slot held, `0` for one that held nothing.
    ///
    /// The records lock is taken before the cache lock, and save and
    /// restore never hold the cache while recording, so the two cannot
    /// wait on each other.
    fn erase(&self, id_slot: u32, cache: &Mutex<PrefixCache>) -> usize {
        let mut records = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let Some(tokens) = records.remove(&id_slot) else {
            return 0;
        };
        if !records.values().any(|other| *other == tokens) {
            cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&tokens);
        }
        tokens.len()
    }
}

/// llama.cpp's `fs_validate_filename` in the strict direction: a slot
/// name is a bare file name, and anything that could leave the
/// configured directory is rejected rather than sanitized.
///
/// Whitelist, not blacklist. A blacklist of `..` and `/` has to be
/// right about every encoding of every separator on every platform; a
/// whitelist of `[A-Za-z0-9._-]` cannot name a parent directory at all.
fn validate_filename(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("filename is empty".to_string());
    }
    if name.len() > 255 {
        return Err(format!(
            "filename is {} bytes; a slot name may be at most 255",
            name.len()
        ));
    }
    if name.starts_with('.') {
        return Err(
            "filename starts with '.'; a slot name may not be a dotfile or a \
                    relative-path component"
                .to_string(),
        );
    }
    if let Some(bad) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '.' || *c == '_' || *c == '-'))
    {
        return Err(format!(
            "filename contains {bad:?}; a slot name may use only ASCII letters, digits, '.', \
             '_' and '-'"
        ));
    }
    Ok(())
}

/// Why a slot file, one geometry for every layer and K and V rows alone,
/// does not hold what `config`'s model keeps, or `None` when it does.
fn layout_refusal(config: &frink_models::ModelConfig) -> Option<String> {
    // Mamba's, a delta net's or a short convolution's state beside the
    // rows: a request that went on from the rows alone would answer as if
    // that state had seen nothing (`frink_core::recurrent_state`).
    if config.has_recurrent_layers() {
        return Some(
            "slots are implemented for models whose whole state is K and V rows; this model \
             also keeps a recurrent state, which the slot file does not hold"
                .to_string(),
        );
    }
    // The slot file header carries ONE `n_kv_heads` and ONE `head_dim`
    // for every layer (`file::encode` writes the first layer's), so a
    // model whose layers cache different widths
    // (`frink_models::layer_shapes`, deci / openelm; or
    // `frink_models::swa_head_dims`, domynedge's sliding layers) has no
    // faithful encoding in this format. Refuse rather than write a
    // header that describes only layer 0.
    if !config.cache_geometry_uniform() {
        return Some(
            "slots are implemented for models whose layers all cache the same KV width; this \
             model's layers differ (per-layer head counts or head widths), and the slot file \
             header holds one geometry"
                .to_string(),
        );
    }
    // An adapter switch's router layer is one more cache, one head wide
    // (`frink_models::adapter_switch`): the header's one geometry and
    // its layer count describe neither it nor the layers beside it.
    if config.adapter_switch.is_some() {
        return Some(
            "slots are implemented for models whose layers all cache the same KV width; this \
             model's adapter router layer caches one head past its last block, and the slot \
             file header holds one geometry"
                .to_string(),
        );
    }
    // The same header holds ONE `head_dim` for K and V; a model whose V
    // head width differs (MiMo-V2, `frink_models::kv_head_dims`) has no
    // faithful encoding either.
    config.kv_head_dims_split().then(|| {
        format!(
            "slots are implemented for models whose K and V heads share one width; this \
             model's are {} and {}, and the slot file header holds one head_dim",
            config.head_dim,
            config.v_head_dim()
        )
    })
}

/// What this server is serving, as a slot identity, or a refusal
/// naming what is missing. Asked under the lease the KV is computed or
/// stored under, so its adapters are the ones that KV belongs to.
fn serving_identity(
    active: &ActiveModel,
    lease: &LoraLease,
) -> Result<(SlotIdentity, Arc<Decoder>), ApiError> {
    let model = active.generative()?;
    let Some(decoder) = model.gguf_decoder() else {
        return Err(error(
            StatusCode::NOT_IMPLEMENTED,
            "slots are implemented for the generic GGUF decoder only; this server is serving a \
             dedicated engine whose KV layout this format does not describe"
                .to_string(),
            "unsupported_feature",
        ));
    };
    let Some(path) = active.checkpoint_path.as_ref() else {
        return Err(error(
            StatusCode::NOT_IMPLEMENTED,
            identity::FingerprintError::NoCheckpoint.to_string(),
            "unsupported_feature",
        ));
    };
    if let Some(why) = layout_refusal(&decoder.config) {
        return Err(error(
            StatusCode::NOT_IMPLEMENTED,
            why,
            "unsupported_feature",
        ));
    }
    // The body is f32 rows. An f16 row widens and narrows back exactly;
    // a q8_0 row is rotated and quantized (`frink_core::kv_q8`), and
    // widening it and storing it again would quantize it a second time.
    //
    // The file also names ONE type for K and V (its identity's), so a
    // cache whose halves differ (`--ctk` and `--ctv` apart) is refused
    // too rather than restored at a type it was not saved at.
    let types = decoder.config.kv_types;
    let dtype = match types.uniform() {
        Some(d) if d != frink_core::kv_store::KvDtype::Q8_0 => d,
        _ => {
            return Err(error(
                StatusCode::NOT_IMPLEMENTED,
                format!(
                    "slots hold f32 or f16 K/V rows, one type for K and V; this server's \
                     cache is K {} and V {} (--ctk {} --ctv {}), which does not round trip \
                     through the slot file's f32 body",
                    types.k.name(),
                    types.v.name(),
                    types.k.name(),
                    types.v.name()
                ),
                "unsupported_feature",
            ));
        }
    };
    let unreadable = |e: identity::FingerprintError| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            e.to_string(),
            "checkpoint_unreadable",
        )
    };
    let fingerprint = identity::fingerprint_gguf(path).map_err(unreadable)?;
    let adapters = identity::adapters(decoder, lease).map_err(unreadable)?;
    let config = &decoder.config;
    Ok((
        SlotIdentity {
            model_name: config.name.to_string(),
            n_layers: decoder.layers.len(),
            n_kv_heads: config.n_kv_heads,
            head_dim: config.head_dim,
            dtype,
            fingerprint,
            adapters,
        },
        Arc::clone(decoder),
    ))
}

/// `POST /slots/{id_slot}?action=save|restore|erase`. Every action needs
/// `--slot-save-path`, erase included, as upstream checks it before it
/// dispatches.
pub(crate) async fn post_slot(
    State(state): State<Arc<AppState>>,
    AxumPath(id_slot): AxumPath<String>,
    Query(query): Query<SlotQuery>,
    body: String,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Some(dir) = slot_dir() else {
        return Err(error(
            StatusCode::NOT_IMPLEMENTED,
            "This server does not support slots action. Start it with `--slot-save-path`"
                .to_string(),
            "unsupported_feature",
        ));
    };
    let Ok(id_slot) = id_slot.parse::<u32>() else {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Invalid slot ID".to_string(),
            "invalid_request_error",
        ));
    };
    act(state, dir, id_slot, &query.action, body).await
}

async fn act(
    state: Arc<AppState>,
    dir: PathBuf,
    id_slot: u32,
    action: &str,
    body: String,
) -> Result<Json<serde_json::Value>, ApiError> {
    match action {
        "save" => save(state, dir, id_slot, body).await,
        "restore" => restore(state, dir, id_slot, body).await,
        "erase" => erase(&state, id_slot),
        other => Err(error(
            StatusCode::BAD_REQUEST,
            format!("Invalid action {other:?}: expected save, restore or erase"),
            "invalid_request_error",
        )),
    }
}

/// upstream's erase: `{"id_slot", "n_erased"}`. Like save and restore
/// it needs the prefix cache: without one no slot can hold anything.
fn erase(state: &AppState, id_slot: u32) -> Result<Json<serde_json::Value>, ApiError> {
    let cache = require_prefix_cache(state)?;
    let n_erased = state.slot_records.erase(id_slot, &cache);
    Ok(Json(serde_json::json!({
        "id_slot": id_slot,
        "n_erased": n_erased,
    })))
}

fn parse_body(body: &str) -> Result<SlotBody, ApiError> {
    let invalid = |why| error(StatusCode::BAD_REQUEST, why, "invalid_request_error");
    let not_json = |e| invalid(format!("slot request body is not JSON: {e}"));
    let body: serde_json::Value = serde_json::from_str(body).map_err(not_json)?;
    if body["prompt"].get("multimodal_data").is_some() {
        return Err(invalid(
            "`prompt.multimodal_data`: a slot file holds text tokens only, so a prompt with \
             images cannot be saved or restored (llama-server writes its media chunks to the \
             file)"
                .to_string(),
        ));
    }
    serde_json::from_value(body).map_err(not_json)
}

fn slot_path(dir: &std::path::Path, body: &SlotBody) -> Result<PathBuf, ApiError> {
    let Some(filename) = body.filename.as_deref() else {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "slot request needs a \"filename\"".to_string(),
            "invalid_request_error",
        ));
    };
    validate_filename(filename).map_err(|why| {
        error(
            StatusCode::BAD_REQUEST,
            format!("Invalid filename: {why}"),
            "invalid_request_error",
        )
    })?;
    Ok(dir.join(filename))
}

/// The prefix cache, or the refusal naming the variable that turns it
/// on. Slots without it would write files nothing could ever use.
fn require_prefix_cache(
    state: &AppState,
) -> Result<Arc<std::sync::Mutex<frink_models::PrefixCache>>, ApiError> {
    state.prefix_cache.clone().ok_or_else(|| {
        error(
            StatusCode::NOT_IMPLEMENTED,
            "slots store and restore into this server's prefix cache, which is off: set \
             FRINK_PREFIX_CACHE_ENTRIES to a positive number of entries"
                .to_string(),
            "unsupported_feature",
        )
    })
}

async fn save(
    state: Arc<AppState>,
    dir: PathBuf,
    id_slot: u32,
    body: String,
) -> Result<Json<serde_json::Value>, ApiError> {
    let started = Instant::now();
    let body = parse_body(&body)?;
    let path = slot_path(&dir, &body)?;
    let Some(prompt) = body.prompt.as_deref() else {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "slot save needs a \"prompt\": frink has no per-slot KV region holding one \
             already, so the save names the prefix to warm"
                .to_string(),
            "invalid_request_error",
        ));
    };
    let active = state.require_active()?;
    let cache = require_prefix_cache(&state)?;
    let mut tokens = active.encode_any(prompt, frink_models::tokenizer::SpecialTokens::Parse);
    frink_models::tokenizer::prepend_bos(
        &mut tokens,
        active.generative_opt().and_then(|m| m.bos_id()),
    );
    if tokens.is_empty() {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "slot save prompt encodes to no tokens; there is no KV state to save".to_string(),
            "invalid_request_error",
        ));
    }

    let n_tokens = tokens.len();
    let recorded = tokens.clone();
    let n_written = blocking("save", "slot_write_failed", move || {
        // Held from the first row to the store: the scales may not change
        // under the prefill, nor between it and what it is labelled with.
        let lease = lora::lease(active.generative()?, None);
        let (identity, decoder) = serving_identity(&active, &lease)?;
        let payload = prefill_slot(&decoder, tokens);
        let written = publish(&path, &file::encode(&identity, &payload)).map_err(|e| {
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("writing the slot file: {e}"),
                "slot_write_failed",
            )
        })?;
        store(&cache, &decoder, payload, &lease);
        Ok(written)
    })
    .await?;
    state.slot_records.record(id_slot, recorded);
    Ok(Json(serde_json::json!({
        "id_slot": id_slot,
        "filename": body.filename,
        "n_saved": n_tokens,
        "n_written": n_written,
        "timings": {"save_ms": started.elapsed().as_secs_f64() * 1000.0},
    })))
}

/// Runs `work` off the async threads: it reads or writes a whole KV, and
/// waits for a request that runs under LoRA scales of its own.
async fn blocking<T: Send + 'static>(
    what: &str,
    failed: &str,
    work: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(work).await.unwrap_or_else(|e| {
        Err(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("the slot {what} task did not finish: {e}"),
            failed,
        ))
    })
}

/// Into the prefix cache, for requests under the scales in force, which
/// `_lease` keeps at what `payload` was computed or verified under.
fn store(cache: &Mutex<PrefixCache>, decoder: &Decoder, payload: SlotPayload, _lease: &LoraLease) {
    let scope = Scope::of(decoder, None, None);
    cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .store_scoped(
            payload.tokens.into(),
            payload.layers,
            Some(payload.pending_logits),
            scope,
        );
}

async fn restore(
    state: Arc<AppState>,
    dir: PathBuf,
    id_slot: u32,
    body: String,
) -> Result<Json<serde_json::Value>, ApiError> {
    let started = Instant::now();
    let body = parse_body(&body)?;
    let path = slot_path(&dir, &body)?;
    let active = state.require_active()?;
    let cache = require_prefix_cache(&state)?;
    let (tokens, n_read) = blocking("restore", "slot_read_failed", move || {
        read_into(&cache, &active, &path)
    })
    .await?;
    let n_restored = tokens.len();
    state.slot_records.record(id_slot, tokens);

    Ok(Json(serde_json::json!({
        "id_slot": id_slot,
        "filename": body.filename,
        "n_restored": n_restored,
        "n_read": n_read,
        "timings": {"restore_ms": started.elapsed().as_secs_f64() * 1000.0},
    })))
}

/// Reads the slot file at `path` into `cache`, if it is one of `active`
/// under the LoRA scales in force. Returns its tokens and its size.
fn read_into(
    cache: &Mutex<PrefixCache>,
    active: &ActiveModel,
    path: &std::path::Path,
) -> Result<(Vec<usize>, usize), ApiError> {
    // Held until the store, so the scales compared are the scales the
    // entry is labelled with.
    let lease = lora::lease(active.generative()?, None);
    let (identity, decoder) = serving_identity(active, &lease)?;
    let vocab = active.generative_opt().and_then(|m| m.vocab_size());

    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(error(
                StatusCode::NOT_FOUND,
                format!("no slot file {}", path.display()),
                "not_found",
            ))
        }
        Err(e) => {
            return Err(error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("reading the slot file: {e}"),
                "slot_read_failed",
            ))
        }
    };
    let n_read = bytes.len();
    let unverified = match file::decode(&bytes) {
        Ok(slot) => slot,
        Err(e) => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                format!("{}: {e}", path.display()),
                "invalid_slot_file",
            ))
        }
    };
    tracing::debug!(
        "restoring {}: saved under model {} with {} layers, checkpoint {}",
        path.display(),
        unverified.identity().model_name,
        unverified.identity().n_layers,
        unverified.identity().fingerprint,
    );
    let payload = match unverified.verify(&identity) {
        Ok(payload) => payload,
        Err(mismatch) => {
            return Err(error(
                StatusCode::BAD_REQUEST,
                format!(
                    "refusing to restore {}: {mismatch}. Restoring attention state computed by \
                     other weights does not fail, it answers wrongly",
                    path.display()
                ),
                "slot_model_mismatch",
            ))
        }
    };
    // The one thing the file's own arithmetic cannot check: a token id
    // is only meaningful against a vocabulary, and this file's ids were
    // written by a tokenizer, not measured from the payload.
    if let Some(vocab) = vocab {
        if let Some(&bad) = payload.tokens.iter().find(|&&t| t >= vocab) {
            return Err(error(
                StatusCode::BAD_REQUEST,
                format!(
                    "refusing to restore {}: it names token id {bad}, and this model's \
                     vocabulary has {vocab} tokens",
                    path.display()
                ),
                "slot_model_mismatch",
            ));
        }
    }

    let tokens = payload.tokens.clone();
    store(cache, &decoder, payload, &lease);
    Ok((tokens, n_read))
}

/// Runs the prompt through the decoder and returns exactly what the
/// prefix cache stores for a finished request: the tokens, one KV cache
/// per layer, and the logits predicting the token after them.
///
/// `host_kv = true` and the Metal sync are not optional and not
/// belt-and-braces. A Metal prefill leaves the real K/V on the device
/// and the host rows zero-filled; a snapshot taken without them is all
/// zeros, and the request that restores it answers fluent nonsense.
/// That exact bug is recorded at `generate::forward_prompt_batch`, and
/// this path would have reproduced it.
fn prefill_slot(decoder: &Decoder, tokens: Vec<usize>) -> SlotPayload {
    let mut layers: Vec<KvCache> = decoder.config.new_kv_caches();
    // A slot file holds every position of every layer: its header
    // carries one position count and the body one row per position
    // (`file::encode`). A windowed layer that evicted during this
    // prefill would write fewer rows than the header says, and the file
    // would be refused on restore. So the prefill keeps every row; the
    // prefix-cache copies made from it may window again, because a
    // clone drops the mark (#61).
    for layer in &mut layers {
        layer.forbid_eviction();
    }
    let pending_logits =
        crate::generate::forward_prompt_batch(decoder, &tokens, 0, &mut layers, true, &|_| ());
    #[cfg(feature = "metal")]
    decoder.sync_metal_attn_kv_to_host(&mut layers);
    SlotPayload {
        tokens,
        pending_logits,
        layers,
    }
}

/// Temp file, `fsync`, rename. A reader sees the whole slot or no slot,
/// never a half-written one.
fn publish(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<u64> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(bytes.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: drop the `multimodal_data` check; the refusal names a
    /// type instead.
    #[test]
    fn a_slot_prompt_with_images_is_refused_by_name() {
        let body = r#"{"filename":"a","prompt":{"prompt_string":"x","multimodal_data":["AA"]}}"#;
        let (status, refusal) = parse_body(body).err().unwrap();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let message = refusal.0["error"]["message"].as_str().unwrap();
        assert!(message.contains("prompt.multimodal_data"), "{message}");
        let plain = parse_body(r#"{"filename":"a","prompt":"x"}"#).ok().unwrap();
        assert_eq!(plain.prompt.as_deref(), Some("x"));
    }

    /// Falcon-H1's layers are all alike, so its rows fitted the header and
    /// its Mamba-2 states were dropped without a word.
    ///
    /// Sabotage: drop the recurrent arm of `layout_refusal`; red.
    #[test]
    fn a_recurrent_model_has_no_slots_and_is_told_why() {
        let refusal = |name: &str| {
            let path = format!(
                "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
                env!("CARGO_MANIFEST_DIR")
            );
            let file = frink_gguf::GgufFile::open(path).unwrap();
            layout_refusal(&frink_models::ModelConfig::from_gguf(&file).unwrap())
        };
        for name in ["falcon_h1", "qwen35", "quark", "quark_global_first"] {
            let why = refusal(name).unwrap_or_else(|| panic!("{name} has slots"));
            assert!(why.contains("recurrent state"), "{name}: {why}");
        }
        assert_eq!(refusal("glm4"), None);
    }

    /// A model with one adapter in its KV at scale 1, its
    /// checkpoint and its adapter real files, and an empty slot directory.
    fn served(name: &str) -> (Arc<AppState>, Arc<Decoder>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("frink-slot-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str| {
            let path = dir.join(name);
            let name = frink_gguf::GgufValue::String(name.into());
            let metadata = [("general.name".to_string(), name)].into();
            let out = std::fs::File::create(&path).unwrap();
            let out = frink_gguf::writer::GgufWriter::create(out, &metadata, vec![]).unwrap();
            out.finish().unwrap();
            path
        };
        let model = crate::lora::http_tests::model_with_values(40.0, Some(&file("values.gguf")));
        let decoder = Arc::clone(model.gguf_decoder().unwrap());
        let mut state = crate::tests::test_state_at(
            model,
            crate::response_cache::ResponseCache::new(16, std::time::Duration::from_secs(60)),
            Some(file("model.gguf")),
        );
        state.prefix_cache = Some(Arc::new(Mutex::new(PrefixCache::new(4))));
        (Arc::new(state), decoder, dir)
    }

    const PROMPT: &str = "the quick brown fox";

    async fn slot(
        state: &Arc<AppState>,
        dir: &std::path::Path,
        action: &str,
    ) -> Result<serde_json::Value, (StatusCode, String)> {
        let body = serde_json::json!({"filename": "a.fslot", "prompt": PROMPT}).to_string();
        match act(Arc::clone(state), dir.into(), 0, action, body).await {
            Ok(Json(body)) => Ok(body),
            Err((status, Json(body))) => Err((status, body.to_string())),
        }
    }

    /// ZAYA1 carries convolution rows beside its K and V, Metis 1.6 two states
    /// for every Mamba-2 layer of every pass and RWKV a matrix a head, which no
    /// slot file holds: nothing is written and nothing read back.
    ///
    /// Sabotage: answer another reason in `serving_identity`; red.
    #[tokio::test]
    async fn an_engine_with_a_carried_state_has_no_slots_and_is_told_why() {
        use crate::engine_serve_tests::{metis16, rwkv7, zaya1};
        for (name, model) in [
            ("zaya1", zaya1()),
            ("metis16", metis16()),
            ("rwkv7", rwkv7()),
        ] {
            let (_, _, dir) = served(name);
            let cache =
                crate::response_cache::ResponseCache::new(4, std::time::Duration::from_secs(9));
            let mut state = crate::tests::test_state(model, cache);
            state.prefix_cache = Some(Arc::new(Mutex::new(PrefixCache::new(4))));
            let state = Arc::new(state);
            for action in ["save", "restore"] {
                let (status, why) = slot(&state, &dir, action).await.unwrap_err();
                assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{action}: {why}");
                assert!(why.contains("dedicated engine"), "{action}: {why}");
            }
            assert!(!dir.join("a.fslot").exists());
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    /// Rows computed under one set of scales are refused under another,
    /// and by the model without the adapter.
    ///
    /// Sabotage: leave the adapters out of `identity::adapters`; red.
    #[tokio::test]
    async fn a_slot_saved_under_other_lora_scales_is_refused_by_name() {
        let (state, decoder, dir) = served("scales");
        let n = PROMPT.len();
        assert_eq!(slot(&state, &dir, "save").await.unwrap()["n_saved"], n);
        assert_eq!(
            slot(&state, &dir, "restore").await.unwrap()["n_restored"],
            n
        );

        let cache = state.prefix_cache.as_ref().unwrap();
        cache.lock().unwrap().clear();
        for scale in [0.5, 0.0] {
            decoder.set_lora_scales(&[(0, scale)]).unwrap();
            let (status, why) = slot(&state, &dir, "restore").await.unwrap_err();
            assert_eq!(status, StatusCode::BAD_REQUEST, "{why}");
            assert!(why.contains("slot_model_mismatch"), "{why}");
            assert!(
                why.contains("LoRA adapters") && why.contains("@1 "),
                "{why}"
            );
            assert_eq!(cache.lock().unwrap().stats().entries, 0);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A save waits for a request that runs under scales of its own, and a
    /// restore too: neither may read them as the server's.
    ///
    /// Sabotage: prefill before taking the lease in `save`; red. A restore
    /// has no such way round: `serving_identity` asks for the lease.
    #[tokio::test]
    async fn a_slot_never_takes_the_scales_of_a_request_running_beside_it() {
        let (state, decoder, dir) = served("beside");
        for action in ["save", "restore"] {
            let active = state.require_active().unwrap();
            let request = lora::lease(active.generative().unwrap(), Some(&[0.5]));
            assert_eq!(decoder.lora_scales(), [0.5]);
            let beside = tokio::spawn({
                let (state, dir) = (Arc::clone(&state), dir.clone());
                async move { slot(&state, &dir, action).await }
            });
            let early = {
                let deadline = Instant::now() + std::time::Duration::from_millis(300);
                while !beside.is_finished() && Instant::now() < deadline {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                beside.is_finished()
            };
            drop(request);
            let done = beside.await.unwrap();
            assert!(!early, "{action} did not wait: {done:?}");
            done.unwrap();
        }
        // What was saved is the server's scales' rows, under their label.
        let fresh = prefill_slot(&decoder, PROMPT.bytes().map(usize::from).collect());
        let bytes = std::fs::read(dir.join("a.fslot")).unwrap();
        let saved = file::decode(&bytes).unwrap();
        assert!(saved.identity().adapters.ends_with("@1"));
        let identity = saved.identity().clone();
        let saved = saved.verify(&identity).ok().unwrap();
        assert_eq!(saved.pending_logits, fresh.pending_logits);
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The whitelist has to reject every way of naming a parent
    /// directory, including the ones a blacklist of "/" and ".." would
    /// miss.
    #[test]
    fn a_filename_that_could_leave_the_slot_directory_is_refused() {
        for bad in [
            "../escape",
            "..",
            ".",
            "sub/dir",
            "back\\slash",
            "nul\0byte",
            ".hidden",
            "",
        ] {
            assert!(
                validate_filename(bad).is_err(),
                "{bad:?} should not be a slot name"
            );
        }
    }

    #[test]
    fn an_ordinary_slot_name_is_accepted() {
        for good in ["system.fslot", "sys-prompt_v2.fslot", "a", "0"] {
            assert!(validate_filename(good).is_ok(), "{good:?}");
        }
    }

    fn one_layer(positions: usize) -> Vec<KvCache> {
        let mut cache = KvCache::new(1, 1);
        for i in 0..positions {
            cache.push(&[i as f32], &[i as f32]).unwrap();
        }
        vec![cache]
    }

    /// An erase empties the slot it names and reports upstream's
    /// `n_erased`; a slot that holds nothing erases nothing.
    ///
    /// Sabotage: skip the `remove` call in `SlotRecords::erase`; the
    /// cache still answers the prompt and this goes red.
    #[test]
    fn erase_empties_the_slot_it_names_and_counts_its_tokens() {
        let cache = Mutex::new(PrefixCache::new(8));
        let records = SlotRecords::default();
        let prompt = vec![1, 2, 3, 4];
        cache
            .lock()
            .unwrap()
            .store(prompt.clone(), one_layer(4), vec![0.0]);
        records.record(0, prompt.clone());

        assert_eq!(records.erase(7, &cache), 0, "slot 7 holds nothing");
        assert_eq!(records.erase(0, &cache), 4);
        assert_eq!(
            cache
                .lock()
                .unwrap()
                .find_longest_prefix(&prompt)
                .matched_len,
            0,
            "the slot's state is gone"
        );
        assert_eq!(records.erase(0, &cache), 0, "and erasing again is a no-op");
    }

    /// Two slots holding one prompt share one cache entry. Erasing one
    /// empties THAT slot and leaves the other's state where it was.
    #[test]
    fn erasing_one_slot_leaves_another_slot_with_the_same_prompt_warm() {
        let cache = Mutex::new(PrefixCache::new(8));
        let records = SlotRecords::default();
        let prompt = vec![5, 6, 7];
        cache
            .lock()
            .unwrap()
            .store(prompt.clone(), one_layer(3), vec![0.0]);
        records.record(0, prompt.clone());
        records.record(1, prompt.clone());

        assert_eq!(records.erase(0, &cache), 3);
        assert_eq!(
            cache
                .lock()
                .unwrap()
                .find_longest_prefix(&prompt)
                .matched_len,
            3,
            "slot 1 still holds it"
        );
        assert_eq!(records.erase(1, &cache), 3);
        assert_eq!(
            cache
                .lock()
                .unwrap()
                .find_longest_prefix(&prompt)
                .matched_len,
            0
        );
    }

    /// upstream's body, and the prefix cache it needs.
    #[test]
    fn erase_answers_upstreams_body_and_needs_the_prefix_cache() {
        let mut state = crate::tests::test_state(
            crate::tests::test_byte_model_with_facts(crate::model::GgufFacts::default()),
            crate::response_cache::ResponseCache::new(16, std::time::Duration::from_secs(60)),
        );
        let (status, _) = erase(&state, 3).unwrap_err();
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "no prefix cache");

        state.prefix_cache = Some(Arc::new(Mutex::new(PrefixCache::new(4))));
        let Json(body) = erase(&state, 3).expect("erased");
        assert_eq!(body, serde_json::json!({"id_slot": 3, "n_erased": 0}));
    }

    /// A length read off the wire, bounded by the format rather than by
    /// a chosen constant: 255 is the shortest maximum any filesystem
    /// frink targets imposes on a path component.
    #[test]
    fn an_over_long_filename_is_refused_rather_than_truncated() {
        let name = "a".repeat(256);
        assert!(validate_filename(&name).is_err());
        assert!(validate_filename(&name[..255]).is_ok());
    }
}
