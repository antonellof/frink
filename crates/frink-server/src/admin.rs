//! The `/admin` control surface: model inventory, model swap, the Hub
//! download job, task polling and server counters.
//!
//! ## What discovery is allowed to cost
//!
//! `GET /admin/models` reads **headers only**. `GgufFile::open` mmaps
//! the file and parses the metadata table plus the tensor descriptors;
//! it never touches a weight byte and never dequantizes anything, so
//! listing twenty checkpoints costs twenty header parses rather than
//! twenty loads. Anything that would need real work to answer -- what a
//! loaded model's true resident-set size is, for instance -- is
//! reported as `null`. A plausible number in that slot is worse than
//! no number, because the UI cannot tell it apart from a measured one.
//!
//! ## What the surface deliberately cannot do
//!
//! There is **no load-by-path endpoint**. A client names a model by an
//! id the server itself minted while scanning a directory it chose, so
//! there is no request shape that can make the server open an arbitrary
//! file. [`download`] is the mirror image: no `repo` or `file` value can
//! write outside the model directory. [`delete`] removes only what the
//! inventory lists there.

pub(crate) mod delete;
pub(crate) mod discover;
pub(crate) mod download;
pub(crate) mod experts;
#[cfg(test)]
mod test_files;
pub(crate) mod usable;

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use frink_api::{
    admin::{
        CancelResponse, LoadModelRequest, ModelEntry, ModelState, ModelsResponse, SleepResponse,
        StatsResponse, TaskAccepted, TaskKind, TasksResponse, UnloadResponse,
    },
    routes,
};

pub(crate) use discover::{discover, model_dirs, Discovered};

use crate::tasks::{Task, TaskGuard};
use crate::{ActiveModel, AppState};

pub(crate) fn json_error(status: StatusCode, message: &str, kind: &str) -> Response {
    (
        status,
        Json(serde_json::json!({"error": {"message": message, "type": kind}})),
    )
        .into_response()
}

pub(crate) async fn models(State(state): State<Arc<AppState>>) -> Response {
    let dirs = model_dirs();
    let active = state.active();
    let active_id = active.as_ref().and_then(|a| a.id.clone());
    let loading_id = state.loading_model_id();

    let found = tokio::task::spawn_blocking(move || discover(&dirs)).await;
    let found = match found {
        Ok(found) => found,
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("model discovery panicked: {e}"),
                "internal",
            )
        }
    };

    let last_error = state.last_load_error();
    let models = found
        .into_iter()
        .map(|d| {
            let state_of = if Some(&d.id) == active_id.as_ref() {
                ModelState::Loaded
            } else if Some(&d.id) == loading_id.as_ref() {
                ModelState::Loading
            } else if d.incomplete.is_some()
                || last_error.as_ref().is_some_and(|(id, _)| *id == d.id)
            {
                ModelState::Error
            } else {
                ModelState::Available
            };
            ModelEntry {
                id: d.id,
                path: d.path.display().to_string(),
                size_bytes: d.size_bytes,
                arch: d.arch,
                quant: d.quant,
                context_length: d.context_length,
                param_count: d.param_count,
                source: d.source,
                incomplete: d.incomplete.is_some(),
                error: if state_of == ModelState::Error {
                    d.incomplete
                        .or_else(|| last_error.as_ref().map(|(_, msg)| msg.clone()))
                } else {
                    None
                },
                state: state_of,
                // Deliberately unmeasured: frink keeps checkpoints
                // mmap-resident, so the honest answer is a page-cache
                // property this process cannot read. See ModelEntry.
                resident_bytes: None,
            }
        })
        .collect();

    Json(ModelsResponse {
        // The directory fixed at startup, not a fresh read of the
        // environment: it is also the only directory a download may
        // write into, and the UI should be told the same one.
        model_dir: state.model_dir.as_ref().map(|d| d.display().to_string()),
        active: active_id,
        models,
    })
    .into_response()
}

pub(crate) async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoadModelRequest>,
) -> Response {
    let dirs = model_dirs();
    let id = req.id.clone();
    let found = match tokio::task::spawn_blocking(move || discover(&dirs)).await {
        Ok(found) => found,
        Err(e) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("model discovery panicked: {e}"),
                "internal",
            )
        }
    };
    let Some(target) = found.iter().find(|d| d.id == id) else {
        return json_error(
            StatusCode::NOT_FOUND,
            &format!("no model with id '{id}' in the scanned model directories"),
            "not_found",
        );
    };
    if let Some(refusal) = incomplete_refusal(target) {
        return refusal;
    }
    let mmproj = match req.mmproj.as_deref().map(|id| find_projector(&found, id)) {
        None => None,
        Some(Ok(projector)) => Some(projector.path.display().to_string()),
        Some(Err((status, why))) => {
            let kind = if status == StatusCode::NOT_FOUND {
                "not_found"
            } else {
                "invalid_request_error"
            };
            return json_error(status, &why, kind);
        }
    };

    // One load at a time. Two concurrent loads would each allocate a
    // checkpoint's worth of memory and then one would win anyway.
    if state
        .load_in_progress
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return json_error(
            StatusCode::CONFLICT,
            "a model load is already in progress",
            "load_in_progress",
        );
    }

    let task = state
        .tasks
        .create(TaskKind::Load, format!("Loading {}", target.id));
    state.set_loading_model(Some(target.id.clone()));
    let task_id = task.task_id.clone();

    let state_for_task = Arc::clone(&state);
    let path = target.path.display().to_string();
    let model_id = target.id.clone();
    tokio::task::spawn_blocking(move || {
        // The guard, not the function, is what guarantees a verdict:
        // nothing awaits this handle, so a panic inside would otherwise
        // leave the task at `running` forever.
        let _guard = TaskGuard::new(Arc::clone(&task));
        run_load_task(state_for_task, task, model_id, path, mmproj);
    });

    (StatusCode::ACCEPTED, Json(TaskAccepted { task_id })).into_response()
}

/// Why a split model with files missing is not loaded, before the one that
/// serves is touched.
fn incomplete_refusal(target: &Discovered) -> Option<Response> {
    let why = target.incomplete.as_ref()?;
    Some(json_error(
        StatusCode::CONFLICT,
        &format!(
            "'{}' cannot be loaded, {why}; download it again or delete it",
            target.id
        ),
        "model_incomplete",
    ))
}

/// The projector a load names, by its inventory id. A file that is no
/// projector is the caller's mistake and is refused before the load: the
/// model it was meant for would come up without its images.
fn find_projector<'a>(
    found: &'a [Discovered],
    id: &str,
) -> Result<&'a Discovered, (StatusCode, String)> {
    let Some(projector) = found.iter().find(|d| d.id == id) else {
        return Err((
            StatusCode::NOT_FOUND,
            format!("mmproj: no file with id '{id}' in the scanned model directories"),
        ));
    };
    if projector.arch.as_deref() != Some("clip") {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "mmproj: '{id}' is not a multimodal projector (its architecture is {}, a \
                 projector's is clip)",
                projector.arch.as_deref().unwrap_or("not stated")
            ),
        ));
    }
    Ok(projector)
}

/// The load worker. Runs on `spawn_blocking` -- `model::load_from_path`
/// mmaps and, for a Kimi checkpoint, touches every expert range.
///
/// Cancellation is checked twice: before starting, and again before
/// publishing. A load in flight cannot be interrupted (there is no
/// cancellation point inside an mmap-and-index pass), so a cancel that
/// arrives mid-load discards the finished result instead of pretending
/// the work stopped early. That costs the wasted load and keeps the
/// reported state true.
pub(crate) fn run_load_task(
    state: Arc<AppState>,
    task: Arc<Task>,
    id: String,
    path: String,
    mmproj: Option<String>,
) {
    struct Guard(Arc<AppState>);
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.load_in_progress.store(false, Ordering::SeqCst);
            self.0.set_loading_model(None);
        }
    }
    let _guard = Guard(Arc::clone(&state));

    if task.is_cancelled() {
        task.acknowledge_cancel();
        return;
    }
    task.start();

    let crate::model::Checkpoint {
        model: loaded,
        sampling,
    } = match crate::model::load_from_path(&path) {
        Ok(loaded) => loaded,
        Err(e) => {
            tracing::warn!("admin load of '{id}' failed: {e}");
            state.set_last_load_error(Some((id, e.to_string())));
            task.fail(e);
            return;
        }
    };

    if task.is_cancelled() {
        tracing::info!("admin load of '{id}' finished but was cancelled; discarding it");
        task.acknowledge_cancel();
        return;
    }

    // A drafter, a paged store or a projector that cannot serve the new
    // model refuses the swap, as it would have at startup.
    let (draft, projector) = {
        let target = crate::server_draft::DraftTarget::of(&loaded);
        let fits =
            crate::generate::check_paged_swap(state.paged_kv.as_ref(), target.decoder(), &id)
                .and_then(|()| {
                    crate::server_draft::for_swap(state.draft.as_ref(), target, &id, &path)
                })
                .and_then(|draft| {
                    let conflicts = crate::media::Conflicts {
                        draft: state.draft.as_ref().is_some_and(|d| d.model.is_some()),
                    };
                    crate::media::projector_for_load(&loaded, &path, mmproj.as_deref(), conflicts)
                        .map(|projector| (draft, projector))
                });
        match fits {
            Ok(parts) => parts,
            Err(e) => {
                tracing::warn!("admin load of '{id}' refused: {e}");
                state.set_last_load_error(Some((id, e.to_string())));
                task.fail(e);
                return;
            }
        }
    };
    // The path this task resolved, not `FRINK_MODEL_PATH`: a swapped-in
    // model must be priced against its own weights, or the new model
    // would admit on the startup model's arithmetic.
    let (loaded, batcher, ceiling) = crate::activate_loaded_model(
        loaded,
        state.continuous_batching_enabled,
        Some(path.as_str()),
        // A hot-swapped model reuses the server's paged store: the
        // pages are the deployment's memory, not the model's.
        state.paged_kv.as_ref(),
        draft.as_ref(),
        projector,
    );
    let previous = state.swap_active(Some(Arc::new(ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: Some(id.clone()),
        loaded,
        batcher,
        ceiling,
        checkpoint_path: Some(PathBuf::from(&path)),
        sampling,
    })));
    state.set_last_load_error(None);
    // Dropped here, outside the swap's write lock and after it: any
    // request still decoding holds its own Arc, so this only frees the
    // old weights once the last of them is finished.
    drop(previous);
    tracing::info!("active model is now '{id}' ({path})");
    task.succeed();
}

pub(crate) async fn unload_model(State(state): State<Arc<AppState>>) -> Response {
    let previous = state.swap_active(None);
    if let Some(previous) = &previous {
        tracing::info!(
            "unloaded model '{}'; in-flight requests keep their handle until they finish",
            previous.id.as_deref().unwrap_or("<startup>")
        );
    }
    drop(previous);
    Json(UnloadResponse {
        ok: true,
        active: None,
    })
    .into_response()
}

/// Free the active model's memory, remembering what it was.
///
/// An UNLOAD THAT REMEMBERS. `/admin/models/unload` leaves the server
/// with nothing to serve and no record of what it served, so only a
/// client that already knows the id can bring it back; a sleeping
/// server can wake itself. That is the difference that makes the pair
/// usable from a scheduler which does not know the deployment.
///
/// **One level, and it is honest about that.** A server that holds its
/// weights in device memory it allocated can offer two: offload them
/// to host memory, or discard them. frink mmaps its weights,
/// so "discard" is what dropping the handle already does and the OS
/// page cache decides how much of a reload touches disk. What sleep
/// really frees here is the allocations around the weights: the KV
/// pool, the paged store, the repack and expert caches, and any device
/// buffers. A `level` parameter would be a knob with one position.
pub(crate) async fn sleep(State(state): State<Arc<AppState>>) -> Response {
    if state.is_sleeping() {
        // Idempotent: a scheduler that sends two is not an error, and
        // the second must not lose the record the first made.
        return Json(SleepResponse {
            ok: true,
            is_sleeping: true,
        })
        .into_response();
    }
    let Some(active) = state.active() else {
        return json_error(
            StatusCode::CONFLICT,
            "nothing is loaded, so there is nothing to put away",
            "model_not_loaded",
        );
    };
    let Some(path) = active.checkpoint_path.clone() else {
        // A model with no path on record cannot be reloaded, and
        // sleeping it would be a one-way door dressed as a round trip.
        return json_error(
            StatusCode::CONFLICT,
            "the active model has no checkpoint path on record, so it could not be reloaded; \
             refusing to put away something that cannot be brought back",
            "not_reloadable",
        );
    };
    *state.slept.lock().unwrap_or_else(|p| p.into_inner()) = Some(crate::SleptModel {
        id: active.id.clone(),
        path,
        mmproj: active
            .generative_opt()
            .and_then(|model| model.mmproj_path())
            .map(Path::to_path_buf),
        props: crate::props::snapshot(&active),
    });
    // After the record, so a wake between the two cannot find an empty
    // one.
    let previous = state.swap_active(None);
    drop(previous);
    tracing::info!("asleep; POST /wake_up reloads the model");
    Json(SleepResponse {
        ok: true,
        is_sleeping: true,
    })
    .into_response()
}

/// Reload the model a [`sleep`] put away.
pub(crate) async fn wake_up(State(state): State<Arc<AppState>>) -> Response {
    let slept = state
        .slept
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let Some(slept) = slept else {
        return json_error(
            StatusCode::CONFLICT,
            "this server is not asleep",
            "not_sleeping",
        );
    };
    if state
        .load_in_progress
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return json_error(
            StatusCode::CONFLICT,
            "a model load is already in progress",
            "load_in_progress",
        );
    }
    let id = slept.id.clone().unwrap_or_else(|| "<startup>".to_string());
    let path = slept.path.display().to_string();
    let mmproj = slept.mmproj.map(|p| p.display().to_string());
    let task = state.tasks.create(TaskKind::Load, &id);
    let handle = task.clone();
    let inner = Arc::clone(&state);
    tokio::task::spawn_blocking(move || run_load_task(inner, handle, id, path, mmproj));
    // The record is cleared only once the load is under way, so a
    // failed wake leaves the server asleep and retryable rather than
    // awake with nothing loaded.
    *state.slept.lock().unwrap_or_else(|p| p.into_inner()) = None;
    Json(SleepResponse {
        ok: true,
        is_sleeping: false,
    })
    .into_response()
}

/// Whether this server is asleep.
pub(crate) async fn is_sleeping(State(state): State<Arc<AppState>>) -> Response {
    Json(serde_json::json!({ "is_sleeping": state.is_sleeping() })).into_response()
}

pub(crate) async fn tasks(State(state): State<Arc<AppState>>) -> Response {
    Json(TasksResponse {
        tasks: state.tasks.views(),
    })
    .into_response()
}

pub(crate) async fn cancel_task(
    State(state): State<Arc<AppState>>,
    AxumPath(task_id): AxumPath<String>,
) -> Response {
    let Some(task) = state.tasks.get(&task_id) else {
        return json_error(
            StatusCode::NOT_FOUND,
            &format!("no task with id '{task_id}'"),
            "not_found",
        );
    };
    if !task.request_cancel() {
        return json_error(
            StatusCode::CONFLICT,
            &format!("task '{task_id}' has already finished"),
            "task_finished",
        );
    }
    Json(CancelResponse { ok: true }).into_response()
}

pub(crate) async fn stats(State(state): State<Arc<AppState>>) -> Response {
    // The queue gauge exists only where a queue exists. Continuous
    // batching is the one path that makes requests wait for a decode
    // slot; without it every request gets its own blocking thread and
    // nothing is queued in front of anything. Reporting `0` in that
    // case would claim an empty queue was measured, and a UI cannot
    // tell that apart from "there is no queue here".
    let queue = state
        .active()
        .and_then(|a| a.batcher.as_ref().map(|b| b.stats()));
    Json(StatsResponse {
        uptime_seconds: state.uptime().as_secs(),
        requests_total: state.requests_total(),
        errors_total: state.errors_total(),
        cache_hits: state.cache_stats().hits,
        cache_misses: state.cache_stats().misses,
        tokens_prompt_total: state.stats.tokens_prompt_total(),
        tokens_generated_total: state.stats.tokens_generated_total(),
        last_request_age_seconds: state.last_request_age_seconds(),
        generating_now: state.cancels.live_count(),
        queue_depth: queue.as_ref().map(|q| q.queue_depth),
        queue_rejected_total: queue.as_ref().map(|q| q.queue_rejected),
        recent: state.stats.recent(),
    })
    .into_response()
}

/// The axum path pattern for [`routes::ADMIN_TASK_CANCEL`].
///
/// axum 0.7 spells a path parameter `:name`; the contract crate spells
/// it `{name}` because it is imported by clients that have never heard
/// of axum. Deriving one from the other keeps them from drifting -- see
/// the test below.
pub(crate) fn cancel_route() -> String {
    routes::ADMIN_TASK_CANCEL.replace("{task_id}", ":task_id")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a projector can be named as one: any other file is refused
    /// before the load, and an unknown id is a 404 of its own.
    #[test]
    fn a_load_names_its_projector_by_inventory_id() {
        let entry = |id: &str, arch: Option<&str>| Discovered {
            id: id.into(),
            path: PathBuf::from(id),
            size_bytes: 0,
            arch: arch.map(Into::into),
            quant: None,
            context_length: None,
            param_count: None,
            source: None,
            incomplete: None,
        };
        let found = [
            entry("text", Some("qwen2vl")),
            entry("mmproj", Some("clip")),
            entry("image-model", None),
        ];
        assert_eq!(find_projector(&found, "mmproj").unwrap().id, "mmproj");
        for (id, status, named) in [
            ("text", StatusCode::BAD_REQUEST, "qwen2vl"),
            ("image-model", StatusCode::BAD_REQUEST, "not stated"),
            ("absent", StatusCode::NOT_FOUND, "absent"),
        ] {
            let (got, why) = find_projector(&found, id).unwrap_err();
            assert_eq!(got, status, "{id}");
            assert!(why.contains(named), "{why}");
        }
    }

    #[test]
    fn the_axum_cancel_pattern_matches_the_published_template() {
        assert_eq!(cancel_route(), "/admin/tasks/:task_id/cancel");
        assert_eq!(
            routes::admin_task_cancel("abc"),
            cancel_route().replace(":task_id", "abc")
        );
    }
}
