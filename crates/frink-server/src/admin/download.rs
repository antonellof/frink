//! `POST /admin/download`: one model from the Hugging Face Hub, as one job.
//!
//! What makes a model, and where it goes on disk, is
//! [`frink_models::hub::fetch`], which `-hf` and `frink download` share.

use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use frink_api::admin::{DownloadRequest, TaskAccepted, TaskKind};
use frink_models::hub::fetch::{check_path, fetch_model, parts_of, sanitize_repo, Strays, Watch};

use super::json_error;
use crate::tasks::{Task, TaskGuard};
use crate::AppState;

impl Watch for Task {
    fn observe(&self, done: u64, total: Option<u64>) {
        Task::observe(self, done, total)
    }
    fn is_cancelled(&self) -> bool {
        Task::is_cancelled(self)
    }
}

pub(crate) async fn download(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DownloadRequest>,
) -> Response {
    let invalid = |e: String| json_error(StatusCode::BAD_REQUEST, &e, "invalid_request");
    let repo = match sanitize_repo(&req.repo) {
        Ok(repo) => repo,
        Err(e) => return invalid(e),
    };
    // A glob is resolved against the repo's file list before anything
    // touches the filesystem; a literal is validated right here. Any part
    // of a model asks for the model, which goes by its first.
    let file = if !req.file.contains('*') {
        match check_path(&req.file).and_then(|file| parts_of(&file)) {
            Ok(mut parts) => parts.swap_remove(0),
            Err(e) => return invalid(e),
        }
    } else if !req.file.to_ascii_lowercase().ends_with(".gguf") {
        return invalid("only .gguf targets can be downloaded".to_string());
    } else {
        req.file
    };

    // Resolved once at startup and never from the request, so no
    // request body can redirect where bytes land.
    let Some(dir) = state.model_dir.clone() else {
        return json_error(
            StatusCode::PRECONDITION_FAILED,
            "no model directory is configured; set FRINK_MODEL_DIR or FRINK_MODEL_PATH",
            "no_model_dir",
        );
    };

    let label = format!("Downloading {file} from {repo}");
    if state.tasks.has_live(TaskKind::Download, &label) {
        return json_error(
            StatusCode::CONFLICT,
            "that file is already downloading",
            "download_in_progress",
        );
    }

    let task = state.tasks.create(TaskKind::Download, label);
    let task_id = task.task_id.clone();
    tokio::task::spawn_blocking(move || {
        let _guard = TaskGuard::new(Arc::clone(&task));
        task.start();
        let done = if file.contains('*') {
            frink_models::hub::resolve_glob(&repo, &file)
        } else {
            Ok(file.clone())
        }
        .and_then(|found| {
            let open = |path: &str, from| frink_models::hub::open_file(&repo, path, from);
            fetch_model(&*task, &repo, &found, &dir, Strays::Refuse, &open)
        });
        match done {
            Ok(path) => {
                tracing::info!("downloaded {}", path.display());
                task.succeed()
            }
            Err(_) if task.is_cancelled() => task.acknowledge_cancel(),
            Err(e) => {
                tracing::warn!("download of {file} from {repo} failed: {e}");
                task.fail(e);
            }
        }
    });

    (StatusCode::ACCEPTED, Json(TaskAccepted { task_id })).into_response()
}

#[cfg(test)]
#[path = "download_tests.rs"]
mod tests;
