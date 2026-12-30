//! `POST /admin/models/delete`: a model's files, off the disk for good.
//!
//! Only from the model directory, the one place this server writes models
//! to, and only what the inventory lists there: a file, the parts of a
//! split model, or a download's own folder. A checkpoint directory is
//! refused, since nothing says which of its files are the model's.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use frink_api::admin::{DeleteModelRequest, DeleteModelResponse};
use frink_gguf::ShardName;
use frink_models::hub::fetch::Origin;

use super::{discover, json_error, model_dirs};
use crate::AppState;

type Refusal = (StatusCode, &'static str, String);

fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// What this server would miss if the file at `path` went, if anything.
fn in_use(state: &AppState, path: &Path) -> Option<&'static str> {
    let is = |used: Option<&Path>| used.is_some_and(|used| same_file(used, path));
    if let Some(active) = state.active() {
        if is(active.checkpoint_path.as_deref()) {
            return Some("it is loaded; unload it first");
        }
        if is(active.generative_opt().and_then(|m| m.mmproj_path())) {
            return Some("the loaded model reads images with it; unload that first");
        }
    }
    let slept = state.slept.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(slept) = slept.as_ref() {
        if is(Some(&slept.path)) || is(slept.mmproj.as_deref()) {
            return Some("the server is asleep and wakes up with it");
        }
    }
    let draft = std::env::var_os(crate::server_draft::DRAFT_ENV);
    if is(draft.as_deref().map(Path::new)) {
        return Some("it is the server's draft model");
    }
    None
}

/// Every file of the model whose first file is `path`, and the folder that
/// is its own when it has one.
fn files_of(path: &Path, dir: &Path) -> Result<(Vec<PathBuf>, Option<PathBuf>), Refusal> {
    let refuse = |why: String| Err((StatusCode::BAD_REQUEST, "invalid_request", why));
    if path.is_dir() {
        return refuse(format!(
            "{} is a folder of files; delete it by hand",
            path.display()
        ));
    }
    let holder = path.parent().unwrap_or(dir);
    let folder = if same_file(holder, dir) {
        None
    } else if !holder.is_symlink()
        && holder.parent().is_some_and(|above| same_file(above, dir))
        && Origin::read(holder).is_some()
    {
        Some(holder.to_path_buf())
    } else {
        return refuse(format!(
            "{} is not in the model directory {}; delete it by hand",
            path.display(),
            dir.display()
        ));
    };
    let files = match ShardName::parse(path) {
        Some(name) => (1..=name.count)
            .map(|no| name.sibling(no))
            // With what a stopped download left of each.
            .flat_map(|part| [part.with_extension("gguf.part"), part])
            .filter(|part| part.symlink_metadata().is_ok())
            .collect(),
        None => vec![path.to_path_buf()],
    };
    Ok((files, folder))
}

/// Deletes `files`, and the folder. The first part goes last: until then what is left is still listed, and
/// can be deleted again.
fn remove(files: &[PathBuf], folder: Option<&Path>) -> std::io::Result<u64> {
    let mut freed = 0;
    for file in files.iter().rev() {
        let size = file.symlink_metadata().map_or(0, |m| m.len());
        std::fs::remove_file(file)?;
        freed += size;
    }
    if let Some(folder) = folder {
        std::fs::remove_file(folder.join(Origin::FILE))?;
        // It stays when someone has put a file of their own there.
        std::fs::remove_dir(folder).ok();
    }
    Ok(freed)
}

fn delete(state: &AppState, req: &DeleteModelRequest) -> Result<u64, Refusal> {
    let Some(dir) = state.model_dir.as_deref() else {
        return Err((
            StatusCode::PRECONDITION_FAILED,
            "no_model_dir",
            "no model directory is configured".to_string(),
        ));
    };
    let mut dirs = model_dirs();
    if !dirs.iter().any(|d| d == dir) {
        dirs.push(dir.to_path_buf());
    }
    let found = discover(&dirs);
    let Some(entry) = found
        .iter()
        .find(|d| d.id == req.id && d.path.as_os_str() == req.path.as_str())
    else {
        return Err((
            StatusCode::NOT_FOUND,
            "not_found",
            format!("no model '{}' at {}", req.id, req.path),
        ));
    };
    let (files, folder) = files_of(&entry.path, dir)?;
    if let Some(why) = files.iter().find_map(|file| in_use(state, file)) {
        return Err((
            StatusCode::CONFLICT,
            "model_in_use",
            format!("'{}' cannot be deleted: {why}", entry.id),
        ));
    }
    let freed = remove(&files, folder.as_deref()).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            format!("deleting '{}': {e}", entry.id),
        )
    })?;
    tracing::info!("deleted model '{}' ({freed} bytes)", entry.id);
    Ok(freed)
}

pub(crate) async fn delete_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DeleteModelRequest>,
) -> Response {
    // Held as a load holds it, so that none begins with these files.
    if state
        .load_in_progress
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return json_error(
            StatusCode::CONFLICT,
            "a model is being loaded or deleted; try again after it",
            "load_in_progress",
        );
    }
    let done = tokio::task::spawn_blocking(move || {
        struct Release<'a>(&'a AppState);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.load_in_progress.store(false, Ordering::SeqCst);
            }
        }
        let _release = Release(&state);
        delete(&state, &req)
    })
    .await;
    match done {
        Ok(Ok(freed_bytes)) => Json(DeleteModelResponse {
            ok: true,
            freed_bytes,
        })
        .into_response(),
        Ok(Err((status, kind, why))) => json_error(status, &why, kind),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("deleting panicked: {e}"),
            "internal",
        ),
    }
}

#[cfg(test)]
#[path = "delete_tests.rs"]
mod tests;
