//! `POST /admin/download`: one model from the Hugging Face Hub, as one job.
//!
//! A model is one file, or the parts `gguf-split` cut it into, and a repo
//! may keep either in a folder. A single file at the top of a repo is saved
//! under its own name in the model directory. Anything else gets a folder
//! of its own there ([`Destination`]), filled beside its final name and
//! renamed once, after the last byte of the last part. So a model that is
//! still missing something is never listed and never loaded, and two builds
//! that call their file the same do not meet.
//!
//! Every path in a request, and every name a glob resolves to, comes from
//! outside. [`check_path`] is a whitelist of what one may look like, and
//! only its last segment ever reaches the disk: the folder a model is saved
//! in is named by this server.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use frink_api::admin::{DownloadRequest, HubSource, TaskAccepted, TaskKind};
use frink_gguf::ShardName;
use frink_models::hub::HubFile;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::json_error;
use crate::tasks::{Task, TaskGuard};
use crate::AppState;

/// The longest file name accepted. Long enough for every real Hub
/// filename, short enough that no filesystem rejects it.
const MAX_FILENAME_LEN: usize = 255;
/// The longest path within a repo.
const MAX_PATH_LEN: usize = 1024;
/// The most parts one model may have. The largest published ones have a
/// few dozen.
const MAX_PARTS: u64 = 999;

/// Checks a path within a repo and returns it: folders and a `.gguf` file,
/// with no segment that is empty, relative, hidden, or means something to a
/// URL or to a filesystem.
fn check_path(path: &str) -> Result<String, String> {
    let path = path.trim();
    if path.is_empty() {
        return Err("file must not be empty".to_string());
    }
    if path.len() > MAX_PATH_LEN {
        return Err(format!("file is longer than {MAX_PATH_LEN} bytes"));
    }
    if !path.to_ascii_lowercase().ends_with(".gguf") {
        return Err("only .gguf targets can be downloaded".to_string());
    }
    for segment in path.split('/') {
        if segment.is_empty() {
            return Err("file must be a path within the repo, without empty folders".to_string());
        }
        if segment.len() > MAX_FILENAME_LEN {
            return Err(format!("file name is longer than {MAX_FILENAME_LEN} bytes"));
        }
        // `.` and `..` too.
        if segment.starts_with('.') {
            return Err("no part of file may start with a dot".to_string());
        }
        if let Some(c) = segment
            .chars()
            .find(|c| c.is_control() || matches!(c, '\\' | ':' | '?' | '#' | '%'))
        {
            return Err(format!("file must not contain {c:?}"));
        }
    }
    Ok(path.to_string())
}

/// Every file of the model that `file` is, or is a part of, in order.
fn parts_of(file: &str) -> Result<Vec<String>, String> {
    let Some(name) = ShardName::parse(Path::new(file)) else {
        return Ok(vec![file.to_string()]);
    };
    if !(1..=name.count).contains(&name.no) {
        return Err(format!("{file} names a part that cannot be"));
    }
    if name.count > MAX_PARTS {
        return Err(format!("{file} is in more than {MAX_PARTS} parts"));
    }
    Ok((1..=name.count)
        .map(|no| name.sibling(no).to_string_lossy().into_owned())
        .collect())
}

/// The last segment of a checked path.
fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A Hub repo id: `owner/name`, no path traversal, no query string.
pub(crate) fn sanitize_repo(repo: &str) -> Result<String, String> {
    let repo = repo.trim().trim_matches('/');
    if repo.is_empty() {
        return Err("repo must not be empty".to_string());
    }
    if repo.len() > 200 {
        return Err("repo is implausibly long".to_string());
    }
    let parts: Vec<&str> = repo.split('/').collect();
    if parts.len() != 2 {
        return Err("repo must be of the form owner/name".to_string());
    }
    for part in &parts {
        if part.is_empty() || *part == "." || *part == ".." {
            return Err("repo contains an empty or relative path segment".to_string());
        }
        if !part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
            return Err("repo may only contain letters, digits, '-', '_' and '.'".to_string());
        }
    }
    Ok(repo.to_string())
}

/// Where a model goes.
#[derive(Debug, PartialEq, Eq)]
enum Destination {
    /// One file at the top of its repo, under its own name.
    File(PathBuf),
    /// A folder, named by the model and by a digest of the repo and the path
    /// it came from: the same request finds its unfinished folder again, and
    /// another repo's file of that name does not.
    Folder(PathBuf),
}

impl Destination {
    fn of(dir: &Path, repo: &str, parts: &[String]) -> Result<Self, String> {
        // The directory only: what goes in it does not exist yet.
        let dir = dir
            .canonicalize()
            .map_err(|e| format!("model directory {} is not readable: {e}", dir.display()))?;
        let first = &parts[0];
        if parts.len() == 1 && !first.contains('/') {
            return Ok(Destination::File(dir.join(first)));
        }
        let name = file_name(first);
        let stem = match ShardName::parse(Path::new(name)) {
            Some(shard) => shard.prefix,
            None => name[..name.len() - ".gguf".len()].to_string(),
        };
        let digest = Sha256::digest(format!("{repo}/{first}").as_bytes());
        let digest: String = digest[..4].iter().map(|b| format!("{b:02x}")).collect();
        // Room for the digest and `.part` within a file name's length.
        let mut end = stem.len().min(MAX_FILENAME_LEN - 20);
        while !stem.is_char_boundary(end) {
            end -= 1;
        }
        Ok(Destination::Folder(
            dir.join(format!("{}-{digest}", &stem[..end])),
        ))
    }

    fn path(&self) -> &Path {
        match self {
            Destination::File(path) | Destination::Folder(path) => path,
        }
    }
}

/// What a download's folder says of itself, in [`Origin::FILE`]: which
/// model it holds. It is what tells such a folder from one the user made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Origin {
    repo: String,
    /// The first part, as a path within the repo.
    file: String,
    /// Every part's size, when the Hub said. A size that has changed means
    /// that the repo's files have.
    bytes: Vec<Option<u64>>,
}

impl Origin {
    pub(super) const FILE: &'static str = "frink-download.json";

    /// The finished download `dir` holds: its first file, and where that
    /// came from.
    pub(super) fn read(dir: &Path) -> Option<(PathBuf, HubSource)> {
        if dir.extension().is_some_and(|e| e == "part") {
            return None;
        }
        let origin = Self::parse(dir)?;
        let first = dir.join(file_name(&check_path(&origin.file).ok()?));
        first.is_file().then_some((
            first,
            HubSource {
                repo: origin.repo,
                file: origin.file,
            },
        ))
    }

    fn parse(dir: &Path) -> Option<Self> {
        serde_json::from_slice(&std::fs::read(dir.join(Self::FILE)).ok()?).ok()
    }
}

/// Opens a file of the repo at a byte: [`frink_models::hub::open_file`].
type Open<'a> = &'a dyn Fn(&str, u64) -> Result<HubFile, String>;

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
            fetch_model(&task, &repo, &found, &dir, &|path, from| {
                frink_models::hub::open_file(&repo, path, from)
            })
        });
        match done {
            Ok(()) => task.succeed(),
            Err(_) if task.is_cancelled() => task.acknowledge_cancel(),
            Err(e) => {
                tracing::warn!("download of {file} from {repo} failed: {e}");
                task.fail(e);
            }
        }
    });

    (StatusCode::ACCEPTED, Json(TaskAccepted { task_id })).into_response()
}

/// Holds a destination while it is written. Two workers on one would
/// interleave their writes and leave a corrupt model of exactly the right
/// size, and two requests can mean one file without looking alike.
struct Claim(PathBuf);

static CLAIMED: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

impl Claim {
    fn new(path: &Path) -> Result<Self, String> {
        let mut claimed = CLAIMED.lock().unwrap_or_else(|p| p.into_inner());
        if !claimed.insert(path.to_path_buf()) {
            return Err(format!("{} is already downloading", path.display()));
        }
        Ok(Claim(path.to_path_buf()))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut claimed = CLAIMED.lock().unwrap_or_else(|p| p.into_inner());
        claimed.remove(&self.0);
    }
}

/// Downloads the model that `file` is, or is a part of, into `dir`.
fn fetch_model(
    task: &Task,
    repo: &str,
    file: &str,
    dir: &Path,
    open: Open<'_>,
) -> Result<(), String> {
    let parts = parts_of(&check_path(file)?)?;
    let to = Destination::of(dir, repo, &parts)?;
    let _claim = Claim::new(to.path())?;
    // A link counts, whatever it leads to.
    let exists = |path: &Path| match path.symlink_metadata() {
        Ok(_) => Err(format!(
            "{} already exists; delete it first",
            path.display()
        )),
        Err(_) => Ok(()),
    };
    exists(to.path())?;
    let bytes = match &to {
        Destination::File(target) => fetch_file(task, &parts[0], target, open, |done, total| {
            task.observe(done, total)
        })?,
        Destination::Folder(folder) => {
            if !parts[0].contains('/') {
                // Parts that were saved, or put there, side by side.
                exists(&folder.with_file_name(&parts[0]))?;
            }
            fetch_folder(task, repo, &parts, folder, open)?
        }
    };
    tracing::info!("downloaded {} ({bytes} bytes)", to.path().display());
    Ok(())
}

/// Fills `<folder>.part` with every part and gives it its name. A restart
/// keeps the parts that are whole and goes on within the one that is not.
fn fetch_folder(
    task: &Task,
    repo: &str,
    parts: &[String],
    folder: &Path,
    open: Open<'_>,
) -> Result<u64, String> {
    let mut staging = folder.as_os_str().to_owned();
    staging.push(".part");
    let staging = PathBuf::from(staging);
    let at = |e: std::io::Error| format!("{}: {e}", staging.display());

    // The whole size first, so that there is one bar and a part that is not
    // there fails before any other is fetched.
    let mut sizes = Vec::with_capacity(parts.len());
    for part in parts {
        if task.is_cancelled() {
            return Err("cancelled".to_string());
        }
        sizes.push(open(part, 0)?.total_bytes);
    }
    let total = sizes.iter().copied().sum::<Option<u64>>();
    let origin = Origin {
        repo: repo.to_string(),
        file: parts[0].clone(),
        bytes: sizes,
    };

    match staging.symlink_metadata() {
        Ok(found) if !found.is_dir() => {
            return Err(format!("{} is in the way", staging.display()));
        }
        // Parts of an older version of the model do not go with new ones.
        Ok(_) if Origin::parse(&staging).as_ref() != Some(&origin) => {
            std::fs::remove_dir_all(&staging).map_err(at)?;
        }
        _ => {}
    }
    std::fs::create_dir_all(&staging).map_err(at)?;
    let said = serde_json::to_vec(&origin).map_err(|e| e.to_string())?;
    std::fs::write(staging.join(Origin::FILE), said).map_err(at)?;

    let mut before = 0;
    for part in parts {
        let target = staging.join(file_name(part));
        before += match target.symlink_metadata() {
            Ok(whole) => whole.len(),
            Err(_) => fetch_file(task, part, &target, open, |done, _| {
                task.observe(before + done, total)
            })?,
        };
        task.observe(before, total);
    }
    std::fs::rename(&staging, folder).map_err(at)?;
    Ok(before)
}

/// Downloads one file and returns its size.
///
/// Resumable: bytes land in `<target>.part`, a restart sends
/// `Range: bytes=<already-there>-`, and the partial file is renamed into
/// place only after the last byte arrives. A server that ignores the
/// range header answers 200 instead of 206, in which case the partial
/// file is truncated and the transfer starts over rather than
/// concatenating two copies of the prefix.
fn fetch_file(
    task: &Task,
    path: &str,
    target: &Path,
    open: Open<'_>,
    observe: impl Fn(u64, Option<u64>),
) -> Result<u64, String> {
    let part = target.with_extension("gguf.part");
    let at = |e: std::io::Error| format!("{}: {e}", part.display());
    let mut done = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut response = open(path, done)?;
    let mut file = if response.resumed {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .open(&part)
            .map_err(at)?;
        file.seek(SeekFrom::Start(done)).map_err(at)?;
        file
    } else {
        done = 0;
        std::fs::File::create(&part).map_err(at)?
    };
    let total = response.total_bytes;
    observe(done, total);

    let mut buf = vec![0u8; 1 << 20];
    loop {
        if task.is_cancelled() {
            // The `.part` file stays: a later retry resumes from it.
            return Err("cancelled".to_string());
        }
        let n = response
            .body
            .read(&mut buf)
            .map_err(|e| format!("reading from the Hub: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(at)?;
        done += n as u64;
        observe(done, total);
    }
    // The rename must not outrun the bytes it publishes.
    file.sync_all().map_err(at)?;
    drop(file);

    if let Some(total) = total.filter(|total| *total != done) {
        return Err(format!(
            "truncated download: {done} of {total} bytes (the partial file was kept for a retry)"
        ));
    }
    std::fs::rename(&part, target).map_err(at)?;
    Ok(done)
}

#[cfg(test)]
#[path = "download_tests.rs"]
mod tests;
