//! Server-side conversation storage: the transcript tree, held by the
//! server instead of by the browser.
//!
//! Studio's Chat screen kept its transcript in `localStorage` because
//! this server had nothing to keep it in. That is the failure mode the
//! UI plan names outright: a browser-side store is per-browser, dies
//! with a cleared profile, and -- in the product this plan was written
//! from -- silently *pops conversations off the end* when the quota is
//! hit. Silent loss is the part that matters. Everything in this module
//! is arranged so that a write either lands on disk or is refused out
//! loud; nothing is ever dropped to make room.
//!
//! ## The surface
//!
//! ```text
//! GET  /v1/conversations                            summaries, newest first
//! POST /v1/conversations                            create
//! GET  /v1/conversations/{conversation_id}          one conversation, with messages
//! POST /v1/conversations/{conversation_id}          update: title/model/head_id/append
//! POST /v1/conversations/{conversation_id}/delete   delete
//! ```
//!
//! Behind the same `FRINK_API_KEY` gate as `/v1/chat/completions`,
//! because a stored transcript is the text a caller paid to generate.
//! It is mounted into the `protected` router in `router.rs`, so it
//! inherits the auth, rate-limit and CORS layers applied there and
//! cannot accidentally be reachable when `/v1/chat/completions` is not.
//!
//! ### Why delete is a POST
//!
//! Because the CORS allow-list in `startup.rs` permits `GET` and `POST` and
//! nothing else, a `DELETE` route would be mounted, would work from
//! `curl`, and would fail the preflight for every cross-origin browser
//! client -- which, since the split that made Studio a standalone app,
//! is the normal deployment. `/admin/tasks/{task_id}/cancel` already
//! spells a destructive action as a `POST` suffix for the same reason,
//! so this follows it rather than inventing a second convention.
//!
//! ## The message tree
//!
//! A conversation is a set of nodes, each naming its `parent_id`. That
//! is what makes edit-and-regenerate a *branch* rather than an
//! overwrite: the old answer keeps its node, the new one hangs off the
//! same parent, and `head_id` says which leaf is currently selected.
//!
//! Two rules keep the set an actual tree, checked on the way in:
//!
//! - A node's `parent_id` must already name a node in the conversation
//!   (or one appended earlier in the same batch). A dangling parent is
//!   refused rather than stored, because a transcript that cannot be
//!   walked back to a root cannot be replayed to the model.
//! - Because a parent must *already* exist, a cycle cannot be
//!   constructed. This is a structural property, not a check that could
//!   be forgotten: append-only plus parent-must-exist is a forest by
//!   construction.
//!
//! Message ids are the client's -- a UI already has ids for the
//! messages on its screen, and making it re-key them against
//! server-minted ones is how transcripts get scrambled. Conversation
//! ids are the *server's*, and that is deliberate: see the path note
//! below.
//!
//! ## Storage
//!
//! One JSON file per conversation under `FRINK_CONVERSATIONS_DIR`
//! (default `./frink-conversations`), written by
//! write-temp-fsync-rename, so a crash mid-write leaves the previous
//! version intact rather than a half-written one. One file per
//! conversation rather than one file for all of them: a rewrite then
//! costs one transcript rather than the whole library, and a file that
//! does get corrupted loses one conversation instead of every
//! conversation.
//!
//! No new dependency. `crates/frink-server/src/journal.rs` already
//! establishes the convention this follows -- a flat file, a plain
//! env-var-or-literal-default path, no `dirs`/XDG resolution, and no
//! embedded database. The UI plan asked for SQLite; SQLite in this
//! workspace means `rusqlite` + `libsqlite3-sys`, which is a C
//! toolchain in the release path of a project whose Cargo.toml already
//! spends a paragraph explaining how it kept `aws-lc-sys` out. A
//! transcript store that never needs a query more complex than "give me
//! conversation X" does not earn that. If a real query ever does, this
//! module is the only thing that has to change.
//!
//! **The directory is created on first write, not at startup.** A
//! server nobody stores a conversation on leaves no directory behind.
//!
//! ## Privacy: the exact inverse of the journal
//!
//! `journal.rs` documents that it never contains prompts or generated
//! text. This module is the other kind of file: it contains *only*
//! that. It is plaintext on disk and it is what the user typed and what
//! the model said. Nothing here is written unless a client explicitly
//! asks for it -- no request to `/v1/chat/completions` is captured on
//! its way past -- so an operator who never uses the conversation API
//! stores nothing. Do not add interception here; storing a transcript
//! must stay something a caller asked for.
//!
//! ## Nothing is evicted
//!
//! The store is bounded, and every bound refuses rather than deletes:
//! too many conversations, too many messages in one, or one that has
//! grown past its byte ceiling all answer with a status and a reason.
//! An eviction the user cannot see is the specific bug this module
//! exists to not have.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::{
    extract::Path as AxumPath,
    http::StatusCode,
    routing::{get, post},
    Extension, Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::ApiError;

// ---------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------

/// The collection.
///
/// Spelled here rather than in `frink_api::routes` on purpose: that
/// crate's stated rule is that a constant is a promise to the clients
/// that import it, and it publishes only what has settled. The
/// conversation tree's shape is expected to move as a second client
/// uses it. These move there when it stops moving, not before.
pub(crate) const CONVERSATIONS: &str = "/v1/conversations";

/// One conversation. **A template, not a literal** -- written in the
/// OpenAPI `{name}` style like every other template in this workspace,
/// and passed through [`crate::axum_path`] before it reaches the
/// router. Mounting it raw is what made `GET /v1/responses/{id}` answer
/// a bodiless 404 for every real id.
pub(crate) const CONVERSATION: &str = "/v1/conversations/{conversation_id}";

/// Deletion, as a `POST` suffix -- see the module docs for why it is
/// not the `DELETE` method.
pub(crate) const CONVERSATION_DELETE: &str = "/v1/conversations/{conversation_id}/delete";

// ---------------------------------------------------------------------
// Bounds
// ---------------------------------------------------------------------

/// How many conversations one store holds. Past this, creation is
/// refused with a reason; nothing older is deleted to make room.
const MAX_CONVERSATIONS: usize = 500;

/// Nodes in one conversation, branches included.
const MAX_MESSAGES: usize = 2_000;

/// One message's text.
const MAX_CONTENT_BYTES: usize = 1 << 20;

/// One conversation's serialized size. Checked against the bytes that
/// would actually be written, so the limit means what it says.
const MAX_CONVERSATION_BYTES: usize = 8 << 20;

/// A client-minted message id. Long enough for a UUID and then some.
const MAX_MESSAGE_ID_LEN: usize = 128;

/// A title, in characters rather than bytes -- it is displayed, so the
/// unit a user would count in is the right one.
const MAX_TITLE_CHARS: usize = 200;

/// Nodes accepted in one `append`. A batch, not a bulk import.
const MAX_APPEND: usize = 256;

/// Characters of the first user message used for a derived title.
const DERIVED_TITLE_CHARS: usize = 60;

/// The roles this store accepts.
///
/// `tool` is deliberately absent. A tool message without its
/// `tool_call_id` cannot be replayed to `/v1/chat/completions`, so
/// storing one would mean keeping a message no client can send back --
/// which reads as a supported feature and is not one. Refusing it is
/// the honest answer until the tool-call round trip is stored whole.
const ROLES: [&str; 3] = ["user", "assistant", "system"];

// ---------------------------------------------------------------------
// The stored shape
// ---------------------------------------------------------------------

/// One node of the tree.
///
/// `metadata` is opaque and client-owned: the server never reads it,
/// never validates its shape, and hands it back byte-identical. Studio
/// puts the server's own `usage` block there, which is what makes the
/// TTFT / prefill / decode line under an answer survive a reload. A
/// second client can put something else there without this module
/// caring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct MessageNode {
    pub(crate) id: String,
    /// `None` for a root. Every other value names a node that already
    /// existed when this one was appended.
    #[serde(default)]
    pub(crate) parent_id: Option<String>,
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: String,
    /// A reasoning model's chain of thought, kept BESIDE `content` the
    /// way `/v1/chat/completions` returns it, never folded in.
    ///
    /// An R1 answer that ran out of `max_tokens` while thinking is
    /// entirely `reasoning_content`; stored as `content: ""` it came
    /// back from a reload as an empty assistant turn, with the thinking
    /// gone. Absent on the wire and on disk when there is none, so a
    /// record written before this field existed reads back unchanged
    /// (`default`), and a client that does not think never sees the
    /// key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    /// How long the model thought, in milliseconds: the wall-clock
    /// between the first `reasoning_content` delta and the first
    /// `content` delta, as the client that consumed the stream saw it.
    /// Stored here rather than derived from `usage` because usage
    /// measures decode, and a thought's length in seconds is not a
    /// decode figure. Only ever beside a `reasoning_content`; a
    /// duration for a turn that did not think is dropped on append.
    /// Absent on records from before it existed (`default`), which
    /// then show their thought with no time on it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_ms: Option<u64>,
    /// Stamped by the server on append. A client-supplied time would be
    /// a claim; this is a fact about when the server was told.
    pub(crate) created_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) metadata: Option<serde_json::Value>,
}

/// One conversation, as stored on disk.
///
/// No `object` field here: that is a wire convention, not a fact worth
/// writing to every file. [`ConversationBody`] adds it on the way out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Conversation {
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) title: Option<String>,
    /// The model the client says this conversation is being held with.
    /// Recorded, never enforced -- this server decodes against whatever
    /// is loaded, and pretending otherwise would make the transcript
    /// disagree with what happened.
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) created_at: u64,
    pub(crate) updated_at: u64,
    /// The currently selected leaf, so a branch choice survives a
    /// reload.
    #[serde(default)]
    pub(crate) head_id: Option<String>,
    #[serde(default)]
    pub(crate) messages: Vec<MessageNode>,
}

impl Conversation {
    fn summary(&self) -> Summary {
        Summary {
            object: "conversation.summary",
            id: self.id.clone(),
            title: self.title.clone(),
            model: self.model.clone(),
            created_at: self.created_at,
            updated_at: self.updated_at,
            head_id: self.head_id.clone(),
            message_count: self.messages.len(),
        }
    }

    fn has(&self, id: &str) -> bool {
        self.messages.iter().any(|m| m.id == id)
    }
}

// ---------------------------------------------------------------------
// Wire bodies
// ---------------------------------------------------------------------

/// A conversation plus its `object` tag.
#[derive(Debug, Serialize)]
struct ConversationBody {
    object: &'static str,
    #[serde(flatten)]
    conversation: Conversation,
}

impl From<Conversation> for ConversationBody {
    fn from(conversation: Conversation) -> Self {
        Self {
            object: "conversation",
            conversation,
        }
    }
}

/// A listed conversation, without its messages.
///
/// Tagged `conversation.summary` rather than `conversation` on purpose:
/// it is missing the `messages` array, and a client that mistook one
/// for the other would render an empty transcript and believe it. Two
/// shapes, two names.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Summary {
    object: &'static str,
    id: String,
    title: Option<String>,
    model: Option<String>,
    created_at: u64,
    updated_at: u64,
    head_id: Option<String>,
    message_count: usize,
}

#[derive(Debug, Serialize)]
struct ListBody {
    object: &'static str,
    data: Vec<Summary>,
}

#[derive(Debug, Serialize)]
struct DeletedBody {
    object: &'static str,
    id: String,
    deleted: bool,
}

/// A message on the way in.
///
/// Separate from [`MessageNode`] so the set of things a client is
/// allowed to state is visible in the type: no `created_at` here, which
/// is what makes "the server stamps the time" structural rather than a
/// line of code somebody could delete.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct NewMessage {
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) parent_id: Option<String>,
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: String,
    /// See [`MessageNode::reasoning_content`]. An empty string is
    /// stored as absent: the field means "this turn thought", and an
    /// empty thought is no thought.
    #[serde(default)]
    pub(crate) reasoning_content: Option<String>,
    /// See [`MessageNode::reasoning_ms`]. Kept only when the turn has a
    /// thought to attach it to.
    #[serde(default)]
    pub(crate) reasoning_ms: Option<u64>,
    #[serde(default)]
    pub(crate) metadata: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct CreateRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    head_id: Option<String>,
    #[serde(default)]
    messages: Vec<NewMessage>,
}

/// Every field optional, and absent means "leave it alone".
///
/// There is deliberately no way to *clear* the title back to `null`:
/// send an empty string for that. Distinguishing absent from
/// explicitly-null costs a nested `Option` on the wire and buys a
/// distinction no caller has asked for.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct UpdateRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    head_id: Option<String>,
    #[serde(default)]
    append: Vec<NewMessage>,
}

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

/// Everything this store can refuse, with the reason kept intact.
///
/// The status codes are load-bearing for the UI: a `404` on the
/// collection means "this build has no conversation API" and sends
/// Studio back to its browser-local transcript, while a `404` on one
/// conversation means "that one is gone". They must not collapse into
/// one message.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum StoreError {
    NotFound,
    Invalid { code: &'static str, message: String },
    TooLarge { code: &'static str, message: String },
    Full(String),
    Io(String),
}

impl StoreError {
    fn invalid(code: &'static str, message: impl Into<String>) -> Self {
        Self::Invalid {
            code,
            message: message.into(),
        }
    }

    fn too_large(code: &'static str, message: impl Into<String>) -> Self {
        Self::TooLarge {
            code,
            message: message.into(),
        }
    }

    fn into_api_error(self) -> ApiError {
        let (status, code, message) = match self {
            Self::NotFound => (
                StatusCode::NOT_FOUND,
                "conversation_not_found",
                "no conversation with that id is stored on this server".to_string(),
            ),
            Self::Invalid { code, message } => (StatusCode::BAD_REQUEST, code, message),
            Self::TooLarge { code, message } => (StatusCode::PAYLOAD_TOO_LARGE, code, message),
            Self::Full(message) => (StatusCode::INSUFFICIENT_STORAGE, "store_full", message),
            Self::Io(message) => (
                StatusCode::SERVICE_UNAVAILABLE,
                "conversation_store_unwritable",
                message,
            ),
        };
        (
            status,
            Json(json!({
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "code": code,
                }
            })),
        )
    }
}

type StoreResult<T> = Result<T, StoreError>;

// ---------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------

const ID_PREFIX: &str = "conv_";

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-process stamp, so ids minted by two runs of the same binary in
/// the same directory cannot collide.
///
/// It is `frink_api::request_id`'s, not a second implementation of the
/// same idea: this file used to carry a byte-identical copy whose own
/// comment said it mirrored that one.
use frink_api::request_id::process_stamp;

fn next_conversation_id() -> String {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{ID_PREFIX}{:012x}{:06x}",
        process_stamp() & 0xffff_ffff_ffff,
        n
    )
}

/// Whether a string is shaped like an id this server minted.
///
/// Used on the *load* path, where filenames come off a disk this
/// process does not exclusively own. It is not what stops path
/// traversal -- nothing built here ever joins a client-supplied string
/// onto the store directory; every path is built from the id inside a
/// [`Conversation`] the server itself minted. That is a structural
/// property, and this check is defence in depth behind it.
pub(crate) fn is_conversation_id(id: &str) -> bool {
    let Some(rest) = id.strip_prefix(ID_PREFIX) else {
        return false;
    };
    !rest.is_empty() && rest.len() <= 32 && rest.bytes().all(|b| b.is_ascii_hexdigit())
}

// ---------------------------------------------------------------------
// The store
// ---------------------------------------------------------------------

/// Every conversation this server holds, in memory and on disk.
///
/// The map is the truth for reads; the files are the truth across
/// restarts. A mutation writes the file *first* and only then commits
/// to the map, so a failed write leaves memory and disk agreeing with
/// each other and the caller holding an error. The alternative --
/// commit then write -- would answer `200` for a conversation that is
/// not stored anywhere, which is the exact lie this module exists to
/// avoid.
///
/// One `Mutex` around the whole map, held across the file write. These
/// are small local files and the store serves one user's Chat screen;
/// a finer-grained lock would buy nothing and would let two writers
/// race on one conversation's file.
pub(crate) struct ConversationStore {
    dir: PathBuf,
    inner: Mutex<BTreeMap<String, Conversation>>,
}

impl ConversationStore {
    /// The store the server runs with: `FRINK_CONVERSATIONS_DIR`, or
    /// `./frink-conversations` beside the working directory. Loads
    /// whatever is already there.
    pub(crate) fn from_env() -> Self {
        Self::open(default_dir())
    }

    /// Open a store over `dir`, reading back everything already in it.
    ///
    /// A missing directory is an empty store, not an error: it is
    /// created by the first write and not before, so a server nobody
    /// stores a conversation on leaves nothing behind.
    pub(crate) fn open(dir: PathBuf) -> Self {
        let inner = Mutex::new(load_dir(&dir));
        Self { dir, inner }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Conversation>> {
        // A panic inside a handler while holding this lock would poison
        // it. The stored map is a plain value with no half-applied
        // state -- every mutation is built and validated before it is
        // committed -- so recovering is correct here, and strictly
        // better than turning one panicked request into a permanently
        // dead conversation API.
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Summaries, most recently updated first.
    ///
    /// Ties break on id, descending, so two conversations touched in
    /// the same second still come back in a stable order rather than
    /// whichever the map happened to yield.
    pub(crate) fn list(&self) -> Vec<Summary> {
        let map = self.lock();
        let mut out: Vec<Summary> = map.values().map(Conversation::summary).collect();
        out.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        out
    }

    pub(crate) fn get(&self, id: &str) -> StoreResult<Conversation> {
        self.lock().get(id).cloned().ok_or(StoreError::NotFound)
    }

    pub(crate) fn create(&self, request: CreateRequest) -> StoreResult<Conversation> {
        let mut map = self.lock();
        if map.len() >= MAX_CONVERSATIONS {
            return Err(StoreError::Full(format!(
                "this server stores at most {MAX_CONVERSATIONS} conversations and is holding \
                 {}; delete one before creating another (nothing is evicted automatically)",
                map.len()
            )));
        }
        let now = crate::unix_now();
        let mut conversation = Conversation {
            id: next_conversation_id(),
            title: validated_title(request.title)?,
            model: request.model,
            created_at: now,
            updated_at: now,
            head_id: None,
            messages: Vec::new(),
        };
        append_messages(&mut conversation, request.messages, now)?;
        set_head(&mut conversation, request.head_id)?;
        derive_title(&mut conversation);
        check_size(&conversation)?;

        self.persist(&conversation)?;
        map.insert(conversation.id.clone(), conversation.clone());
        Ok(conversation)
    }

    pub(crate) fn update(&self, id: &str, request: UpdateRequest) -> StoreResult<Conversation> {
        let mut map = self.lock();
        let current = map.get(id).ok_or(StoreError::NotFound)?;
        let mut next = current.clone();
        let mut changed = false;

        if let Some(title) = validated_title(request.title)? {
            if next.title.as_deref() != Some(title.as_str()) {
                next.title = Some(title);
                changed = true;
            }
        }
        if let Some(model) = request.model {
            if next.model.as_deref() != Some(model.as_str()) {
                next.model = Some(model);
                changed = true;
            }
        }
        if !request.append.is_empty() {
            append_messages(&mut next, request.append, crate::unix_now())?;
            changed = true;
        }
        if request.head_id.is_some() {
            let before = next.head_id.clone();
            set_head(&mut next, request.head_id)?;
            changed |= before != next.head_id;
        }
        if derive_title(&mut next) {
            changed = true;
        }

        // Nothing to write means nothing to write. A UI that polls with
        // an empty update must not rewrite the file and bump
        // `updated_at`, which would reorder the list on every tick.
        if !changed {
            return Ok(next);
        }

        next.updated_at = crate::unix_now();
        check_size(&next)?;
        self.persist(&next)?;
        map.insert(next.id.clone(), next.clone());
        Ok(next)
    }

    pub(crate) fn delete(&self, id: &str) -> StoreResult<()> {
        let mut map = self.lock();
        let conversation = map.get(id).ok_or(StoreError::NotFound)?;
        let path = self.file_for(&conversation.id);
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            // Already gone on disk is the state we were asking for.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(StoreError::Io(format!(
                    "could not delete {}: {e}",
                    path.display()
                )))
            }
        }
        map.remove(id);
        Ok(())
    }

    /// The file holding one conversation.
    ///
    /// Takes the id off a stored [`Conversation`], never off a request.
    /// That is what makes traversal impossible here rather than merely
    /// unlikely: there is no code path from a client-supplied string to
    /// a filesystem path.
    fn file_for(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Write-temp, fsync, rename.
    ///
    /// The `sync_all` before the rename is what makes the rename mean
    /// anything: without it the directory entry can land ahead of the
    /// bytes, and a crash leaves a file that exists and is empty --
    /// which reads as "the conversation is there but has no messages",
    /// the most confusing of the possible failures.
    fn persist(&self, conversation: &Conversation) -> StoreResult<()> {
        let io = |what: &str, e: std::io::Error| {
            StoreError::Io(format!(
                "conversation store at {} is not writable ({what}: {e})",
                self.dir.display()
            ))
        };
        std::fs::create_dir_all(&self.dir).map_err(|e| io("create directory", e))?;
        let bytes = serde_json::to_vec_pretty(conversation)
            .map_err(|e| StoreError::Io(format!("could not serialize conversation: {e}")))?;
        let final_path = self.file_for(&conversation.id);
        let tmp_path = self.dir.join(format!("{}.json.tmp", conversation.id));
        {
            let mut file = std::fs::File::create(&tmp_path).map_err(|e| io("create", e))?;
            file.write_all(&bytes).map_err(|e| io("write", e))?;
            file.sync_all().map_err(|e| io("sync", e))?;
        }
        std::fs::rename(&tmp_path, &final_path).map_err(|e| {
            std::fs::remove_file(&tmp_path).ok();
            io("rename", e)
        })
    }
}

fn default_dir() -> PathBuf {
    std::env::var("FRINK_CONVERSATIONS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("./frink-conversations"))
}

/// Read every `conv_*.json` in `dir`.
///
/// A file that will not parse is skipped and logged, never deleted and
/// never rewritten: the bytes stay on disk for a human to look at. A
/// file whose inner `id` disagrees with its name is skipped too, since
/// one of the two is wrong and guessing which would rename someone's
/// conversation.
fn load_dir(dir: &PathBuf) -> BTreeMap<String, Conversation> {
    let mut map = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return map;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if path.extension().and_then(|e| e.to_str()) != Some("json") || !is_conversation_id(stem) {
            continue;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) => {
                tracing::warn!("conversation {} could not be read: {e}", path.display());
                continue;
            }
        };
        match serde_json::from_str::<Conversation>(&text) {
            Ok(conversation) if conversation.id == stem => {
                map.insert(conversation.id.clone(), conversation);
            }
            Ok(conversation) => tracing::warn!(
                "conversation file {} holds id {:?}; skipped rather than guessing which is right",
                path.display(),
                conversation.id
            ),
            Err(e) => tracing::warn!(
                "conversation file {} is not readable as a conversation ({e}); left in place, \
                 not loaded",
                path.display()
            ),
        }
        if map.len() >= MAX_CONVERSATIONS {
            tracing::warn!(
                "conversation store at {} holds more than {MAX_CONVERSATIONS} files; the rest \
                 are on disk but not loaded",
                dir.display()
            );
            break;
        }
    }
    map
}

// ---------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------

fn validated_title(title: Option<String>) -> StoreResult<Option<String>> {
    let Some(title) = title else { return Ok(None) };
    if title.chars().count() > MAX_TITLE_CHARS {
        return Err(StoreError::too_large(
            "title_too_long",
            format!("a title is at most {MAX_TITLE_CHARS} characters"),
        ));
    }
    Ok(Some(title))
}

/// Append a batch, checking every rule before any of it is committed.
///
/// Operates on a clone of the conversation, so a batch whose fourth
/// message is bad leaves the first three unstored as well. Half a batch
/// is worse than none: the client would have to diff to find out what
/// landed.
fn append_messages(
    conversation: &mut Conversation,
    messages: Vec<NewMessage>,
    now: u64,
) -> StoreResult<()> {
    if messages.len() > MAX_APPEND {
        return Err(StoreError::too_large(
            "too_many_messages",
            format!("at most {MAX_APPEND} messages may be appended in one request"),
        ));
    }
    if conversation.messages.len() + messages.len() > MAX_MESSAGES {
        return Err(StoreError::too_large(
            "conversation_full",
            format!(
                "a conversation holds at most {MAX_MESSAGES} messages (branches included); \
                 start a new conversation rather than losing the old one"
            ),
        ));
    }

    let existing: HashSet<String> = conversation.messages.iter().map(|m| m.id.clone()).collect();
    let mut staged: Vec<MessageNode> = Vec::with_capacity(messages.len());
    // Ids of the nodes staged so far, so a batch can carry a parent and
    // its child in one request -- which is exactly what a turn is.
    let mut staged_ids: HashSet<String> = HashSet::new();

    for message in messages {
        if message.id.is_empty() || message.id.len() > MAX_MESSAGE_ID_LEN {
            return Err(StoreError::invalid(
                "invalid_message_id",
                format!("a message id must be 1..={MAX_MESSAGE_ID_LEN} bytes"),
            ));
        }
        if existing.contains(&message.id) || staged_ids.contains(&message.id) {
            return Err(StoreError::invalid(
                "duplicate_message_id",
                format!(
                    "message {:?} is already in this conversation; appending is not an update",
                    message.id
                ),
            ));
        }
        if !ROLES.contains(&message.role.as_str()) {
            return Err(StoreError::invalid(
                "unsupported_role",
                format!(
                    "role {:?} is not one of {}; a message this server cannot replay to \
                     /v1/chat/completions is refused rather than stored",
                    message.role,
                    ROLES.join(", ")
                ),
            ));
        }
        if message.content.len() > MAX_CONTENT_BYTES {
            return Err(StoreError::too_large(
                "message_too_large",
                format!("a message holds at most {MAX_CONTENT_BYTES} bytes of content"),
            ));
        }
        // The same ceiling, applied to the thought on its own rather
        // than to the sum: a long thought must not make a short answer
        // unstorable, and vice versa. The conversation-wide byte
        // ceiling still bounds the two together.
        let reasoning_content = message.reasoning_content.filter(|r| !r.is_empty());
        // The clock goes with the thought. A duration on a turn with
        // no reasoning is a number about nothing, and storing it would
        // make a reload show "Thought for 15 seconds" over no thought.
        let reasoning_ms = message.reasoning_ms.filter(|_| reasoning_content.is_some());
        if reasoning_content
            .as_ref()
            .is_some_and(|r| r.len() > MAX_CONTENT_BYTES)
        {
            return Err(StoreError::too_large(
                "message_too_large",
                format!("a message holds at most {MAX_CONTENT_BYTES} bytes of reasoning_content"),
            ));
        }
        if let Some(parent) = message.parent_id.as_deref() {
            if !existing.contains(parent) && !staged_ids.contains(parent) {
                return Err(StoreError::invalid(
                    "unknown_parent",
                    format!(
                        "message {:?} names parent {parent:?}, which is not in this \
                         conversation; a transcript that cannot be walked back to a root \
                         cannot be replayed",
                        message.id
                    ),
                ));
            }
        }
        staged_ids.insert(message.id.clone());
        staged.push(MessageNode {
            id: message.id,
            parent_id: message.parent_id,
            role: message.role,
            content: message.content,
            reasoning_content,
            reasoning_ms,
            created_at: now,
            metadata: message.metadata,
        });
    }

    conversation.messages.extend(staged);
    Ok(())
}

fn set_head(conversation: &mut Conversation, head_id: Option<String>) -> StoreResult<()> {
    let Some(head) = head_id else { return Ok(()) };
    // An empty string clears the selection, which is what a client with
    // nothing selected has to be able to say.
    if head.is_empty() {
        conversation.head_id = None;
        return Ok(());
    }
    if !conversation.has(&head) {
        return Err(StoreError::invalid(
            "unknown_head",
            format!("head_id {head:?} names no message in this conversation"),
        ));
    }
    conversation.head_id = Some(head);
    Ok(())
}

/// Give an untitled conversation the first line of its first user
/// message.
///
/// Server-side rather than client-side so that a transcript stored by
/// something other than Studio still lists with a readable name.
/// Returns whether anything changed.
fn derive_title(conversation: &mut Conversation) -> bool {
    if conversation.title.is_some() {
        return false;
    }
    let Some(first) = conversation
        .messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
    else {
        return false;
    };
    let line: String = first
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    conversation.title = Some(truncate_chars(&line, DERIVED_TITLE_CHARS));
    true
}

/// Cut on a character boundary, with an ellipsis when anything was cut.
/// Byte slicing would panic on the first multi-byte character, and a
/// title is the field most likely to hold one.
fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

/// The ceiling is checked against the bytes that would be written, not
/// against a running total of the parts, so it means exactly what it
/// says on disk.
fn check_size(conversation: &Conversation) -> StoreResult<()> {
    let size = serde_json::to_vec(conversation)
        .map(|b| b.len())
        .unwrap_or(0);
    if size > MAX_CONVERSATION_BYTES {
        return Err(StoreError::too_large(
            "conversation_too_large",
            format!(
                "this conversation would be {size} bytes and the ceiling is \
                 {MAX_CONVERSATION_BYTES}; nothing was stored and nothing was dropped"
            ),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------

type Store = Extension<Arc<ConversationStore>>;

async fn list(Extension(store): Store) -> Json<ListBody> {
    Json(ListBody {
        object: "list",
        data: store.list(),
    })
}

async fn create(
    Extension(store): Store,
    Json(request): Json<CreateRequest>,
) -> Result<(StatusCode, Json<ConversationBody>), ApiError> {
    let conversation = store.create(request).map_err(StoreError::into_api_error)?;
    Ok((StatusCode::CREATED, Json(conversation.into())))
}

async fn fetch(
    Extension(store): Store,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<ConversationBody>, ApiError> {
    let conversation = store.get(&id).map_err(StoreError::into_api_error)?;
    Ok(Json(conversation.into()))
}

async fn update(
    Extension(store): Store,
    AxumPath(id): AxumPath<String>,
    Json(request): Json<UpdateRequest>,
) -> Result<Json<ConversationBody>, ApiError> {
    let conversation = store
        .update(&id, request)
        .map_err(StoreError::into_api_error)?;
    Ok(Json(conversation.into()))
}

async fn delete(
    Extension(store): Store,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<DeletedBody>, ApiError> {
    store.delete(&id).map_err(StoreError::into_api_error)?;
    Ok(Json(DeletedBody {
        object: "conversation.deleted",
        id,
        deleted: true,
    }))
}

/// The conversation routes, over the store `FRINK_CONVERSATIONS_DIR`
/// names.
///
/// Generic over the router's state and carrying the store as an
/// `Extension` instead of reaching into `AppState`: the store has
/// nothing to do with the loaded model, so it does not belong in the
/// state that guards one, and this keeps the router's diff to the module
/// declaration and one `.merge`.
pub(crate) fn router<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    router_with(Arc::new(ConversationStore::from_env()))
}

/// [`router`] over a caller-owned store, which is what the tests below
/// mount so they never touch the process-wide default directory.
pub(crate) fn router_with<S>(store: Arc<ConversationStore>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route(CONVERSATIONS, get(list).post(create))
        .route(&crate::axum_path(CONVERSATION), get(fetch).post(update))
        .route(&crate::axum_path(CONVERSATION_DELETE), post(delete))
        .layer(Extension(store))
}

#[cfg(test)]
mod tests;
