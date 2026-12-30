//! `/admin/agents/sessions` and what is below it.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use frink_api::agents::{AgentAnswer, AgentEventsQuery, AgentMessage, AgentSession, AgentStart};
use frink_api::routes as paths;
use tokio::sync::watch;

use super::bounds::Bounds;
use super::guard;
use super::history::{End, History};
use super::mcp;
use super::run::is_set;
use super::session::{no, No, Order, Place};
use super::{AgentSessions, Served};
use crate::{admin::json_error, router::axum_path, ApiError, AppState};

/// More than any request here needs: a message in JSON may be six times as
/// long as it is.
const BODY_BYTES: usize = 2 * 1024 * 1024;

pub(crate) fn routes(state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route(paths::ADMIN_AGENT_SESSIONS, get(list).post(start))
        .route(&axum_path(paths::ADMIN_AGENT_EVENTS), get(events))
        .route(&axum_path(paths::ADMIN_AGENT_MESSAGE), post(message))
        .route(&axum_path(paths::ADMIN_AGENT_ANSWER), post(answer))
        .route(&axum_path(paths::ADMIN_AGENT_STOP), post(stop))
        .route(&axum_path(paths::ADMIN_AGENT_DELETE), post(delete))
        .route_layer(DefaultBodyLimit::max(BODY_BYTES))
        .route_layer(axum::middleware::from_fn_with_state(
            Arc::clone(state),
            guard::check,
        ))
        // It has a check of its own, since no page calls it. A question may
        // be as long as a line that a program writes, to be refused as one.
        .merge(
            Router::new()
                .route(&axum_path(paths::ADMIN_AGENT_ASK), post(mcp::hear))
                .route_layer(DefaultBodyLimit::max(Bounds::default().line_bytes)),
        )
}

impl IntoResponse for No {
    fn into_response(self) -> Response {
        json_error(self.status, &self.why, self.kind)
    }
}

/// The guard lets nothing by without them.
pub(super) fn sessions(state: &AppState) -> Result<Arc<AgentSessions>, No> {
    let off = || {
        no(
            StatusCode::NOT_FOUND,
            "agents_off",
            "agent sessions are off",
        )
    };
    state.agents.clone().ok_or_else(off)
}

fn body<T>(body: Result<Json<T>, JsonRejection>) -> Result<T, No> {
    let Json(body) = body.map_err(|e| no(e.status(), "agents_request", e.body_text()))?;
    Ok(body)
}

/// Our own refusal, or the server's when no chat model is loaded.
enum Refusal {
    Ours(No),
    Model(ApiError),
}

impl From<No> for Refusal {
    fn from(no: No) -> Self {
        Refusal::Ours(no)
    }
}

impl From<ApiError> for Refusal {
    fn from(e: ApiError) -> Self {
        Refusal::Model(e)
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        match self {
            Refusal::Ours(no) => no.into_response(),
            Refusal::Model(e) => e.into_response(),
        }
    }
}

/// The model that is loaded now.
fn served(state: &AppState) -> Result<Served, ApiError> {
    let active = state.require_active()?;
    let model = active.generative()?;
    Ok(Served {
        model: active.name().to_string(),
        context: active.ceiling.as_ref().and_then(|c| c.limit()),
        images: model.has_vision(),
    })
}

async fn list(State(state): State<Arc<AppState>>) -> Result<Response, No> {
    Ok(Json(sessions(&state)?.view()).into_response())
}

async fn start(
    State(state): State<Arc<AppState>>,
    ask: Result<Json<AgentStart>, JsonRejection>,
) -> Result<Json<AgentSession>, Refusal> {
    let ask = body(ask)?;
    let started = sessions(&state)?.start(served(&state)?, ask).await;
    Ok(Json(started?))
}

async fn message(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    said: Result<Json<AgentMessage>, JsonRejection>,
) -> Result<Json<AgentSession>, Refusal> {
    let said = body(said)?;
    let told = sessions(&state)?.say(&id, served(&state)?, said.text).await;
    Ok(Json(told?))
}

async fn answer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    given: Result<Json<AgentAnswer>, JsonRejection>,
) -> Result<Json<AgentSession>, No> {
    let given = body(given)?;
    let told = sessions(&state)?.tell(&id, Order::Answer(given)).await;
    told.map(Json)
}

async fn stop(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<AgentSession>, No> {
    let told = sessions(&state)?.tell(&id, Order::Stop).await;
    told.map(Json)
}

async fn delete(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, No> {
    sessions(&state)?.delete(&id).await?;
    Ok(Json(serde_json::json!({"deleted": id})))
}

/// A page that follows a session.
struct Follower {
    history: Arc<History>,
    end: watch::Receiver<End>,
    closing: watch::Receiver<bool>,
    gone: watch::Receiver<bool>,
    lines: VecDeque<String>,
    /// Bytes and events read so far.
    at: u64,
    n: u64,
    after: u64,
    _place: Place,
}

impl Follower {
    async fn next(&mut self) -> Option<Event> {
        loop {
            while let Some(line) = self.lines.pop_front() {
                self.n += 1;
                if self.n > self.after {
                    let id = self.n.to_string();
                    return Some(Event::default().id(id).data(line.trim_end()));
                }
            }
            let end = *self.end.borrow_and_update();
            if self.at < end.bytes {
                let lines = self.history.read(self.at, end).ok()?;
                self.at += lines.iter().map(|line| line.len() as u64).sum::<u64>();
                self.lines = lines.into();
                // A file that has become shorter has nothing more to say.
                if self.lines.is_empty() {
                    return None;
                }
                continue;
            }
            tokio::select! {
                more = self.end.changed() => more.ok()?,
                () = is_set(&mut self.closing) => return None,
                () = is_set(&mut self.gone) => return None,
            }
        }
    }
}

async fn events(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<AgentEventsQuery>,
    headers: HeaderMap,
) -> Result<Response, No> {
    let sessions = sessions(&state)?;
    let session = sessions.session(&id)?;
    let most = sessions.bounds.followers;
    let place = session.enter(most).ok_or_else(|| {
        let why = format!("{most} pages follow this session already, the most at once");
        no(StatusCode::TOO_MANY_REQUESTS, "agents_too_many", why)
    })?;
    let last = headers.get("last-event-id").and_then(|v| v.to_str().ok());
    let history = session.history().map_err(super::broken)?;
    let follower = Follower {
        end: history.watch(),
        history,
        closing: sessions.closing.subscribe(),
        gone: session.gone.subscribe(),
        lines: VecDeque::new(),
        at: 0,
        n: 0,
        after: last.and_then(|n| n.parse().ok()).unwrap_or(query.after),
        _place: place,
    };
    let stream = futures_util::stream::unfold(follower, |mut follower| async move {
        let event = follower.next().await?;
        Some((Ok::<_, Infallible>(event), follower))
    });
    let alive = KeepAlive::new().interval(crate::sse::KEEPALIVE_INTERVAL);
    Ok(Sse::new(stream).keep_alive(alive).into_response())
}
