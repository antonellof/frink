//! One session: what stays of it when no program runs, and the way to the
//! program when one does.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use axum::http::StatusCode;
use frink_api::agents::{AgentAnswer, AgentSession, AgentState};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

use super::history::History;
use super::mcp::Door;
use super::store::{self, About};

/// Why something was not done, for the page.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct No {
    pub status: StatusCode,
    pub kind: &'static str,
    pub why: String,
}

pub(super) fn no(status: StatusCode, kind: &'static str, why: impl Into<String>) -> No {
    No {
        status,
        kind,
        why: why.into(),
    }
}

pub(super) enum Order {
    Say(String),
    Answer(AgentAnswer),
    Stop,
}

/// An order, and where its outcome goes.
pub(super) type Command = (Order, oneshot::Sender<Result<(), No>>);

/// Who looks at a session.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pages {
    pub open: usize,
    /// When the last one left.
    pub left: Instant,
}

pub(super) struct Session {
    pub id: String,
    pub dir: PathBuf,
    about: Mutex<About>,
    state: Mutex<AgentState>,
    history: Mutex<Option<Arc<History>>>,
    pub pages: watch::Sender<Pages>,
    /// Set when the session is deleted.
    pub gone: watch::Sender<bool>,
    /// The way to the program, while one runs. Whoever starts one, ends one
    /// or deletes the session holds this meanwhile.
    pub run: tokio::sync::Mutex<Option<mpsc::Sender<Command>>>,
    /// The way to it from the route of [`super::mcp`], for one that asks
    /// there.
    door: Mutex<Option<Arc<Door>>>,
}

fn hold<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl Session {
    pub(super) fn new(id: String, dir: PathBuf, about: About) -> Arc<Self> {
        Arc::new(Session {
            id,
            dir,
            about: Mutex::new(about),
            state: Mutex::new(AgentState::Ended),
            history: Mutex::new(None),
            pages: watch::Sender::new(Pages {
                open: 0,
                left: Instant::now(),
            }),
            gone: watch::Sender::new(false),
            run: tokio::sync::Mutex::new(None),
            door: Mutex::new(None),
        })
    }

    pub(super) fn about(&self) -> About {
        hold(&self.about).clone()
    }

    /// Remembers what names the conversation to the program.
    pub(super) fn set_resume(&self, resume: String) -> std::io::Result<()> {
        let mut about = hold(&self.about);
        about.resume = Some(resume);
        store::save(&self.dir, &about)
    }

    pub(super) fn door(&self) -> Option<Arc<Door>> {
        hold(&self.door).clone()
    }

    pub(super) fn set_door(&self, door: Option<Door>) {
        *hold(&self.door) = door.map(Arc::new);
    }

    pub(super) fn state(&self) -> AgentState {
        *hold(&self.state)
    }

    pub(super) fn set_state(&self, state: AgentState) {
        *hold(&self.state) = state;
    }

    /// Read from the disk the first time it is wanted.
    pub(super) fn history(&self) -> std::io::Result<Arc<History>> {
        let mut history = hold(&self.history);
        if let Some(history) = &*history {
            return Ok(Arc::clone(history));
        }
        let opened = Arc::new(History::open(&self.dir)?);
        *history = Some(Arc::clone(&opened));
        Ok(opened)
    }

    pub(super) fn view(&self) -> AgentSession {
        let about = self.about();
        AgentSession {
            id: self.id.clone(),
            agent: about.agent,
            folder: about.folder,
            title: about.title,
            created: about.created,
            state: self.state(),
        }
    }

    /// Counts a page in, unless there are `most`.
    pub(super) fn enter(self: &Arc<Self>, most: usize) -> Option<Place> {
        let entered = self.pages.send_if_modified(|pages| {
            let room = pages.open < most;
            pages.open += usize::from(room);
            room
        });
        entered.then(|| Place(Arc::clone(self)))
    }
}

/// A page's place among a session's followers.
pub(super) struct Place(Arc<Session>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.pages.send_modify(|pages| {
            pages.open -= 1;
            pages.left = Instant::now();
        });
    }
}

/// Gives a running program an order and waits for the outcome.
pub(super) async fn order(run: mpsc::Sender<Command>, order: Order) -> Result<(), No> {
    let (reply, outcome) = oneshot::channel();
    let ended = || {
        no(
            StatusCode::CONFLICT,
            "agents_ended",
            "the agent's program has just ended",
        )
    };
    run.send((order, reply)).await.map_err(|_| ended())?;
    outcome.await.map_err(|_| ended())?
}
