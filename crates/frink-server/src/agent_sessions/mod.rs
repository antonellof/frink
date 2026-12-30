//! Coding agents that this server runs in a project's folder, for Studio.
//!
//! Off unless the server is started with `--agent-dir`. A session is one
//! conversation with one agent in one folder; its program is a child of the
//! server's, spoken to in the machine-readable mode its makers document.
//!
//! What stands between a page, a model's idea and the user's machine:
//!
//! * [`guard`]: who may call the routes.
//! * [`folders`]: where a session may be.
//! * [`env`]: what a program inherits.
//! * [`ask`]: which tool calls wait for a yes, and [`show`], what the card
//!   says of them.
//! * [`allowed`]: that a tool which ran had a yes.
//! * [`mcp`]: the way in for a program that asks over HTTP.
//! * [`run`]: whose answer it is, and that everything else is a no.
//! * [`instructions`]: what of the folder the model is given unasked.
//! * [`kin`]: that what a program started ends with it.
//!
//! None of it is a sandbox. A command that was allowed runs as the user.

mod allowed;
mod ask;
mod at_signal;
mod bounds;
mod claude;
mod env;
mod folders;
mod guard;
mod history;
mod instructions;
mod kin;
mod mcp;
mod pi;
mod process;
mod protocol;
mod routes;
mod run;
mod secret;
mod session;
mod show;
mod store;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use axum::http::StatusCode;
use frink_api::agents::{AgentSession, AgentSessionsView, AgentStart, AgentState, AgentView};
use tokio::sync::{mpsc, watch, Semaphore};

pub(crate) use at_signal::end_with as end_at_signal;
pub(crate) use routes::routes;

use self::bounds::Bounds;
use self::folders::Folders;
use self::protocol::{Opening, Runs, NOT_RUN, PROTOCOLS, STARTED};
use self::secret::{random_hex, Secret};
use self::session::{no, order, No, Order, Session};
use self::store::{About, Store};
use crate::agents::{agent, Agent, Target};
use crate::api_keys::KeyRing;

/// The start of a first message that names a session.
const TITLE_CHARS: usize = 80;

/// What the sessions need to know of the server.
struct Settings {
    folders: Vec<PathBuf>,
    /// `FRINK_CORS_ORIGINS`.
    cors: Option<String>,
    keys: Option<Arc<KeyRing>>,
    home: Option<PathBuf>,
    cache: PathBuf,
    env: Vec<(OsString, OsString)>,
    bounds: Bounds,
}

/// The model a session starts with.
struct Served {
    model: String,
    context: Option<usize>,
    images: bool,
}

pub(crate) struct AgentSessions {
    folders: Folders,
    origins: Vec<String>,
    secret: Secret,
    keys: Option<Arc<KeyRing>>,
    env: Vec<(OsString, OsString)>,
    bounds: Bounds,
    store: Store,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    running: Arc<Semaphore>,
    closing: watch::Sender<bool>,
    bound: OnceLock<SocketAddr>,
}

/// The sessions of a server started with `--agent-dir`, or why it does not
/// start.
pub(crate) fn from_startup(
    named: &[PathBuf],
    addr: &str,
    keys: Option<Arc<KeyRing>>,
) -> Result<Option<Arc<AgentSessions>>, String> {
    if named.is_empty() {
        return Ok(None);
    }
    if !crate::security::is_loopback(addr) {
        return Err(format!(
            "--agent-dir lets a page run commands on this machine, so the server may listen on a \
             loopback address alone, and {addr:?} is not one. Use --host 127.0.0.1"
        ));
    }
    if crate::security::tls_paths_from_env()?.is_some() {
        return Err(
            "--agent-dir works over plain HTTP on this machine only: leave out --ssl-key-file \
             and --ssl-cert-file"
                .into(),
        );
    }
    if !std::io::stderr().is_terminal() {
        return Err(
            "--agent-dir prints a link with a secret, and prints it to a terminal alone so that \
             it stays out of log files. Start the server in a terminal, without redirecting its \
             stderr"
                .into(),
        );
    }
    let settings = Settings {
        folders: named.to_vec(),
        cors: std::env::var("FRINK_CORS_ORIGINS").ok(),
        keys,
        home: std::env::var_os("HOME").map(PathBuf::from),
        cache: frink_models::hub::hf_ref::cache_dir(),
        env: std::env::vars_os().collect(),
        bounds: Bounds::default(),
    };
    AgentSessions::new(settings).map(|sessions| Some(Arc::new(sessions)))
}

impl AgentSessions {
    fn new(settings: Settings) -> Result<Self, String> {
        let store = Store::open(&settings.cache)?;
        let folders = Folders::new(&settings.folders, settings.home.as_deref(), store.root())?;
        let kept = store.load().map_err(|e| e.to_string())?;
        let sessions = kept
            .into_iter()
            .map(|(id, dir, about)| (id.clone(), Session::new(id, dir, about)))
            .collect();
        Ok(AgentSessions {
            folders,
            origins: guard::origins(settings.cors.as_deref())?,
            secret: Secret::new().map_err(|e| format!("no random secret: {e}"))?,
            keys: settings.keys,
            env: env::passed(settings.env.into_iter()),
            running: Arc::new(Semaphore::new(settings.bounds.running)),
            bounds: settings.bounds,
            store,
            sessions: Mutex::new(sessions),
            closing: watch::Sender::new(false),
            bound: OnceLock::new(),
        })
    }

    /// Takes the address the server got, and prints the way in. The secret
    /// goes to the terminal alone: not through a log, which may be a file.
    pub(crate) fn listen(&self, bound: SocketAddr) {
        self.set_bound(bound);
        eprintln!("\nAgent sessions are on. They run programs as you, in and below:");
        for folder in self.folders.named() {
            eprintln!("  {}", show::in_order(&folder.to_string_lossy()));
        }
        eprintln!("Open Studio with this link, and give it to nobody:");
        eprintln!("  {}\n", self.link());
    }

    /// The first origin is the user's own Studio when one was named, and
    /// none is on another machine. Without one it is where Vite listens by
    /// itself, `localhost`, which may be `[::1]` alone or 127.0.0.1 alone.
    fn link(&self) -> String {
        let studio = self.origins.first().map_or("", String::as_str);
        format!("{studio}/ui/sessions#agents={}", self.secret.reveal())
    }

    fn set_bound(&self, bound: SocketAddr) {
        // A server binds once.
        let _ = self.bound.set(bound);
    }

    fn bound(&self) -> Option<SocketAddr> {
        self.bound.get().copied()
    }

    fn origins(&self) -> &[String] {
        &self.origins
    }

    fn secret_is(&self, given: &[u8]) -> bool {
        self.secret.is(given)
    }

    fn view(&self) -> AgentSessionsView {
        let folders = self.folders.named().iter();
        let mut sessions: Vec<_> = self.all().values().map(|s| s.view()).collect();
        sessions.sort_by(|a, b| (b.created, &b.id).cmp(&(a.created, &a.id)));
        AgentSessionsView {
            folders: folders.map(|f| f.to_string_lossy().into_owned()).collect(),
            agents: PROTOCOLS
                .iter()
                .filter_map(|runs| agent(runs.id))
                .map(|agent| AgentView {
                    id: agent.id.into(),
                    name: agent.name.into(),
                    installed: env::find(agent.program, &self.env).is_some(),
                    install: agent.install.into(),
                })
                .collect(),
            sessions,
            answer_within_ms: self.bounds.answer_within.as_millis() as u64,
            page_within_ms: self.bounds.page_within.as_millis() as u64,
        }
    }

    fn all(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Session>>> {
        self.sessions.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn session(&self, id: &str) -> Result<Arc<Session>, No> {
        let found = self.all().get(id).cloned();
        found.ok_or_else(|| {
            no(
                StatusCode::NOT_FOUND,
                "agents_no_session",
                "there is no such session",
            )
        })
    }

    async fn start(&self, served: Served, ask: AgentStart) -> Result<AgentSession, No> {
        let bad = |why: String| no(StatusCode::BAD_REQUEST, "agents_start", why);
        if let Some((_, why)) = NOT_RUN.iter().find(|(id, _)| *id == ask.agent) {
            return Err(bad((*why).into()));
        }
        if !PROTOCOLS.iter().any(|runs| runs.id == ask.agent) {
            let known: Vec<_> = PROTOCOLS.iter().map(|runs| runs.id).collect();
            return Err(bad(format!(
                "{:?} is not an agent this server runs: {}",
                ask.agent,
                known.join(", ")
            )));
        }
        self.check_text(&ask.text)?;
        let forbidden = |why| no(StatusCode::FORBIDDEN, "agents_folder", why);
        let folder = self.folders.admit(&ask.folder).map_err(forbidden)?;
        if self.all().len() >= self.bounds.kept {
            return Err(no(
                StatusCode::CONFLICT,
                "agents_too_many",
                format!(
                    "there are {} sessions, the most this server keeps. Delete one first",
                    self.bounds.kept
                ),
            ));
        }
        let first_line = ask.text.trim().lines().next().unwrap_or_default();
        let about = About {
            agent: ask.agent,
            folder: folder.to_string_lossy().into_owned(),
            title: show::visible(&first_line.chars().take(TITLE_CHARS).collect::<String>()),
            created: history::now_ms(),
            resume: None,
        };
        let (id, dir) = self.store.create(&about).map_err(broken)?;
        let session = Session::new(id.clone(), dir, about);
        let mut run = session.run.lock().await;
        match self.launch(&session, served, ask.text) {
            Ok(commands) => *run = Some(commands),
            Err(why) => {
                // Nothing has happened in it.
                let _ = self.store.remove(&id);
                return Err(why);
            }
        }
        drop(run);
        self.all().insert(id, Arc::clone(&session));
        Ok(session.view())
    }

    /// Says something to a session, whose program is started again when it
    /// has ended.
    async fn say(&self, id: &str, served: Served, text: String) -> Result<AgentSession, No> {
        self.check_text(&text)?;
        let session = self.session(id)?;
        let mut run = session.run.lock().await;
        let commands = match &*run {
            Some(commands) => commands.clone(),
            None => {
                // It may have been deleted while this waited.
                self.session(id)?;
                *run = Some(self.launch(&session, served, text)?);
                return Ok(session.view());
            }
        };
        drop(run);
        order(commands, Order::Say(text)).await?;
        Ok(session.view())
    }

    /// Gives an order that only a running program can take.
    async fn tell(&self, id: &str, what: Order) -> Result<AgentSession, No> {
        let session = self.session(id)?;
        let commands = session.run.lock().await.clone();
        let commands = commands.ok_or_else(|| {
            no(
                StatusCode::CONFLICT,
                "agents_ended",
                "no program runs in this session",
            )
        })?;
        order(commands, what).await?;
        Ok(session.view())
    }

    async fn delete(&self, id: &str) -> Result<(), No> {
        let session = self.session(id)?;
        let run = session.run.lock().await;
        if run.is_some() {
            return Err(no(
                StatusCode::CONFLICT,
                "agents_busy",
                "its program still runs. Stop it first",
            ));
        }
        // Taken out under the lock, so that no message starts it again.
        self.session(id)?;
        self.all().remove(id);
        session.gone.send_replace(true);
        self.store.remove(id).map_err(broken)
    }

    /// Ends every program, and waits for them.
    pub(crate) async fn close(&self) {
        self.closing.send_replace(true);
        // Each gives its place back at its end. One that is just being
        // started looks at `closing` first thing.
        let all = self.bounds.running as u32;
        let every = self.running.acquire_many(all);
        let within = self.bounds.end_within * 2;
        if tokio::time::timeout(within, every).await.is_err() {
            tracing::warn!("an agent's program did not end in time");
        }
    }

    fn check_text(&self, text: &str) -> Result<(), No> {
        let bad = |why: String| no(StatusCode::BAD_REQUEST, "agents_message", why);
        if text.trim().is_empty() {
            return Err(bad("the message is empty".into()));
        }
        // As it is kept and sent on, which is as JSON.
        let bytes = serde_json::Value::from(text).to_string().len();
        if bytes > self.bounds.message_bytes {
            return Err(bad(format!(
                "the message takes {bytes} bytes, and the most is {}",
                self.bounds.message_bytes
            )));
        }
        Ok(())
    }

    /// Starts the session's program. The caller holds [`Session::run`].
    fn launch(
        &self,
        session: &Arc<Session>,
        served: Served,
        text: String,
    ) -> Result<mpsc::Sender<session::Command>, No> {
        let conflict = |kind, why: String| no(StatusCode::CONFLICT, kind, why);
        let (Some(bound), false) = (self.bound(), *self.closing.borrow()) else {
            let why = "the server is starting or stopping";
            return Err(no(StatusCode::SERVICE_UNAVAILABLE, "agents_closed", why));
        };
        let about = session.about();
        let folder = self.folders.admit(&about.folder);
        let folder = folder.map_err(|why| no(StatusCode::FORBIDDEN, "agents_folder", why))?;
        if folder != Path::new(&about.folder) {
            let why = "the session's folder now leads to another place";
            return Err(no(StatusCode::FORBIDDEN, "agents_folder", why));
        }
        let known = PROTOCOLS.iter().find(|runs| runs.id == about.agent);
        let (Some(runs), Some(agent)) = (known, agent(&about.agent)) else {
            let why = format!("this server does not run {:?}", about.agent);
            return Err(conflict("agents_unknown", why));
        };
        check_context(agent, runs, &served)?;
        let program = env::find(agent.program, &self.env).ok_or_else(|| {
            let why = format!(
                "{} is not installed, or not in the server's PATH. Its makers give: {}",
                agent.name, agent.install
            );
            conflict("agents_not_installed", why)
        })?;
        let history = session.history().map_err(broken)?;
        // The message itself has to fit.
        let whole = self.bounds.history_bytes;
        if history.end().bytes + 2 * self.bounds.message_bytes as u64 > whole {
            return Err(conflict("agents_full", history::full(whole)));
        }
        let place = Arc::clone(&self.running).try_acquire_owned().map_err(|_| {
            let why = format!(
                "{} programs run already, the most at once. Stop one first",
                self.bounds.running
            );
            no(StatusCode::TOO_MANY_REQUESTS, "agents_too_many", why)
        })?;
        // The server's own keys stay here. The program gets a word that
        // opens the model's routes until it ends.
        let guest = self.keys.as_ref().map(|keys| {
            let word = random_hex(32)?;
            Ok(keys.admit_guest(word))
        });
        let guest = guest.transpose().map_err(broken)?;
        let target = Target {
            base: format!("http://{bound}"),
            model: served.model,
            context: served.context,
            images: served.images,
            key: guest.as_ref().map(|guest| guest.word().to_string()),
        };
        let nonce = random_hex(16).map_err(broken)?;
        let (door, calls) = mcp::Door::new().map_err(broken)?;
        let ask = frink_api::routes::ADMIN_AGENT_ASK.replace("{session_id}", &session.id);
        let opened = (runs.open)(&Opening {
            target: &target,
            folder: &folder,
            dir: &session.dir,
            resume: about.resume.as_deref(),
            nonce: &nonce,
            env: &self.env,
            ask_url: &format!("http://{bound}{ask}"),
            ask_word: door.word(),
        });
        let opened = opened.map_err(|why| conflict("agents_open", why))?;
        for file in &opened.launch.files {
            store::write_private(&session.dir, file.name, file.contents.as_bytes())
                .map_err(broken)?;
        }
        let started = opened.runner.as_ref().map(|_| session.dir.join(STARTED));
        if let Some(runner) = &opened.runner {
            let contents = runner.contents.as_bytes();
            store::write_program(&session.dir, runner.name, contents).map_err(broken)?;
            // The numbers of the run before are others' by now.
            store::write_private(&session.dir, STARTED, b"").map_err(broken)?;
        }
        let mut env = self.env.clone();
        for (name, value) in &opened.launch.env {
            env.push((name.into(), value.into()));
        }
        let args = &opened.launch.args;
        // Before the program may ask.
        session.set_door(opened.calls.then_some(door));
        let line_bytes = self.bounds.line_bytes;
        let process = process::Process::start(&program, args, &env, &folder, line_bytes, started);
        let process = process.map_err(|e| {
            session.set_door(None);
            broken(e)
        })?;
        let (commands, orders) = mpsc::channel(8);
        session.set_state(AgentState::Starting);
        let run = run::Run {
            session: Arc::clone(session),
            history,
            process,
            protocol: opened.protocol,
            commands: orders,
            calls,
            closing: self.closing.subscribe(),
            bounds: self.bounds.clone(),
            folder,
            first: Some(text),
            continued: opened.continued,
            notices: opened.notices,
            held: (place, guest),
        };
        tokio::spawn(run.go());
        Ok(commands)
    }
}

fn broken(e: std::io::Error) -> No {
    let why = format!("the session's files or its program: {e}");
    no(StatusCode::INTERNAL_SERVER_ERROR, "agents_broken", why)
}

fn check_context(agent: &Agent, runs: &Runs, served: &Served) -> Result<(), No> {
    let needs = runs.needs.unwrap_or(agent.instructions);
    match served.context {
        Some(context) if context <= needs => Err(no(
            StatusCode::CONFLICT,
            "agents_context",
            format!(
                "{} has {context} tokens of context here, and {} needs more than {needs} to work. \
                 Start the server with a larger -c",
                served.model, agent.name
            ),
        )),
        _ => Ok(()),
    }
}
