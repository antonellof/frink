//! What every agent's machine-readable mode comes down to.
//!
//! An implementation turns a session's commands into what its program is
//! sent, and what the program says into [`Heard`]. It holds no process and
//! no clock, so it is tested on text alone. What reaches the program in
//! another way than by a line on its stdin is another kind of [`Wire`]. The rules
//! (what needs an answer, how long it may take, what is too much) are the
//! session's, and so the same for all.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::mcp::Said;
use crate::agents::{Launch, SessionFile, Target};

/// Something to be sent to the program.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Wire {
    /// One line on its stdin, without the line's end.
    Line(String),
    /// The answer to the call on the route of [`super::mcp`] that was given
    /// this key.
    Reply { key: String, text: String },
    /// SIGINT, to the program alone.
    Interrupt,
}

/// A tool call that does not run before it is answered.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Question {
    /// The program's own name for it.
    pub key: String,
    /// The tool call it is about.
    pub call: String,
    pub tool: String,
    /// What will run, with the path already resolved where `real` is one.
    pub input: Value,
    /// The canonical path the tool will open. `None` when the tool has none
    /// or the path could not be resolved.
    pub real: Option<PathBuf>,
    /// What else the card is to say, in sentences.
    pub notes: Vec<String>,
}

#[derive(Debug, PartialEq)]
pub(super) enum Heard {
    /// The program runs with our rules in force and takes messages.
    Ready {
        /// What names the conversation when it is continued.
        resume: String,
    },
    Text(String),
    Thought(String),
    ToolStarted {
        call: String,
        tool: String,
        input: Value,
    },
    ToolEnded {
        call: String,
        output: String,
        failed: bool,
    },
    Asks(Question),
    /// It has started a process of this number, for the server to end.
    Child(libc::pid_t),
    Notice(String),
    /// To be sent to the program right away.
    Send(Wire),
    TurnEnded {
        stopped: bool,
    },
    /// It was asked to stop, and ends now.
    Over,
}

/// One run of a program.
pub(super) trait Protocol: Send {
    /// Sent as soon as the program runs.
    fn open(&mut self) -> Vec<Wire>;
    /// Reads one line. An error ends the session: a program that is not
    /// understood is not known to ask.
    fn hear(&mut self, line: &str) -> Result<Vec<Heard>, String>;
    /// Takes what it said on the route of [`super::mcp`]. `key` names an
    /// [`Said::Ask`] for its [`Wire::Reply`].
    fn called(&mut self, _key: &str, _said: Said) -> Result<Vec<Heard>, String> {
        Err("it asked in a way that is not its own".into())
    }
    fn say(&mut self, text: &str) -> Vec<Wire>;
    /// Answers the question of that [`Question::key`].
    fn answer(&mut self, key: &str, yes: bool) -> Vec<Wire>;
    /// Ends the turn. Its open questions have been answered no before.
    fn stop(&mut self) -> Vec<Wire>;
}

/// What a run starts from.
pub(super) struct Opening<'a> {
    pub target: &'a Target,
    /// The project, canonical.
    pub folder: &'a Path,
    /// The session's own folder, canonical, for what the program keeps.
    pub dir: &'a Path,
    /// [`Heard::Ready::resume`] of the run before.
    pub resume: Option<&'a str>,
    /// A random word of this run.
    pub nonce: &'a str,
    /// What the program inherits.
    pub env: &'a [(OsString, OsString)],
    /// The route of [`super::mcp`] and its word, for one that asks there.
    pub ask_url: &'a str,
    pub ask_word: &'a str,
}

pub(super) struct Opened {
    /// Its files are to be written in [`Opening::dir`].
    pub launch: Launch,
    /// Whether the conversation of the run before goes on.
    pub continued: bool,
    /// What the user is to know of this run from its start.
    pub notices: Vec<String>,
    pub protocol: Box<dyn Protocol>,
    /// Whether it asks on the route of [`super::mcp`].
    pub calls: bool,
    /// A program of ours that starts its commands, and adds the process
    /// group of each to the file [`STARTED`].
    pub runner: Option<SessionFile>,
}

/// In [`Opening::dir`], a number a line.
pub(super) const STARTED: &str = "started";

/// Refuses a version that nobody tried.
pub(super) fn check_version(agent: &str, version: &str, tried: &[&str]) -> Result<(), String> {
    if tried.contains(&version) {
        return Ok(());
    }
    Err(format!(
        "this is {agent} {version:?}, and agent sessions were tried with {} only. Install that \
         one, or a newer frink",
        tried.join(", ")
    ))
}

/// The text of a tool's result, given its parts. A picture is named.
pub(super) fn text_of(parts: &Value) -> String {
    let parts = parts.as_array().into_iter().flatten();
    let parts: Vec<_> = parts
        .map(|part| match part["type"].as_str().unwrap_or_default() {
            "text" => part["text"].as_str().unwrap_or_default().to_string(),
            other => format!("[{other}]"),
        })
        .collect();
    parts.join("\n")
}

/// An agent that a session can run.
pub(super) struct Runs {
    /// Its name in [`crate::agents::AGENTS`].
    pub id: &'static str,
    pub open: Open,
    /// The context it needs more than here, when that is not
    /// [`crate::agents::Agent::instructions`].
    pub needs: Option<usize>,
}

type Open = fn(&Opening) -> Result<Opened, String>;

/// The agents that `frink start` runs and a session does not, and why.
///
/// Codex, tried as 0.167.2 with its app-server protocol: a project that is
/// marked `untrusted` has it ask before each command and patch, but not
/// before `write_stdin`, the model's input to a terminal that an allowed
/// command left open. A shell in that terminal then runs commands unasked.
/// Its documentation leaves the switch for that tool (`unified_exec`) to an
/// administrator's `requirements.toml`, and has no hook run before it.
pub(super) const NOT_RUN: &[(&str, &str)] = &[(
    "codex",
    "Codex does not run in a session: it types into a terminal that is already open without \
     asking first, and has no setting of the user's against it. Use `frink start codex` in a \
     terminal.",
)];

pub(super) const PROTOCOLS: &[Runs] = &[
    Runs {
        id: "pi",
        open: super::pi::open,
        needs: None,
    },
    Runs {
        id: "claude",
        open: super::claude::open,
        needs: Some(super::claude::NEEDS),
    },
];
