//! What every agent's machine-readable mode comes down to.
//!
//! An implementation turns a session's commands into what its program is
//! sent, and what the program says into [`Heard`]. It holds no process and
//! no clock, so it is tested on text alone, and one that is reached in
//! another way than by lines on stdin adds a kind of [`Wire`]. The rules
//! (what needs an answer, how long it may take, what is too much) are the
//! session's, and so the same for all.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::agents::{Launch, Target};

/// Something to be sent to the program.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Wire {
    /// One line on its stdin, without the line's end.
    Line(String),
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
    TurnEnded {
        stopped: bool,
    },
}

/// One run of a program.
pub(super) trait Protocol: Send {
    /// Sent as soon as the program runs.
    fn open(&mut self) -> Vec<Wire>;
    /// Reads one line. An error ends the session: a program that is not
    /// understood is not known to ask.
    fn hear(&mut self, line: &str) -> Result<Vec<Heard>, String>;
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
}

pub(super) struct Opened {
    /// Its files are to be written in [`Opening::dir`].
    pub launch: Launch,
    /// Whether the conversation of the run before goes on.
    pub continued: bool,
    /// What the user is to know of this run from its start.
    pub notices: Vec<String>,
    pub protocol: Box<dyn Protocol>,
}

type Open = fn(&Opening) -> Result<Opened, String>;

/// The agents a session can run, by their name in [`crate::agents::AGENTS`].
pub(super) const PROTOCOLS: &[(&str, Open)] = &[("pi", super::pi::open)];
