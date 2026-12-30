//! `/admin/agents/sessions`: coding agents that the server runs in a
//! project's folder for Frink Studio.
//!
//! Every text of an [`AgentAsk`], and [`AgentWhat::ToolStarted`]'s input,
//! is written so that it shows all it has: a character that is invisible,
//! or that moves the ones around it, stands as its number, `⟦U+202E⟧`.
//! Everything else an agent says ([`AgentWhat::Text`], a tool's output) is
//! as it came, and is to be shown as text and never as HTML.

use serde::{Deserialize, Serialize};

/// The header that carries the page's secret.
pub const AGENT_SECRET_HEADER: &str = "x-frink-agents";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSessionsView {
    /// The folders a session may be in, or below.
    pub folders: Vec<String>,
    pub agents: Vec<AgentView>,
    /// Newest first.
    pub sessions: Vec<AgentSession>,
    /// A question without an answer is answered no after so long.
    pub answer_within_ms: u64,
    /// The same, while no page follows its session.
    pub page_within_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentView {
    pub id: String,
    pub name: String,
    pub installed: bool,
    /// The command its makers give to install it.
    pub install: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSession {
    pub id: String,
    pub agent: String,
    pub folder: String,
    /// The start of the first message.
    pub title: String,
    /// Milliseconds since 1970.
    pub created: u64,
    pub state: AgentState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    /// The program runs and has not reported in yet.
    Starting,
    /// It waits for a message.
    Idle,
    Working,
    /// It waits for an answer to an [`AgentAsk`].
    Waiting,
    /// No program runs. A message starts it again.
    Ended,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentStart {
    pub agent: String,
    pub folder: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentMessage {
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentAnswer {
    /// [`AgentAsk::id`].
    pub ask: String,
    pub yes: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentEventsQuery {
    /// The number of the last event the page has. A `Last-Event-ID` header
    /// says the same.
    #[serde(default)]
    pub after: u64,
}

/// One line of a session's history, and one server-sent event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentEvent {
    /// From 1, without gaps.
    pub n: u64,
    /// Milliseconds since 1970.
    pub at: u64,
    #[serde(flatten)]
    pub what: AgentWhat,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentWhat {
    /// The program reported in, with only our rules in force.
    Started {
        continued: bool,
    },
    User {
        text: String,
    },
    /// The next piece of the answer. Markdown.
    Text {
        text: String,
    },
    Thought {
        text: String,
    },
    ToolStarted {
        call: String,
        tool: String,
        /// Its whole input, as JSON.
        input: String,
    },
    ToolEnded {
        call: String,
        output: String,
        failed: bool,
    },
    Asked {
        ask: AgentAsk,
    },
    Answered {
        ask: String,
        yes: bool,
        by: AnsweredBy,
    },
    /// Something the reader should know, in a sentence.
    Notice {
        text: String,
    },
    TurnEnded {
        stopped: bool,
    },
    /// The program has ended.
    Ended {
        reason: String,
        /// Its exit code, when it ended by itself.
        code: Option<i32>,
        /// The end of what it wrote to stderr.
        stderr: String,
    },
}

/// A question that waits for the reader.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentAsk {
    /// Good for one answer, to this question.
    pub id: String,
    /// The [`AgentWhat::ToolStarted`] it is about.
    pub call: String,
    pub tool: String,
    #[serde(flatten)]
    pub what: AskWhat,
    /// The whole input as JSON, whatever `what` made of it.
    pub input: String,
    /// What else the reader should know, in sentences.
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AskWhat {
    Command {
        command: String,
    },
    Read {
        path: String,
    },
    Write {
        path: String,
        content: String,
        /// What the file holds now. `null` when there is none, or when a
        /// note says why it is not shown.
        before: Option<String>,
        /// Nothing is at the path now. `false` when that is not known, as
        /// in a history from before this field.
        #[serde(default)]
        new_file: bool,
    },
    Edit {
        path: String,
        edits: Vec<AskEdit>,
    },
    /// A tool this server does not know: `input` is all there is.
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskEdit {
    pub old: String,
    pub new: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnsweredBy {
    User,
    /// Nobody answered in time.
    Timeout,
    /// No page was open on the session.
    NoPage,
    /// The turn was stopped.
    Stopped,
    /// The turn or the program ended first.
    Ended,
}
