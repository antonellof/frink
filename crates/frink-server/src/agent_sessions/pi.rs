//! pi, in its RPC mode: JSON lines on stdin and stdout.
//!
//! Its documentation: `rpc.md`, `rpc-commands.md`, `rpc-extension-ui.md`,
//! `json.md` and `extensions.md`. pi runs its tools without asking, so an
//! extension of ours (`pi/gate.ts`) holds each call and asks with a dialog,
//! which arrives here as an `extension_ui_request`.
//!
//! The flags leave nothing else loaded that runs code: no extension of the
//! user's or the project's, no MCP server, no skill. pi does not look for
//! `AGENTS.md` and its like either, since it would follow links and go
//! through the folders above: the server reads the project's
//! ([`super::instructions`]) and hands it over as a file.
//!
//! That a tool waits for its answer rests on what pi does with an
//! extension. So only versions that were tried are accepted, and a tool
//! that ran without a yes ends the session, once pi says that it ran.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::instructions;
use super::protocol::{Heard, Opened, Opening, Protocol, Question, Wire};
use crate::agents::{pi as shared, Launch, SessionFile};

const GATE: &str = "frink-gate.ts";
/// Where pi keeps the conversation, in the session's own folder.
const KEPT: &str = "pi";
/// The project's own text for agents.
const SAID: &str = "instructions.md";
/// The versions these flags and the extension were tried with, by hand: a
/// tool that is refused does not run, and the folder's files stay unread.
const TRIED: &[&str] = &["1.10.0"];
const TOOLS: &[&str] = &["read", "bash", "edit", "write"];

pub(super) fn open(opening: &Opening) -> Result<Opened, String> {
    let kept = opening.dir.join(KEPT);
    let text = |path: &Path| {
        let text = path.to_str().map(str::to_string);
        text.ok_or_else(|| "the cache folder's name is not UTF-8".to_string())
    };
    let mut args: Vec<String> = [
        "--mode",
        "rpc",
        "--no-approve",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--offline",
        "--tools",
        &TOOLS.join(","),
        "--session-dir",
        &text(&kept)?,
        "-e",
        &text(&opening.dir.join(GATE))?,
        "--provider",
        "frink",
        "--model",
        &opening.target.model,
    ]
    .map(str::to_string)
    .to_vec();
    let mut continued = false;
    if let Some(name) = opening.resume {
        let file = kept.join(plain_name(name)?);
        // pi writes the file with the first answer.
        if file.is_file() {
            continued = true;
            args.extend(["--session".into(), text(&file)?]);
        }
    }
    let project = instructions::of(opening.folder);
    let mut files = vec![];
    if let Some(contents) = project.text {
        // By its path: pi takes a text that is the name of a file for that
        // file, and the folder's files have the names it wants.
        args.extend([
            "--append-system-prompt".into(),
            text(&opening.dir.join(SAID))?,
        ]);
        files.push(SessionFile {
            name: SAID,
            contents,
        });
    }
    let known = json!({"nonce": opening.nonce, "provider": shared::provider(opening.target)});
    files.push(SessionFile {
        name: GATE,
        contents: include_str!("pi/gate.ts").replace("__FRINK__", &known.to_string()),
    });
    Ok(Opened {
        launch: Launch {
            program: "pi",
            args,
            env: shared::environment(opening.target),
            env_remove: Vec::new(),
            files,
        },
        continued,
        notices: project.notices,
        protocol: Box::new(Pi {
            nonce: opening.nonce.to_string(),
            folder: opening.folder.to_path_buf(),
            kept,
            greeted: false,
            resume: None,
            ready: false,
            asked: HashMap::new(),
            allowed: HashMap::new(),
        }),
    })
}

/// A file's name and nothing that leads elsewhere.
fn plain_name(name: &str) -> Result<&str, String> {
    match Path::new(name).file_name() {
        Some(only) if only == name => Ok(name),
        _ => Err(format!(
            "{name:?} is not the name of a conversation of pi's"
        )),
    }
}

struct Pi {
    nonce: String,
    folder: PathBuf,
    kept: PathBuf,
    /// The extension has reported in.
    greeted: bool,
    resume: Option<String>,
    ready: bool,
    /// The tool call of each question that has no answer yet.
    asked: HashMap<String, String>,
    /// How many calls of each id may run, in this turn. A model may give two
    /// calls one id, or none.
    allowed: HashMap<String, usize>,
}

fn line(value: Value) -> Vec<Wire> {
    vec![Wire::Line(value.to_string())]
}

impl Protocol for Pi {
    fn open(&mut self) -> Vec<Wire> {
        line(json!({"id": "state", "type": "get_state"}))
    }

    fn say(&mut self, text: &str) -> Vec<Wire> {
        line(json!({"id": "prompt", "type": "prompt", "message": text}))
    }

    fn answer(&mut self, key: &str, yes: bool) -> Vec<Wire> {
        if let Some(call) = self.asked.remove(key).filter(|_| yes) {
            *self.allowed.entry(call).or_default() += 1;
        }
        line(json!({"type": "extension_ui_response", "id": key, "confirmed": yes}))
    }

    fn stop(&mut self) -> Vec<Wire> {
        line(json!({"id": "abort", "type": "abort"}))
    }

    fn hear(&mut self, text: &str) -> Result<Vec<Heard>, String> {
        let said: Value =
            serde_json::from_str(text).map_err(|_| "pi wrote a line that is not JSON")?;
        let kind = str_of(&said, "type");
        let heard = match kind {
            "response" => self.response(&said)?,
            "extension_ui_request" => self.request(&said)?,
            // Ours is the only extension, and holds back nothing when it
            // does not work.
            "extension_error" => {
                let why = said["error"].as_str().unwrap_or("no reason given");
                return Err(format!(
                    "the extension that asks before a tool runs failed: {why}"
                ));
            }
            "message_update" => delta(&said["assistantMessageEvent"]),
            "message_end" => failure(&said["message"]).into_iter().collect(),
            "tool_execution_start" => vec![Heard::ToolStarted {
                call: str_of(&said, "toolCallId").into(),
                tool: str_of(&said, "toolName").into(),
                input: said["args"].clone(),
            }],
            "tool_execution_update" => {
                self.may_run(&said)?;
                Vec::new()
            }
            "tool_execution_end" => {
                // Anything but a plain `true` counts as having run.
                let failed = said["isError"] == true;
                let call = str_of(&said, "toolCallId");
                // An error takes no yes away: it may be of a call that was
                // refused, and another of the same id is still to run.
                if !failed {
                    self.may_run(&said)?;
                    if let Some(left) = self.allowed.get_mut(call) {
                        *left -= 1;
                    }
                }
                vec![Heard::ToolEnded {
                    call: call.into(),
                    output: output(&said["result"]),
                    failed,
                }]
            }
            "compaction_start" => vec![Heard::Notice(
                "The conversation is getting long. pi is making a summary of its start.".into(),
            )],
            "auto_retry_start" => vec![Heard::Notice(format!(
                "pi tries again after an error: {}",
                str_of(&said, "errorMessage")
            ))],
            "agent_settled" => {
                // A yes is for its turn. None of its calls runs any more.
                self.asked.clear();
                self.allowed.clear();
                vec![Heard::TurnEnded {
                    stopped: said["aborted"] == true,
                }]
            }
            _ => Vec::new(),
        };
        let early = |h: &Heard| matches!(h, Heard::Ready { .. } | Heard::Child(_));
        if !self.ready && !heard.iter().all(early) {
            return Err(format!("pi sent {kind:?} before it had reported in"));
        }
        Ok(heard)
    }
}

impl Pi {
    /// An error when a tool ran that nobody had allowed.
    fn may_run(&self, said: &Value) -> Result<(), String> {
        let allowed = self.allowed.get(str_of(said, "toolCallId"));
        if allowed.is_some_and(|left| *left > 0) {
            return Ok(());
        }
        Err(format!(
            "pi ran the tool {:?} without waiting for an answer",
            str_of(said, "toolName")
        ))
    }

    fn response(&mut self, said: &Value) -> Result<Vec<Heard>, String> {
        let failed = said["success"] != true;
        match str_of(said, "command") {
            "get_state" => {
                let file = Path::new(str_of(&said["data"], "sessionFile"));
                let name = file.file_name().and_then(|n| n.to_str());
                match name.filter(|_| !failed && file.parent() == Some(&self.kept)) {
                    Some(name) => self.resume = Some(name.to_string()),
                    None => return Err("pi keeps the conversation in another place".into()),
                }
                Ok(self.is_ready())
            }
            "prompt" if failed => Ok(vec![
                Heard::Notice(format!(
                    "pi did not take the message: {}",
                    str_of(said, "error")
                )),
                Heard::TurnEnded { stopped: false },
            ]),
            // A line it could not read, which is ours.
            "parse" => Err("pi did not understand a message of the server's".into()),
            _ => Ok(Vec::new()),
        }
    }

    fn request(&mut self, said: &Value) -> Result<Vec<Heard>, String> {
        match (
            str_of(said, "method"),
            str_of(said, "statusKey"),
            str_of(said, "title"),
        ) {
            ("setStatus", "frink-hello", _) => {
                self.hello(str_of(said, "statusText"))?;
                Ok(self.is_ready())
            }
            ("setStatus", "frink-child", _) => {
                let child: Value =
                    serde_json::from_str(str_of(said, "statusText")).unwrap_or_default();
                let pid = child["pid"].as_i64().and_then(|pid| pid.try_into().ok());
                match pid.filter(|_| child["nonce"] == self.nonce) {
                    Some(pid) => Ok(vec![Heard::Child(pid)]),
                    None => Err("pi named a process in a way that cannot be read".into()),
                }
            }
            ("confirm", _, "frink-ask") => {
                let asked: Value = serde_json::from_str(str_of(said, "message"))
                    .map_err(|_| "pi asked a question that cannot be read")?;
                if asked["nonce"] != self.nonce {
                    return Err("pi asked a question that is not from our extension".into());
                }
                let (key, call) = (str_of(said, "id"), str_of(&asked, "call"));
                self.asked.insert(key.into(), call.into());
                Ok(vec![Heard::Asks(Question {
                    key: key.into(),
                    call: call.into(),
                    tool: str_of(&asked, "tool").into(),
                    input: asked["input"].clone(),
                    real: asked["real"].as_str().map(PathBuf::from),
                })])
            }
            ("select" | "confirm" | "input" | "editor", ..) => {
                Err("pi opened a dialog that is not from our extension".into())
            }
            _ => Ok(Vec::new()),
        }
    }

    /// The extension runs in this start of pi, beside no tool but ours and
    /// in the folder that was asked for.
    fn hello(&mut self, text: &str) -> Result<(), String> {
        let hello: Value = serde_json::from_str(text).unwrap_or_default();
        let mut tools: Vec<_> = hello["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        tools.sort_unstable();
        let mut wanted = TOOLS.to_vec();
        wanted.sort_unstable();
        if hello["nonce"] != self.nonce {
            return Err("pi reported in with another start's word".into());
        }
        let version = str_of(&hello, "version");
        if !TRIED.contains(&version) {
            return Err(format!(
                "this is pi {version:?}, and agent sessions were tried with {} only. Install \
                 that one, or a newer frink",
                TRIED.join(", ")
            ));
        }
        if tools != wanted {
            return Err(format!(
                "pi has the tools {tools:?} and not only {wanted:?}"
            ));
        }
        if hello["cwd"].as_str().map(Path::new) != Some(&self.folder) {
            return Err("pi runs in another folder than the one asked for".into());
        }
        self.greeted = true;
        Ok(())
    }

    fn is_ready(&mut self) -> Vec<Heard> {
        match &self.resume {
            Some(resume) if self.greeted && !self.ready => {
                self.ready = true;
                vec![Heard::Ready {
                    resume: resume.clone(),
                }]
            }
            _ => Vec::new(),
        }
    }
}

fn str_of<'a>(value: &'a Value, name: &str) -> &'a str {
    value[name].as_str().unwrap_or_default()
}

fn delta(event: &Value) -> Vec<Heard> {
    let text = str_of(event, "delta").to_string();
    match str_of(event, "type") {
        "text_delta" => vec![Heard::Text(text)],
        "thinking_delta" => vec![Heard::Thought(text)],
        _ => Vec::new(),
    }
}

fn failure(message: &Value) -> Option<Heard> {
    (str_of(message, "stopReason") == "error").then(|| {
        Heard::Notice(format!(
            "The model's answer failed: {}",
            str_of(message, "errorMessage")
        ))
    })
}

/// The text of a tool's result. A picture is named.
fn output(result: &Value) -> String {
    let parts = result["content"].as_array().into_iter().flatten();
    let parts: Vec<_> = parts
        .map(|part| match str_of(part, "type") {
            "text" => str_of(part, "text").to_string(),
            other => format!("[{other}]"),
        })
        .collect();
    parts.join("\n")
}

#[cfg(test)]
mod tests;
