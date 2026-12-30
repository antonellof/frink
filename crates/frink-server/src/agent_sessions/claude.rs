//! Claude Code, in its print mode: JSON lines on stdin and stdout.
//!
//! Its documentation, <https://code.claude.com/docs/en/>: `headless`,
//! `cli-reference`, `env-vars`, `permissions` and `errors`. It asks before a
//! tool runs by calling a tool of an MCP server (`--permission-prompt-tool`),
//! which is this server's own ([`super::mcp`]). One rule in its settings has
//! it ask before every tool, reads included, and the server decides
//! ([`super::ask`]).
//!
//! `--bare` leaves out what runs or is read without a tool call: hooks,
//! skills, plug-ins, MCP servers, memory and `CLAUDE.md`, the user's and the
//! project's. No settings file is read but ours, and that of the machine's
//! administrator, which nothing turns off. What it keeps is in the session's
//! own folder. The project's text for agents is read by the server
//! ([`super::instructions`]).
//!
//! That it asks rests on what it does with all this. So only versions that
//! were tried are accepted, it reports what is in force before each turn,
//! and a tool that ran without a yes ends the session, once it says that it
//! ran.

mod call;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use self::call::Looked;
use super::allowed::Allowed;
use super::instructions;
use super::mcp::{Said, SERVER, TOOL, WORD_HEADER};
use super::protocol::{check_version, Heard, Opened, Opening, Protocol, Question, Wire, STARTED};
use crate::agents::{claude as shared, Launch, SessionFile};

const NAME: &str = "Claude Code";
/// It keeps 13,000 tokens of the context free, and the length of an answer
/// besides, a quarter here. With less than this it makes a summary of the
/// conversation before every answer.
pub(super) const NEEDS: usize = 24_000;
/// The versions these flags were tried with, by hand: a tool that is refused
/// does not run, and the folder's and the user's own files stay unread.
const TRIED: &[&str] = &["2.1.358"];
/// In the order of the alphabet. `--bare` has no others.
const TOOLS: &[&str] = &["Bash", "Edit", "Read"];

const SETTINGS: &str = "claude-settings.json";
const SERVERS: &str = "claude-mcp.json";
/// The project's own text for agents.
const SAID: &str = "instructions.md";
const RUNNER: &str = "claude-run.sh";
/// Its own folder, in the session's.
const KEPT: &str = "claude";

const FIXED: &[(&str, &str)] = &[
    ("DISABLE_UPDATES", "1"),
    // It would load the system's certificates, and needs none: it talks to
    // this server only.
    ("CLAUDE_CODE_CERT_STORE", "bundled"),
    ("CLAUDE_CODE_DISABLE_FEATURE_FLAGS", "1"),
    // An `@name` in a message would be read without a question.
    ("CLAUDE_CODE_DISABLE_FILE_MENTIONS", "1"),
    ("CLAUDE_CODE_DISABLE_ATTACHMENTS", "1"),
    // The user's shell files would run before the question is answered.
    ("CLAUDE_CODE_DISABLE_SHELL_HEAD_START", "1"),
    // A command runs in the project's folder, wherever the last one went.
    ("CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR", "1"),
    // It would ask for a second answer, whose tools could run twice.
    ("CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK", "1"),
];

pub(super) fn open(opening: &Opening) -> Result<Opened, String> {
    let path = |name: &str| {
        let path = opening.dir.join(name);
        let text = path.to_str().map(str::to_string);
        text.ok_or_else(|| "the cache folder's name is not UTF-8".to_string())
    };
    let kept = path(KEPT)?;
    let runner = runner_path(path(RUNNER)?)?;
    let old = opening.resume.map(conversation).transpose()?;
    let continued = old.as_ref().is_some_and(|id| has(Path::new(&kept), id));
    let id = match old {
        Some(id) => id,
        None => uuid(opening.nonce),
    };
    let mut args: Vec<String> = [
        "--bare",
        "--print",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--setting-sources=",
        "--settings",
        &path(SETTINGS)?,
        "--strict-mcp-config",
        "--mcp-config",
        &path(SERVERS)?,
        "--permission-prompt-tool",
        &format!("mcp__{SERVER}__{TOOL}"),
        "--permission-mode",
        "manual",
        "--tools",
        &TOOLS.join(","),
        "--disable-slash-commands",
        "--no-chrome",
        "--model",
        shared::model_name(&opening.target.model),
        if continued {
            "--resume"
        } else {
            "--session-id"
        },
        &id,
    ]
    .map(str::to_string)
    .to_vec();

    let project = instructions::of(opening.folder);
    let settings = json!({"permissions": {"ask": ["*"]}, "disableAllHooks": true});
    let mut headers = json!({WORD_HEADER: opening.ask_word});
    if let Some(key) = &opening.target.key {
        headers["Authorization"] = json!(format!("Bearer {key}"));
    }
    let server = json!({
        "type": "http",
        "url": opening.ask_url,
        "headers": headers,
        // Longer than a question may stay open here.
        "timeout": 3_600_000,
    });
    let mut files = vec![
        SessionFile {
            name: SETTINGS,
            contents: settings.to_string(),
        },
        SessionFile {
            name: SERVERS,
            contents: json!({"mcpServers": {SERVER: server}}).to_string(),
        },
    ];
    if let Some(contents) = project.text {
        args.extend(["--append-system-prompt-file".into(), path(SAID)?]);
        files.push(SessionFile {
            name: SAID,
            contents,
        });
    }
    let mut env = shared::environment(opening.target);
    env.extend([
        // The only kind of key it takes in this mode.
        ("ANTHROPIC_API_KEY", opening.target.key_or_none().into()),
        ("CLAUDE_CONFIG_DIR", kept.clone()),
        ("CLAUDE_CODE_TMPDIR", path("tmp")?),
        ("CLAUDE_CODE_SHELL_PREFIX", runner),
    ]);
    env.extend(FIXED.iter().map(|(name, value)| (*name, value.to_string())));
    let runner = SessionFile {
        name: RUNNER,
        contents: include_str!("claude/run.sh")
            .replace("__STARTED__", &quoted(&path(STARTED)?))
            .replace("__COPIES__", &quoted(&format!("{kept}/shell-snapshots")))
            .replace("__ENV__", &variables(opening)?),
    };
    Ok(Opened {
        launch: Launch {
            program: "claude",
            args,
            env,
            env_remove: Vec::new(),
            files,
        },
        continued,
        notices: project.notices,
        protocol: Box::new(Claude::new(opening.folder.to_path_buf(), id)),
        calls: true,
        runner: Some(runner),
    })
}

/// Claude Code takes what follows a space and a hyphen for the arguments of
/// the program that it runs commands with, and has no way to quote them.
fn runner_path(path: String) -> Result<String, String> {
    if !path.contains(" -") {
        return Ok(path);
    }
    Err(format!(
        "{NAME} cannot run commands from {path:?}: it cuts a path at a space that a hyphen \
         follows. Start the server with FRINK_CACHE set to a folder whose path has none."
    ))
}

/// A conversation's name, which goes into an argument and a file's name.
fn conversation(id: &str) -> Result<String, String> {
    let plain = |c: char| c.is_ascii_hexdigit() || c == '-';
    if id.len() == 36 && id.chars().all(plain) && !id.starts_with('-') {
        return Ok(id.to_string());
    }
    Err(format!(
        "{id:?} is not the name of a conversation of {NAME}'s"
    ))
}

/// Whether that conversation was written down. It is with its first message.
fn has(kept: &Path, id: &str) -> bool {
    let projects = std::fs::read_dir(kept.join("projects"));
    let mut projects = projects.into_iter().flatten().flatten();
    projects.any(|project| project.path().join(format!("{id}.jsonl")).is_file())
}

/// A random UUID (version 4) of 32 random hex digits.
fn uuid(hex: &str) -> String {
    format!(
        "{}-{}-4{}-a{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[13..16],
        &hex[17..20],
        &hex[20..32]
    )
}

/// One word for a shell.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// The environment of a command, for `env -i`.
fn variables(opening: &Opening) -> Result<String, String> {
    let mut all = Vec::new();
    for (name, value) in opening.env {
        let (Some(name), Some(value)) = (name.to_str(), value.to_str()) else {
            return Err(format!("the variable {name:?} is not UTF-8"));
        };
        all.push(quoted(&format!("{name}={value}")));
    }
    // Nobody is there to use an editor.
    all.push("GIT_EDITOR=true".into());
    Ok(all.join(" "))
}

struct Claude {
    folder: PathBuf,
    /// The conversation's name.
    id: String,
    /// It has connected to our server, and is a version that was tried.
    greeted: bool,
    ready: bool,
    /// It has said what is in force in this turn.
    reported: bool,
    /// The calls of this turn, each with its tool and whether it was asked
    /// about.
    calls: Vec<(String, String, bool)>,
    /// Questions that came before the line that has their call.
    early: Vec<(String, Value)>,
    /// The questions that have no answer yet.
    asked: HashMap<String, Looked>,
    allowed: Allowed,
    /// The text, or thought, that comes whole next has come in pieces.
    in_pieces: bool,
    stopping: bool,
}

impl Protocol for Claude {
    fn open(&mut self) -> Vec<Wire> {
        Vec::new()
    }

    fn say(&mut self, text: &str) -> Vec<Wire> {
        // It would take `/name` for a command of its own.
        let line = if text.starts_with('/') { "\n" } else { "" };
        let content = json!([{"type": "text", "text": format!("{line}{text}")}]);
        let said = json!({"type": "user", "message": {"role": "user", "content": content}});
        vec![Wire::Line(said.to_string())]
    }

    fn answer(&mut self, key: &str, yes: bool) -> Vec<Wire> {
        let asked = self.asked.remove(key);
        let verdict = match &asked {
            Some(looked) if yes => call::is_as_shown(looked),
            _ => Err("This was not allowed. Do not try it again in another way.".into()),
        };
        self.allowed.answer(key, verdict.is_ok());
        let instead = asked.and_then(|looked| looked.instead);
        let text = match (verdict, instead) {
            (Err(why), _) => return vec![refuse(key, &why)],
            (Ok(()), None) => json!({"behavior": "allow"}),
            (Ok(()), Some(input)) => json!({"behavior": "allow", "updatedInput": input}),
        };
        vec![Wire::Reply {
            key: key.into(),
            text: text.to_string(),
        }]
    }

    /// It ends the turn, says so, and ends. A message starts it again.
    fn stop(&mut self) -> Vec<Wire> {
        self.stopping = true;
        vec![Wire::Interrupt]
    }

    fn called(&mut self, key: &str, said: Said) -> Result<Vec<Heard>, String> {
        match said {
            Said::Hello { name, version } => {
                if name != "claude-code" {
                    return Err(format!("{name:?} and not {NAME} reported in"));
                }
                check_version(NAME, &version, TRIED)?;
                self.greeted = true;
                Ok(Vec::new())
            }
            Said::Listed if !self.greeted => Err(format!("{NAME} did not say its version")),
            Said::Listed if self.ready => Ok(Vec::new()),
            Said::Listed => {
                self.ready = true;
                Ok(vec![Heard::Ready {
                    resume: self.id.clone(),
                }])
            }
            Said::Ask { input, .. } => {
                if !self.ready {
                    return Err(format!("{NAME} asked a question before it had reported in"));
                }
                self.early.push((key.into(), input));
                Ok(self.ask())
            }
            Said::Cancelled { .. } => Ok(Vec::new()),
        }
    }

    fn hear(&mut self, text: &str) -> Result<Vec<Heard>, String> {
        let said: Value = serde_json::from_str(text)
            .map_err(|_| format!("{NAME} wrote a line that is not JSON"))?;
        let kind = str_of(&said, "type");
        if kind == "system" {
            return self.system(&said);
        }
        if !self.reported && ["stream_event", "assistant", "user", "result"].contains(&kind) {
            let why = failure(&said).unwrap_or_default();
            return Err(format!(
                "{NAME} sent {kind:?} before it had reported in. {why}"
            ));
        }
        match kind {
            "stream_event" => Ok(self.piece(&said["event"])),
            "assistant" => Ok(self.whole(&said)),
            "user" => self.results(&said),
            "result" => Ok(self.turn_ended(&said)),
            _ => Ok(Vec::new()),
        }
    }
}

impl Claude {
    fn new(folder: PathBuf, id: String) -> Self {
        Claude {
            folder,
            id,
            greeted: false,
            ready: false,
            reported: false,
            calls: Vec::new(),
            early: Vec::new(),
            asked: HashMap::new(),
            allowed: Allowed::default(),
            in_pieces: false,
            stopping: false,
        }
    }

    fn system(&mut self, said: &Value) -> Result<Vec<Heard>, String> {
        Ok(match str_of(said, "subtype") {
            "init" => {
                self.check(said)?;
                self.reported = true;
                Vec::new()
            }
            "status" if said["status"] == "compacting" => vec![Heard::Notice(format!(
                "The conversation is getting long. {NAME} is making a summary of its start."
            ))],
            "api_retry" => vec![Heard::Notice(format!(
                "{NAME} tries again after an error of the model's: {}",
                str_of(said, "error")
            ))],
            _ => Vec::new(),
        })
    }

    /// What it says is in force has to be what it was started with.
    fn check(&self, said: &Value) -> Result<(), String> {
        if !self.ready {
            return Err(format!("{NAME} did not connect to this server first"));
        }
        check_version(NAME, str_of(said, "claude_code_version"), TRIED)?;
        let mut tools = said["tools"].clone();
        if let Some(tools) = tools.as_array_mut() {
            tools.sort_by_key(|tool| tool.as_str().map(str::to_string));
        }
        let servers = said["mcp_servers"].as_array().map(Vec::as_slice);
        let only_ours = matches!(servers, Some([one])
            if one["name"] == SERVER && one["status"] == "connected");
        // Some are part of the program itself.
        let plugins = said["plugins"].as_array().into_iter().flatten();
        let built_in = plugins
            .map(|plugin| str_of(plugin, "source"))
            .all(|source| source.ends_with("@builtin"));
        let none = |name: &str| said[name].as_array().is_none_or(Vec::is_empty);
        for (right, what) in [
            (said["session_id"] == self.id, "another conversation"),
            (
                said["cwd"].as_str().map(Path::new) == Some(&self.folder),
                "another folder",
            ),
            (
                none("additional_directories"),
                "folders beside the project's",
            ),
            (tools == json!(TOOLS), "other tools"),
            (
                said["permissionMode"] == "default",
                "another permission mode",
            ),
            (only_ours, "other MCP servers"),
            (built_in, "plug-ins"),
            (
                none("skills") && none("slash_commands"),
                "skills or commands",
            ),
            (said["apiKeySource"] == "ANTHROPIC_API_KEY", "another login"),
        ] {
            if !right {
                return Err(format!(
                    "{NAME} reports {what}, which it was not started with"
                ));
            }
        }
        Ok(())
    }

    fn piece(&mut self, event: &Value) -> Vec<Heard> {
        let delta = &event["delta"];
        let heard = match str_of(delta, "type") {
            "text_delta" => Heard::Text(str_of(delta, "text").into()),
            "thinking_delta" => Heard::Thought(str_of(delta, "thinking").into()),
            _ => return Vec::new(),
        };
        self.in_pieces = true;
        vec![heard]
    }

    /// A part of an answer, once it is complete.
    fn whole(&mut self, said: &Value) -> Vec<Heard> {
        // Its own words for an error, which the end of the turn has too.
        if !said["error"].is_null() {
            return Vec::new();
        }
        let mut heard = Vec::new();
        for part in parts(said) {
            match str_of(part, "type") {
                kind @ ("text" | "thinking") => {
                    let text = str_of(part, kind).to_string();
                    let known = std::mem::take(&mut self.in_pieces);
                    match kind {
                        _ if known || text.is_empty() => {}
                        "text" => heard.push(Heard::Text(text)),
                        _ => heard.push(Heard::Thought(text)),
                    }
                }
                "tool_use" => {
                    let (call, name) = (str_of(part, "id"), str_of(part, "name"));
                    let (tool, input) = call::shared(name, &part["input"]);
                    heard.push(Heard::ToolStarted {
                        call: call.into(),
                        tool,
                        input,
                    });
                    self.calls.push((call.into(), name.into(), false));
                    heard.extend(self.ask());
                }
                _ => {}
            }
        }
        heard
    }

    /// Asks what has come of [`Self::early`] and whose call is known. The
    /// two arrive by different ways.
    fn ask(&mut self) -> Vec<Heard> {
        let mut heard = Vec::new();
        for (key, asked) in std::mem::take(&mut self.early) {
            let (call, tool) = (str_of(&asked, "tool_use_id"), str_of(&asked, "tool_name"));
            let known = self
                .calls
                .iter_mut()
                .find(|(id, name, asked)| id == call && name == tool && !asked);
            let Some((_, _, was_asked)) = known else {
                self.early.push((key, asked));
                continue;
            };
            *was_asked = true;
            let input = &asked["input"];
            match call::look(&self.folder, tool, input) {
                Err(why) => heard.push(Heard::Send(refuse(&key, &why))),
                Ok(looked) => {
                    let shown = looked.instead.as_ref().unwrap_or(input);
                    let (tool, shown) = call::shared(tool, shown);
                    self.allowed.asks(&key, call);
                    heard.push(Heard::Asks(Question {
                        key: key.clone(),
                        call: call.into(),
                        tool,
                        input: shown,
                        real: looked.real.clone(),
                        notes: looked.notes.clone(),
                    }));
                    self.asked.insert(key, looked);
                }
            }
        }
        heard
    }

    fn results(&mut self, said: &Value) -> Result<Vec<Heard>, String> {
        let mut heard = Vec::new();
        for part in parts(said) {
            if str_of(part, "type") != "tool_result" {
                continue;
            }
            let call = str_of(part, "tool_use_id");
            let failed = part["is_error"] == true;
            // A command that fails has run as well.
            let metas = said["tool_result_meta"].as_array().into_iter().flatten();
            let went_on = metas
                .filter(|meta| meta["id"] == call)
                .any(|meta| meta["permission_decision"]["decision"] == "accept");
            if !failed || went_on {
                let known = self.calls.iter().find(|(id, ..)| id == call);
                let tool = known.map_or("", |(_, tool, _)| tool);
                self.allowed.ran(NAME, call, tool)?;
            }
            heard.push(Heard::ToolEnded {
                call: call.into(),
                output: output(&part["content"]),
                failed,
            });
        }
        Ok(heard)
    }

    fn turn_ended(&mut self, said: &Value) -> Vec<Heard> {
        let stopped = str_of(said, "terminal_reason").starts_with("aborted");
        let mut heard = Vec::new();
        if let Some(why) = failure(said).filter(|_| !stopped) {
            heard.push(Heard::Notice(format!("The model's answer failed: {why}")));
        }
        for (key, _) in self.early.drain(..) {
            heard.push(Heard::Send(refuse(&key, "The turn is over.")));
        }
        self.calls.clear();
        self.allowed.turn_is_over();
        self.reported = false;
        self.in_pieces = false;
        heard.push(Heard::TurnEnded { stopped });
        if self.stopping {
            heard.push(Heard::Over);
        }
        heard
    }
}

fn refuse(key: &str, why: &str) -> Wire {
    Wire::Reply {
        key: key.into(),
        text: json!({"behavior": "deny", "message": why}).to_string(),
    }
}

fn str_of<'a>(value: &'a Value, name: &str) -> &'a str {
    value[name].as_str().unwrap_or_default()
}

fn parts(said: &Value) -> impl Iterator<Item = &Value> {
    said["message"]["content"].as_array().into_iter().flatten()
}

/// Why a turn failed, when it did.
fn failure(result: &Value) -> Option<String> {
    if result["is_error"] != true {
        return None;
    }
    let errors = result["errors"].as_array().into_iter().flatten();
    let errors: Vec<_> = errors.filter_map(Value::as_str).collect();
    let text = str_of(result, "result").to_string();
    Some(if text.is_empty() {
        errors.join(" ")
    } else {
        text
    })
}

/// The text of a tool's result. A picture is named.
fn output(content: &Value) -> String {
    if let Some(text) = content.as_str() {
        return text.to_string();
    }
    super::protocol::text_of(content)
}

#[cfg(test)]
mod tests;
