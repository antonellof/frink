//! Coding agents, and how each is pointed at a server for one session.
//!
//! [`AGENTS`] is the one table: a program is added by adding an entry and
//! the function that prepares it. Nothing here starts a process, reads
//! the environment or writes a file. [`Agent::launch`] turns the server's
//! address, model and context into a program, its arguments, its
//! environment and the temporary files it reads, and the caller does the
//! rest (`frink start` in frink-cli).
//!
//! Two rules hold for every entry:
//!
//! * The user's own settings files are not touched. An agent is told
//!   through its environment, its own flags, or a temporary file that a
//!   flag of its own names.
//! * The server's key is only ever in the environment or in a file that
//!   the caller writes for its user alone. Arguments can be read by every
//!   user of the machine with `ps`.

use std::path::Path;

pub(crate) mod claude;
mod codex;
mod opencode;
pub(crate) mod pi;

/// The variable the server's key travels in, to the agents that can be
/// told the name of one.
pub const KEY_ENV: &str = "FRINK_API_KEY";

/// What stands for the key in a program that insists on one, when the
/// server wants none.
const NO_KEY: &str = "none";

/// The server a session talks to.
#[derive(Clone, PartialEq, Eq)]
pub struct Target {
    /// `http://127.0.0.1:8383`, without a path.
    pub base: String,
    /// The name the server answers to.
    pub model: String,
    /// The longest prompt and answer together, when the server says.
    pub context: Option<usize>,
    /// Whether the model reads images.
    pub images: bool,
    /// The server's key, when it wants one.
    pub key: Option<String>,
}

/// The key stays out of logs and panics.
impl std::fmt::Debug for Target {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Target")
            .field("base", &self.base)
            .field("model", &self.model)
            .field("context", &self.context)
            .field("images", &self.images)
            .field("key", &self.key.as_ref().map(|_| "…"))
            .finish()
    }
}

impl Target {
    /// The longest answer an agent is told to ask for: a quarter of the
    /// context, so that the conversation keeps the rest.
    fn output(&self) -> Option<usize> {
        self.context.map(|n| (n / 4).clamp(1024, 16_384))
    }

    /// The OpenAI-compatible address.
    fn v1(&self) -> String {
        format!("{}/v1", self.base)
    }

    pub(crate) fn key_or_none(&self) -> &str {
        self.key.as_deref().unwrap_or(NO_KEY)
    }
}

/// A file an agent reads for this session. It may hold the key, so it is
/// for its user's eyes only and goes when the session ends.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionFile {
    pub name: &'static str,
    pub contents: String,
}

/// A program to run and all it is given.
#[derive(Clone, PartialEq, Eq)]
pub struct Launch {
    pub program: &'static str,
    pub args: Vec<String>,
    /// Set for the agent, over what it would inherit.
    pub env: Vec<(&'static str, String)>,
    /// Taken out of what it would inherit.
    pub env_remove: Vec<&'static str>,
    /// To write in the folder given to [`Agent::launch`] before it runs.
    pub files: Vec<SessionFile>,
}

/// One coding agent.
pub struct Agent {
    /// The word on the command line.
    pub id: &'static str,
    pub name: &'static str,
    pub program: &'static str,
    /// The install command its own documentation gives.
    pub install: &'static str,
    /// Tokens its own instructions and tools take before the first
    /// message, rounded down, so that a smaller context cannot work.
    pub instructions: usize,
    /// Whether how it is told depends on its major version.
    pub by_version: bool,
    /// Arguments of its own that ours would be lost under.
    pub reserved: &'static [&'static str],
    prepare: fn(&Target, &Session) -> Launch,
}

/// What is known of this run besides the server.
struct Session<'a> {
    /// Where [`Launch::files`] will be.
    dir: &'a Path,
    /// The agent's major version, for [`Agent::by_version`].
    major: Option<u32>,
}

pub const AGENTS: &[Agent] = &[
    Agent {
        id: "claude",
        name: "Claude Code",
        program: "claude",
        install: "curl -fsSL https://claude.ai/install.sh | bash",
        instructions: 16_000,
        by_version: false,
        reserved: &["--settings"],
        prepare: claude::prepare,
    },
    Agent {
        id: "pi",
        name: "pi",
        program: "pi",
        install: "curl -fsSL https://pi.dev/install.sh | sh",
        instructions: 1_000,
        by_version: false,
        reserved: &[],
        prepare: pi::prepare,
    },
    Agent {
        id: "opencode",
        name: "opencode",
        program: "opencode",
        install: "curl -fsSL https://opencode.ai/v2/install | bash",
        instructions: 8_000,
        by_version: true,
        reserved: &[],
        prepare: opencode::prepare,
    },
    Agent {
        id: "codex",
        name: "Codex",
        program: "codex",
        install: "curl -fsSL https://chatgpt.com/codex/install.sh | sh",
        instructions: 6_000,
        by_version: false,
        reserved: &[],
        prepare: codex::prepare,
    },
];

/// The agent of that name.
pub fn agent(id: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|a| a.id == id)
}

/// Keys and addresses of model providers. A session that talks to a local
/// server needs none of them, and an agent that finds one may use it.
/// What an agent's commands may need for the project itself stays:
/// `GITHUB_TOKEN`, `HF_TOKEN` and the `AWS_*` family are not here.
pub const PROVIDER_ENV: &[&str] = &[
    "AI_GATEWAY_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_OAUTH_TOKEN",
    "ANT_LING_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "BASETEN_API_KEY",
    "CEREBRAS_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CODEX_API_KEY",
    "COPILOT_GITHUB_TOKEN",
    "DEEPSEEK_API_KEY",
    "FIREWORKS_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "GROQ_API_KEY",
    "KIMI_API_KEY",
    "META_API_KEY",
    "MINIMAX_API_KEY",
    "MISTRAL_API_KEY",
    "MOONSHOT_API_KEY",
    "NVIDIA_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENCODE_API_KEY",
    "OPENROUTER_API_KEY",
    "TOGETHER_API_KEY",
    "XAI_API_KEY",
    "ZAI_API_KEY",
];

impl Agent {
    /// Whether the user's arguments leave ours in force.
    pub fn check(&self, user: &[String]) -> Result<(), String> {
        let given = |flag: &str| {
            user.iter()
                .any(|a| a.split_once('=').map_or(a.as_str(), |(name, _)| name) == flag)
        };
        match self.reserved.iter().find(|flag| given(flag)) {
            Some(flag) => Err(format!(
                "`{flag}` is how {} is told to use the local server, so it cannot be given a \
                 second time. Put those settings in the project's settings file or your own",
                self.name
            )),
            None => Ok(()),
        }
    }

    /// The program, its arguments and its environment. `dir` is where the
    /// caller will write [`Launch::files`], `major` the agent's version
    /// when [`Agent::by_version`] asks for it, and `user` the arguments
    /// that go to the agent as they are.
    pub fn launch(
        &self,
        target: &Target,
        dir: &Path,
        major: Option<u32>,
        user: &[String],
    ) -> Result<Launch, String> {
        self.check(user)?;
        let mut launch = (self.prepare)(target, &Session { dir, major });
        launch.args.extend(user.iter().cloned());
        // A server that wants no key is not told of one for another.
        launch.env_remove.push(KEY_ENV);
        launch.env_remove.extend(PROVIDER_ENV);
        launch
            .env_remove
            .retain(|name| !launch.env.iter().any(|(set, _)| set == name));
        Ok(launch)
    }
}

/// `NO_PROXY` with this machine in it: a proxy for the internet would be
/// asked for the local server too, and be sent the whole conversation.
pub fn without_proxy(current: Option<&str>) -> String {
    let mut hosts: Vec<&str> = current
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .collect();
    for local in ["127.0.0.1", "localhost"] {
        if !hosts.contains(&local) {
            hosts.push(local);
        }
    }
    hosts.join(",")
}

#[cfg(test)]
mod tests;
