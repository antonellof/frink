//! `frink start <agent>`: a coding agent on a local model, in one command.
//!
//! What each agent is told is `frink_server::agents`, a table and pure
//! functions. This module does what needs a terminal and processes: it
//! finds the server on the port or starts one ([`server`], [`hold`]),
//! says what the model lacks for this agent ([`checks`]), and runs the
//! agent ([`session`]).

use std::path::PathBuf;

use anyhow::{bail, Result};
use frink_models::hub::hf_ref;
use frink_server::agents::{self, Agent, Target};
use frink_server::{first_key, Asked};

mod checks;
mod choose;
mod cmdline;
mod hold;
mod server;
mod session;
mod signals;

use cmdline::CommandLine;
use server::Found;

const DEFAULT_PORT: u16 = 8383;

#[derive(clap::Args)]
pub struct StartArgs {
    /// The agent to open.
    #[arg(value_name = "AGENT", value_parser = clap::builder::PossibleValuesParser::new(
        agents::AGENTS.iter().map(|a| a.id)
    ))]
    agent: String,

    /// Leave the server running when the last agent ends.
    #[arg(long)]
    keep: bool,

    /// Use the server that is on the port, and never start one.
    #[arg(long, conflicts_with = "keep")]
    join: bool,

    #[command(flatten)]
    server: frink_server::ServerArgs,

    /// What follows `--` goes to the agent as it is.
    #[arg(last = true, value_name = "AGENT ARGUMENTS")]
    agent_args: Vec<String>,
}

/// A line about what is happening. Standard output is the agent's.
fn say(line: &str) {
    eprintln!("frink: {line}");
}

/// Runs the agent and gives its exit code.
pub fn run(args: StartArgs) -> Result<i32> {
    let agent = agents::agent(&args.agent).expect("clap takes only names of the table");
    let line = CommandLine::of_this_process()?;
    agent.check(&args.agent_args).map_err(anyhow::Error::msg)?;
    let Some(program) = session::find_program(agent.program) else {
        bail!(
            "{} is not installed: there is no `{}` in PATH. Its own install command is\n\n    {}\n",
            agent.name,
            agent.program,
            agent.install
        );
    };
    let port = port(&line)?;

    let mut key = line
        .asked
        .keys
        .clone()
        .or_else(|| std::env::var(agents::KEY_ENV).ok());
    let asking = |key: &Option<String>| key.as_deref().and_then(first_key);
    let running = match server::find(port, asking(&key).as_deref())? {
        Found::Nothing => None,
        found => Some(found),
    };
    // Settled before the terminal's signals are taken over and before
    // another `frink start` is kept waiting: it may download or ask.
    let model = match running {
        Some(_) => None,
        None if args.join => bail!(
            "no server on port {port}, and --join never starts one. Leave --join out to start \
             one, or name its --port"
        ),
        None => Some(model_to_load(&line.asked)?),
    };

    signals::take_over();
    let opened = server::open(server::Request {
        port,
        line: &line,
        model,
        keep: args.keep,
        join_only: args.join,
        key: key.take(),
    })?;
    let served = &opened.served;
    checks::report(agent, served)?;

    let target = Target {
        base: served.base.clone(),
        model: served.model.clone(),
        context: served.context,
        images: served.images,
        key: served.key.clone(),
    };
    let code = open_agent(agent, &program, &target, &args.agent_args)?;
    if let Some(pid) = opened.kept {
        say(&format!(
            "the server stays on port {port}. `kill {pid}` stops it"
        ));
    }
    Ok(code)
}

fn open_agent(
    agent: &Agent,
    program: &std::path::Path,
    target: &Target,
    user: &[String],
) -> Result<i32> {
    let dir = session::Folder::new(&state_dir())?;
    let major = agent
        .by_version
        .then(|| session::major_version(program))
        .flatten();
    let mut launch = agent
        .launch(target, dir.path(), major, user)
        .map_err(anyhow::Error::msg)?;
    let proxied = ["NO_PROXY", "no_proxy"].map(|name| {
        let current = std::env::var(name).ok();
        (name, agents::without_proxy(current.as_deref()))
    });
    launch.env.extend(proxied);
    session::run(program, &launch, &dir)
}

/// Where logs and the state of running servers are.
fn state_dir() -> PathBuf {
    let dir = hf_ref::cache_dir().join("start");
    // A relative cache would be another one to an agent that changes
    // folder.
    std::path::absolute(&dir).unwrap_or(dir)
}

fn port(line: &CommandLine) -> Result<u16> {
    if line.asked.https {
        bail!("frink start talks to its server without HTTPS, on this machine only. Leave --ssl-* out");
    }
    if let Some(host) = line.asked.host.filter(|h| !h.is_loopback() || h.is_ipv6()) {
        bail!(
            "--host {host}: frink start uses a server on this machine, at 127.0.0.1. To serve \
             other machines run `frink serve`, and then `frink start --join` here"
        );
    }
    let from_env = std::env::var("FRINK_ADDR")
        .ok()
        .and_then(|a| a.parse::<std::net::SocketAddr>().ok())
        .map(|a| a.port());
    match line.asked.port.or(from_env).unwrap_or(DEFAULT_PORT) {
        0 => bail!("--port 0: sessions find their server by its port, so name one"),
        port => Ok(port),
    }
}

/// The file a new server loads: the one asked for, else the only one
/// there is, else the user's choice.
fn model_to_load(asked: &Asked) -> Result<PathBuf> {
    if let Some((repo, file)) = &asked.repo {
        if let Some(token) = &asked.hf_token {
            // SAFETY: no other thread is running yet.
            unsafe { std::env::set_var("HF_TOKEN", token) };
        }
        return hf_ref::for_command(repo, file.as_deref(), asked.offline)
            .map_err(anyhow::Error::msg);
    }
    let named = asked
        .model
        .clone()
        .or_else(|| std::env::var("FRINK_MODEL_PATH").ok());
    if let Some(model) = named {
        let path = PathBuf::from(frink_models::hf_pull::resolve_model_path(&model)?);
        if !path.exists() {
            bail!("{model}: no such file");
        }
        return Ok(path);
    }
    let model = choose::choose(&frink_server::usable_models(&choose::folders()))?;
    say(&format!("model {}", model.path.display()));
    Ok(model.path)
}
