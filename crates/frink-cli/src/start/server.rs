//! The server a session talks to: the one on the port, or a new one.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use frink_models::hub::hf_ref::HfRef;
use frink_server::agents::KEY_ENV;
use frink_server::{first_key, Asked};
use serde_json::Value;

use super::cmdline::{CommandLine, NOT_FORWARDED_ENV};
use super::hold::{private_file, rayon_threads_are_ours, Note, Place, Share};
use super::{say, signals, state_dir};
use crate::http;

/// The name a new server answers to, whichever model it has.
const ALIAS: &str = "local";
/// The conversations a new server keeps ready to go on with. Each is a
/// full copy, so not one per session.
const KEPT_PREFIXES: &str = "2";

/// A server that answers, as it describes itself.
#[derive(Default)]
pub(super) struct Served {
    pub(super) base: String,
    pub(super) model: String,
    pub(super) path: Option<PathBuf>,
    pub(super) context: Option<usize>,
    pub(super) template: Option<String>,
    pub(super) images: bool,
    pub(super) embedding: bool,
    /// Only when it wants one.
    pub(super) key: Option<String>,
    pub(super) pid: u32,
    /// Whether this command started it.
    pub(super) ours: bool,
}

pub(super) enum Found {
    Nothing,
    Server(Box<Served>),
}

pub(super) struct Request<'a> {
    pub(super) port: u16,
    pub(super) line: &'a CommandLine,
    /// The file for a new server. `None` when one was there to join.
    pub(super) model: Option<PathBuf>,
    pub(super) keep: bool,
    pub(super) join_only: bool,
    /// A `FRINK_API_KEY` value.
    pub(super) key: Option<String>,
}

/// A server this session may use until this is dropped.
pub(super) struct Opened {
    pub(super) served: Served,
    /// The process that stays when the session ends, if this one started it.
    pub(super) kept: Option<u32>,
    _share: Option<Share>,
}

fn json(url: &str, key: Option<&str>) -> Result<(u16, Value)> {
    let answer = http::ask(url, key)?;
    Ok((
        answer.status,
        serde_json::from_slice(&answer.body).unwrap_or(Value::Null),
    ))
}

/// What is on the port. An error says what else than a usable frink
/// server is.
pub(super) fn find(port: u16, key: Option<&str>) -> Result<Found> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    if std::net::TcpStream::connect_timeout(&address, Duration::from_secs(2)).is_err() {
        return Ok(Found::Nothing);
    }
    let base = format!("http://{address}");
    let health = json(&format!("{base}/health"), None).map(|(_, body)| body);
    let health = health.unwrap_or(Value::Null);
    let pid = health["pid"].as_u64().and_then(|p| u32::try_from(p).ok());
    let (Some(pid), true) = (pid, health["capabilities"].is_array()) else {
        bail!(
            "port {port} is in use by a program that is not a frink server. Name another with \
             --port"
        );
    };
    if health["state"] == "unavailable" {
        bail!("the frink server on port {port} has no model loaded. Load one there, or name another --port");
    }
    // Without a key first, so that one meant for another server is not
    // handed to an agent that needs none.
    let models = format!("{base}/v1/models");
    let (mut status, mut list) = json(&models, None)?;
    let mut used = None;
    if status == 401 {
        let Some(key) = key else {
            bail!("the frink server on port {port} wants a key. Put it in {KEY_ENV}");
        };
        (status, list) = json(&models, Some(key))?;
        if status == 401 {
            bail!(
                "the frink server on port {port} does not take the key in {KEY_ENV} or --api-key"
            );
        }
        used = Some(key.to_string());
    }
    let model = &list["data"][0];
    let Some(name) = model["id"].as_str().filter(|_| status == 200) else {
        bail!("the frink server on port {port} does not say which model it has (status {status})");
    };
    let (_, props) = json(&format!("{base}/props"), used.as_deref())?;
    Ok(Found::Server(Box::new(Served {
        model: name.to_string(),
        path: props["model_path"].as_str().map(PathBuf::from),
        context: props["default_generation_settings"]["n_ctx"]
            .as_u64()
            .map(|n| n as usize),
        template: props["chat_template"].as_str().map(str::to_string),
        images: props["modalities"]["vision"] == true,
        embedding: model["frink_model_kind"] == "embedding",
        key: used,
        pid,
        base,
        ours: false,
    })))
}

/// Joins the server on the port, or starts one.
pub(super) fn open(request: Request) -> Result<Opened> {
    let place = Place::new(&state_dir(), request.port)?;
    let _lock = place.lock()?;
    let key = request.key.as_deref().and_then(first_key);
    if let Found::Server(served) = find(request.port, key.as_deref())? {
        if let Some(opened) = join(*served, &request, &place)? {
            return Ok(opened);
        }
        // Its last session ended just now, and it is on its way out.
        wait_until_free(request.port)?;
    }
    match &request.model {
        Some(model) if !request.join_only => start(model, &request, &place),
        _ => bail!(
            "the server on port {} stopped just now. Try again",
            request.port
        ),
    }
}

/// `None` when the server is stopping.
fn join(served: Served, request: &Request, place: &Place) -> Result<Option<Opened>> {
    let port = request.port;
    if let Some(asked) = other_model(&served, &request.line.typed) {
        bail!(
            "the frink server on port {port} has {}, not {asked}. Name another --port to start \
             one with it, or leave the model out to use this one",
            served.model
        );
    }
    let note = place.note().filter(|note| note.pid == served.pid);
    if let Some(option) = not_honoured(&served, note.as_ref(), &request.line.forward) {
        bail!(
            "a frink server is already on port {port}, and `{option}` is for a new one. Leave \
             the option out to join it, or name another --port"
        );
    }
    let shared = note.as_ref().is_some_and(|note| note.shared);
    if shared && request.keep {
        bail!(
            "the server on port {port} was started without --keep and stops with its last \
             session. Leave --keep out to join it, or name another --port"
        );
    }
    let share = if shared {
        let Some(share) = place.share() else {
            return Ok(None);
        };
        // The one before may have been the last, a moment ago. With a
        // share taken the server can no longer decide to stop; it may
        // have decided already.
        std::thread::sleep(Duration::from_millis(150));
        let key = served.key.as_deref();
        if !matches!(find(port, key), Ok(Found::Server(now)) if now.pid == served.pid) {
            return Ok(None);
        }
        Some(share)
    } else {
        None
    };
    say(&format!(
        "joined the server on port {port}, which has {}",
        described(&served)
    ));
    Ok(Some(Opened {
        served,
        kept: None,
        _share: share,
    }))
}

/// The alias says little, so the file is named as well.
fn described(served: &Served) -> String {
    let file = served.path.as_deref().and_then(Path::file_name);
    match file.and_then(|f| f.to_str()) {
        Some(file) => format!("{} ({file})", served.model),
        None => served.model.clone(),
    }
}

/// The model that was named, when the server has another.
fn other_model(served: &Served, asked: &Asked) -> Option<String> {
    let (words, path) = match (&asked.model, &asked.repo) {
        (Some(model), _) => (model.clone(), Some(PathBuf::from(model))),
        (None, Some((repo, file))) => {
            let mut hf = HfRef::parse(repo);
            hf.file = file.clone();
            // From the cache alone. What is not there, no server has.
            (repo.clone(), hf.resolve_in_dir(&hf.cache_path()).ok())
        }
        (None, None) => return None,
    };
    let real = |path: &Path| std::fs::canonicalize(path).ok();
    let asked = path.as_deref().and_then(real);
    let same = asked.is_some() && asked == served.path.as_deref().and_then(real);
    (!same).then_some(words)
}

/// An option for a new server that the running one was not started with.
fn not_honoured(served: &Served, note: Option<&Note>, options: &[String]) -> Option<String> {
    if options.is_empty() || note.is_some_and(|note| note.options == options) {
        return None;
    }
    let words: Vec<&str> = options.iter().map(String::as_str).collect();
    match words[..] {
        // About this machine and not about the server.
        ["--allow-multiple-instances"] => None,
        ["-a" | "--alias", name] if name == served.model => None,
        [first, ..] => Some(first.to_string()),
        [] => None,
    }
}

fn wait_until_free(port: u16) -> Result<()> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let since = Instant::now();
    while since.elapsed() < Duration::from_secs(30) {
        if std::net::TcpStream::connect(address).is_err() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    bail!("the server on port {port} is stopping, and has not after 30 seconds")
}

/// The architecture in a model's header.
fn arch_of(model: &Path) -> Option<String> {
    let file = frink_gguf::GgufFile::open(model).ok()?;
    file.metadata_str("general.architecture")
        .map(str::to_string)
}

fn command(model: &Path, request: &Request, place: &Place, shared: bool) -> Result<Command> {
    let line = request.line;
    let mut command = Command::new(std::env::current_exe()?);
    command
        .args(["serve", "--host", "127.0.0.1", "--port"])
        .arg(request.port.to_string())
        .arg("--model")
        .arg(model)
        .args(&line.forward);
    let unset = |name: &str| std::env::var_os(name).is_none();
    if line.asked.alias.is_none() && unset("FRINK_MODEL_NAME") {
        command.args(["--alias", ALIAS]);
    }
    if shared {
        command.arg("--exit-on-stdin-close");
    }
    for name in NOT_FORWARDED_ENV {
        command.env_remove(name);
    }
    // It is told by the option above, or not at all.
    command.env_remove("FRINK_EXIT_ON_STDIN_CLOSE");
    if rayon_threads_are_ours() {
        command.env_remove("RAYON_NUM_THREADS");
    }
    if let Some(key) = &request.key {
        command.env(KEY_ENV, key);
    }
    let env = |name: &str| std::env::var(name).ok();
    if unset("FRINK_PREFIX_CACHE_ENTRIES")
        && line.asked.can_keep_prefixes(arch_of(model).as_deref(), env)
    {
        command.env("FRINK_PREFIX_CACHE_ENTRIES", KEPT_PREFIXES);
    }
    // By default both are written in the current folder, which here is
    // the user's project.
    let state = place.log();
    let state = state.parent().expect("a file in a folder");
    for (name, file) in [
        ("FRINK_JOURNAL_PATH", "journal.log"),
        ("FRINK_CONVERSATIONS_DIR", "conversations"),
    ] {
        if unset(name) {
            command.env(name, state.join(file));
        }
    }
    Ok(command)
}

fn start(model: &Path, request: &Request, place: &Place) -> Result<Opened> {
    let shared = !request.keep;
    let log = private_file(&place.log())?;
    let mut command = command(model, request, place, shared)?;
    command.stdout(log.try_clone()?).stderr(log);
    let share = if shared {
        let (input, share) = place.new_pipe()?;
        command.stdin(input);
        Some(share)
    } else {
        command.stdin(Stdio::null());
        None
    };
    #[cfg(unix)]
    {
        // Out of the terminal's reach: its Ctrl-C is for the agent.
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().context("starting the server")?;
    // The command keeps the server's end of the pipe open until it goes.
    drop(command);
    let result = wait_until_ready(&mut child, model, request, place);
    let mut served = match result {
        Ok(served) => served,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    };
    served.ours = true;
    place.write_note(&Note {
        pid: child.id(),
        shared,
        options: request.line.forward.clone(),
    })?;
    say(&format!(
        "started a server on port {} with {}. Its log is {}",
        request.port,
        described(&served),
        place.log().display()
    ));
    Ok(Opened {
        kept: request.keep.then_some(served.pid),
        served,
        _share: share,
    })
}

fn wait_until_ready(
    child: &mut Child,
    model: &Path,
    request: &Request,
    place: &Place,
) -> Result<Served> {
    use std::io::IsTerminal;
    let terminal = std::io::stderr().is_terminal();
    let name = model.file_name().unwrap_or(model.as_os_str());
    let name = name.to_string_lossy();
    if !terminal {
        say(&format!("loading {name}"));
    }
    let key = request.key.as_deref().and_then(first_key);
    let since = Instant::now();
    let clear = || {
        if terminal {
            eprint!("\r\x1b[K");
        }
    };
    loop {
        if terminal {
            eprint!(
                "\r\x1b[Kfrink: loading {name}, {} s",
                since.elapsed().as_secs()
            );
        }
        if let Some(status) = child.try_wait()? {
            clear();
            bail!(
                "the server stopped before it was ready ({status}). The end of its log, {}:\n\n{}",
                place.log().display(),
                tail(&place.log(), 20)
            );
        }
        if signals::interrupted() {
            clear();
            bail!("interrupted");
        }
        // An error may be another program that took the port meanwhile, in
        // which case the server stops and says so.
        if let Ok(Found::Server(served)) = find(request.port, key.as_deref()) {
            if served.pid == child.id() {
                clear();
                return Ok(*served);
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The last lines of a file.
fn tail(path: &Path, lines: usize) -> String {
    let text = std::fs::read(path).unwrap_or_default();
    let text = String::from_utf8_lossy(&text);
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}
