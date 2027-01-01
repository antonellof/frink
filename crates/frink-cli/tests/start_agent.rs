//! `frink start` with a script in the place of the agent, and a fixture
//! model: which server a session gets, when that server stops, and what
//! the agent is given.

#![cfg(all(unix, feature = "serve"))]

use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::{Duration, Instant};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_suppress_tiny.gguf"
);
const OTHER_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_biases_tiny.gguf"
);
const CLOUD_KEY: &str = "cloud-key-of-the-user";

/// Writes what it was given, asks the server who it is, and stays until
/// the file `go` holds its exit code. Ctrl-C is only noted.
const AGENT: &str = r#"#!/bin/sh
out="$OUT/$NAME"
trap 'echo caught > "$out.int"' INT
printf '%s\n' "$@" > "$out.args"
env > "$out.env"
[ "$1" = --settings ] && cp "$2" "$out.settings"
curl -s "$ANTHROPIC_BASE_URL/health" > "$out.health"
echo ready > "$out.ready"
while [ ! -s "$out.go" ]; do [ -d "$OUT" ] || exit 0; sleep 0.05; done
exit "$(cat "$out.go")"
"#;

/// A user with a home, a project and an agent installed.
struct World {
    dir: PathBuf,
    port: u16,
}

struct Session {
    child: Child,
    out: PathBuf,
}

fn wait_for<T>(what: &str, mut ready: impl FnMut() -> Option<T>) -> T {
    let since = Instant::now();
    loop {
        if let Some(found) = ready() {
            return found;
        }
        assert!(since.elapsed() < Duration::from_secs(60), "no {what}");
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn runs(pid: i32) -> bool {
    // SAFETY: signal 0 is sent to nobody; it only asks.
    unsafe { libc::kill(pid, 0) == 0 }
}

fn signal(pid: i32, signal: i32) {
    // SAFETY: `kill` takes two integers.
    assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
}

/// Not one the system would give to another connection meanwhile.
fn free_port() -> u16 {
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let first = 20_000 + (std::process::id() % 200) as u16 * 50;
    loop {
        let port = first + NEXT.fetch_add(1, Ordering::Relaxed);
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

impl World {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("frink-start-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for part in ["bin", "home/.claude", "project", "out"] {
            std::fs::create_dir_all(dir.join(part)).unwrap();
        }
        std::fs::write(dir.join("home/.claude/settings.json"), "{\"own\":1}").unwrap();
        let agent = dir.join("bin/claude");
        std::fs::write(&agent, AGENT).unwrap();
        std::fs::set_permissions(&agent, PermissionsExt::from_mode(0o755)).unwrap();
        World {
            dir,
            port: free_port(),
        }
    }

    fn command(&self, name: &str, words: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_frink"));
        for (set, _) in std::env::vars() {
            if set.starts_with("FRINK_") || set.starts_with("LLAMA_") || set.contains("ANTHROPIC") {
                command.env_remove(set);
            }
        }
        for switch in frink_models::offload::SWITCHES {
            command.env_remove(switch);
        }
        // The caller's own: `frink` gives the agent none of its making.
        command.env_remove("RAYON_NUM_THREADS");
        command
            .args(["start", "claude", "--port", &self.port.to_string()])
            .args(words)
            .current_dir(self.dir.join("project"))
            .env(
                "PATH",
                format!("{}:/usr/bin:/bin", self.dir.join("bin").display()),
            )
            .env("HOME", self.dir.join("home"))
            .env("FRINK_CACHE", self.dir.join("cache"))
            .env("FRINK_INSTANCE_DIR", self.dir.join("instances"))
            .env("OUT", self.dir.join("out"))
            .env("NAME", name)
            .env("OPENAI_API_KEY", CLOUD_KEY)
            .env("ANTHROPIC_API_KEY", CLOUD_KEY)
            .stdin(Stdio::null())
            // As a terminal does: the command and its agent are a group.
            .process_group(0);
        // A test run in the background may have these ignored.
        // SAFETY: `signal` may be called between fork and exec.
        unsafe {
            command.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGHUP, libc::SIG_DFL);
                Ok(())
            })
        };
        command
    }

    fn spawn(&self, name: &str, mut command: Command) -> Session {
        let out = self.dir.join("out").join(name);
        let log = std::fs::File::create(out.with_extension("err")).unwrap();
        let child = command.stderr(log).spawn().unwrap();
        let mut session = Session { child, out };
        wait_for("agent", || {
            if let Some(status) = session.child.try_wait().unwrap() {
                panic!("ended early, {status}: {}", session.err());
            }
            session.file("ready").exists().then_some(())
        });
        session
    }

    fn start(&self, name: &str, words: &[&str]) -> Session {
        self.spawn(name, self.command(name, words))
    }

    /// A session with the fixture model and room for the agent.
    fn start_model(&self, name: &str, more: &[&str]) -> Session {
        self.start(name, &[&new_server(MODEL), more].concat())
    }

    /// What a command that must not get as far as the agent says.
    fn refused(&self, words: &[&str]) -> String {
        // Should one run after all, it ends at once.
        std::fs::write(self.dir.join("out/refused.go"), "0").unwrap();
        let out = self.command("refused", words).output().unwrap();
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(!out.status.success(), "{said}");
        assert!(!self.dir.join("out/refused.args").exists(), "{said}");
        said
    }
}

/// Without `-c` the fixture has no room for an agent's instructions.
fn new_server(model: &str) -> [&str; 6] {
    ["-m", model, "-c", "65536", "-ngl", "0"]
}

impl Drop for World {
    fn drop(&mut self) {
        // A failed test may leave a server.
        if let Some(pid) = self.server_pid() {
            if runs(pid) {
                signal(pid, libc::SIGKILL);
            }
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl World {
    /// From the note that the command keeps.
    fn server_pid(&self) -> Option<i32> {
        let note = self
            .dir
            .join(format!("cache/start/{}/server.json", self.port));
        let note: serde_json::Value = serde_json::from_str(&read(&note)).ok()?;
        note["pid"].as_i64().map(|pid| pid as i32)
    }
}

impl Session {
    fn file(&self, kind: &str) -> PathBuf {
        self.out.with_extension(kind)
    }

    fn err(&self) -> String {
        read(&self.file("err"))
    }

    /// The server the agent reached.
    fn server(&self) -> i32 {
        let health: serde_json::Value = serde_json::from_str(&read(&self.file("health"))).unwrap();
        health["pid"].as_i64().unwrap() as i32
    }

    fn pid(&self) -> i32 {
        self.child.id() as i32
    }

    /// Lets the agent end with `code`, and gives the command's own.
    fn end(mut self, code: i32) -> Option<i32> {
        std::fs::write(self.file("go"), code.to_string()).unwrap();
        ended(&mut self.child).code()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        // The script goes when it is let go.
        let _ = std::fs::write(self.file("go"), "0");
    }
}

fn ended(child: &mut Child) -> std::process::ExitStatus {
    wait_for("end of the session", || child.try_wait().unwrap())
}

fn stops(pid: i32) {
    wait_for("end of the server", || (!runs(pid)).then_some(()));
}

/// Every file under `dir`, with what is in it.
fn contents(dir: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(contents(&path));
        } else {
            out.push((path.clone(), read(&path)));
        }
    }
    out
}

#[test]
fn a_session_has_its_own_server_and_the_agents_exit_code() {
    let world = World::new("alone");
    let session = world.start_model("a", &["--", "-p", "hello there"]);
    let server = session.server();
    assert!(
        session.err().contains("started a server"),
        "{}",
        session.err()
    );

    let args = read(&session.file("args"));
    let args: Vec<&str> = args.lines().collect();
    assert_eq!(args[0], "--settings");
    assert_eq!(args[2..], ["-p", "hello there"]);
    let settings: serde_json::Value =
        serde_json::from_str(&read(&session.file("settings"))).unwrap();
    assert_eq!(settings["env"]["ANTHROPIC_MODEL"], "local");

    // The whole environment, the caller's secrets with it: a failure names
    // the variable and never prints this.
    let env = read(&session.file("env"));
    let base = format!("ANTHROPIC_BASE_URL=http://127.0.0.1:{}", world.port);
    for line in [
        &base,
        "ANTHROPIC_MODEL=local",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536",
    ] {
        assert!(
            env.lines().any(|l| l == line),
            "the agent's environment has no {line}"
        );
    }
    let cloud: Vec<&str> = env
        .lines()
        .filter(|l| l.contains(CLOUD_KEY))
        .filter_map(|l| l.split('=').next())
        .collect();
    assert!(
        cloud.is_empty(),
        "the agent was given the cloud key: {cloud:?}"
    );
    assert!(
        !env.contains("RAYON_NUM_THREADS="),
        "the agent was given RAYON_NUM_THREADS"
    );
    assert!(
        env.contains("NO_PROXY=127.0.0.1,localhost"),
        "the agent's NO_PROXY leaves out this machine"
    );

    let config = PathBuf::from(args[1]);
    assert_eq!(
        config.metadata().unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(session.end(7), Some(7));
    stops(server);
    assert!(!config.exists(), "the session's files go with it");
    assert_eq!(contents(&world.dir.join("project")), []);
    let own = (
        world.dir.join("home/.claude/settings.json"),
        "{\"own\":1}".into(),
    );
    assert_eq!(contents(&world.dir.join("home")), [own]);
}

#[test]
fn sessions_share_a_server_until_the_last_one_ends() {
    let world = World::new("shared");
    let first = world.start_model("a", &[]);
    let server = first.server();
    // The same command in a second terminal, and one that names nothing.
    let second = world.start_model("b", &[]);
    let third = world.start("c", &["--join"]);
    assert_eq!([second.server(), third.server()], [server, server]);
    assert!(second.err().contains("joined"), "{}", second.err());
    assert_eq!(first.end(0), Some(0));
    assert_eq!(second.end(0), Some(0));
    std::thread::sleep(Duration::from_millis(500));
    assert!(runs(server), "a session still has it");
    let refused = world.refused(&["--keep"]);
    assert!(refused.contains("without --keep"), "{refused}");
    assert!(runs(server), "one that was refused took no share with it");
    assert_eq!(third.end(0), Some(0));
    stops(server);
}

#[test]
fn a_killed_session_gives_its_share_back() {
    let world = World::new("killed");
    let mut session = world.start_model("a", &[]);
    let server = session.server();
    session.child.kill().unwrap();
    session.child.wait().unwrap();
    stops(server);
    // What is left of it is in nobody's way.
    drop(session);
    let next = world.start_model("b", &[]);
    assert_ne!(next.server(), server);
    assert_eq!(next.end(0), Some(0));
}

#[test]
fn keep_leaves_the_server_and_no_session_stops_it() {
    let world = World::new("keep");
    let session = world.start_model("a", &["--keep"]);
    let server = session.server();
    let said = session.file("err");
    assert_eq!(session.end(0), Some(0));
    let said = read(&said);
    assert!(said.contains(&format!("kill {server}")), "{said}");
    let joined = world.start("b", &[]);
    assert_eq!(joined.server(), server);
    assert_eq!(joined.end(0), Some(0));
    std::thread::sleep(Duration::from_millis(500));
    assert!(runs(server));
    signal(server, libc::SIGTERM);
    stops(server);
}

#[test]
fn ctrl_c_is_the_agents() {
    let world = World::new("ctrl-c");
    let session = world.start_model("a", &[]);
    let server = session.server();
    signal(-session.pid(), libc::SIGINT);
    wait_for("Ctrl-C at the agent", || {
        session.file("int").exists().then_some(())
    });
    std::thread::sleep(Duration::from_millis(300));
    assert!(runs(session.pid()) && runs(server));
    assert_eq!(session.end(3), Some(3));
    stops(server);
}

/// A signal for the command alone is passed on. A terminal that closes
/// tells both. The end is told as a shell tells it.
#[test]
fn a_request_to_end_and_a_closed_terminal_end_the_session() {
    let world = World::new("term");
    for (name, signal_no, group) in [("a", libc::SIGTERM, false), ("b", libc::SIGHUP, true)] {
        let mut session = world.start_model(name, &[]);
        let server = session.server();
        let to = if group { -session.pid() } else { session.pid() };
        signal(to, signal_no);
        let status = ended(&mut session.child);
        let told = (status.code(), status.signal());
        assert_eq!(told, (Some(128 + signal_no), None), "{name}");
        stops(server);
    }
}

#[test]
fn a_named_model_or_option_is_not_dropped_to_join_a_server() {
    let world = World::new("other");
    let session = world.start_model("a", &[]);
    let said = world.refused(&["-m", OTHER_MODEL]);
    assert!(said.contains("not") && said.contains("--port"), "{said}");
    let said = world.refused(&["-c", "2048"]);
    assert!(said.contains("`-c`") && said.contains("--port"), "{said}");
    let same = world.start("b", &["-m", MODEL]);
    assert_eq!(same.server(), session.server());
}

#[test]
fn a_port_with_another_program_on_it_is_an_error() {
    let world = World::new("taken");
    let other = std::net::TcpListener::bind(("127.0.0.1", world.port)).unwrap();
    let web = std::thread::spawn(move || {
        use std::io::{Read, Write};
        // Another inference server, with the same path and like fields.
        let answer = b"HTTP/1.1 200 OK\r\nContent-Length: 23\r\n\r\n{\"status\":\"ok\",\"pid\":1}";
        for stream in other.incoming().take(2) {
            let mut stream = stream.unwrap();
            // The first only looks whether anybody is there.
            if stream.read(&mut [0; 1024]).is_ok_and(|n| n > 0) {
                let _ = stream.write_all(answer);
            }
        }
    });
    let said = world.refused(&new_server(MODEL));
    assert!(said.contains("not a frink server"), "{said}");
    web.join().unwrap();
}

#[test]
fn a_key_is_used_and_never_shown() {
    const KEY: &str = "key-of-the-server";
    let world = World::new("key");
    let mut command = world.command("a", &new_server(MODEL));
    command.env("FRINK_API_KEY", KEY);
    let session = world.spawn("a", command);
    assert!(read(&session.file("env")).contains(&format!("ANTHROPIC_AUTH_TOKEN={KEY}")));
    let processes = Command::new("ps")
        .args(["-axww", "-o", "args="])
        .output()
        .unwrap();
    // Those of this test, by the port or the folder in them.
    let mine = [
        format!("--port {}", world.port),
        world.dir.display().to_string(),
    ];
    let processes: Vec<String> = String::from_utf8_lossy(&processes.stdout)
        .lines()
        .filter(|line| mine.iter().any(|part| line.contains(part)))
        .map(str::to_string)
        .collect();
    assert_eq!(processes.len(), 3, "command, server, agent: {processes:?}");
    let processes = processes.join("\n");
    let log = world
        .dir
        .join(format!("cache/start/{}/server.log", world.port));
    for text in [processes, session.err(), read(&log)] {
        assert!(!text.contains(KEY), "{text}");
    }
    let said = world.refused(&["--join"]);
    assert!(
        said.contains("wants a key") && said.contains("FRINK_API_KEY"),
        "{said}"
    );
    let said = world.refused(&["--join", "--api-key", "wrong-one"]);
    assert!(
        said.contains("does not take") && !said.contains("wrong-one"),
        "{said}"
    );
}

#[test]
fn a_server_that_cannot_start_shows_the_end_of_its_log() {
    let world = World::new("broken");
    let broken = world.dir.join("broken.gguf");
    std::fs::write(&broken, "not a model").unwrap();
    let said = world.refused(&["-m", broken.to_str().unwrap()]);
    assert!(said.contains("stopped before it was ready"), "{said}");
    assert!(
        said.contains("server.log") && said.contains("magic"),
        "{said}"
    );
}

#[test]
fn what_is_missing_is_said_and_nothing_is_started() {
    let world = World::new("missing");
    let said = world.refused(&["--join"]);
    assert!(said.contains("no server on port"), "{said}");
    let said = world.refused(&[]);
    assert!(said.contains("no model was named"), "{said}");
    let said = world.refused(&["-m", "nowhere.gguf"]);
    assert!(said.contains("no such file"), "{said}");
    let said = world.refused(&["-m", MODEL, "-c", "64"]);
    assert!(
        said.contains("64 tokens") && said.contains("larger -c"),
        "{said}"
    );
    std::fs::remove_file(world.dir.join("bin/claude")).unwrap();
    let said = world.refused(&new_server(MODEL));
    assert!(said.contains("https://claude.ai/install.sh"), "{said}");
}

#[test]
fn a_model_nobody_named_is_the_only_one_or_is_asked_for() {
    let world = World::new("choice");
    let models = world.dir.join("project/models");
    std::fs::create_dir(&models).unwrap();
    std::fs::copy(MODEL, models.join("one.gguf")).unwrap();
    let session = world.start("a", &["-c", "65536", "-ngl", "0"]);
    assert!(session.err().contains("one.gguf"), "{}", session.err());
    let server = session.server();
    session.end(0);
    stops(server);
    std::fs::copy(OTHER_MODEL, models.join("two.gguf")).unwrap();
    let said = world.refused(&[]);
    assert!(
        said.contains("one.gguf") && said.contains("two.gguf"),
        "{said}"
    );
}
