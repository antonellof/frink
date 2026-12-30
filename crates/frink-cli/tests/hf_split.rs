//! `-hf`, `frink download` and `frink serve -hf` on a model that a repo
//! keeps in a folder and in parts (#1098), against a stand-in for the Hub.

#![cfg(feature = "serve")]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../frink-models/tests/fixtures/llama_suppress_tiny.gguf"
);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("frink-cli-hf-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// The repo `org/tiny`, by path.
type Files = Vec<(String, Vec<u8>)>;

struct Hub {
    url: String,
    /// `path@byte` of each file asked for.
    asked: Arc<Mutex<Vec<String>>>,
    /// This file stops half way, its connection open.
    stall: Arc<Mutex<Option<String>>>,
}

impl Hub {
    fn serve(files: Files) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let hub = Hub {
            url: format!("http://{}", listener.local_addr().unwrap()),
            asked: Arc::default(),
            stall: Arc::default(),
        };
        let (asked, stall) = (Arc::clone(&hub.asked), Arc::clone(&hub.stall));
        let files = Arc::new(files);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (files, asked, stall) = (files.clone(), asked.clone(), stall.clone());
                std::thread::spawn(move || answer(stream.unwrap(), &files, &asked, &stall));
            }
        });
        hub
    }

    fn asked(&self) -> Vec<String> {
        std::mem::take(&mut self.asked.lock().unwrap())
    }
}

fn answer(
    mut stream: TcpStream,
    files: &Files,
    asked: &Mutex<Vec<String>>,
    stall: &Mutex<Option<String>>,
) {
    let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
    let Some(Ok(request)) = lines.next() else {
        return;
    };
    let mut from = 0;
    for line in lines.map_while(Result::ok).take_while(|l| !l.is_empty()) {
        if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
            from = range.trim_end_matches('-').parse().unwrap();
        }
    }
    let path = request.split(' ').nth(1).unwrap();
    let mut send = |status: &str, more: &str, length: usize, body: &[u8]| {
        let head = format!(
            "HTTP/1.1 {status}\r\ncontent-length: {length}\r\nconnection: close\r\n{more}\r\n"
        );
        // The client may be killed half way.
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(body);
        let _ = stream.flush();
    };
    if path == "/api/models/org/tiny" {
        let names: Vec<_> = files
            .iter()
            .map(|(name, _)| serde_json::json!({"rfilename": name}))
            .collect();
        let list = serde_json::json!({"siblings": names}).to_string();
        return send("200 OK", "", list.len(), list.as_bytes());
    }
    let name = path.strip_prefix("/org/tiny/resolve/main/");
    let Some((name, bytes)) = files.iter().find(|(n, _)| Some(&**n) == name) else {
        return send("404 Not Found", "", 0, b"");
    };
    asked.lock().unwrap().push(format!("{name}@{from}"));
    let (status, range) = match from {
        0 => ("200 OK", String::new()),
        _ => (
            "206 Partial Content",
            format!(
                "content-range: bytes {from}-{}/{}\r\n",
                bytes.len() - 1,
                bytes.len()
            ),
        ),
    };
    let rest = &bytes[from..];
    if stall.lock().unwrap().as_ref() == Some(name) {
        send(status, &range, rest.len(), &rest[..rest.len() / 2]);
        std::thread::sleep(Duration::from_secs(600));
    } else {
        send(status, &range, rest.len(), rest);
    }
}

fn frink(cache: &Path, endpoint: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_frink"));
    for switch in frink_models::offload::SWITCHES {
        cmd.env_remove(switch);
    }
    cmd.env("FRINK_QUIET", "1")
        .env("FRINK_CACHE", cache)
        .env("HF_ENDPOINT", endpoint)
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("FRINK_API_KEY");
    cmd
}

/// Runs a few greedy tokens and returns the text.
fn run(cmd: &mut Command, model: &[&str]) -> Result<String, String> {
    let out = cmd
        .args(["--allow-multiple-instances", "-dev", "none", "--no-cnv"])
        .args(["-p", "ab", "--temp", "0", "-n", "8"])
        .args(model)
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    match out.status.success() {
        true => Ok(text(&out.stdout)),
        false => Err(text(&out.stderr)),
    }
}

/// The model split in at least three parts, in a folder, beside another of
/// no use: anything but the right files fails to load.
fn repo(dir: &Path) -> Files {
    let to = dir.join("m-Q4_K_M");
    let split = Command::new(env!("CARGO_BIN_EXE_frink"))
        .args(["gguf-split", "--split-max-tensors", "8", MODEL])
        .arg(&to)
        .output()
        .unwrap();
    assert!(split.status.success(), "{split:?}");
    let mut files: Files = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "gguf"))
        .map(|path| {
            let name = path.file_name().unwrap().to_str().unwrap();
            (format!("Q4_K_M/{name}"), std::fs::read(&path).unwrap())
        })
        .collect();
    assert!(files.len() >= 3, "{}", files.len());
    files.push(("A-Q8_0.gguf".into(), b"not a model".to_vec()));
    files.push(("mmproj-Q4_K_M.gguf".into(), b"not a model".to_vec()));
    files.sort();
    files
}

fn wait_for<T>(what: &str, mut look: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(found) = look() {
            return found;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "waited for {what}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Every file under `dir`, with its size.
fn tree(dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        match entry.path() {
            path if path.is_dir() => out.extend(tree(&path)),
            path => out.push((path, entry.metadata().unwrap().len())),
        }
    }
    out
}

struct Killed(Child);

impl Drop for Killed {
    fn drop(&mut self) {
        self.0.kill().ok();
        self.0.wait().ok();
    }
}

#[test]
fn a_split_model_in_a_folder_runs_resumes_and_is_found_offline() {
    let (made, cache) = (TempDir::new("made"), TempDir::new("cache"));
    let files = repo(&made.0);
    let parts: Vec<_> = files
        .iter()
        .filter(|f| f.0.contains('/'))
        .cloned()
        .collect();
    let hub = Hub::serve(files);
    let want = run(&mut frink(&cache.0, ""), &["-m", MODEL]).unwrap();
    assert!(!want.trim().is_empty());
    let spec = ["-hf", "org/tiny:q4_k_m"];

    // Killed within the second part.
    let (name, bytes) = &parts[1];
    *hub.stall.lock().unwrap() = Some(name.clone());
    let half = bytes.len() as u64 / 2;
    let child = frink(&cache.0, &hub.url)
        .args(["--allow-multiple-instances", "-dev", "none", "-p", "ab"])
        .args(spec)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let child = Killed(child);
    wait_for("half of the second part", || {
        tree(&cache.0).into_iter().find(|(path, size)| {
            path.to_string_lossy().ends_with("00002-of-00003.gguf.part") && *size == half
        })
    });
    drop(child);
    *hub.stall.lock().unwrap() = None;

    // What is there does not pass for a model.
    let offline = |cmd: &mut Command| run(cmd.arg("--offline"), &spec);
    let error = offline(&mut frink(&cache.0, &hub.url)).unwrap_err();
    assert!(error.contains("not in the cache"), "{error}");

    // It goes on within the part, after asking each for its size.
    hub.asked();
    let got = run(&mut frink(&cache.0, &hub.url), &spec).unwrap();
    assert_eq!(got, want);
    let asked = hub.asked();
    let sizes: Vec<_> = parts.iter().map(|(name, _)| format!("{name}@0")).collect();
    assert_eq!(asked[..parts.len()], sizes);
    assert_eq!(asked[parts.len()], format!("{name}@{half}"));
    assert_eq!(asked[parts.len() + 1..], sizes[2..]);

    // From the cache: when asked to, when the Hub is away, and with it.
    let away = "http://127.0.0.1:9";
    assert_eq!(offline(&mut frink(&cache.0, away)).unwrap(), want);
    assert_eq!(run(&mut frink(&cache.0, away), &spec).unwrap(), want);
    let last = ["-hf", "org/tiny", "-hff", &parts[2].0];
    assert_eq!(run(&mut frink(&cache.0, &hub.url), &last).unwrap(), want);
    assert_eq!(hub.asked(), [""; 0]);
}

#[test]
fn a_server_starts_on_a_split_model() {
    let (made, cache) = (TempDir::new("srv-made"), TempDir::new("srv-cache"));
    let hub = Hub::serve(repo(&made.0));
    let child = frink(&cache.0, &hub.url)
        .args(["serve", "-hf", "org/tiny:Q4_K_M", "--port", "0"])
        .args(["--allow-multiple-instances", "-ngl", "0"])
        .env("FRINK_CONVERSATIONS_DIR", cache.0.join("chats"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut child = Killed(child);
    let out = child.0.stdout.take().unwrap();
    let ready = BufReader::new(out)
        .lines()
        .map_while(Result::ok)
        .find(|line| line.contains("frink.server.ready"))
        .expect("the server starts");
    let ready: serde_json::Value = serde_json::from_str(&ready).unwrap();
    assert!(ready.to_string().contains("127.0.0.1"), "{ready}");
    assert_eq!(hub.asked().len(), 2 * 3);
}

#[test]
fn download_brings_all_parts_and_names_the_candidates() {
    let (made, dir) = (TempDir::new("dl-made"), TempDir::new("dl"));
    let files = repo(&made.0);
    let hub = Hub::serve(files.clone());
    let to = dir.0.join("models");
    let download = |args: &[&str]| {
        let out = frink(&dir.0, &hub.url)
            .arg("download")
            .args(args)
            .arg("--local-dir")
            .arg(&to)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        (out.status.success(), text.into_owned())
    };
    let (ok, text) = download(&["org/tiny"]);
    assert!(!ok);
    let both = "name one: A-Q8_0.gguf, Q4_K_M/m-Q4_K_M-00001-of-00003.gguf";
    assert!(text.contains(both), "{text}");
    assert!(!to.exists());

    for args in [&["org/tiny", "*K_M*"][..], &["org/tiny:Q4_K_M"]] {
        let (ok, text) = download(args);
        assert!(ok && text.contains("00001-of-00003.gguf"), "{text}");
    }
    let mut saved: Vec<Vec<u8>> = Vec::new();
    for (path, _) in tree(&to) {
        let mut bytes = Vec::new();
        std::fs::File::open(&path)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        if path.extension().is_some_and(|e| e == "gguf") {
            saved.push(bytes);
        }
    }
    let mut want: Vec<_> = files
        .into_iter()
        .filter(|(name, _)| name.contains('/'))
        .map(|(_, bytes)| bytes)
        .collect();
    saved.sort();
    want.sort();
    assert!(saved == want, "{} files", saved.len());
}
