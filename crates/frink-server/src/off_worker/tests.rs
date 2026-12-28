use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use frink_api::routes;
use serde_json::{json, Value};

/// How many compiles wait, and whether they may go on.
static GATE: (Mutex<(usize, bool)>, Condvar) = (Mutex::new((0, true)), Condvar::new());

const HELD: &str = "root ::= held-for-the-test\nheld-for-the-test ::= \"a\"*";

/// Called by the compile of a request's grammar.
pub(crate) fn hold(src: &str) {
    if src != HELD {
        return;
    }
    let (state, changed) = &GATE;
    let mut state = state.lock().unwrap();
    state.0 += 1;
    changed.notify_all();
    let _state = changed.wait_while(state, |state| !state.1).unwrap();
}

/// Opens the gate, also when the test fails.
struct Open;

impl Drop for Open {
    fn drop(&mut self) {
        GATE.0.lock().unwrap().1 = true;
        GATE.1.notify_all();
    }
}

fn http(at: SocketAddr, method: &str, path: &str, body: &str, wait: u64) -> Option<String> {
    let mut stream = TcpStream::connect(at).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(wait)))
        .unwrap();
    let length = body.len();
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n{body}"
    )
    .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).ok()?;
    Some(answer)
}

/// With as many requests in their compile as there are workers, and one more
/// waiting for a place, the server still answers `/health` and a request
/// without a grammar.
///
/// Sabotage: in `off_worker`, call `work` without `spawn_blocking`; or let a
/// request without a grammar take a place; red.
#[test]
fn a_compile_holds_up_nobody_else() {
    const WORKERS: usize = super::AT_ONCE;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(WORKERS)
        .enable_all()
        .build()
        .unwrap();
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let at = listener.local_addr().unwrap();
    runtime.spawn(async move {
        axum::serve(listener, crate::tests::test_app())
            .await
            .unwrap();
    });

    let chat =
        json!({"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": "x"}]});
    let completions = json!({"model": "m", "max_tokens": 1, "prompt": "x"});
    let completion = json!({"n_predict": 1, "prompt": "x"});
    let with_grammar = |body: &Value| {
        let mut body = body.clone();
        body["grammar"] = json!(HELD);
        body.to_string()
    };
    for (path, body) in [
        (routes::V1_CHAT_COMPLETIONS, &chat),
        (routes::V1_COMPLETIONS, &completions),
        (routes::COMPLETION, &completion),
    ] {
        *GATE.0.lock().unwrap() = (0, false);
        let held = with_grammar(body);
        std::thread::scope(|scope| {
            let open = Open;
            let requests: Vec<_> = (0..=WORKERS)
                .map(|_| scope.spawn(|| http(at, "POST", path, &held, 60)))
                .collect();
            let (state, changed) = &GATE;
            let (state, timeout) = changed
                .wait_timeout_while(state.lock().unwrap(), Duration::from_secs(30), |state| {
                    state.0 < WORKERS
                })
                .unwrap();
            assert!(!timeout.timed_out(), "{path}: {} compiles", state.0);
            drop(state);

            let health = http(at, "GET", routes::HEALTH, "", 10);
            assert!(
                health.is_some_and(|a| a.contains("200 OK")),
                "{path}: /health"
            );
            let free = http(at, "POST", path, &body.to_string(), 10);
            assert!(
                free.is_some_and(|a| a.contains("200 OK")),
                "{path}: no grammar"
            );
            assert_eq!(GATE.0.lock().unwrap().0, WORKERS, "{path}: one waits");

            drop(open);
            for request in requests {
                let answer = request.join().unwrap().expect("an answer once let go");
                assert!(answer.contains("200 OK"), "{path}: {answer}");
            }
        });
    }
    runtime.shutdown_background();
}

/// The proof guards this crate's functions. The library's own can still be
/// called from anywhere, so the files that do are listed: the two that ask
/// for the proof, and the server's flags, which are read before it listens.
///
/// Sabotage: call `json_schema_to_grammar_value` in a handler; red.
#[test]
fn only_guarded_code_compiles_a_grammar() {
    const CALLS: [&str; 5] = [
        "Grammar::from_str",
        "json_schema_to_grammar",
        "GrammarBuilder::new",
        "GrammarBuilder::counting_from",
        ".accept_str(",
    ];
    fn visit(dir: &std::path::Path, found: &mut std::collections::BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, found);
                continue;
            }
            let name = path.to_str().unwrap().replace('\\', "/");
            let name = name.split("/src/").last().unwrap().to_string();
            if !name.ends_with(".rs")
                || name.ends_with("tests.rs")
                || name.starts_with("tests/")
                || name.contains("/tests/")
                || name == "llama_grammars.rs"
            {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let served = text
                .find("#[cfg(test)]\nmod tests {")
                .or_else(|| text.find("#[cfg(test)]\npub(crate) mod tests {"))
                .map_or(text.as_str(), |tests| &text[..tests]);
            let calls = served.lines().any(|line| {
                let code = line.trim_start();
                !code.starts_with("//") && CALLS.iter().any(|call| code.contains(call))
            });
            if calls {
                found.insert(name);
            }
        }
    }
    let mut found = std::collections::BTreeSet::new();
    visit(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut found,
    );
    let found: Vec<&str> = found.iter().map(String::as_str).collect();
    assert_eq!(
        found,
        [
            "grammar_request.rs",
            "request_defaults.rs",
            "tool_grammar/auto.rs",
            "tool_grammar/mod.rs",
        ]
    );
}
