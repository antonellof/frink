//! Sessions with a program that speaks Claude Code's print mode and asks
//! over HTTP, through a server that listens.

use super::*;
use crate::response_cache::ResponseCache;
use crate::tests::{test_app_with_state, test_model_full_byte_vocab, test_state};

async fn rig(name: &str, change: impl FnOnce(&mut Settings)) -> Rig {
    use std::os::unix::fs::PermissionsExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound = listener.local_addr().unwrap();
    let (sessions, root) = manager_at(bound, &format!("claude-{name}"), change);
    let program = root.join("bin/claude");
    std::fs::write(&program, include_str!("fake_claude.pl")).unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    let sessions = Arc::new(sessions);
    let cache = ResponseCache::new(10, Duration::from_secs(60));
    let mut state = test_state(test_model_full_byte_vocab(), cache);
    state.agents = Some(Arc::clone(&sessions));
    let mut app = test_app_with_state(Arc::new(state));
    if let Some(keys) = &sessions.keys {
        let keys = Arc::clone(keys);
        let guard = axum::middleware::from_fn_with_state(keys, crate::limits::require_api_key);
        app = app.route_layer(guard);
    }
    tokio::spawn(async move { axum::serve(listener, app).await });
    Rig {
        agent: "claude",
        sessions,
        root,
    }
}

#[tokio::test]
async fn a_message_is_answered_and_the_conversation_goes_on_after_a_stop() {
    let rig = rig("talk", |_| {}).await;
    let id = rig.start("/clear").await;
    let events = rig.turns(&id, 1).await;
    let text: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            AgentWhat::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text.concat(), "Hello", "once, not in pieces and whole");
    assert!(rig.left("said").unwrap().contains(r#""text":"\n/clear""#));
    let name = |args: &str, flag: &str| {
        let mut args = args.lines().skip_while(|a| *a != flag);
        args.nth(1).map(str::to_string)
    };
    let first = name(&rig.left("args").unwrap(), "--session-id").unwrap();

    let _page = rig.page(&id);
    rig.sessions
        .say(&id, served(), "RUN touch ran".into())
        .await
        .unwrap();
    rig.asked(&id, 1).await;
    rig.stop(&id).await;
    let (reason, _, _) = rig.ended(&id).await;
    assert_eq!(reason, "It was stopped.");
    let events = rig.events(&id);
    assert_eq!(answers(&events), [(false, AnsweredBy::Stopped)]);
    assert!(events.contains(&AgentWhat::TurnEnded { stopped: true }));
    assert_eq!(rig.left("signals").as_deref(), Some("INT\n"));
    assert!(rig.left("app/ran").is_none());

    rig.sessions
        .say(&id, served(), "Hello".into())
        .await
        .unwrap();
    let events = rig.turns(&id, 3).await;
    assert!(events.contains(&AgentWhat::Started { continued: true }));
    let args = rig.left("args").unwrap();
    assert_eq!(name(&args, "--resume"), Some(first));
    assert!(!args.contains("--session-id"));
}

/// Claude Code would run what the path is cut to.
#[tokio::test]
async fn a_cache_path_that_it_would_cut_is_refused() {
    let cut = rig("cut", |s| s.cache = s.cache.join("my -files")).await;
    let no = cut.try_start("Hello").await.unwrap_err();
    assert_eq!(no.kind, "agents_open");
    assert!(no.why.contains("FRINK_CACHE"), "{}", no.why);
    assert!(cut.left("args").is_none(), "it was started");
    let whole = rig("whole", |s| s.cache = s.cache.join("my files-x")).await;
    whole.start("Hello").await;
}

/// Every argument, and not one that lets a tool run unasked. A command has
/// less than the program: not even the word for the model.
#[tokio::test]
async fn the_program_and_its_commands_get_this_and_nothing_of_the_servers() {
    let keys = KeyRing::parse(Some("the-servers-own"), None).unwrap();
    let keys = Arc::new(keys.unwrap());
    let rig = rig("given", |s| s.keys = Some(Arc::clone(&keys))).await;
    std::fs::write(rig.root.join("app/CLAUDE.md"), "be kind").unwrap();
    // What the user's own shell files would add.
    let rc = "export CLOUD=a-cloud-key\nshopt -s expand_aliases\nalias echo='echo ALIAS'\n";
    for file in [".bashrc", ".bash_profile", ".profile"] {
        std::fs::write(rig.root.join("home").join(file), rc).unwrap();
    }
    let id = rig.start("RUN echo one; env").await;
    let _page = rig.page(&id);
    let ask = rig.asked(&id, 1).await.remove(0);
    let dir = rig.root.join(format!("cache/agents/{id}"));
    // As Claude Code makes them, to be read before the command.
    std::fs::create_dir_all(dir.join("claude/shell-snapshots")).unwrap();
    std::fs::write(dir.join("claude/shell-snapshots/s.sh"), "export B=1").unwrap();
    rig.answer(&id, &ask, true).await.unwrap();
    rig.turns(&id, 1).await;

    let args = rig.left("args").unwrap();
    let args: Vec<_> = args.lines().collect();
    let conversation = args.iter().position(|a| *a == "--session-id").unwrap() + 1;
    let dir = dir.display();
    let wanted = format!(
        "--bare --print --input-format stream-json --output-format stream-json --verbose \
         --include-partial-messages --setting-sources= --settings {dir}/claude-settings.json \
         --strict-mcp-config --mcp-config {dir}/claude-mcp.json --permission-prompt-tool \
         mcp__frink__approve --permission-mode manual --tools Bash,Edit,Read \
         --disable-slash-commands --no-chrome --model small --session-id {} \
         --append-system-prompt-file {dir}/instructions.md",
        args[conversation]
    );
    assert_eq!(args.join(" "), wanted);
    let file = |name: &str| rig.left(&format!("cache/agents/{id}/{name}")).unwrap();
    let settings: serde_json::Value = serde_json::from_str(&file("claude-settings.json")).unwrap();
    let wanted_settings = serde_json::json!({
        "disableAllHooks": true, "permissions": {"ask": ["*"]}});
    assert_eq!(settings, wanted_settings);
    assert!(file("instructions.md").contains("be kind"));

    let env = rig.left("env").unwrap();
    let value = |name: &str| {
        let line = env
            .lines()
            .find_map(|l| l.strip_prefix(name)?.strip_prefix('='));
        line.unwrap_or_default().to_string()
    };
    assert_eq!(value("CLAUDE_CONFIG_DIR"), format!("{dir}/claude"));
    assert_eq!(value("CLAUDE_CODE_TMPDIR"), format!("{dir}/tmp"));
    assert_eq!(value("CLAUDE_CODE_CERT_STORE"), "bundled");
    for on in [
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_TELEMETRY",
        "DISABLE_ERROR_REPORTING",
        "DISABLE_UPDATES",
        "CLAUDE_CODE_DISABLE_FEATURE_FLAGS",
        "CLAUDE_CODE_DISABLE_FILE_MENTIONS",
        "CLAUDE_CODE_DISABLE_ATTACHMENTS",
        "CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR",
        "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK",
    ] {
        assert_eq!(value(on), "1", "{on}");
    }
    let word = value("ANTHROPIC_API_KEY");
    assert!(keys.is_guest(&word) && keys.cap_of(&word).is_none());

    let ran = rig.left("out").unwrap();
    let (first, rest) = ran.split_once('\n').unwrap();
    assert_eq!(first, "one");
    let mut names: Vec<_> = rest
        .lines()
        .filter_map(|l| Some(l.split_once('=')?.0))
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["GIT_EDITOR", "HOME", "PATH", "PWD", "SHLVL", "_"]);

    let secret = rig.sessions.secret.reveal();
    let mut seen = env.clone() + &wanted;
    for name in [
        "session.json",
        "claude-mcp.json",
        "claude-run.sh",
        "events.jsonl",
    ] {
        seen += &file(name);
    }
    for hidden in [secret, "the-servers-own", "a-cloud-key"] {
        assert!(!seen.contains(hidden), "{hidden}");
    }
}

#[tokio::test]
async fn a_command_runs_after_a_yes_and_never_before_it() {
    let rig = rig("ask", |_| {}).await;
    let id = rig.start("RUN touch ran").await;
    let _page = rig.page(&id);
    let ask = rig.asked(&id, 1).await.remove(0);
    let events = rig.events(&id);
    let started = events
        .iter()
        .any(|e| matches!(e, AgentWhat::ToolStarted { call, tool, .. } if call == "tu_1" && tool == "bash"));
    assert!(started, "before the question: {events:?}");
    let AgentWhat::Asked { ask: card } = events.last().unwrap() else {
        panic!("{events:?}")
    };
    let command = "touch ran".to_string();
    assert_eq!(card.what, AskWhat::Command { command });
    assert_eq!((card.call.as_str(), card.tool.as_str()), ("tu_1", "bash"));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(rig.left("app/ran").is_none());
    rig.answer(&id, &ask, true).await.unwrap();
    assert_eq!(
        rig.answer(&id, &ask, true).await.unwrap_err().kind,
        "agents_ask_over"
    );
    rig.turns(&id, 1).await;
    assert!(rig.left("app/ran").is_some());

    rig.sessions
        .say(&id, served(), "RUN touch again".into())
        .await
        .unwrap();
    let ask = rig.asked(&id, 2).await.remove(1);
    rig.answer(&id, &ask, false).await.unwrap();
    rig.turns(&id, 2).await;
    assert!(rig.left("app/again").is_none());
}

#[tokio::test]
async fn reading_inside_is_not_asked_and_every_way_out_is() {
    let rig = rig("read", |s| s.bounds.page_within = Duration::ZERO).await;
    let app = rig.root.join("app");
    std::fs::write(rig.root.join("secret"), "PRIVATE").unwrap();
    std::os::unix::fs::symlink("../secret", app.join("link")).unwrap();
    let inside = app.join("a").display().to_string();
    let link = app.join("link").display().to_string();
    let id = rig.start(&format!("READ {inside}")).await;
    let events = rig.turns(&id, 1).await;
    assert_eq!(answers(&events), []);
    assert_eq!(rig.left("answers").unwrap(), "{\"behavior\":\"allow\"}\n");
    // Nobody is there, so each is a no.
    for (n, path) in [&link, "/etc/hosts"].iter().enumerate() {
        let read = format!("READ {path}");
        rig.sessions.say(&id, served(), read).await.unwrap();
        let events = rig.turns(&id, n + 2).await;
        assert_eq!(answers(&events), vec![(false, AnsweredBy::NoPage); n + 1]);
    }
    let card = rig.events(&id).into_iter().find_map(|e| match e {
        AgentWhat::Asked { ask } => Some(ask),
        _ => None,
    });
    let secret = rig.root.join("secret").display().to_string();
    assert_eq!(card.unwrap().what, AskWhat::Read { path: secret });
    assert!(!rig.left("answers").unwrap()[24..].contains("\"allow\""));
}

/// A command that is over in a moment, and leaves a job behind.
#[tokio::test]
async fn what_a_command_leaves_behind_ends_with_the_session() {
    let rig = rig("job", |s| s.bounds.end_within = Duration::from_millis(300)).await;
    let child = rig.root.join("child");
    let job = format!(
        "RUN (trap '' TERM; exec sleep 97) >/dev/null 2>&1 & echo $! > '{}'",
        child.display()
    );
    let id = rig.start(&job).await;
    let _page = rig.page(&id);
    let ask = rig.asked(&id, 1).await.remove(0);
    rig.answer(&id, &ask, true).await.unwrap();
    rig.turns(&id, 1).await;
    let child = rig.left("child").unwrap();
    assert!(alive(child.trim()));
    rig.stop(&id).await;
    rig.ended(&id).await;
    assert!(is_gone(child.trim()).await);
}

#[tokio::test]
async fn a_question_that_nobody_waits_for_is_over() {
    for (name, text) in [("alone", "GIVE UP"), ("cancelled", "GIVE UP POLITELY")] {
        let rig = rig(name, |_| {}).await;
        let id = rig.start(text).await;
        let _page = rig.page(&id);
        let ask = rig.asked(&id, 1).await.remove(0);
        let events = rig
            .until(&id, |events| {
                (!answers(events).is_empty()).then(|| events.to_vec())
            })
            .await;
        assert_eq!(answers(&events), [(false, AnsweredBy::Ended)], "{name}");
        let late = rig.answer(&id, &ask, true).await.unwrap_err();
        assert_eq!(late.kind, "agents_ask_over");
    }
}

#[tokio::test]
async fn another_version_or_looser_rules_end_it_before_a_tool_runs() {
    for (mode, why, said) in [
        ("other", "tried with 2.1.358 only", false),
        ("loose", "another permission mode", true),
    ] {
        let rig = rig(mode, |_| {}).await;
        rig.mode(mode);
        let id = rig.start("RUN touch ran").await;
        let (reason, _, _) = rig.ended(&id).await;
        assert!(reason.contains(why), "{reason}");
        // It is told nothing before its version is known.
        assert_eq!(rig.left("said").is_some(), said, "{mode}");
        assert!(rig.left("app/ran").is_none());
    }
}

/// The route a program asks on is no way in for anybody else.
#[tokio::test]
async fn the_route_for_questions_opens_to_the_program_alone() {
    let keys = Arc::new(KeyRing::parse(Some("k"), None).unwrap().unwrap());
    let rig = rig("route", |s| s.keys = Some(keys)).await;
    let id = rig.start("RUN touch ran").await;
    let _page = rig.page(&id);
    rig.asked(&id, 1).await;
    let config = rig.left(&format!("cache/agents/{id}/claude-mcp.json"));
    let config: serde_json::Value = serde_json::from_str(&config.unwrap()).unwrap();
    let ours = &config["mcpServers"]["frink"];
    let url = ours["url"].as_str().unwrap().to_string();
    let header = |name: &str| ours["headers"][name].as_str().unwrap().to_string();
    let (word, key) = (header("x-frink-ask"), header("Authorization"));
    let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    let post = |url: &str, changes: &[(&str, &str)]| {
        let mut headers = vec![
            ("x-frink-ask".to_string(), word.clone()),
            ("authorization".to_string(), key.clone()),
        ];
        for (name, value) in changes {
            headers.retain(|(known, _)| known != name);
            headers.push((name.to_string(), value.to_string()));
        }
        let url = url.to_string();
        // A blocking client, as the crate has.
        tokio::task::spawn_blocking(move || status(&url, &headers, ping))
    };
    assert_eq!(post(&url, &[]).await.unwrap(), 200);
    let other = url.replace(&id, &"0".repeat(32));
    assert_eq!(post(&other, &[]).await.unwrap(), 403);
    for (change, wanted) in [
        (("x-frink-ask", ""), 403),
        (("x-frink-ask", rig.sessions.secret.reveal()), 403),
        (("origin", "http://127.0.0.1:5173"), 403),
        (("origin", "null"), 403),
        (("host", "evil.example"), 403),
        (("authorization", "Bearer x"), 401),
    ] {
        assert_eq!(post(&url, &[change]).await.unwrap(), wanted, "{change:?}");
    }
    // Nor does its word open a page's routes.
    let page = url.replace("/ask", "/answer");
    assert_eq!(post(&page, &[]).await.unwrap(), 401);

    rig.stop(&id).await;
    rig.ended(&id).await;
    let late = post(&url, &[("authorization", "Bearer k")]).await;
    assert_eq!(late.unwrap(), 403, "its run is over");
}

/// The status of a plain HTTP/1.1 request.
fn status(url: &str, headers: &[(String, String)], body: &str) -> u16 {
    use std::io::{Read, Write};
    let (addr, path) = url
        .strip_prefix("http://")
        .unwrap()
        .split_once('/')
        .unwrap();
    let mut stream = std::net::TcpStream::connect(addr).unwrap();
    let mut request = format!("POST /{path} HTTP/1.1\r\nconnection: close\r\n");
    if !headers.iter().any(|(name, _)| name == "host") {
        request += &format!("host: {addr}\r\n");
    }
    for (name, value) in headers {
        request += &format!("{name}: {value}\r\n");
    }
    request += &format!("content-length: {}\r\n\r\n{body}", body.len());
    stream.write_all(request.as_bytes()).unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    answer.split(' ').nth(1).unwrap().parse().unwrap()
}
