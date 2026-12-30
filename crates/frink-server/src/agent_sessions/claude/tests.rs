use super::super::protocol::Wire::Reply;
use super::*;

const ID: &str = "0a1b2c3d-0000-4000-a000-000000000001";

fn hello(version: &str) -> Said {
    Said::Hello {
        name: "claude-code".into(),
        version: version.into(),
    }
}

fn init() -> Value {
    json!({"type": "system", "subtype": "init", "cwd": "/app", "session_id": ID,
        "tools": ["Read", "Bash", "Edit"], "permissionMode": "default",
        "mcp_servers": [{"name": "frink", "status": "connected"}],
        "slash_commands": [], "skills": [], "additional_directories": [],
        "plugins": [{"source": "cc-plugin-privacy@builtin"}],
        "apiKeySource": "ANTHROPIC_API_KEY", "claude_code_version": TRIED[0]})
}

fn connected(folder: &Path) -> Claude {
    let mut claude = Claude::new(folder.into(), ID.into());
    assert_eq!(claude.called("a", hello(TRIED[0])), Ok(vec![]));
    let resume = ID.to_string();
    assert_eq!(
        claude.called("b", Said::Listed),
        Ok(vec![Heard::Ready { resume }])
    );
    assert_eq!(claude.called("b", Said::Listed), Ok(vec![]), "once");
    claude
}

fn at_work(folder: &Path) -> Claude {
    let mut claude = connected(folder);
    let mut init = init();
    init["cwd"] = json!(folder);
    assert_eq!(claude.hear(&init.to_string()), Ok(vec![]));
    claude
}

fn calls(id: &str, tool: &str, input: &Value) -> String {
    let part = json!({"type": "tool_use", "id": id, "name": tool, "input": input});
    json!({"type": "assistant", "message": {"content": [part]}}).to_string()
}

fn wants(id: &str, tool: &str, input: &Value) -> Said {
    Said::Ask {
        rpc: "1".into(),
        input: json!({"tool_name": tool, "input": input, "tool_use_id": id}),
    }
}

fn result(id: &str, failed: bool, decision: Value) -> String {
    let part =
        json!({"type": "tool_result", "tool_use_id": id, "content": "out", "is_error": failed});
    json!({"type": "user", "message": {"content": [part]},
        "tool_result_meta": [{"id": id, "permission_decision": {"decision": decision}}]})
    .to_string()
}

fn asked(heard: &[Heard]) -> Vec<&Question> {
    let asked = heard.iter().filter_map(|h| match h {
        Heard::Asks(question) => Some(question),
        _ => None,
    });
    asked.collect()
}

/// What was refused without a question.
fn refused(heard: &[Heard]) -> Option<&str> {
    heard.iter().find_map(|h| match h {
        Heard::Send(Reply { text, .. }) if text.contains("deny") => Some(text.as_str()),
        _ => None,
    })
}

#[test]
fn only_a_tried_version_that_knows_our_tool_is_ready() {
    let mut claude = Claude::new("/app".into(), ID.into());
    assert!(claude.called("a", Said::Listed).is_err(), "no version yet");
    let why = claude.called("a", hello("2.1.359")).unwrap_err();
    assert!(why.contains("2.1.359") && why.contains(TRIED[0]), "{why}");
    let (name, version) = ("other".into(), TRIED[0].into());
    assert!(claude.called("a", Said::Hello { name, version }).is_err());
    let early = claude.called("a", wants("c", "Bash", &json!({})));
    assert!(early.unwrap_err().contains("before it had reported"));
}

#[test]
fn a_report_that_is_not_as_it_should_be_ends_it() {
    assert!(Claude::new("/app".into(), ID.into())
        .hear(&init().to_string())
        .is_err());
    let app = Path::new("/app");
    assert_eq!(connected(app).hear(&init().to_string()), Ok(vec![]));
    for (name, value) in [
        ("cwd", json!("/")),
        ("session_id", json!("other")),
        ("tools", json!(["Bash", "Edit", "Read", "WebFetch"])),
        ("tools", json!(["Bash", "Edit"])),
        ("tools", Value::Null),
        ("permissionMode", json!("bypassPermissions")),
        ("permissionMode", json!("acceptEdits")),
        (
            "mcp_servers",
            json!([{"name": "frink", "status": "failed"}]),
        ),
        ("mcp_servers", json!([])),
        (
            "mcp_servers",
            json!([{"name": "frink", "status": "connected"}, {"name": "x", "status": "connected"}]),
        ),
        ("plugins", json!([{"source": "x@market"}])),
        ("plugins", json!([{}])),
        ("skills", json!(["x"])),
        ("slash_commands", json!(["x"])),
        ("additional_directories", json!(["/"])),
        ("apiKeySource", json!("none")),
        ("claude_code_version", json!("2.1.400")),
    ] {
        let mut init = init();
        init[name] = value.clone();
        let heard = connected(app).hear(&init.to_string());
        assert!(heard.is_err(), "{name}: {value}");
    }
}

#[test]
fn nothing_may_happen_before_the_report_of_each_turn() {
    let ls = json!({"command": "ls"});
    let app = Path::new("/app");
    let mut claude = connected(app);
    assert!(claude.hear(&calls("c", "Bash", &ls)).is_err());
    let mut claude = at_work(app);
    let end = json!({"type": "result", "terminal_reason": "completed"}).to_string();
    assert_eq!(
        claude.hear(&end),
        Ok(vec![Heard::TurnEnded { stopped: false }])
    );
    assert!(claude.hear(&calls("c", "Bash", &ls)).is_err());
}

#[test]
fn a_tool_that_ran_without_a_yes_ends_it() {
    let ls = json!({"command": "ls"});
    let start = || {
        let mut claude = at_work(Path::new("/app"));
        claude.hear(&calls("c", "Bash", &ls)).unwrap();
        claude
    };
    for (failed, decision) in [
        (false, json!("accept")),
        (false, Value::Null),
        (true, json!("accept")),
    ] {
        let why = start().hear(&result("c", failed, decision)).unwrap_err();
        assert!(why.contains("\"Bash\" without waiting"), "{why}");
    }
    // One that it would not take has not run.
    assert!(start().hear(&result("c", true, Value::Null)).is_ok());

    let mut claude = start();
    assert_eq!(
        asked(&claude.called("k", wants("c", "Bash", &ls)).unwrap()).len(),
        1
    );
    let mut refused = start();
    refused.called("k", wants("c", "Bash", &ls)).unwrap();
    refused.answer("k", false);
    assert!(refused.hear(&result("c", false, Value::Null)).is_err());
    // A yes is good for one run.
    claude.answer("k", true);
    assert!(claude.hear(&result("c", true, json!("accept"))).is_ok());
    assert!(claude.hear(&result("c", false, json!("accept"))).is_err());
}

#[test]
fn calls_of_one_id_each_have_their_own_question_and_answer() {
    let mut claude = at_work(Path::new("/app"));
    let (one, two) = (json!({"command": "one"}), json!({"command": "two"}));
    claude.hear(&calls("c", "Bash", &one)).unwrap();
    assert_eq!(
        asked(&claude.called("k1", wants("c", "Bash", &one)).unwrap()).len(),
        1
    );
    // The second question comes before its call: it waits for it.
    assert_eq!(claude.called("k2", wants("c", "Bash", &two)), Ok(vec![]));
    let heard = claude.hear(&calls("c", "Bash", &two)).unwrap();
    assert!(matches!(heard[0], Heard::ToolStarted { .. }));
    assert_eq!(asked(&heard)[0].input, two);
    claude.answer("k1", true);
    claude.answer("k2", false);
    assert!(claude.hear(&result("c", false, json!("accept"))).is_ok());
    assert!(claude.hear(&result("c", false, json!("accept"))).is_err());
    // Of another tool's name than the call's there is no question.
    let mut claude = at_work(Path::new("/app"));
    claude.hear(&calls("c", "Read", &one)).unwrap();
    assert_eq!(claude.called("k", wants("c", "Bash", &one)), Ok(vec![]));
}

#[test]
fn an_answer_to_no_open_question_is_a_no() {
    let mut claude = at_work(Path::new("/app"));
    let ls = json!({"command": "ls"});
    claude.hear(&calls("c", "Bash", &ls)).unwrap();
    claude.called("k", wants("c", "Bash", &ls)).unwrap();
    let text = |mut wires: Vec<Wire>| match wires.pop() {
        Some(Reply { text, .. }) => serde_json::from_str::<Value>(&text).unwrap(),
        other => panic!("{other:?}"),
    };
    assert_eq!(text(claude.answer("other", true))["behavior"], "deny");
    assert_eq!(text(claude.answer("k", true)), json!({"behavior": "allow"}));
    assert_eq!(text(claude.answer("k", true))["behavior"], "deny");
}

/// The files that a call names, as the server sees them.
#[test]
fn a_question_is_about_the_file_that_is_really_meant() {
    let root = crate::agent_sessions::tests::scratch("claude-files");
    let app = root.join("app");
    std::fs::create_dir(&app).unwrap();
    std::fs::write(app.join("a"), "say “hi”\r\nend\r\n").unwrap();
    std::fs::write(root.join("b"), "say “hi”\n").unwrap();
    for (link, to) in [("in", "a"), ("out", "../b"), ("gone", "nowhere")] {
        std::os::unix::fs::symlink(to, app.join(link)).unwrap();
    }
    let at = |name: &str| app.join(name).to_str().unwrap().to_string();
    let ask = |tool: &str, input: &Value| {
        let mut claude = at_work(&app);
        claude.hear(&calls("c", tool, input)).unwrap();
        let heard = claude.called("k", wants("c", tool, input)).unwrap();
        (claude, heard)
    };
    let read = |path: &str| ask("Read", &json!({"file_path": path})).1;
    let heard = read(&at("a"));
    let question = asked(&heard)[0];
    assert_eq!(question.tool, "read");
    assert_eq!(question.input, json!({"path": at("a")}));
    assert_eq!(question.real, Some(app.join("a")));
    // The model is told of a link inside, and of one that leads out not.
    assert!(refused(&read(&at("in"))).unwrap().contains(&at("a")));
    assert!(refused(&read(&at("new")))
        .unwrap()
        .contains("There is no file"));
    for bad in [at("gone"), "a".into(), String::new()] {
        assert!(refused(&read(&bad)).is_some(), "{bad}");
    }
    let (mut claude, heard) = ask("Read", &json!({"file_path": at("out"), "limit": 1}));
    let real = root.join("b");
    assert_eq!(asked(&heard)[0].real, Some(real.clone()));
    assert_eq!(asked(&heard)[0].input["path"], json!(real));
    let Reply { text, .. } = &claude.answer("k", true)[0] else {
        panic!()
    };
    let instead = json!({"file_path": real, "limit": 1});
    assert_eq!(
        *text,
        json!({"behavior": "allow", "updatedInput": instead}).to_string()
    );

    let edit = |path: &str, old: &str, new: &str| {
        let input = json!({"file_path": path, "old_string": old, "new_string": new,
            "replace_all": false});
        ask("Edit", &input)
    };
    let (_, heard) = edit(&at("a"), "say “hi”\nend", "x");
    let edits = json!([{"oldText": "say “hi”\nend", "newText": "x"}]);
    assert_eq!(
        asked(&heard)[0].input,
        json!({"path": at("a"), "edits": edits})
    );
    assert!(asked(&heard)[0].notes.is_empty());
    // It would find this one, and change the quotes of the new text.
    let (_, heard) = edit(&at("a"), "say \"hi\"", "x");
    assert!(refused(&heard).unwrap().contains("exactly as written"));
    assert!(
        refused(&edit(&at("a"), "", "x").1).is_some(),
        "it is not empty"
    );
    let (_, heard) = edit(&at("a"), "end", "");
    let note = "Claude Code takes out the end of the line after this text as well.";
    assert_eq!(asked(&heard)[0].notes, [note]);
    let (_, heard) = edit(&at("sub/new"), "", "x");
    assert_eq!(asked(&heard)[0].real, Some(app.join("sub/new")));

    let mixed = |text: &str, old: &str| {
        std::fs::write(app.join("ends"), text).unwrap();
        let (_, heard) = edit(&at("ends"), old, "x");
        asked(&heard)[0].notes.clone()
    };
    assert_eq!(mixed("a\r\nb\nc\n", "a").len(), 1);
    assert!(mixed("a\r\nb\nc\n", "a")[0].contains("CRLF and some in LF"));
    assert!(mixed("a\r\nb\r\n", "a\nb").is_empty(), "all CRLF");
    assert!(mixed("a\nb\n", "a\nb").is_empty(), "all LF");

    // Of a file elsewhere the model learns nothing before a yes, and the
    // question says what may be, whatever the file holds.
    for (file, old, new, noted) in [
        ("b", "secret", "", true),
        ("not-there", "secret", "", true),
        ("b", "secret\n", "", false),
        ("b", "secret", "x", false),
    ] {
        let (_, heard) = edit(root.join(file).to_str().unwrap(), old, new);
        let notes = &asked(&heard)[0].notes;
        let says = notes
            .iter()
            .any(|n| n.starts_with("If this text is at the end"));
        assert_eq!((says, notes.len()), (noted, noted.into()), "{file} {old:?}");
    }
    let (mut claude, heard) = edit(real.to_str().unwrap(), "say \"hi\"", "x");
    assert_eq!(asked(&heard).len(), 1);
    assert_eq!(claude.answer("k", true).len(), 1);
    let fails = claude.hear(&result("c", false, json!("accept")));
    assert!(fails.is_err(), "its yes became a no");
}

#[test]
fn what_changes_after_the_question_does_not_run() {
    let root = crate::agent_sessions::tests::scratch("claude-changes");
    let app = root.join("app");
    std::fs::create_dir(&app).unwrap();
    std::fs::write(root.join("b"), "x").unwrap();
    std::fs::write(app.join("a"), "x").unwrap();
    let input = json!({"file_path": app.join("a"), "old_string": "x", "new_string": "y"});
    let answer = |change: &dyn Fn()| {
        std::fs::remove_file(app.join("a")).unwrap();
        std::fs::write(app.join("a"), "x").unwrap();
        let mut claude = at_work(&app);
        claude.hear(&calls("c", "Edit", &input)).unwrap();
        claude.called("k", wants("c", "Edit", &input)).unwrap();
        change();
        format!("{:?}", claude.answer("k", true))
    };
    assert!(answer(&|| {}).contains("allow"));
    let now_a_link = answer(&|| {
        std::fs::remove_file(app.join("a")).unwrap();
        std::os::unix::fs::symlink("../b", app.join("a")).unwrap();
    });
    assert!(
        now_a_link.contains("changed after it was allowed"),
        "{now_a_link}"
    );
    let other_text = answer(&|| std::fs::write(app.join("a"), "z").unwrap());
    assert!(other_text.contains("exactly as written"), "{other_text}");
}

/// A name that is not one of its tools gets no other tool's rule.
#[test]
fn a_tool_that_is_not_known_is_asked_about_under_its_own_name() {
    let root = crate::agent_sessions::tests::scratch("claude-tools");
    std::fs::write(root.join("a"), "x").unwrap();
    for tool in ["read", "mcp__x__read", "WebFetch"] {
        let input = json!({"path": root.join("a"), "file_path": root.join("a")});
        let mut claude = at_work(&root);
        claude.hear(&calls("c", tool, &input)).unwrap();
        let heard = claude.called("k", wants("c", tool, &input)).unwrap();
        let question = asked(&heard)[0];
        assert_eq!((question.tool.as_str(), &question.real), (tool, &None));
        assert!(crate::agent_sessions::ask::needs_answer(&root, question));
    }
}

#[test]
fn what_it_says_is_read_once() {
    let mut claude = at_work(Path::new("/app"));
    let piece = |delta: Value| {
        json!({"type": "stream_event", "event": {"type": "content_block_delta", "delta": delta}})
            .to_string()
    };
    let whole =
        |part: Value| json!({"type": "assistant", "message": {"content": [part]}}).to_string();
    let thought = claude.hear(&piece(json!({"type": "thinking_delta", "thinking": "h"})));
    assert_eq!(thought, Ok(vec![Heard::Thought("h".into())]));
    let known = claude.hear(&whole(json!({"type": "thinking", "thinking": "h"})));
    assert_eq!(known, Ok(vec![]));
    let text = whole(json!({"type": "text", "text": "Hi"}));
    assert_eq!(
        claude.hear(&text),
        Ok(vec![Heard::Text("Hi".into())]),
        "no pieces"
    );
    claude
        .hear(&piece(json!({"type": "text_delta", "text": "Hi"})))
        .unwrap();
    assert_eq!(claude.hear(&text), Ok(vec![]));

    let failed = json!({"type": "result", "is_error": true, "result": "too long"}).to_string();
    let heard = claude.hear(&failed).unwrap();
    assert!(
        matches!(&heard[0], Heard::Notice(why) if why.ends_with("too long")),
        "{heard:?}"
    );
    assert!(claude.hear("no JSON").is_err());
}

#[test]
fn a_stop_ends_the_program_and_answers_what_still_waits() {
    let mut claude = at_work(Path::new("/app"));
    claude.called("k", wants("c", "Bash", &json!({}))).unwrap();
    assert_eq!(claude.stop(), [Wire::Interrupt]);
    let end = json!({"type": "result", "is_error": true, "terminal_reason": "aborted_streaming"});
    let heard = claude.hear(&end.to_string()).unwrap();
    assert!(refused(&heard).is_some());
    assert_eq!(
        heard[1..],
        [Heard::TurnEnded { stopped: true }, Heard::Over]
    );
}

#[test]
fn a_conversation_has_a_plain_name_and_is_continued_when_it_is_there() {
    let name = uuid("0123456789abcdef0123456789abcdef");
    assert_eq!(name, "01234567-89ab-4def-a123-456789abcdef");
    assert_eq!(conversation(&name), Ok(name.clone()));
    for bad in [
        "",
        "../../x",
        "--resume",
        "01234567-89ab-4def-a123-456789abcde/",
    ] {
        assert!(conversation(bad).is_err(), "{bad}");
    }
    let kept = crate::agent_sessions::tests::scratch("claude-resume");
    assert!(!has(&kept, &name));
    std::fs::create_dir_all(kept.join("projects/-app")).unwrap();
    std::fs::write(kept.join(format!("projects/-app/{name}.jsonl")), "").unwrap();
    assert!(has(&kept, &name));
}

#[test]
fn a_word_stays_one_word_for_a_shell() {
    assert_eq!(quoted("a b"), "'a b'");
    assert_eq!(quoted("it's $(x)"), r"'it'\''s $(x)'");
}
