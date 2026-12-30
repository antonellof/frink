use super::*;
use crate::agents::Target;

const HELLO: &str = "extension_ui_request";

fn pi() -> Pi {
    Pi {
        nonce: "n".into(),
        folder: "/app".into(),
        kept: "/s/pi".into(),
        greeted: false,
        resume: None,
        ready: false,
        allowed: Allowed::default(),
    }
}

fn hello(nonce: &str, tools: &[&str], cwd: &str) -> String {
    hello_of(TRIED[0], nonce, tools, cwd)
}

fn hello_of(version: &str, nonce: &str, tools: &[&str], cwd: &str) -> String {
    let status = json!({"nonce": nonce, "version": version, "tools": tools, "cwd": cwd});
    let status = status.to_string();
    json!({"type": HELLO, "id": "1", "method": "setStatus", "statusKey": "frink-hello",
        "statusText": status})
    .to_string()
}

fn state(file: &str) -> String {
    json!({"type": "response", "command": "get_state", "success": true,
        "data": {"sessionFile": file}})
    .to_string()
}

fn ready() -> Pi {
    let mut pi = pi();
    pi.hear(&state("/s/pi/a.jsonl")).unwrap();
    pi.hear(&hello("n", TOOLS, "/app")).unwrap();
    assert!(pi.ready);
    pi
}

#[test]
fn it_is_ready_when_our_extension_and_its_state_have_come() {
    let is_ready = vec![Heard::Ready {
        resume: "a.jsonl".into(),
    }];
    let mut one = pi();
    assert_eq!(one.hear(&state("/s/pi/a.jsonl")).unwrap(), []);
    assert_eq!(one.hear(&hello("n", TOOLS, "/app")).unwrap(), is_ready);
    let mut other = pi();
    assert_eq!(other.hear(&hello("n", TOOLS, "/app")).unwrap(), []);
    assert_eq!(other.hear(&state("/s/pi/a.jsonl")).unwrap(), is_ready);
    // And once.
    assert_eq!(other.hear(&hello("n", TOOLS, "/app")).unwrap(), []);
}

#[test]
fn a_report_that_is_not_as_it_should_be_ends_it() {
    let more = ["read", "bash", "edit", "write", "fetch"];
    for bad in [
        hello("other", TOOLS, "/app"),
        hello("n", &more, "/app"),
        hello("n", &TOOLS[1..], "/app"),
        hello("n", &[], "/app"),
        hello("n", TOOLS, "/"),
        state("/elsewhere/a.jsonl"),
        state("/s/pi/deeper/a.jsonl"),
        state(""),
        "pi 1.10.0".into(),
    ] {
        assert!(pi().hear(&bad).is_err(), "{bad}");
    }
}

/// Before the extension has reported in nothing holds a tool back.
#[test]
fn nothing_may_happen_before_it_has_reported_in() {
    let early = json!({"type": "tool_execution_start", "toolCallId": "c", "toolName": "bash",
        "args": {}});
    assert!(pi().hear(&early.to_string()).is_err());
    assert!(ready().hear(&early.to_string()).is_ok());
}

fn dialog(method: &str, title: &str, nonce: &str) -> String {
    let message = json!({"nonce": nonce, "call": "c", "tool": "bash", "real": null,
        "input": {"command": "ls"}});
    json!({"type": "extension_ui_request", "id": "7", "method": method, "title": title,
        "message": message.to_string()})
    .to_string()
}

#[test]
fn only_our_extensions_question_is_one() {
    let asked = ready().hear(&dialog("confirm", "frink-ask", "n")).unwrap();
    let question = Question {
        key: "7".into(),
        call: "c".into(),
        tool: "bash".into(),
        input: json!({"command": "ls"}),
        real: None,
        notes: Vec::new(),
    };
    assert_eq!(asked, [Heard::Asks(question)]);
    for bad in [
        dialog("confirm", "Trust this folder?", "n"),
        dialog("confirm", "frink-ask", "other"),
        dialog("select", "frink-ask", "n"),
        dialog("input", "", "n"),
        json!({"type": "extension_error", "error": "x"}).to_string(),
        json!({"type": "response", "command": "parse", "success": false}).to_string(),
    ] {
        assert!(ready().hear(&bad).is_err(), "{bad}");
    }
}

#[test]
fn a_version_that_was_not_tried_is_refused_by_name() {
    for version in ["1.5.2", "1.10.1", "1.10", "2.0.0", ""] {
        let refused = pi().hear(&hello_of(version, "n", TOOLS, "/app"));
        let why = refused.unwrap_err();
        assert!(
            why.contains(&format!("{version:?}")) && why.contains("1.10.0"),
            "{why}"
        );
    }
}

/// Should pi no longer wait for the extension, the first tool that ran ends
/// the session.
#[test]
fn a_tool_that_ran_without_a_yes_ends_it() {
    let event = |kind: &str, call: &str, failed: Value| {
        json!({"type": kind, "toolCallId": call, "toolName": "bash", "isError": failed}).to_string()
    };
    let (update, end) = ("tool_execution_update", "tool_execution_end");
    let asked = || {
        let mut pi = ready();
        pi.hear(&dialog("confirm", "frink-ask", "n")).unwrap();
        pi
    };
    let ran = [
        event(update, "c", Value::Null),
        event(end, "c", false.into()),
        event(end, "c", Value::Null),
    ];
    let mut said_no = asked();
    said_no.answer("7", false);
    let mut other_key = asked();
    other_key.answer("8", true);
    for mut pi in [ready(), asked(), said_no, other_key] {
        for event in &ran {
            let why = pi.hear(event).unwrap_err();
            assert!(why.contains("without waiting"), "{why}");
        }
        // A call that was held back ends as an error.
        assert!(pi.hear(&event(end, "c", true.into())).is_ok());
    }
    let mut pi = asked();
    pi.answer("7", true);
    assert!(pi.hear(&event(end, "d", false.into())).is_err());
    assert!(pi.hear(&ran[0]).is_ok() && pi.hear(&ran[1]).is_ok());
    assert!(pi.hear(&ran[1]).is_err(), "a yes is for one call");
    // One that failed has left its yes, which ends with the turn.
    let mut pi = asked();
    pi.answer("7", true);
    pi.hear(&event(end, "c", true.into())).unwrap();
    pi.hear(r#"{"type":"agent_settled"}"#).unwrap();
    assert!(pi.hear(&ran[1]).is_err());
}

#[test]
fn calls_of_one_id_each_have_their_own_answer() {
    let end = |failed: bool| {
        json!({"type": "tool_execution_end", "toolCallId": "", "toolName": "bash",
            "isError": failed})
        .to_string()
    };
    let asked = |key: &str| {
        let message = json!({"nonce": "n", "call": "", "tool": "bash", "input": {}}).to_string();
        json!({"type": HELLO, "id": key, "method": "confirm", "title": "frink-ask",
            "message": message})
        .to_string()
    };
    // The refused one ends first, and last.
    for order in [[true, false], [false, true]] {
        let mut pi = ready();
        for key in ["1", "2"] {
            pi.hear(&asked(key)).unwrap();
        }
        pi.answer("1", true);
        pi.answer("2", false);
        for failed in order {
            assert!(pi.hear(&end(failed)).is_ok(), "{order:?}");
        }
        assert!(pi.hear(&end(false)).is_err(), "one yes, one call");
    }
    let mut pi = ready();
    for key in ["1", "2"] {
        pi.hear(&asked(key)).unwrap();
        pi.answer(key, true);
    }
    assert!(pi.hear(&end(false)).is_ok() && pi.hear(&end(false)).is_ok());
    assert!(pi.hear(&end(false)).is_err());
}

#[test]
fn it_names_what_it_starts() {
    let status = |text: String| {
        json!({"type": HELLO, "id": "1", "method": "setStatus", "statusKey": "frink-child",
            "statusText": text})
        .to_string()
    };
    let good = status(json!({"nonce": "n", "pid": 41}).to_string());
    assert_eq!(pi().hear(&good).unwrap(), [Heard::Child(41)]);
    for bad in [
        json!({"nonce": "other", "pid": 41}),
        json!({"nonce": "n", "pid": 1_u64 << 40}),
        json!({"nonce": "n", "pid": "41"}),
        json!({}),
    ] {
        assert!(ready().hear(&status(bad.to_string())).is_err(), "{bad}");
    }
}

#[test]
fn what_it_says_is_read_and_what_it_is_told_is_one_line() {
    let mut pi = ready();
    let mut hear = |value: Value| pi.hear(&value.to_string()).unwrap();
    let ended = hear(
        json!({"type": "tool_execution_end", "toolCallId": "c", "isError": true,
        "result": {"content": [{"type": "text", "text": "a"}, {"type": "image"}]}}),
    );
    assert_eq!(
        ended,
        [Heard::ToolEnded {
            call: "c".into(),
            output: "a\n[image]".into(),
            failed: true,
        }]
    );
    let thought = json!({"type": "thinking_delta", "delta": "hm"});
    assert_eq!(
        hear(json!({"type": "message_update", "assistantMessageEvent": thought})),
        [Heard::Thought("hm".into())]
    );
    let failed = json!({"role": "assistant", "stopReason": "error", "errorMessage": "no"});
    assert!(matches!(
        &hear(json!({"type": "message_end", "message": failed}))[..],
        [Heard::Notice(text)] if text.ends_with("no")
    ));
    assert_eq!(
        hear(json!({"type": "agent_settled", "aborted": true})),
        [Heard::TurnEnded { stopped: true }]
    );
    assert_eq!(hear(json!({"type": "something_new"})), []);

    let [Wire::Line(said)] = &pi.say("a\n\"b\"\u{2028}")[..] else {
        panic!()
    };
    assert!(!said.contains('\n'));
    let said: Value = serde_json::from_str(said).unwrap();
    assert_eq!(said["message"], "a\n\"b\"\u{2028}");
}

#[test]
fn a_conversation_is_continued_from_our_folder_only() {
    let dir = crate::agent_sessions::tests::scratch("pi-resume");
    std::fs::create_dir(dir.join(KEPT)).unwrap();
    std::fs::write(dir.join("pi/a.jsonl"), "").unwrap();
    std::fs::write(dir.join("b.jsonl"), "").unwrap();
    let target = Target {
        base: "http://127.0.0.1:1".into(),
        model: "m".into(),
        context: None,
        images: false,
        key: None,
    };
    let open = |resume: &'static str| {
        let opened = super::open(&Opening {
            target: &target,
            folder: Path::new("/app"),
            dir: &dir,
            resume: Some(resume),
            nonce: "n",
            env: &[],
            ask_url: "",
            ask_word: "",
        });
        opened.map(|o| (o.continued, o.launch.args.last().cloned().unwrap()))
    };
    let file = dir.join("pi/a.jsonl").to_str().unwrap().to_string();
    assert_eq!(open("a.jsonl"), Ok((true, file)));
    assert_eq!(open("gone.jsonl"), Ok((false, "m".into())));
    for bad in ["../b.jsonl", "/etc/passwd", "", "..", "x/a.jsonl"] {
        assert!(open(bad).is_err(), "{bad:?}");
    }
}

/// The extension itself, in the JavaScript engine pi runs on. A machine
/// without one cannot run pi either, but CI has to have it.
#[test]
fn the_gate_asks_before_every_call_and_runs_what_was_asked() {
    let dir = crate::agent_sessions::tests::scratch("gate");
    let known = r#"{"nonce":"n","provider":{"baseUrl":"here"}}"#;
    let version = r#"import { VERSION } from "@earendil-works/pi-coding-agent";"#;
    let gate = include_str!("gate.ts").replace("__FRINK__", known);
    assert!(gate.contains(version));
    let gate = gate.replace(version, r#"const VERSION = "v";"#);
    std::fs::write(dir.join("gate.mjs"), gate).unwrap();
    std::fs::write(dir.join("test.mjs"), include_str!("gate_test.mjs")).unwrap();
    let ran = std::process::Command::new("node")
        .arg(dir.join("test.mjs"))
        .output();
    let ran = match ran {
        Err(_) if std::env::var_os("CI").is_none() => {
            eprintln!("skipped: node is not installed");
            return;
        }
        ran => ran.expect("node, to test pi's extension"),
    };
    let said = String::from_utf8_lossy(&ran.stdout);
    let errors = String::from_utf8_lossy(&ran.stderr);
    assert!(
        ran.status.success() && said.contains("all held"),
        "{errors}"
    );
}
