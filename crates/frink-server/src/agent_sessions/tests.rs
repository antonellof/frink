//! Sessions with a program that speaks pi's protocol, and the routes.

mod claude;
mod http;

use std::time::Duration;

use frink_api::agents::{AgentAnswer, AgentEvent, AgentWhat, AnsweredBy, AskWhat};

use super::session::Place;
use super::*;

/// An empty folder of this test's own, canonical.
pub(super) fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frink-agents-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.canonicalize().unwrap()
}

/// Sessions over a scratch folder that holds `app`, the project, `home` and
/// `bin`, with a `pi` of ours.
pub(super) fn manager(name: &str, change: impl FnOnce(&mut Settings)) -> (AgentSessions, PathBuf) {
    manager_at("127.0.0.1:8383".parse().unwrap(), name, change)
}

fn manager_at(
    bound: SocketAddr,
    name: &str,
    change: impl FnOnce(&mut Settings),
) -> (AgentSessions, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let root = scratch(name);
    for dir in ["app", "home", "bin"] {
        std::fs::create_dir(root.join(dir)).unwrap();
    }
    std::fs::write(root.join("app/a"), "x").unwrap();
    let pi = root.join("bin/pi");
    std::fs::write(&pi, include_str!("tests/fake_pi.sh")).unwrap();
    std::fs::set_permissions(&pi, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = format!("{}:/usr/bin:/bin", root.join("bin").display());
    let env = [
        ("PATH", path.as_str()),
        ("HOME", root.join("home").to_str().unwrap()),
        ("FRINK_API_KEY", "the-servers-own"),
        ("OPENAI_API_KEY", "a-cloud-key"),
    ]
    .map(|(name, value)| (name.into(), value.into()));
    let mut settings = Settings {
        folders: vec![root.join("app")],
        cors: None,
        keys: None,
        home: Some(root.join("home")),
        cache: root.join("cache"),
        env: env.to_vec(),
        bounds: Bounds::default(),
    };
    change(&mut settings);
    let sessions = AgentSessions::new(settings).unwrap();
    sessions.set_bound(bound);
    (sessions, root)
}

struct Rig {
    agent: &'static str,
    sessions: Arc<AgentSessions>,
    root: PathBuf,
}

fn served() -> Served {
    Served {
        model: "small".into(),
        context: Some(32_768),
        images: false,
    }
}

fn rig(name: &str, change: impl FnOnce(&mut Settings)) -> Rig {
    let (sessions, root) = manager(name, change);
    Rig {
        agent: "pi",
        sessions: Arc::new(sessions),
        root,
    }
}

impl Rig {
    async fn start(&self, text: &str) -> String {
        self.try_start(text).await.unwrap().id
    }

    async fn try_start(&self, text: &str) -> Result<AgentSession, No> {
        let ask = AgentStart {
            agent: self.agent.into(),
            folder: self.root.join("app").to_str().unwrap().into(),
            text: text.into(),
        };
        self.sessions.start(served(), ask).await
    }

    /// Counts as a page that follows the session.
    fn page(&self, id: &str) -> Place {
        self.sessions.session(id).unwrap().enter(1).unwrap()
    }

    fn events(&self, id: &str) -> Vec<AgentWhat> {
        let history = self.sessions.session(id).unwrap().history().unwrap();
        let lines = history.read(0, history.end()).unwrap();
        let events = lines
            .iter()
            .map(|l| serde_json::from_str::<AgentEvent>(l).unwrap());
        events.map(|e| e.what).collect()
    }

    /// The events, once `found` finds in them what it looks for.
    async fn until<T>(&self, id: &str, found: impl Fn(&[AgentWhat]) -> Option<T>) -> T {
        for _ in 0..2000 {
            if let Some(found) = found(&self.events(id)) {
                return found;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("it did not come: {:#?}", self.events(id));
    }

    async fn ended(&self, id: &str) -> (String, Option<i32>, String) {
        self.until(id, |events| match events.last()? {
            AgentWhat::Ended {
                reason,
                code,
                stderr,
            } => Some((reason.clone(), *code, stderr.clone())),
            _ => None,
        })
        .await
    }

    async fn turns(&self, id: &str, n: usize) -> Vec<AgentWhat> {
        self.until(id, |events| {
            let ends = events
                .iter()
                .filter(|e| matches!(e, AgentWhat::TurnEnded { .. }));
            (ends.count() >= n).then(|| events.to_vec())
        })
        .await
    }

    async fn asked(&self, id: &str, n: usize) -> Vec<String> {
        self.until(id, |events| {
            let asks: Vec<_> = events
                .iter()
                .filter_map(|e| match e {
                    AgentWhat::Asked { ask } => Some(ask.id.clone()),
                    _ => None,
                })
                .collect();
            (asks.len() == n).then_some(asks)
        })
        .await
    }

    async fn answer(&self, id: &str, ask: &str, yes: bool) -> Result<AgentSession, No> {
        let ask = ask.to_string();
        self.sessions
            .tell(id, Order::Answer(AgentAnswer { ask, yes }))
            .await
    }

    async fn stop(&self, id: &str) {
        self.sessions.tell(id, Order::Stop).await.unwrap();
    }

    fn left(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.root.join(name)).ok()
    }

    fn mode(&self, mode: &str) {
        std::fs::write(self.root.join("mode"), mode).unwrap();
    }
}

fn answers(events: &[AgentWhat]) -> Vec<(bool, AnsweredBy)> {
    let answers = events.iter().filter_map(|e| match e {
        AgentWhat::Answered { yes, by, .. } => Some((*yes, *by)),
        _ => None,
    });
    answers.collect()
}

#[tokio::test]
async fn a_message_is_answered_and_the_session_goes_on_after_its_end() {
    let rig = rig("talk", |_| {});
    let id = rig.start("Say hello\nto me").await;
    let events = rig.turns(&id, 1).await;
    assert_eq!(
        events,
        [
            AgentWhat::User {
                text: "Say hello\nto me".into()
            },
            AgentWhat::Started { continued: false },
            AgentWhat::Text {
                text: "Hello".into()
            },
            AgentWhat::TurnEnded { stopped: false },
        ]
    );
    let view = rig.sessions.session(&id).unwrap().view();
    assert_eq!(
        (view.title.as_str(), view.state),
        ("Say hello", AgentState::Idle)
    );

    // While it runs, and once it has ended.
    let say = |text: &str| rig.sessions.say(&id, served(), text.into());
    say("Again").await.unwrap();
    rig.turns(&id, 2).await;
    assert!(!rig.left("args").unwrap().contains("--session\n"));
    rig.stop(&id).await;
    assert_eq!(rig.ended(&id).await.0, "It was stopped.");
    say("Once more").await.unwrap();
    let events = rig.turns(&id, 3).await;
    assert!(events.contains(&AgentWhat::Started { continued: true }));
    let file = rig.root.join(format!("cache/agents/{id}/pi/s.jsonl"));
    let args = rig.left("args").unwrap();
    assert!(
        args.ends_with(&format!("--session\n{}\n", file.display())),
        "{args}"
    );
    rig.sessions.close().await;

    // Another server finds it again, with all its events.
    let events = rig.events(&id);
    let Rig {
        agent,
        sessions,
        root,
    } = rig;
    drop(sessions);
    let settings = Settings {
        folders: vec![root.join("app")],
        cors: None,
        keys: None,
        home: None,
        cache: root.join("cache"),
        env: Vec::new(),
        bounds: Bounds::default(),
    };
    let sessions = Arc::new(AgentSessions::new(settings).unwrap());
    let rig = Rig {
        agent,
        sessions,
        root,
    };
    assert_eq!(rig.events(&id), events);
    assert_eq!(rig.sessions.view().sessions[0].title, "Say hello");
}

/// What a program is given: every argument, and not one that lets a tool
/// run unasked. Its environment has nothing of the server's.
#[tokio::test]
async fn the_program_gets_these_arguments_and_nothing_of_the_servers() {
    let keys = KeyRing::parse(Some("the-servers-own"), None).unwrap();
    let keys = Arc::new(keys.unwrap());
    let rig = rig("given", |s| s.keys = Some(Arc::clone(&keys)));
    let text = "--approve $(touch ran) 'x";
    let id = rig.start(text).await;
    rig.turns(&id, 1).await;
    let dir = rig.root.join(format!("cache/agents/{id}"));
    let dir = dir.display();
    let wanted = format!(
        "--mode rpc --no-approve --no-extensions --no-mcp --no-skills --no-prompt-templates \
         --no-themes --no-context-files --offline --tools read,bash,edit,write --session-dir {dir}/pi \
         -e {dir}/frink-gate.ts --provider frink --model small"
    );
    let args = rig.left("args").unwrap();
    assert_eq!(args.lines().collect::<Vec<_>>().join(" "), wanted);
    let folder = rig.left("cwd").unwrap();
    assert_eq!(Path::new(folder.trim()), rig.root.join("app"));

    let env = rig.left("env").unwrap();
    let mut names: Vec<_> = env
        .lines()
        .filter_map(|l| l.split_once('=').map(|(name, _)| name))
        // The shell's own.
        .filter(|name| !["PWD", "OLDPWD", "SHLVL", "_"].contains(name))
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["FRINK_API_KEY", "HOME", "PATH", "PI_OFFLINE"]);

    // The key it has is its own, and ends with it.
    let word = env.lines().find_map(|l| l.strip_prefix("FRINK_API_KEY="));
    let word = word.unwrap();
    assert_ne!(word, "the-servers-own");
    assert!(keys.is_guest(word) && keys.cap_of(word).is_none());
    let secret = rig.sessions.secret.reveal();
    let mut seen = env.clone() + &args;
    for file in ["session.json", "events.jsonl", "frink-gate.ts"] {
        seen += &rig.left(&format!("cache/agents/{id}/{file}")).unwrap();
    }
    for hidden in [secret, "the-servers-own", "a-cloud-key"] {
        assert!(!seen.contains(hidden), "{hidden}");
    }
    let word = word.to_string();
    rig.stop(&id).await;
    rig.ended(&id).await;
    rig.until(&id, |_| (!keys.is_guest(&word)).then_some(()))
        .await;
    assert!(rig.left("app/ran").is_none());
}

#[tokio::test]
async fn a_command_waits_for_its_answer_and_an_answer_is_good_once() {
    let rig = rig("answer", |_| {});
    let id = rig.start("RUN").await;
    let _page = rig.page(&id);
    let ask = rig.asked(&id, 1).await.remove(0);
    let what = rig.events(&id).into_iter().find_map(|e| match e {
        AgentWhat::Asked { ask } => Some(ask.what),
        _ => None,
    });
    let command = "touch ran".into();
    assert_eq!(what, Some(AskWhat::Command { command }));
    assert_eq!(
        rig.sessions.session(&id).unwrap().state(),
        AgentState::Waiting
    );
    assert!(rig.left("answers").is_none(), "nothing ran before");

    // A message is not an answer, nor is one to another question.
    let busy = rig.sessions.say(&id, served(), "yes".into()).await;
    assert_eq!(busy.unwrap_err().kind, "agents_busy");
    for other in ["", "1", "c1", &"0".repeat(32)] {
        assert_eq!(
            rig.answer(&id, other, true).await.unwrap_err().kind,
            "agents_ask_over"
        );
    }
    let second = rig.start("RUN").await;
    let _page_2 = rig.page(&second);
    let theirs = rig.asked(&second, 1).await.remove(0);
    assert_eq!(
        rig.answer(&id, &theirs, true).await.unwrap_err().kind,
        "agents_ask_over"
    );
    assert!(rig.left("ran").is_none());

    rig.answer(&id, &ask, true).await.unwrap();
    rig.turns(&id, 1).await;
    assert_eq!(rig.left("ran").as_deref(), Some("x\n"));
    assert_eq!(
        rig.answer(&id, &ask, true).await.unwrap_err().kind,
        "agents_ask_over"
    );

    rig.answer(&second, &theirs, false).await.unwrap();
    let events = rig.turns(&second, 1).await;
    assert_eq!(answers(&events), [(false, AnsweredBy::User)]);
    assert_eq!(rig.left("ran").as_deref(), Some("x\n"));
    assert_eq!(answers(&rig.events(&id)), [(true, AnsweredBy::User)]);
}

#[tokio::test]
async fn two_questions_at_once_have_two_answers() {
    let rig = rig("two", |_| {});
    let id = rig.start("TWO").await;
    let _page = rig.page(&id);
    let asks = rig.asked(&id, 2).await;
    rig.answer(&id, &asks[1], true).await.unwrap();
    assert_eq!(
        rig.sessions.session(&id).unwrap().state(),
        AgentState::Waiting
    );
    rig.answer(&id, &asks[0], false).await.unwrap();
    rig.turns(&id, 1).await;
    let given: Vec<serde_json::Value> = rig
        .left("answers")
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let given: Vec<_> = given
        .iter()
        .map(|a| (a["id"].as_str().unwrap(), a["confirmed"].as_bool().unwrap()))
        .collect();
    assert_eq!(given, [("2", true), ("1", false)]);
}

#[tokio::test]
async fn reading_inside_the_folder_is_not_asked_and_outside_is() {
    let rig = rig("read", |_| {});
    let id = rig.start("INSIDE").await;
    let events = rig.turns(&id, 1).await;
    assert!(!events.iter().any(|e| matches!(e, AgentWhat::Asked { .. })));
    assert!(rig.left("ran").is_some());
    rig.sessions
        .say(&id, served(), "OUTSIDE".into())
        .await
        .unwrap();
    rig.asked(&id, 1).await;
    assert_eq!(rig.left("ran").as_deref(), Some("x\n"));
}

#[tokio::test]
async fn no_answer_in_time_is_no() {
    let rig = rig("late", |s| {
        s.bounds.answer_within = Duration::from_millis(400)
    });
    let id = rig.start("RUN").await;
    let _page = rig.page(&id);
    let ask = rig.asked(&id, 1).await.remove(0);
    let events = rig.turns(&id, 1).await;
    assert_eq!(answers(&events), [(false, AnsweredBy::Timeout)]);
    assert!(rig.answer(&id, &ask, true).await.is_err());
    assert!(rig.left("ran").is_none());
}

/// A page that is loaded again comes back in time, and one that is closed
/// does not.
#[tokio::test]
async fn without_a_page_the_answer_is_no_and_a_reload_is_not_that() {
    let rig = rig("page", |s| s.bounds.page_within = Duration::from_secs(2));
    let id = rig.start("RUN").await;
    let page = rig.page(&id);
    rig.asked(&id, 1).await;
    tokio::time::sleep(Duration::from_millis(2500)).await;
    drop(page);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let page = rig.page(&id);
    tokio::time::sleep(Duration::from_millis(2500)).await;
    assert_eq!(answers(&rig.events(&id)), [], "the page was there");
    drop(page);
    let events = rig.turns(&id, 1).await;
    assert_eq!(answers(&events), [(false, AnsweredBy::NoPage)]);
    assert!(rig.left("ran").is_none());
}

#[tokio::test]
async fn a_stop_answers_no_first_and_a_second_one_ends_the_program() {
    let rig = rig("stop", |s| s.bounds.end_within = Duration::from_millis(300));
    let id = rig.start("RUN").await;
    let _page = rig.page(&id);
    rig.asked(&id, 1).await;
    rig.stop(&id).await;
    let events = rig.turns(&id, 1).await;
    assert_eq!(answers(&events), [(false, AnsweredBy::Stopped)]);

    rig.mode("stubborn");
    let id = rig.start("RUN").await;
    let _page = rig.page(&id);
    rig.asked(&id, 1).await;
    rig.stop(&id).await;
    rig.stop(&id).await;
    assert_eq!(rig.ended(&id).await.0, "It was stopped.");
    assert!(rig.left("ran").is_none());
}

#[tokio::test]
async fn one_that_does_not_stop_is_ended() {
    let rig = rig("stubborn", |s| {
        s.bounds.stop_within = Duration::from_millis(300);
        s.bounds.end_within = Duration::from_millis(300);
    });
    rig.mode("stubborn");
    let id = rig.start("RUN").await;
    let _page = rig.page(&id);
    rig.asked(&id, 1).await;
    rig.stop(&id).await;
    assert!(rig.ended(&id).await.0.contains("did not stop"));
}

#[tokio::test]
async fn a_program_that_dies_says_how_and_can_go_on() {
    let rig = rig("dies", |_| {});
    let id = rig.start("DIE").await;
    let (reason, code, stderr) = rig.ended(&id).await;
    assert_eq!(reason, "The program ended by itself.");
    assert_eq!((code, stderr.as_str()), (Some(3), "it went wrong"));
    let answer = rig.answer(&id, "x", true).await;
    assert_eq!(answer.unwrap_err().kind, "agents_ended");
    rig.sessions
        .say(&id, served(), "Hello".into())
        .await
        .unwrap();
    rig.turns(&id, 1).await;
}

#[tokio::test]
async fn one_that_does_not_report_in_is_ended_before_it_is_told_anything() {
    let rig = rig("silent", |s| {
        s.bounds.ready_within = Duration::from_millis(300)
    });
    rig.mode("silent");
    let id = rig.start("RUN").await;
    assert!(rig.ended(&id).await.0.contains("had not reported in"));
}

fn alive(pid: &str) -> bool {
    let status = std::process::Command::new("kill")
        .args(["-0", pid.trim()])
        .stderr(std::process::Stdio::null())
        .status();
    status.unwrap().success()
}

impl Rig {
    /// The number of the process that the fake pi has left running.
    async fn child(&self, id: &str) -> String {
        let child = self.until(id, |_| self.left("child").filter(|c| c.ends_with('\n')));
        let child = child.await;
        assert!(alive(&child));
        child
    }
}

/// The kernel may take a moment to be done with it.
async fn is_gone(pid: &str) -> bool {
    for _ in 0..500 {
        if !alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// Also what a command had left in the background, in a group of its own
/// and though it ignores the signal.
#[tokio::test]
async fn a_server_that_stops_leaves_nothing_running() {
    let rig = rig("closes", |s| {
        s.bounds.end_within = Duration::from_millis(500)
    });
    let asking = rig.start("RUN").await;
    let _page = rig.page(&asking);
    rig.asked(&asking, 1).await;
    let id = rig.start("CHILD").await;
    rig.turns(&id, 1).await;
    let child = rig.child(&id).await;
    rig.sessions.close().await;
    for id in [&asking, &id] {
        assert_eq!(rig.ended(id).await.0, "The server was stopped.");
    }
    assert_eq!(answers(&rig.events(&asking)), [(false, AnsweredBy::Ended)]);
    assert!(is_gone(&child).await && rig.left("ran").is_none());
    assert_eq!(
        rig.try_start("Hello").await.unwrap_err().kind,
        "agents_closed"
    );
}

/// With job control each job has a group of its own.
#[tokio::test]
async fn a_job_in_a_group_of_its_own_ends_with_the_session() {
    let rig = rig("job", |s| s.bounds.end_within = Duration::from_millis(500));
    let id = rig.start("JOB").await;
    rig.turns(&id, 1).await;
    let child = rig.child(&id).await;
    rig.stop(&id).await;
    assert_eq!(rig.ended(&id).await.0, "It was stopped.");
    assert!(is_gone(&child).await);
}

/// By a look at the process table alone, and after the program was killed.
#[tokio::test]
async fn a_program_that_is_killed_takes_its_commands_along() {
    let rig = rig("killed", |s| {
        s.bounds.end_within = Duration::from_millis(500)
    });
    let id = rig.start("KILLED").await;
    let child = rig.child(&id).await;
    assert_eq!(rig.ended(&id).await.0, "The program ended by itself.");
    assert!(is_gone(&child).await);
}

/// A session that is lost without its end, as when a test fails.
#[tokio::test]
async fn a_session_that_is_dropped_takes_its_commands_along() {
    let root = scratch("dropped");
    let file = root.join("child");
    let script = format!(
        "perl -MPOSIX=setsid -e 'setsid; exec \"sleep\", \"60\"' & echo $! > '{}'; wait",
        file.display()
    );
    let args = ["-c".to_string(), script];
    let env = [("PATH".into(), "/usr/bin:/bin".into())];
    let mut program =
        process::Process::start(Path::new("/bin/sh"), &args, &env, &root, 100, None).unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    program.look();
    let child = std::fs::read_to_string(file).unwrap();
    assert!(alive(&child));
    drop(program);
    assert!(is_gone(&child).await);
}

#[tokio::test]
async fn a_tool_that_nobody_allowed_ends_the_session_and_it_says_why() {
    let rig = rig("unasked", |_| {});
    let id = rig.start("UNASKED").await;
    let (reason, ..) = rig.ended(&id).await;
    assert!(
        reason.contains("\"bash\" without waiting for an answer"),
        "{reason}"
    );
}

/// The project's own instructions are handed over by the server, as text
/// that no name of a file in the folder can stand for.
#[tokio::test]
async fn the_projects_instructions_are_the_folders_own_or_left_out() {
    let rig = rig("instructions-sent", |_| {});
    let app = rig.root.join("app");
    std::fs::write(rig.root.join("AGENTS.md"), "PRIVATE above").unwrap();
    std::fs::write(rig.root.join("secret"), "PRIVATE key").unwrap();
    std::os::unix::fs::symlink("../secret", app.join("AGENTS.override.md")).unwrap();
    std::fs::write(app.join("AGENTS.md"), "Use tabs").unwrap();
    let id = rig.start("Hello").await;
    let events = rig.turns(&id, 1).await;
    let told = AgentWhat::Notice {
        text: "The model was not given AGENTS.override.md: it is a link, or no file of exactly \
               this name."
            .into(),
    };
    assert_eq!(events[2], told);
    let file = format!("cache/agents/{id}/instructions.md");
    assert_eq!(
        rig.left(&file).unwrap(),
        "The project's AGENTS.md says:\n\nUse tabs"
    );
    let args = rig.left("args").unwrap();
    let path = rig.root.join(&file);
    assert!(args.contains(&format!("--append-system-prompt\n{}\n", path.display())));
    assert!(args.contains("--no-context-files\n") && !args.contains("Use tabs"));
}

#[tokio::test]
async fn past_a_bound_there_is_a_reason() {
    let rig = rig("bounds", |s| {
        s.bounds.running = 1;
        s.bounds.kept = 2;
        s.bounds.message_bytes = 100;
    });
    for (text, kind) in [("", "agents_message"), (" \n", "agents_message")] {
        assert_eq!(rig.try_start(text).await.unwrap_err().kind, kind);
    }
    let long = rig.try_start(&"x".repeat(99)).await.unwrap_err();
    assert!(
        long.why.contains("101 bytes") && long.why.contains("100"),
        "{long:?}"
    );
    let id = rig.start(&"x".repeat(98)).await;
    rig.turns(&id, 1).await;
    let more = rig.try_start("Hello").await.unwrap_err();
    assert_eq!(more.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(rig.sessions.view().sessions.len(), 1, "it left nothing");
    assert_eq!(
        std::fs::read_dir(rig.root.join("cache/agents"))
            .unwrap()
            .count(),
        2
    );

    rig.stop(&id).await;
    rig.ended(&id).await;
    let id = rig.start("Hello").await;
    rig.turns(&id, 1).await;
    rig.stop(&id).await;
    rig.ended(&id).await;
    let full = rig.try_start("Hello").await.unwrap_err();
    assert!(full.why.contains("Delete one"), "{full:?}");
    rig.sessions.delete(&id).await.unwrap();
    assert!(!rig.root.join(format!("cache/agents/{id}")).exists());
    rig.start("Hello").await;
}

#[tokio::test]
async fn a_question_too_long_to_show_is_answered_no_and_a_full_history_ends() {
    let rig = rig("long", |s| s.bounds.event_bytes = 400);
    let id = rig.start("LONG").await;
    let _page = rig.page(&id);
    let events = rig.turns(&id, 1).await;
    let said = events.iter().any(
        |e| matches!(e, AgentWhat::Notice { text } if text.contains("400 bytes") && text.contains("no")),
    );
    assert!(said, "{events:#?}");
    assert!(rig.left("ran").is_none());

    let rig = self::rig("full", |s| {
        s.bounds.message_bytes = 20;
        s.bounds.history_bytes = 150;
    });
    let id = rig.start("RUN").await;
    let (reason, ..) = rig.ended(&id).await;
    assert!(reason.contains("150 bytes"), "{reason}");
    let more = rig.sessions.say(&id, served(), "Hello".into()).await;
    assert_eq!(more.unwrap_err().kind, "agents_full");
}

#[tokio::test]
async fn a_folder_is_looked_at_again_when_a_session_goes_on() {
    let rig = rig("again", |_| {});
    let outside = rig.root.join("outside");
    std::fs::create_dir(&outside).unwrap();
    for folder in [
        rig.root.clone(),
        outside.clone(),
        rig.root.join("app/../outside"),
    ] {
        let ask = AgentStart {
            agent: "pi".into(),
            folder: folder.to_str().unwrap().into(),
            text: "Hello".into(),
        };
        let refused = rig.sessions.start(served(), ask).await.unwrap_err();
        assert_eq!(
            refused.status,
            StatusCode::FORBIDDEN,
            "{}",
            folder.display()
        );
    }
    let app = rig.root.join("app");
    let (sub, other) = (app.join("sub"), app.join("other"));
    for dir in [&sub, &other] {
        std::fs::create_dir(dir).unwrap();
    }
    let ask = AgentStart {
        agent: "pi".into(),
        folder: sub.to_str().unwrap().into(),
        text: "Hello".into(),
    };
    let id = rig.sessions.start(served(), ask).await.unwrap().id;
    rig.turns(&id, 1).await;
    rig.stop(&id).await;
    rig.ended(&id).await;
    // Allowed as well, but not where the session was.
    std::fs::remove_dir(&sub).unwrap();
    std::os::unix::fs::symlink(&other, &sub).unwrap();
    let refused = rig.sessions.say(&id, served(), "Hello".into()).await;
    assert_eq!(refused.unwrap_err().kind, "agents_folder");

    let id = rig.start("Hello").await;
    rig.turns(&id, 1).await;
    rig.stop(&id).await;
    rig.ended(&id).await;
    std::fs::rename(&app, rig.root.join("moved")).unwrap();
    std::os::unix::fs::symlink(&outside, &app).unwrap();
    let refused = rig.sessions.say(&id, served(), "Hello".into()).await;
    assert_eq!(refused.unwrap_err().kind, "agents_folder");
}

#[tokio::test]
async fn what_cannot_run_is_refused_by_name() {
    let rig = rig("refused", |_| {});
    let start = |agent: &str, context| {
        let ask = AgentStart {
            agent: agent.into(),
            folder: rig.root.join("app").to_str().unwrap().into(),
            text: "Hello".into(),
        };
        let served = Served {
            context: Some(context),
            ..served()
        };
        rig.sessions.start(served, ask)
    };
    for agent in ["codex", "../pi", "sh", ""] {
        assert_eq!(start(agent, 32_768).await.unwrap_err().kind, "agents_start");
    }
    let codex = start("codex", 32_768).await.unwrap_err().why;
    assert!(codex.contains("frink start codex"), "{codex}");
    let listed = rig.sessions.view().agents;
    assert!(listed.iter().all(|agent| agent.id != "codex"));
    for (agent, context) in [("pi", 1_000), ("claude", 16_384)] {
        let small = start(agent, context).await.unwrap_err();
        assert_eq!(small.kind, "agents_context");
        assert!(small.why.contains("larger -c"), "{small:?}");
    }
    std::fs::remove_file(rig.root.join("bin/pi")).unwrap();
    // A real one may be in /usr/bin, but hardly.
    let missing = start("pi", 32_768).await.unwrap_err();
    assert!(missing.why.contains("install.sh"), "{missing:?}");
    assert!(!rig.sessions.view().agents[0].installed);
    assert!(rig.sessions.view().sessions.is_empty());
}
