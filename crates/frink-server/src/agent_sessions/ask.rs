//! Which tool calls need an answer, and the card that asks for it.
//!
//! One rule for all agents: a file inside the session's folder is read
//! without a question. Everything else waits for one, a read outside the
//! folder or through a link that leaves it included.

use std::io::Read;
use std::path::Path;

use frink_api::agents::{AgentAsk, AskEdit, AskWhat};
use serde_json::Value;

use super::folders;
use super::protocol::Question;
use super::show::{in_order, visible};

/// The most of a file's present content that a card carries.
const BEFORE_BYTES: u64 = 256 * 1024;

pub(super) fn needs_answer(folder: &Path, question: &Question) -> bool {
    let inside = |path: &std::path::PathBuf| folders::holds(folder, path);
    !(question.tool == "read" && question.real.as_ref().is_some_and(inside))
}

/// The fields a card of that tool shows by name. Any other gets a note.
fn known(tool: &str) -> &'static [&'static str] {
    match tool {
        "bash" => &["command"],
        "read" => &["path"],
        "write" => &["path", "content"],
        "edit" => &["path", "edits"],
        _ => &[],
    }
}

pub(super) fn card(id: String, folder: &Path, question: &Question) -> AgentAsk {
    let input = &question.input;
    let mut notes = question.notes.clone();
    let what = what(folder, question, &mut notes).unwrap_or(AskWhat::Other);
    if what != AskWhat::Other {
        for (name, value) in input.as_object().into_iter().flatten() {
            if !known(&question.tool).contains(&name.as_str()) {
                notes.push(format!(
                    "It also says {} = {}.",
                    in_order(name),
                    shown(value)
                ));
            }
        }
    }
    AgentAsk {
        id,
        call: question.call.clone(),
        tool: in_order(&question.tool),
        what,
        input: shown(input),
        notes,
    }
}

pub(super) fn shown(value: &Value) -> String {
    in_order(&value.to_string())
}

fn what(folder: &Path, question: &Question, notes: &mut Vec<String>) -> Option<AskWhat> {
    let field = |name: &str| question.input.get(name)?.as_str();
    if question.tool == "bash" {
        return Some(AskWhat::Command {
            command: in_order(field("command")?),
        });
    }
    let path = in_order(field("path")?);
    let what = match question.tool.as_str() {
        "read" => AskWhat::Read { path },
        "write" => AskWhat::Write {
            path,
            content: visible(field("content")?),
            before: before(folder, question, notes),
            new_file: is_new(question),
        },
        "edit" => AskWhat::Edit {
            path,
            edits: question
                .input
                .get("edits")?
                .as_array()?
                .iter()
                .map(edit)
                .collect::<Option<_>>()?,
        },
        _ => return None,
    };
    match &question.real {
        None => notes.push(
            "Where this path leads could not be made out. It may be another place than it says."
                .into(),
        ),
        Some(real) if !real.starts_with(folder) => {
            notes.push("This is outside the project's folder.".into())
        }
        Some(_) => {}
    }
    Some(what)
}

fn edit(edit: &Value) -> Option<AskEdit> {
    let edit = edit.as_object()?;
    // A field nobody shows would run unseen.
    if edit.len() != 2 {
        return None;
    }
    Some(AskEdit {
        old: visible(edit.get("oldText")?.as_str()?),
        new: visible(edit.get("newText")?.as_str()?),
    })
}

/// Whether nothing is there now. Any doubt is a no.
fn is_new(question: &Question) -> bool {
    question.real.as_ref().is_some_and(|real| {
        std::fs::symlink_metadata(real)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    })
}

/// What the file holds now, for a comparison.
fn before(folder: &Path, question: &Question, notes: &mut Vec<String>) -> Option<String> {
    let real = question.real.as_ref()?;
    // `symlink_metadata` does not follow, and a canonical path has no link.
    let meta = std::fs::symlink_metadata(real).ok()?;
    let mut why_not = |why: &str| {
        notes.push(format!("This replaces a file that is there now, {why}."));
        None
    };
    if !folders::holds(folder, real) {
        return why_not("which is not shown because it is outside the project's folder");
    }
    if meta.len() > BEFORE_BYTES {
        return why_not("which is too long to be shown");
    }
    let mut text = String::new();
    let read = std::fs::File::open(real).map(|f| f.take(BEFORE_BYTES).read_to_string(&mut text));
    match read {
        Ok(Ok(_)) => Some(visible(&text)),
        _ => why_not("which could not be read as text"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn question(tool: &str, input: Value, real: Option<&Path>) -> Question {
        Question {
            key: "k".into(),
            call: "c".into(),
            tool: tool.into(),
            input,
            real: real.map(Path::to_path_buf),
            notes: Vec::new(),
        }
    }

    #[test]
    fn only_reading_inside_the_folder_goes_unasked() {
        let root = crate::agent_sessions::tests::scratch("rule");
        let app = root.join("app");
        std::fs::create_dir_all(&app).unwrap();
        for file in ["app/a", "secret"] {
            std::fs::write(root.join(file), "x").unwrap();
        }
        std::os::unix::fs::symlink(root.join("secret"), app.join("link")).unwrap();
        let asks = |tool: &str, real: Option<&Path>| {
            needs_answer(&app, &question(tool, json!({"path": "a"}), real))
        };
        let inside = app.join("a");
        assert!(!asks("read", Some(&inside)));
        for tool in ["write", "edit", "bash", "Read", "read2", ""] {
            assert!(asks(tool, Some(&inside)), "{tool}");
        }
        for real in [
            app.join("link"),
            root.join("secret"),
            app.join("../app/a"),
            app.join("new"),
        ] {
            assert!(asks("read", Some(&real)), "{}", real.display());
        }
        assert!(asks("read", None));
    }

    #[test]
    fn only_a_path_with_nothing_at_it_is_a_new_file() {
        let root = crate::agent_sessions::tests::scratch("new-file");
        let app = root.join("app");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::write(app.join("small"), "x").unwrap();
        std::fs::write(app.join("long"), "x".repeat(BEFORE_BYTES as usize + 1)).unwrap();
        std::fs::write(root.join("outside"), "x").unwrap();
        let written = |real: Option<&Path>| {
            let input = json!({"path": "a", "content": "y"});
            let card = card("id".into(), &app, &question("write", input, real));
            match card.what {
                AskWhat::Write {
                    before, new_file, ..
                } => (before.is_some(), new_file),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(written(Some(&app.join("none"))), (false, true));
        assert_eq!(written(Some(&app.join("small"))), (true, false));
        for real in [app.join("long"), root.join("outside"), app.join("small/x")] {
            assert_eq!(written(Some(&real)), (false, false), "{}", real.display());
        }
        assert_eq!(written(None), (false, false));
        // A history from before the field does not claim it.
        let old = json!({"kind": "write", "path": "a", "content": "y", "before": null});
        let AskWhat::Write { new_file, .. } = serde_json::from_value(old).unwrap() else {
            panic!()
        };
        assert!(!new_file);
    }

    #[test]
    fn a_card_shows_the_whole_command_and_every_field() {
        let folder = Path::new("/");
        let long = format!("echo {} ; \u{202e}rm x", "a".repeat(100_000));
        let card = card(
            "id".into(),
            folder,
            &question(
                "bash",
                json!({"command": long, "timeout": 5, "\u{200b}x": "y\r"}),
                None,
            ),
        );
        let AskWhat::Command { command } = &card.what else {
            panic!("{card:?}")
        };
        assert!(command.ends_with("a ; ⟦U+202E⟧rm x") && command.len() > 100_000);
        assert_eq!(
            card.notes,
            [
                "It also says timeout = 5.",
                "It also says ⟦U+200B⟧x = \"y\\r\"."
            ]
        );
        assert!(!card.input.contains('\u{202e}') && card.input.contains("⟦U+202E⟧rm x"));
    }

    /// What a program is given stands in its own order. A file's text is
    /// left as it is written.
    #[test]
    fn right_to_left_letters_are_marked_where_the_order_counts() {
        let of = |tool: &str, input: Value| {
            card("id".into(), Path::new("/"), &question(tool, input, None))
        };
        let bash = of("bash", json!({"command": "echo א > 1 && 2 ב"}));
        let AskWhat::Command { command } = &bash.what else {
            panic!("{bash:?}")
        };
        assert_eq!(command, "echo ⟦U+05D0⟧ > 1 && 2 ⟦U+05D1⟧");
        assert!(!bash.input.contains('א'));
        let write = of("write", json!({"path": "/א/1", "content": "שלום"}));
        let AskWhat::Write { path, content, .. } = &write.what else {
            panic!("{write:?}")
        };
        assert_eq!((path.as_str(), content.as_str()), ("/⟦U+05D0⟧/1", "שלום"));
    }

    /// An input in a shape that is not the tool's is shown as it is, and
    /// not as the part of it that was understood.
    #[test]
    fn what_is_not_understood_is_shown_as_json() {
        let edits = json!({"path": "/a", "edits": [{"oldText": "a", "newText": "b", "x": 1}]});
        for (tool, input) in [
            ("bash", json!({"command": ["ls"]})),
            ("write", json!({"path": "/a"})),
            ("edit", edits),
            ("teleport", json!({"path": "/a"})),
        ] {
            let card = card(
                "id".into(),
                Path::new("/"),
                &question(tool, input.clone(), None),
            );
            assert_eq!(card.what, AskWhat::Other, "{tool}");
            assert_eq!(card.input, input.to_string());
        }
    }

    #[test]
    fn a_write_says_what_it_replaces_and_where() {
        let root = crate::agent_sessions::tests::scratch("card");
        let app = root.join("app");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::write(app.join("a"), "old\u{200b}").unwrap();
        std::fs::write(app.join("big"), vec![b'x'; BEFORE_BYTES as usize + 1]).unwrap();
        std::fs::write(app.join("bytes"), [0xff, 0xfe]).unwrap();
        std::fs::write(root.join("b"), "private").unwrap();
        let write = |real: &Path| {
            let input = json!({"path": real.to_str().unwrap(), "content": "new"});
            let card = card("id".into(), &app, &question("write", input, Some(real)));
            let AskWhat::Write { before, .. } = card.what else {
                panic!("not a write")
            };
            (before, card.notes.join(" "))
        };
        assert_eq!(
            write(&app.join("a")),
            (Some("old⟦U+200B⟧".into()), String::new())
        );
        assert_eq!(write(&app.join("new")), (None, String::new()));
        assert!(write(&app.join("big")).1.contains("too long"));
        assert!(write(&app.join("bytes")).1.contains("as text"));
        let (before, notes) = write(&root.join("b"));
        assert!(before.is_none() && notes.contains("outside"), "{notes}");
    }
}
