//! One tool call of Claude Code's: what a page is shown of it, and whether
//! it will do just that.
//!
//! Claude Code asks once it has checked a call itself, with the path made
//! absolute and the texts as it will write them. It differs from what it
//! says in two cases only. A path may lead elsewhere through a link, and a
//! text that is not in a file may be taken for one with other quotes, which
//! changes the new text's quotes too.
//!
//! Its own check comes before the question, so it tells the model whether a
//! file is there, also outside the folder. So does the refusal here of a path
//! that leads nowhere certain.

use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::agent_sessions::folders;

/// More than Claude Code takes for a changed input is refused by it.
const CHANGED_BYTES: usize = 30_000;
const LINE_END: &str = "If this text is at the end of a line, Claude Code takes out the line end \
                        as well.";
const MIXED: &str = "Some lines of this file end in CRLF and some in LF. Those that this edit \
                     touches will end in LF.";
/// A file that is longer is not edited here.
const FILE_BYTES: u64 = 32 * 1024 * 1024;

/// A call under the names that all agents' calls have in a session.
pub(super) fn shared(tool: &str, input: &Value) -> (String, Value) {
    let named = |tool: &str| (tool.to_string(), input.clone());
    let mut fields: Map<String, Value> = match (tool, input.as_object()) {
        ("Bash", _) => return named("bash"),
        ("Read" | "Edit", Some(fields)) => fields.clone(),
        _ => return named(tool),
    };
    if let Some(path) = fields.remove("file_path") {
        fields.insert("path".into(), path);
    }
    if tool == "Read" {
        return ("read".into(), fields.into());
    }
    // It is always there, and says something only when it is not `false`.
    if fields.get("replace_all") == Some(&json!(false)) {
        fields.remove("replace_all");
    }
    if let (Some(old), Some(new)) = (fields.remove("old_string"), fields.remove("new_string")) {
        fields.insert("edits".into(), json!([{"oldText": old, "newText": new}]));
        return ("edit".into(), fields.into());
    }
    named("edit")
}

/// A call that may be asked about.
#[derive(Debug)]
pub(super) struct Looked {
    /// See [`super::super::protocol::Question::real`].
    pub real: Option<PathBuf>,
    pub notes: Vec<String>,
    /// To run in place of what was asked, when a path is a link.
    pub instead: Option<Value>,
    old: Option<String>,
}

/// Looks at a call before anyone is asked. An error is for the model: such a
/// call is refused, since it would not do what a question could show.
pub(super) fn look(folder: &Path, tool: &str, input: &Value) -> Result<Looked, String> {
    let mut looked = Looked {
        real: None,
        notes: Vec::new(),
        instead: None,
        old: None,
    };
    if !matches!(tool, "Read" | "Edit") {
        return Ok(looked);
    }
    let field = |name: &str| input[name].as_str().ok_or(format!("{name} is not a text"));
    let path = Path::new(field("file_path")?);
    let real = folders::lead(path)
        .ok_or_else(|| format!("{} is not a path that leads to a file", path.display()))?;
    let inside = real.starts_with(folder);
    if path != real {
        // Of a file elsewhere nothing is told before the user has said yes.
        if inside {
            return Err(format!(
                "{} is the file {}. Use that path.",
                path.display(),
                real.display()
            ));
        }
        let mut instead = input.clone();
        instead["file_path"] = json!(real);
        if instead.to_string().len() > CHANGED_BYTES {
            return Err("This path is a link, and the edit is too long for one.".into());
        }
        looked.instead = Some(instead);
    }
    if tool == "Read" {
        if inside && real.symlink_metadata().is_err() {
            return Err(format!("There is no file {}", real.display()));
        }
    } else {
        let old = field("old_string")?;
        let whole_line = field("new_string")?.is_empty() && !old.ends_with('\n');
        if inside {
            let held = exact(&real, old)?;
            if whole_line && held.text.contains(&format!("{}\n", lines(old))) {
                looked.notes.push(
                    "Claude Code takes out the end of the line after this text as well.".into(),
                );
            }
            if held.mixed {
                looked.notes.push(MIXED.into());
            }
        } else if whole_line {
            // Whether it is, is not told before the user has said yes.
            looked.notes.push(LINE_END.into());
        }
        looked.old = Some(old.to_string());
    }
    looked.real = Some(real);
    Ok(looked)
}

/// Looks again once there is a yes, which is for what was shown.
pub(super) fn is_as_shown(looked: &Looked) -> Result<(), String> {
    let Some(real) = &looked.real else {
        return Ok(());
    };
    if folders::lead(real).as_ref() != Some(real) {
        return Err("This changed after it was allowed, so it was not run.".into());
    }
    match &looked.old {
        Some(old) => exact(real, old).map(|_| ()),
        None => Ok(()),
    }
}

/// Claude Code reads a file and the old text this way too.
fn lines(text: &str) -> String {
    text.replace("\r\n", "\n")
}

/// A file's text.
struct Held {
    /// With LF at the end of each line.
    text: String,
    /// Its lines do not all end alike.
    mixed: bool,
}

/// What the file holds, when `old` is in it just as it is written. No text
/// at all is for a file that is not there yet, or is empty.
fn exact(real: &Path, old: &str) -> Result<Held, String> {
    if old.is_empty() && real.symlink_metadata().is_err() {
        return Ok(Held {
            text: String::new(),
            mixed: false,
        });
    }
    let cannot = |why: String| format!("{} cannot be edited: {why}", real.display());
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(real)
        .map_err(|e| cannot(e.to_string()))?;
    let meta = file.metadata().map_err(|e| cannot(e.to_string()))?;
    if !meta.is_file() || meta.len() > FILE_BYTES {
        return Err(cannot("it is not a file, or too long".into()));
    }
    let mut held = String::new();
    let read = file.take(FILE_BYTES).read_to_string(&mut held);
    read.map_err(|_| cannot("it is not text in UTF-8".into()))?;
    let crlf = held.matches("\r\n").count();
    let mixed = crlf > 0 && crlf < held.matches('\n').count();
    let text = lines(&held);
    if (old.is_empty() && !text.is_empty()) || !text.contains(&lines(old)) {
        return Err(format!(
            "old_string is not in {} exactly as written, so nothing was changed. Read the file \
             again and copy the text as it is there, with its own dashes, quotes and spaces.",
            real.display()
        ));
    }
    Ok(Held { text, mixed })
}
