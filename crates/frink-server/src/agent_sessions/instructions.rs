//! The file in which a project tells agents how to work on it.
//!
//! An agent's program would read it by itself, through any link and from
//! every folder above as well, and nobody would be asked. So it is told not
//! to, and the server reads the one in the session's folder, under the rule
//! that holds for every file read without a question ([`super::ask`]).

use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use super::folders;

/// The first that is there is the one.
const NAMES: &[&str] = &["AGENTS.override.md", "AGENTS.md", "CLAUDE.md"];
pub(super) const BYTES: u64 = 64 * 1024;

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Instructions {
    pub text: Option<String>,
    /// What was left out and why, in sentences.
    pub notices: Vec<String>,
}

pub(super) fn of(folder: &Path) -> Instructions {
    let mut out = Instructions::default();
    for name in NAMES {
        let path = folder.join(name);
        if path.symlink_metadata().is_err() {
            continue;
        }
        match read(folder, &path) {
            Ok(text) => {
                out.text = Some(format!("The project's {name} says:\n\n{text}"));
                break;
            }
            Err(why) => out
                .notices
                .push(format!("The model was not given {name}: {why}.")),
        }
    }
    out
}

fn read(folder: &Path, path: &Path) -> Result<String, String> {
    if !folders::holds(folder, path) {
        return Err("it is a link, or no file of exactly this name".into());
    }
    let mut bytes = Vec::new();
    let file = open(path).map_err(|e| e.to_string())?;
    file.take(BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > BYTES {
        return Err(format!("it has more than {BYTES} bytes"));
    }
    String::from_utf8(bytes).map_err(|_| "it is not text".into())
}

/// It may have become a link since it was looked at, or a pipe that nobody
/// writes to.
fn open(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_real_file_of_the_folder_itself_is_read() {
        let root = crate::agent_sessions::tests::scratch("instructions");
        let app = root.join("app");
        std::fs::create_dir(&app).unwrap();
        std::fs::write(root.join("secret"), "PRIVATE").unwrap();
        // The folder above has one too.
        std::fs::write(root.join("AGENTS.md"), "PRIVATE").unwrap();
        assert_eq!(of(&app), Instructions::default());

        for name in ["AGENTS.override.md", "AGENTS.md"] {
            std::os::unix::fs::symlink("../secret", app.join(name)).unwrap();
        }
        assert!(open(&app.join("AGENTS.md")).is_err(), "it became a link");
        let found = of(&app);
        assert_eq!(found.text, None);
        assert_eq!(found.notices.len(), 2, "{found:?}");
        std::fs::write(app.join("CLAUDE.md"), "be kind").unwrap();
        let found = of(&app).text.unwrap();
        assert_eq!(found, "The project's CLAUDE.md says:\n\nbe kind");

        std::fs::remove_file(app.join("AGENTS.md")).unwrap();
        std::fs::write(app.join("AGENTS.md"), "x".repeat(BYTES as usize)).unwrap();
        assert!(of(&app).text.unwrap().contains("AGENTS.md"));
        std::fs::write(app.join("AGENTS.md"), "x".repeat(BYTES as usize + 1)).unwrap();
        let found = of(&app);
        assert!(found.text.unwrap().contains("CLAUDE.md"));
        assert!(found.notices[1].contains("65536 bytes"));
    }
}
