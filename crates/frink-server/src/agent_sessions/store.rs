//! The sessions' folders: `<cache>/agents/<id>/`, for the user's eyes only.

use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

const ABOUT: &str = "session.json";
const ID_BYTES: usize = 16;

/// What is known of a session besides its events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct About {
    pub agent: String,
    pub folder: String,
    pub title: String,
    pub created: u64,
    /// The program's own name for the conversation.
    pub resume: Option<String>,
}

/// The folder of all sessions, held by one server at a time: two would each
/// number the events of one history.
#[derive(Debug)]
pub(super) struct Store {
    /// Canonical.
    root: PathBuf,
    _lock: File,
}

impl Store {
    pub(super) fn open(cache: &Path) -> Result<Self, String> {
        let root = cache.join("agents");
        let failed = |e: io::Error| format!("{}: {e}", root.display());
        std::fs::create_dir_all(cache).map_err(failed)?;
        private_dir(&root).map_err(failed)?;
        let root = root.canonicalize().map_err(failed)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(root.join("lock"))
            .map_err(failed)?;
        // One that has just stopped may still hold it for a moment, in a
        // child it was starting.
        let mut tries = 0;
        while lock.try_lock().is_err() {
            tries += 1;
            if tries > 20 {
                return Err(format!(
                    "another server with --agent-dir keeps its sessions in {}. Stop it, or give \
                     this one another FRINK_CACHE",
                    root.display()
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        Ok(Store { root, _lock: lock })
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    /// A new session's id and folder.
    pub(super) fn create(&self, about: &About) -> io::Result<(String, PathBuf)> {
        let id = super::secret::random_hex(ID_BYTES)?;
        let dir = self.root.join(&id);
        DirBuilder::new().mode(0o700).create(&dir)?;
        save(&dir, about)?;
        Ok((id, dir))
    }

    /// Every session that is there. A folder that is not one is passed over.
    pub(super) fn load(&self) -> io::Result<Vec<(String, PathBuf, About)>> {
        let mut out = Vec::new();
        for entry in std::fs::read_dir(&self.root)? {
            let name = entry?.file_name();
            let Some(id) = name.to_str() else { continue };
            let Some(dir) = self.dir(id) else { continue };
            let about = std::fs::read(dir.join(ABOUT)).ok();
            if let Some(about) = about.and_then(|text| serde_json::from_slice(&text).ok()) {
                out.push((id.to_string(), dir, about));
            }
        }
        Ok(out)
    }

    /// The folder of that session, when the id is one and the folder is
    /// really here and not a link to another place.
    fn dir(&self, id: &str) -> Option<PathBuf> {
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if id.len() != 2 * ID_BYTES || !id.bytes().all(hex) {
            return None;
        }
        let dir = self.root.join(id);
        let real = dir.canonicalize().ok()?;
        (real == dir && real.is_dir()).then_some(dir)
    }

    /// Removes that session's folder and nothing else. A link inside it goes
    /// and what it leads to stays.
    pub(super) fn remove(&self, id: &str) -> io::Result<()> {
        let dir = self.dir(id).ok_or(io::ErrorKind::NotFound)?;
        std::fs::remove_dir_all(dir)
    }
}

pub(super) fn save(dir: &Path, about: &About) -> io::Result<()> {
    write_private(dir, ABOUT, &serde_json::to_vec(about)?)
}

/// Writes a file whole or not at all, readable by the user alone.
pub(super) fn write_private(dir: &Path, name: &str, contents: &[u8]) -> io::Result<()> {
    write(dir, name, contents, 0o600)
}

/// The same for a program.
pub(super) fn write_program(dir: &Path, name: &str, contents: &[u8]) -> io::Result<()> {
    write(dir, name, contents, 0o700)
}

fn write(dir: &Path, name: &str, contents: &[u8], mode: u32) -> io::Result<()> {
    let part = dir.join(format!("{name}.part"));
    match std::fs::remove_file(&part) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(mode)
        .open(&part)?;
    file.write_all(contents)?;
    std::fs::rename(part, dir.join(name))
}

fn private_dir(dir: &Path) -> io::Result<()> {
    match DirBuilder::new().mode(0o700).create(dir) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
        }
        made => made,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn about() -> About {
        About {
            agent: "pi".into(),
            folder: "/x".into(),
            title: "t".into(),
            created: 1,
            resume: None,
        }
    }

    #[test]
    fn only_a_sessions_own_folder_is_removed() {
        let root = crate::agent_sessions::tests::scratch("store");
        let store = Store::open(&root).unwrap();
        let (id, dir) = store.create(&about()).unwrap();
        let (other, _) = store.create(&about()).unwrap();
        let outside = root.join("outside");
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("kept"), "x").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
        // An id of the right form that is a link out.
        let linked = "a".repeat(32);
        std::os::unix::fs::symlink(&outside, store.root().join(&linked)).unwrap();

        let upper = id.to_uppercase();
        let around = format!("{id}/../{other}");
        for bad in [
            "",
            ".",
            "..",
            "../outside",
            "lock",
            "/",
            &around,
            &linked,
            &"f".repeat(32),
        ] {
            assert!(store.remove(bad).is_err(), "{bad:?}");
        }
        if upper != id {
            assert!(store.remove(&upper).is_err());
        }
        store.remove(&id).unwrap();
        assert!(!dir.exists() && outside.join("kept").exists());
        let left: Vec<_> = store.load().unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!((&left[0].0, &left[0].2), (&other, &about()));
    }

    #[test]
    fn the_folder_is_private_and_one_servers() {
        let root = crate::agent_sessions::tests::scratch("private");
        let store = Store::open(&root).unwrap();
        let (_, dir) = store.create(&about()).unwrap();
        write_private(&dir, "gate", b"1").unwrap();
        write_private(&dir, "gate", b"2").unwrap();
        assert_eq!(std::fs::read(dir.join("gate")).unwrap(), b"2");
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(store.root()), mode(&dir)), (0o700, 0o700));
        assert_eq!(
            (mode(&dir.join("gate")), mode(&dir.join(ABOUT))),
            (0o600, 0o600)
        );
        assert!(Store::open(&root).unwrap_err().contains("FRINK_CACHE"));
        drop(store);
        Store::open(&root).unwrap();
    }
}
