//! The folders a session may be in, and what counts as inside one.
//!
//! Every comparison is of canonical paths, component by component: a link
//! or a `..` is resolved first, and `/work/app2` is not inside `/work/app`.

use std::path::{Path, PathBuf};

/// The folders named with `--agent-dir`, canonical.
#[derive(Debug)]
pub(super) struct Folders(Vec<PathBuf>);

impl Folders {
    /// `home` and `state` hold what an agent must not read unasked, and a
    /// file inside a session's folder is read without a question.
    pub(super) fn new(
        named: &[PathBuf],
        home: Option<&Path>,
        state: &Path,
    ) -> Result<Self, String> {
        let private = [home.map(Path::to_path_buf), Some(state.to_path_buf())];
        let private: Vec<PathBuf> = private
            .into_iter()
            .flatten()
            .filter_map(|p| p.canonicalize().ok())
            .collect();
        let mut out = Vec::new();
        for path in named {
            let real = folder(path).map_err(|e| format!("--agent-dir {}: {e}", path.display()))?;
            if let Some(held) = private.iter().find(|p| p.starts_with(&real)) {
                return Err(format!(
                    "--agent-dir {}: it holds {}, and an agent reads the files of its folder \
                     without asking. Name the project's own folder",
                    path.display(),
                    held.display()
                ));
            }
            out.push(real);
        }
        Ok(Folders(out))
    }

    pub(super) fn named(&self) -> &[PathBuf] {
        &self.0
    }

    /// The canonical form of a folder that is one of these or below one.
    pub(super) fn admit(&self, asked: &str) -> Result<PathBuf, String> {
        // Whether it exists is not told for one that is not allowed.
        let refusal = || {
            format!(
                "{asked:?} is not a folder below one that the server was given with --agent-dir"
            )
        };
        let asked = Path::new(asked);
        if !asked.is_absolute() {
            return Err(refusal());
        }
        let real = folder(asked).map_err(|_| refusal())?;
        if self.0.iter().any(|named| real.starts_with(named)) {
            Ok(real)
        } else {
            Err(refusal())
        }
    }
}

fn folder(path: &Path) -> Result<PathBuf, String> {
    let real = path.canonicalize().map_err(|e| e.to_string())?;
    if !real.is_dir() {
        return Err("it is not a folder".into());
    }
    if real.to_str().is_none() {
        return Err("its name is not UTF-8".into());
    }
    Ok(real)
}

/// Whether `path` is canonical and names an existing file inside `folder`,
/// which is canonical too.
pub(super) fn holds(folder: &Path, path: &Path) -> bool {
    path.canonicalize()
        .is_ok_and(|real| real == path && real.starts_with(folder) && real.is_file())
}

/// Where `path` leads, links resolved. One that does not exist yet is placed
/// in its nearest folder that does. `None` when that is not certain.
pub(super) fn lead(path: &Path) -> Option<PathBuf> {
    if !path.is_absolute() {
        return None;
    }
    let mut at = path;
    let mut rest = Vec::new();
    loop {
        match at.symlink_metadata() {
            Ok(_) => {
                // A link to nothing has no canonical form.
                let real = at.canonicalize().ok()?;
                return Some(rest.iter().rev().fold(real, |real, name| real.join(name)));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return None,
        }
        // `None` for a `..` as well.
        rest.push(at.file_name()?);
        at = at.parent()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_really_below_a_named_folder_is_admitted() {
        let root = crate::agent_sessions::tests::scratch("folders");
        for dir in ["app/sub", "app2", "home/.ssh", "state"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        std::fs::write(root.join("app/file"), "x").unwrap();
        std::os::unix::fs::symlink(root.join("app2"), root.join("app/out")).unwrap();
        std::os::unix::fs::symlink(root.join("app/sub"), root.join("in")).unwrap();
        let (home, state) = (root.join("home"), root.join("state"));
        let new = |named: &str| Folders::new(&[root.join(named)], Some(&home), &state);
        let folders = new("app").unwrap();
        let admit = |path: &str| folders.admit(root.join(path).to_str().unwrap());

        assert_eq!(admit("app").unwrap(), root.join("app"));
        assert_eq!(admit("app/sub/..").unwrap(), root.join("app"));
        assert_eq!(admit("in").unwrap(), root.join("app/sub"));
        for path in [
            "app2",
            "app/../app2",
            "app/out",
            "app/file",
            "app/none",
            "",
            "home",
        ] {
            assert!(admit(path).is_err(), "{path}");
        }
        assert!(folders.admit("app").is_err() && folders.admit("").is_err());

        // A folder with the user's own in it, or the server's.
        for wide in ["", "home", "state", "none", "app/file"] {
            assert!(new(wide).is_err(), "{wide:?}");
        }
    }

    #[test]
    fn a_link_out_of_the_folder_is_not_inside_it() {
        let root = crate::agent_sessions::tests::scratch("holds");
        std::fs::create_dir_all(root.join("app")).unwrap();
        for file in ["app/a", "secret"] {
            std::fs::write(root.join(file), "x").unwrap();
        }
        std::os::unix::fs::symlink(root.join("secret"), root.join("app/link")).unwrap();
        let app = root.join("app");
        assert!(holds(&app, &root.join("app/a")));
        for path in ["app/link", "secret", "app/../app/a", "app/none", "app"] {
            assert!(!holds(&app, &root.join(path)), "{path}");
        }
    }
}
