//! What an agent inherits from the server: the names below and no other.
//!
//! The server's own environment may hold its API key, cloud keys and tokens.
//! A list of what to take out is always one name short, so this is the list
//! of what may stay.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

const PASSED: &[&str] = &["HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR"];

/// The part of `env` an agent gets.
pub(super) fn passed(env: impl Iterator<Item = (OsString, OsString)>) -> Vec<(OsString, OsString)> {
    env.filter_map(|(name, value)| {
        let known = name.to_str()?;
        if known == "PATH" {
            return Some((name, absolute(&value)));
        }
        (PASSED.contains(&known) || known.starts_with("LC_")).then_some((name, value))
    })
    .collect()
}

/// `PATH` without the entries that depend on the folder a program is in: an
/// agent is in the project's, whose files are not to stand for `git`.
fn absolute(path: &OsStr) -> OsString {
    let kept = std::env::split_paths(path).filter(|dir| dir.is_absolute());
    std::env::join_paths(kept).unwrap_or_default()
}

/// The program `name` in the `PATH` of `env`.
pub(super) fn find(name: &str, env: &[(OsString, OsString)]) -> Option<PathBuf> {
    let (_, path) = env.iter().find(|(name, _)| name == "PATH")?;
    std::env::split_paths(path)
        .map(|dir| dir.join(name))
        .find(|path| runs(path))
}

fn runs(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_names_pass() {
        let env = [
            ("PATH", "/bin:.::rel/bin:/usr/bin"),
            ("HOME", "/home/me"),
            ("LC_ALL", "C"),
            ("LANG", "C"),
            ("FRINK_API_KEY", "k"),
            ("ANTHROPIC_API_KEY", "k"),
            ("GITHUB_TOKEN", "k"),
            ("HF_TOKEN", "k"),
            ("AWS_SECRET_ACCESS_KEY", "k"),
            ("NODE_OPTIONS", "--require ./x.js"),
            ("BASH_ENV", "x"),
            ("LD_PRELOAD", "x"),
            ("home", "x"),
            ("SOMETHING_NEW", "x"),
        ];
        let env = env.map(|(k, v)| (k.into(), v.into()));
        let passed: Vec<_> = passed(env.into_iter())
            .into_iter()
            .map(|(k, v)| (k.into_string().unwrap(), v.into_string().unwrap()))
            .collect();
        let wanted = [
            ("PATH", "/bin:/usr/bin"),
            ("HOME", "/home/me"),
            ("LC_ALL", "C"),
            ("LANG", "C"),
        ];
        assert_eq!(passed, wanted.map(|(k, v)| (k.to_string(), v.to_string())));
    }
}
