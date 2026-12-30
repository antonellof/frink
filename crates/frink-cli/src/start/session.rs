//! The agent's process, and the folder of files it reads.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use frink_server::agents::Launch;

use super::{hold, signals};

/// The program `name` in `PATH`.
pub(super) fn find_program(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(name))
        .find(|path| runs(path))
}

#[cfg(unix)]
fn runs(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn runs(path: &Path) -> bool {
    path.is_file()
}

/// The first number of what `--version` prints.
pub(super) fn major_version(program: &Path) -> Option<u32> {
    let out = Command::new(program).arg("--version").output().ok()?;
    major_in(&String::from_utf8_lossy(&out.stdout))
}

fn major_in(text: &str) -> Option<u32> {
    text.split_whitespace().find_map(|word| {
        let (major, _) = word.trim_start_matches('v').split_once('.')?;
        major.parse().ok()
    })
}

/// A folder for one session's files, for this user alone. It goes with
/// the session, and a crashed session's goes with the next one.
pub(super) struct Folder(PathBuf);

impl Folder {
    pub(super) fn new(state: &Path) -> Result<Self> {
        let all = state.join("sessions");
        hold::private_dir(&all)?;
        for entry in std::fs::read_dir(&all).into_iter().flatten().flatten() {
            let pid = entry.file_name().to_str().and_then(|n| n.parse().ok());
            if pid.is_some_and(|pid| !hold::alive(pid)) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        let dir = all.join(std::process::id().to_string());
        let _ = std::fs::remove_dir_all(&dir);
        hold::private_dir(&dir)?;
        Ok(Folder(dir))
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs the agent in this terminal and folder, and gives its exit code.
pub(super) fn run(program: &Path, launch: &Launch, dir: &Folder) -> Result<i32> {
    for file in &launch.files {
        hold::private_file(&dir.path().join(file.name))?.write_all(file.contents.as_bytes())?;
    }
    let mut command = Command::new(program);
    command.args(&launch.args);
    for name in &launch.env_remove {
        command.env_remove(name);
    }
    if super::hold::rayon_threads_are_ours() {
        command.env_remove("RAYON_NUM_THREADS");
    }
    command.envs(launch.env.iter().map(|(name, value)| (name, value)));
    let mut child = command
        .spawn()
        .with_context(|| format!("starting {}", program.display()))?;
    signals::pass_on_to(child.id());
    let status = child.wait();
    signals::pass_on_to_nobody();
    Ok(exit_code(status?))
}

/// The code a shell would give: 128 and the signal, for one that ended it.
fn exit_code(status: std::process::ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    status.code().unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_major_version_is_read_from_what_programs_print() {
        assert_eq!(major_in("2.0.14\n"), Some(2));
        assert_eq!(major_in("opencode v1.18.3"), Some(1));
        assert_eq!(major_in("unknown"), None);
    }
}
