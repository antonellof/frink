//! How sessions share a server, and how it ends with the last of them.
//!
//! The server runs with `--exit-on-stdin-close`, and its standard input
//! is a named pipe that every session holds open for writing. When the
//! last one closes, the server reads the end of its input and stops. The
//! kernel closes the pipe of a process however it ends, so this needs
//! nobody to clean up after a crash or a closed terminal.
//!
//! Each port has a folder with the pipe, the log, a note on the server,
//! and a lock that keeps two sessions from starting one each.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::signals;

/// The folder of one port.
pub(super) struct Place(PathBuf);

/// The server that `frink start` last started on a port.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Note {
    pub(super) pid: u32,
    /// Whether it stops with its last session.
    pub(super) shared: bool,
    /// The options it was given.
    pub(super) options: Vec<String>,
}

/// A session's share in a server. Dropped, or lost with the process, it
/// gives the share back.
pub(super) struct Share(#[allow(dead_code)] File);

impl Place {
    pub(super) fn new(state: &Path, port: u16) -> Result<Self> {
        let dir = state.join(port.to_string());
        private_dir(state)?;
        private_dir(&dir)?;
        Ok(Place(dir))
    }

    pub(super) fn log(&self) -> PathBuf {
        self.0.join("server.log")
    }

    fn pipe(&self) -> PathBuf {
        self.0.join("sessions.pipe")
    }

    fn note_path(&self) -> PathBuf {
        self.0.join("server.json")
    }

    /// Waits for another session that is starting a server on this port.
    pub(super) fn lock(&self) -> Result<File> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.0.join("lock"))?;
        let mut told = false;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(TryLockError::Error(e)) => return Err(e).context("locking the port's folder"),
                Err(TryLockError::WouldBlock) => {}
            }
            if !std::mem::replace(&mut told, true) {
                super::say("waiting for the server another session is starting");
            }
            if signals::interrupted() {
                bail!("interrupted");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub(super) fn note(&self) -> Option<Note> {
        let text = std::fs::read(self.note_path()).ok()?;
        let note: Value = serde_json::from_slice(&text).ok()?;
        let words = note["options"].as_array()?.iter();
        Some(Note {
            pid: u32::try_from(note["pid"].as_u64()?).ok()?,
            shared: note["shared"].as_bool()?,
            options: words
                .map(|w| w.as_str().map(str::to_string))
                .collect::<Option<_>>()?,
        })
    }

    pub(super) fn write_note(&self, note: &Note) -> Result<()> {
        let text = json!({"pid": note.pid, "shared": note.shared, "options": note.options});
        private_file(&self.note_path())?.write_all(text.to_string().as_bytes())?;
        Ok(())
    }

    /// A new pipe: the server's end, and this session's share.
    #[cfg(unix)]
    pub(super) fn new_pipe(&self) -> Result<(Stdio, Share)> {
        use std::os::fd::AsRawFd;
        use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};

        let path = self.pipe();
        let _ = std::fs::remove_file(&path);
        let name = std::ffi::CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: `name` is a NUL-terminated string that outlives the call.
        if unsafe { libc::mkfifo(name.as_ptr(), 0o600) } != 0 {
            return Err(std::io::Error::last_os_error())
                .with_context(|| format!("making {}", path.display()));
        }
        // Without O_NONBLOCK this would wait for a writer.
        let read = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&path)?;
        let share = Share(OpenOptions::new().write(true).open(&path)?);
        // The server waits on it, so it must block again.
        // SAFETY: the descriptor is open, and F_SETFL takes an integer.
        if unsafe { libc::fcntl(read.as_raw_fd(), libc::F_SETFL, 0) } != 0 {
            return Err(std::io::Error::last_os_error()).context("preparing the server's input");
        }
        Ok((read.into(), share))
    }

    #[cfg(not(unix))]
    pub(super) fn new_pipe(&self) -> Result<(Stdio, Share)> {
        bail!(
            "a server that stops with its last session needs a Unix system. Add --keep, or run \
             `frink serve` and use --join"
        )
    }

    /// A share in the server that reads this pipe, or `None` when no
    /// process does any more.
    #[cfg(unix)]
    pub(super) fn share(&self) -> Option<Share> {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(self.pipe())
            .ok()
            .map(Share)
    }

    #[cfg(not(unix))]
    pub(super) fn share(&self) -> Option<Share> {
        None
    }
}

/// Makes a folder that only this user can look into.
pub(super) fn private_dir(dir: &Path) -> Result<()> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .create(dir)
        .with_context(|| format!("making {}", dir.display()))
}

/// A new, empty file that only this user can read.
pub(super) fn private_file(path: &Path) -> Result<File> {
    let _ = std::fs::remove_file(path);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
        .open(path)
        .with_context(|| format!("writing {}", path.display()))
}

/// Whether a process has this number.
#[cfg(unix)]
pub(super) fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 is sent to nobody; it only asks.
    let there = pid > 0 && unsafe { libc::kill(pid, 0) } == 0;
    there || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
pub(super) fn alive(_: i32) -> bool {
    true
}

/// Whether `RAYON_NUM_THREADS` is this process's own doing.
pub(super) fn rayon_threads_are_ours() -> bool {
    crate::RAYON_THREADS_SET_HERE.load(std::sync::atomic::Ordering::Relaxed)
}
