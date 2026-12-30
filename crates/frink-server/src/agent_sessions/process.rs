//! An agent's process, and all that it starts.
//!
//! It leads a process group of its own, and [`Kin`] knows the groups that
//! were made below it. All of them end with the session, however the
//! program itself ended. What can still escape is listed there.

use std::ffi::OsString;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

use super::kin::Kin;

/// How much of stderr is kept, from its end.
const STDERR_BYTES: usize = 8 * 1024;
/// What a program that has ended may still have in its pipe is read for so
/// long. One it started may hold the pipe open for ever.
const REST_WITHIN: Duration = Duration::from_secs(1);
/// A program that reads nothing for so long is stuck.
const WRITE_WITHIN: Duration = Duration::from_secs(10);
/// How often what still runs is looked for at the end.
const LOOK_EVERY: Duration = Duration::from_millis(20);
/// After a SIGKILL there is only the kernel to wait for.
const KILLED_WITHIN: Duration = Duration::from_secs(1);

pub(super) struct Process {
    child: Child,
    /// `None` once all of them have ended.
    kin: Option<Kin>,
    stdin: ChildStdin,
    stderr: Arc<Mutex<Vec<u8>>>,
    /// One line, or why there will be no more. Closed at the end of stdout.
    lines: mpsc::Receiver<Result<String, String>>,
}

impl Process {
    pub(super) fn start(
        program: &Path,
        args: &[String],
        env: &[(OsString, OsString)],
        folder: &Path,
        line_bytes: usize,
    ) -> std::io::Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .env_clear()
            .envs(env.iter().map(|(name, value)| (name, value)))
            .current_dir(folder)
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        let (Some(stdin), Some(stdout), Some(mut errors)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(std::io::Error::other("a pipe is missing"));
        };
        // The channel is short: a program that is ahead of us waits.
        let (tx, lines) = mpsc::channel(16);
        tokio::spawn(async move {
            let mut from = BufReader::new(stdout);
            while let Some(line) = next_line(&mut from, line_bytes).await {
                let last = line.is_err();
                if tx.send(line).await.is_err() || last {
                    break;
                }
            }
        });
        let stderr = Arc::new(Mutex::new(Vec::new()));
        let kept = Arc::clone(&stderr);
        tokio::spawn(async move {
            let mut piece = [0u8; 1024];
            while let Ok(n @ 1..) = errors.read(&mut piece).await {
                let mut kept = kept.lock().unwrap_or_else(|p| p.into_inner());
                kept.extend_from_slice(&piece[..n]);
                let over = kept.len().saturating_sub(STDERR_BYTES);
                kept.drain(..over);
            }
        });
        Ok(Process {
            kin: child.id().and_then(|id| id.try_into().ok()).map(Kin::of),
            child,
            stdin,
            stderr,
            lines,
        })
    }

    /// The next line, or why there will be no more. `None` when the program
    /// has ended. Nothing is lost when this is dropped.
    pub(super) async fn next(&mut self) -> Option<Result<String, String>> {
        tokio::select! {
            biased;
            line = self.lines.recv() => line,
            _ = self.child.wait() => {
                let rest = tokio::time::timeout(REST_WITHIN, self.lines.recv());
                rest.await.ok().flatten()
            }
        }
    }

    pub(super) async fn send(&mut self, line: &str) -> Result<(), String> {
        let bytes = [line.as_bytes(), b"\n"].concat();
        match tokio::time::timeout(WRITE_WITHIN, self.stdin.write_all(&bytes)).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(format!("it no longer reads what it is sent: {e}")),
            Err(_) => Err("it has stopped reading what it is sent".into()),
        }
    }

    /// The program has started `pid`, by its own word.
    pub(super) fn told_of(&mut self, pid: libc::pid_t) {
        if let Some(kin) = &mut self.kin {
            kin.told(pid);
        }
    }

    /// Looks for what the program has started. To be called now and then.
    pub(super) fn look(&mut self) {
        if let Some(kin) = &mut self.kin {
            kin.look();
        }
    }

    /// Ends the program and all it has started: asked at first, made to
    /// after `within`. Its exit code, when it had ended by itself, and the end of
    /// what it wrote to stderr.
    pub(super) async fn end(mut self, within: Duration) -> (Option<i32>, String) {
        // One that has closed its stdout is about to end.
        let before = tokio::time::timeout(Duration::from_millis(200), self.child.wait());
        let before = before.await.ok().and_then(Result::ok);
        if let Some(mut kin) = self.kin.take() {
            kin.signal(libc::SIGTERM);
            let gone = async {
                let _ = self.child.wait().await;
                while kin.left() {
                    tokio::time::sleep(LOOK_EVERY).await;
                }
            };
            if tokio::time::timeout(within, gone).await.is_err() {
                // Again each time: one may have started another just before.
                let killed = async {
                    while kin.left() {
                        kin.signal(libc::SIGKILL);
                        tokio::time::sleep(LOOK_EVERY).await;
                    }
                };
                if tokio::time::timeout(KILLED_WITHIN, killed).await.is_err() {
                    tracing::warn!("something an agent started could not be ended");
                }
            }
        }
        // Also when the process table could not be read.
        let _ = self.child.kill().await;
        let kept = self.stderr.lock().unwrap_or_else(|p| p.into_inner());
        let text = String::from_utf8_lossy(&kept).trim().to_string();
        (before.and_then(|status| status.code()), text)
    }
}

/// For a session that is lost without [`Process::end`].
impl Drop for Process {
    fn drop(&mut self) {
        if let Some(kin) = &mut self.kin {
            kin.signal(libc::SIGKILL);
        }
    }
}

/// The next line, `None` at the end. One of more than `most` bytes is an
/// error, and so is one that is not UTF-8.
async fn next_line(
    from: &mut (impl AsyncBufReadExt + Unpin),
    most: usize,
) -> Option<Result<String, String>> {
    let mut line = Vec::new();
    let mut from = from.take(most as u64 + 1);
    match from.read_until(b'\n', &mut line).await {
        Err(e) => return Some(Err(format!("reading what it says failed: {e}"))),
        Ok(0) => return None,
        Ok(_) => {}
    }
    if line.last() == Some(&b'\n') {
        line.pop();
    } else if line.len() > most {
        return Some(Err(format!(
            "it wrote a line of more than {most} bytes, the most this server reads"
        )));
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Some(String::from_utf8(line).map_err(|_| "it wrote a line that is not UTF-8".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lines_end_at_a_line_feed_and_a_long_one_is_an_error() {
        let mut from: &[u8] = "a\u{2028}b\r\n\n123456\n1234567\nrest".as_bytes();
        let mut next = async || next_line(&mut from, 6).await;
        assert_eq!(next().await.unwrap().unwrap(), "a\u{2028}b");
        assert_eq!(next().await.unwrap().unwrap(), "");
        assert_eq!(next().await.unwrap().unwrap(), "123456");
        assert!(next().await.unwrap().unwrap_err().contains("6 bytes"));
    }
}
