//! A session's events on disk, and those who follow them.
//!
//! The file is the only copy: a follower reads it from where it stands, so
//! a page that comes back finds all it missed, and a slow one costs nothing.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use frink_api::agents::{AgentEvent, AgentWhat};
use tokio::sync::watch;

const FILE: &str = "events.jsonl";
/// What a follower reads at once, beside one event of any size.
const PIECE: u64 = 256 * 1024;

pub(super) fn now_ms() -> u64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |d| d.as_millis() as u64)
}

/// Kept free for the events that say how a session went on and ended.
const LAST_WORDS: u64 = 256 * 1024;

/// Why an event was not written.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refused {
    /// It alone is too long: so many bytes.
    TooLong(usize),
    /// Nothing more can be written.
    Over(String),
}

/// How far the file is written: events, and bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct End {
    pub events: u64,
    pub bytes: u64,
}

pub(super) struct History {
    path: PathBuf,
    /// `None` when it could not be opened.
    file: Mutex<Option<File>>,
    end: watch::Sender<End>,
}

impl History {
    /// Opens or makes the file in `dir`. What a crash left of a last line
    /// is cut off.
    pub(super) fn open(dir: &Path) -> std::io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let path = dir.join(FILE);
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(&path)?;
        let mut end = End::default();
        let mut reader = BufReader::new(&file);
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 || line.last() != Some(&b'\n') {
                break;
            }
            end.events += 1;
            end.bytes += n as u64;
        }
        file.set_len(end.bytes)?;
        file.seek(SeekFrom::End(0))?;
        Ok(History {
            path,
            file: Mutex::new(Some(file)),
            end: watch::Sender::new(end),
        })
    }

    pub(super) fn end(&self) -> End {
        *self.end.borrow()
    }

    pub(super) fn watch(&self) -> watch::Receiver<End> {
        self.end.subscribe()
    }

    /// Adds an event, whole or not at all. `event` is the most bytes it may
    /// take, `whole` the most for the file. The last events of a session have
    /// some more room.
    pub(super) fn add(&self, what: AgentWhat, event: usize, whole: u64) -> Result<(), Refused> {
        let last = matches!(
            what,
            AgentWhat::Answered { .. } | AgentWhat::Notice { .. } | AgentWhat::Ended { .. }
        );
        let mut file = self.file.lock().unwrap_or_else(|p| p.into_inner());
        let end = self.end();
        let line = AgentEvent {
            n: end.events + 1,
            at: now_ms(),
            what,
        };
        let mut line = serde_json::to_vec(&line).map_err(|e| Refused::Over(e.to_string()))?;
        line.push(b'\n');
        if line.len() > event {
            return Err(Refused::TooLong(line.len()));
        }
        let bytes = end.bytes + line.len() as u64;
        if bytes > whole + if last { LAST_WORDS } else { 0 } {
            return Err(Refused::Over(full(whole)));
        }
        let written = match file.as_mut() {
            Some(file) => file.write_all(&line).map_err(|e| e.to_string()),
            None => Err("an earlier write failed".into()),
        };
        if let Err(e) = written {
            // Part of a line may be there. Opening the file again cuts it off.
            *file = None;
            return Err(Refused::Over(format!("its history cannot be written: {e}")));
        }
        self.end.send_replace(End {
            events: end.events + 1,
            bytes,
        });
        Ok(())
    }

    /// Whole lines from byte `from` up to `end`, a piece of them.
    pub(super) fn read(&self, from: u64, end: End) -> std::io::Result<Vec<String>> {
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(from))?;
        let mut reader = BufReader::new(file.take(end.bytes.saturating_sub(from)));
        let mut lines = Vec::new();
        let mut taken = 0;
        while taken < PIECE {
            let mut line = String::new();
            match reader.read_line(&mut line)? {
                0 => break,
                n => taken += n as u64,
            }
            lines.push(line);
        }
        Ok(lines)
    }
}

pub(super) fn full(whole: u64) -> String {
    format!(
        "its history has reached {whole} bytes, the most this server keeps. Start a new session"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(text: &str) -> AgentWhat {
        AgentWhat::Text { text: text.into() }
    }

    #[test]
    fn events_are_numbered_kept_and_bounded() {
        let dir = crate::agent_sessions::tests::scratch("history");
        let history = History::open(&dir).unwrap();
        history.add(text("one"), 200, 1000).unwrap();
        let long = history.add(text(&"x".repeat(200)), 200, 1000);
        assert!(matches!(long, Err(Refused::TooLong(200..))), "{long:?}");
        history.add(text("two"), 200, 1000).unwrap();
        let end = history.end();
        let over = history.add(text("three"), 200, end.bytes + 5);
        assert_eq!(over, Err(Refused::Over(full(end.bytes + 5))));
        assert_eq!(history.end(), end, "a refused event is not half there");

        // A crash in the middle of a line.
        let path = dir.join(FILE);
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(b"{\"n\":3,\"at").unwrap();
        let again = History::open(&dir).unwrap();
        assert_eq!(again.end(), end);
        // The reason a session ended fits in a full history.
        let why = AgentWhat::Notice { text: "why".into() };
        again.add(why.clone(), 200, end.bytes).unwrap();
        let lines = again.read(0, again.end()).unwrap();
        let events: Vec<AgentEvent> = lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(events.iter().map(|e| e.n).collect::<Vec<_>>(), [1, 2, 3]);
        assert_eq!(events[2].what, why);
        assert_eq!(again.read(end.bytes, again.end()).unwrap().len(), 1);
    }
}
