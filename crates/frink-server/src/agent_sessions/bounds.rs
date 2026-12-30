//! How much there may be of everything, and how long it may take. All of
//! them are in `docs/API.md`, under the routes.

use std::time::Duration;

#[derive(Debug, Clone)]
pub(super) struct Bounds {
    /// Programs at once.
    pub running: usize,
    /// Sessions on disk.
    pub kept: usize,
    /// Pages that follow one session.
    pub followers: usize,
    /// A message of the reader's.
    pub message_bytes: usize,
    /// One line from a program.
    pub line_bytes: usize,
    /// One event of the history.
    pub event_bytes: usize,
    pub history_bytes: u64,
    /// From the start of a program to its report.
    pub ready_within: Duration,
    /// An answer that has not come by then is no.
    pub answer_within: Duration,
    /// The same, while no page follows the session.
    pub page_within: Duration,
    /// From a stop to the end of the turn. The program is ended after it.
    pub stop_within: Duration,
    /// From the request to end to the end by force.
    pub end_within: Duration,
    /// Text is written to the history in pieces of so much time.
    pub flush_every: Duration,
}

impl Default for Bounds {
    fn default() -> Self {
        Bounds {
            running: 4,
            kept: 200,
            followers: 16,
            message_bytes: 256 * 1024,
            line_bytes: 32 * 1024 * 1024,
            event_bytes: 1024 * 1024,
            history_bytes: 64 * 1024 * 1024,
            ready_within: Duration::from_secs(60),
            answer_within: Duration::from_secs(10 * 60),
            page_within: Duration::from_secs(30),
            stop_within: Duration::from_secs(10),
            end_within: Duration::from_secs(5),
            flush_every: Duration::from_millis(150),
        }
    }
}
