//! The expert store's readers: a small pool of threads that run
//! [`ExpertSource::read_expert`](super::ExpertSource::read_expert), and
//! the one-shot cell each read reports into.
//!
//! Every read of a missed expert goes through here, whether an acquire
//! is waiting on it at once or a [`Prefetch`](super::Prefetch) started
//! it earlier: the synchronous load is "submit, then wait". A reader
//! only fills a heap buffer. It never touches the store's map or a
//! slot; the thread that claims the read places it, writing the slot
//! under the pool's device lock as before.

use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Readers a store starts when `FRINK_EXPERT_READERS` is unset: enough
/// for a top-8 router's misses to be read at once.
pub const DEFAULT_EXPERT_READERS: usize = 8;

/// The most readers `FRINK_EXPERT_READERS` may ask for.
pub const MAX_EXPERT_READERS: usize = 64;

/// `FRINK_EXPERT_READERS`, read once by whoever builds a store. Unset is
/// [`DEFAULT_EXPERT_READERS`]; anything but a whole number from 1 to
/// [`MAX_EXPERT_READERS`] is refused, since a count accepted and not
/// honoured would be a silent default.
pub fn expert_readers_from_env() -> Result<usize, String> {
    match std::env::var("FRINK_EXPERT_READERS") {
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_EXPERT_READERS),
        Err(e) => Err(format!("FRINK_EXPERT_READERS: {e}")),
        Ok(v) => parse_readers(&v),
    }
}

fn parse_readers(v: &str) -> Result<usize, String> {
    match v.trim().parse::<usize>() {
        Ok(n) if (1..=MAX_EXPERT_READERS).contains(&n) => Ok(n),
        _ => Err(format!(
            "FRINK_EXPERT_READERS={v:?} is not a reader count (a whole number from 1 \
             to {MAX_EXPERT_READERS})"
        )),
    }
}

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Reader threads fed by one queue. Dropping the pool closes the queue
/// and joins every reader, after the jobs already queued have run.
pub(super) struct ReadPool {
    tx: Option<mpsc::Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
}

impl ReadPool {
    pub(super) fn spawn(readers: usize) -> Self {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(readers);
        for i in 0..readers {
            let rx = Arc::clone(&rx);
            let spawned = std::thread::Builder::new()
                .name(format!("frink-expert-read-{i}"))
                .spawn(move || loop {
                    // The guard drops at the end of this statement, so a
                    // reader holds the queue only while it waits for a job.
                    let job = rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    match job {
                        Ok(job) => job(),
                        Err(mpsc::RecvError) => return,
                    }
                });
            match spawned {
                Ok(h) => workers.push(h),
                Err(e) => {
                    eprintln!("frink: expert reader {i} did not start ({e}); {i} readers");
                    break;
                }
            }
        }
        ReadPool {
            tx: (!workers.is_empty()).then_some(tx),
            workers,
        }
    }

    /// Readers actually running.
    pub(super) fn readers(&self) -> usize {
        self.workers.len()
    }

    /// Runs `job` on a reader, or on the calling thread when no reader
    /// started: the same read, only not overlapped.
    pub(super) fn submit(&self, job: Job) {
        match &self.tx {
            Some(tx) => {
                if let Err(mpsc::SendError(job)) = tx.send(job) {
                    job();
                }
            }
            None => job(),
        }
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        drop(self.tx.take());
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

enum State {
    Reading,
    Done(io::Result<Vec<u8>>),
    Claimed,
}

/// One expert read in flight: filled once by a reader, taken once by
/// the thread that claimed it.
pub(super) struct PendingRead {
    state: Mutex<State>,
    ready: Condvar,
}

impl PendingRead {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(PendingRead {
            state: Mutex::new(State::Reading),
            ready: Condvar::new(),
        })
    }

    /// The job a reader runs: `read`, with a panic turned into the
    /// error the waiter gets, so a panicking source cannot leave its
    /// waiter blocked forever.
    pub(super) fn job(
        self: &Arc<Self>,
        read: impl FnOnce() -> io::Result<Vec<u8>> + Send + 'static,
    ) -> Job {
        let done = Arc::clone(self);
        Box::new(move || {
            let result = catch_unwind(AssertUnwindSafe(read))
                .unwrap_or_else(|_| Err(io::Error::other("expert read panicked")));
            *done.state.lock().unwrap_or_else(|p| p.into_inner()) = State::Done(result);
            done.ready.notify_all();
        })
    }

    /// Blocks until the read finishes and takes its result. The store
    /// hands each pending read to exactly one claimer; a second wait is
    /// a bug in the store, answered with an error rather than a hang.
    pub(super) fn wait(&self) -> io::Result<Vec<u8>> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while matches!(*state, State::Reading) {
            state = self.ready.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        match std::mem::replace(&mut *state, State::Claimed) {
            State::Done(result) => result,
            State::Claimed => {
                debug_assert!(false, "an expert read was claimed twice");
                Err(io::Error::other("expert read claimed twice"))
            }
            State::Reading => unreachable!("the loop above waits out Reading"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader count that is not one is refused rather than replaced by
    /// the default, which would read as honouring it.
    #[test]
    fn a_reader_count_out_of_range_is_refused_not_defaulted() {
        assert_eq!(parse_readers("4"), Ok(4));
        assert_eq!(parse_readers(" 1 "), Ok(1));
        assert_eq!(parse_readers("64"), Ok(64));
        for bad in ["0", "65", "-1", "four", ""] {
            assert!(parse_readers(bad).is_err(), "{bad:?} accepted");
        }
    }

    /// A source that panics mid-read must wake its waiter with an
    /// error: before the `catch_unwind`, the waiter would block forever
    /// on a cell nobody fills.
    #[test]
    fn a_panicking_read_wakes_its_waiter_with_an_error() {
        let pool = ReadPool::spawn(1);
        let p = PendingRead::new();
        pool.submit(p.job(|| panic!("source bug")));
        // Waited on another thread, so a regression fails here instead
        // of hanging the suite.
        let (tx, rx) = mpsc::channel();
        let waiter = Arc::clone(&p);
        std::thread::spawn(move || tx.send(waiter.wait().is_err()));
        let woke = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(woke, Ok(true), "the waiter was not woken with an error");
    }
}
