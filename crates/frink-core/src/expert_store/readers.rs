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

use std::collections::VecDeque;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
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

/// Which reads a free reader takes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Priority {
    /// An expert the router has chosen: a step waits on it, or will.
    Demand,
    /// An expert only a prediction named. Started when no demand read is
    /// queued, and never on the last free reader of a pool that has more
    /// than one, so a demand read does not wait out a guess.
    Speculative,
}

struct Queued {
    read: Arc<PendingRead>,
    job: Job,
}

#[derive(Default)]
struct Queue {
    demand: VecDeque<Queued>,
    speculative: VecDeque<Queued>,
    /// Speculative reads on a reader now, and the most there may be.
    speculating: usize,
    speculating_max: usize,
    /// Reads of either class on a reader now.
    running: usize,
    closed: bool,
}

impl Queue {
    /// The next job and whether it counts in `speculating`.
    fn take(&mut self) -> Option<(Job, bool)> {
        if let Some(q) = self.demand.pop_front() {
            return Some((q.job, false));
        }
        if self.speculating >= self.speculating_max {
            return None;
        }
        let q = self.speculative.pop_front()?;
        self.speculating += 1;
        Some((q.job, true))
    }
}

fn remove(queue: &mut VecDeque<Queued>, read: &Arc<PendingRead>) -> Option<Queued> {
    let at = queue.iter().position(|q| Arc::ptr_eq(&q.read, read))?;
    queue.remove(at)
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    work: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn serve(&self) {
        let mut queue = self.lock();
        loop {
            if let Some((job, speculative)) = queue.take() {
                queue.running += 1;
                drop(queue);
                job();
                queue = self.lock();
                queue.running -= 1;
                // This reader looks at the queue again before it sleeps,
                // so the place it frees needs no wake-up.
                queue.speculating -= usize::from(speculative);
            } else if queue.closed {
                return;
            } else {
                queue = self.work.wait(queue).unwrap_or_else(|p| p.into_inner());
            }
        }
    }
}

/// Reader threads fed by one queue of two classes ([`Priority`]).
/// Dropping the pool forgets the speculative reads nobody started, runs
/// the demand reads still queued, and joins every reader.
pub(super) struct ReadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl ReadPool {
    pub(super) fn spawn(readers: usize) -> Self {
        let shared = Arc::new(Shared::default());
        let mut workers = Vec::with_capacity(readers);
        for i in 0..readers {
            let served = Arc::clone(&shared);
            let spawned = std::thread::Builder::new()
                .name(format!("frink-expert-read-{i}"))
                .spawn(move || served.serve());
            match spawned {
                Ok(h) => workers.push(h),
                Err(e) => {
                    eprintln!("frink: expert reader {i} did not start ({e}); {i} readers");
                    break;
                }
            }
        }
        shared.lock().speculating_max = workers.len().saturating_sub(1).max(1);
        ReadPool { shared, workers }
    }

    /// Readers actually running.
    pub(super) fn readers(&self) -> usize {
        self.workers.len()
    }

    /// Nothing queued and nothing being read, of either class.
    pub(super) fn is_idle(&self) -> bool {
        let queue = self.shared.lock();
        queue.running == 0 && queue.demand.is_empty() && queue.speculative.is_empty()
    }

    /// Runs `load` on a reader and puts its result in `read`; on the
    /// calling thread when no reader started: the same read, only not
    /// overlapped.
    pub(super) fn submit(
        &self,
        read: &Arc<PendingRead>,
        priority: Priority,
        load: impl FnOnce() -> io::Result<Vec<u8>> + Send + 'static,
    ) {
        let job = read.job(load);
        if self.workers.is_empty() {
            return job();
        }
        let queued = Queued {
            read: Arc::clone(read),
            job,
        };
        let mut queue = self.shared.lock();
        match priority {
            Priority::Demand => queue.demand.push_back(queued),
            Priority::Speculative => queue.speculative.push_back(queued),
        }
        drop(queue);
        self.shared.work.notify_one();
    }

    /// Moves `read` into the demand class if it is still queued as
    /// speculative. A started or finished read needs nothing.
    pub(super) fn promote(&self, read: &Arc<PendingRead>) {
        let mut queue = self.shared.lock();
        if let Some(q) = remove(&mut queue.speculative, read) {
            queue.demand.push_back(q);
            drop(queue);
            self.shared.work.notify_one();
        }
    }

    /// Forgets `read` if no reader has started it, and says whether it
    /// did: true means it cost no I/O. Only for a read nobody will wait
    /// on, since a forgotten one never finishes.
    pub(super) fn cancel(&self, read: &Arc<PendingRead>) -> bool {
        let mut queue = self.shared.lock();
        remove(&mut queue.speculative, read)
            .or_else(|| remove(&mut queue.demand, read))
            .is_some()
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.lock();
            queue.closed = true;
            queue.speculative.clear();
        }
        self.shared.work.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Bytes a speculative read may come to hold, counted in the store's
/// gauge from its submission until its buffer is claimed or freed, so a
/// read that was dropped while it ran still counts until it ends.
pub(super) struct SpeculativeBytes {
    gauge: Arc<AtomicUsize>,
    len: usize,
}

impl SpeculativeBytes {
    pub(super) fn charge(gauge: &Arc<AtomicUsize>, len: usize) -> Self {
        gauge.fetch_add(len, Ordering::Relaxed);
        SpeculativeBytes {
            gauge: Arc::clone(gauge),
            len,
        }
    }
}

impl Drop for SpeculativeBytes {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.len, Ordering::Relaxed);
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
    /// Held for its drop: see [`SpeculativeBytes`].
    _charge: Option<SpeculativeBytes>,
}

impl PendingRead {
    pub(super) fn new(charge: Option<SpeculativeBytes>) -> Arc<Self> {
        Arc::new(PendingRead {
            state: Mutex::new(State::Reading),
            ready: Condvar::new(),
            _charge: charge,
        })
    }

    /// The job a reader runs: `read`, with a panic turned into the
    /// error the waiter gets, so a panicking source cannot leave its
    /// waiter blocked forever.
    fn job(self: &Arc<Self>, read: impl FnOnce() -> io::Result<Vec<u8>> + Send + 'static) -> Job {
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
    use std::sync::mpsc;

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
        let p = PendingRead::new(None);
        pool.submit(&p, Priority::Demand, || panic!("source bug"));
        // Waited on another thread, so a regression fails here instead
        // of hanging the suite.
        let (tx, rx) = mpsc::channel();
        let waiter = Arc::clone(&p);
        std::thread::spawn(move || tx.send(waiter.wait().is_err()));
        let woke = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(woke, Ok(true), "the waiter was not woken with an error");
    }

    /// Reads whose order of starting is recorded, the first of which
    /// holds its reader until released.
    struct Order {
        started: Arc<Mutex<Vec<&'static str>>>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl Order {
        fn new() -> Self {
            Order {
                started: Arc::default(),
                gate: Arc::default(),
            }
        }

        fn submit(
            &self,
            pool: &ReadPool,
            name: &'static str,
            priority: Priority,
            hold: bool,
        ) -> Arc<PendingRead> {
            let read = PendingRead::new(None);
            let (started, gate) = (Arc::clone(&self.started), Arc::clone(&self.gate));
            pool.submit(&read, priority, move || {
                started.lock().unwrap().push(name);
                if hold {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                }
                Ok(Vec::new())
            });
            read
        }

        fn wait_started(&self, n: usize) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while self.started.lock().unwrap().len() < n {
                assert!(std::time::Instant::now() < deadline, "reads never started");
                std::thread::yield_now();
            }
        }

        fn release(&self) {
            *self.gate.0.lock().unwrap() = true;
            self.gate.1.notify_all();
        }

        fn started(&self) -> Vec<&'static str> {
            self.started.lock().unwrap().clone()
        }
    }

    /// Waits for `read` on another thread, so a read that never finishes
    /// fails the test instead of hanging it.
    fn finishes(read: &Arc<PendingRead>) -> bool {
        let (tx, rx) = mpsc::channel();
        let read = Arc::clone(read);
        std::thread::spawn(move || tx.send(read.wait().is_ok()));
        rx.recv_timeout(std::time::Duration::from_secs(10)) == Ok(true)
    }

    /// The only reader is busy with a guess. The demand read submitted
    /// last runs next, before the guesses queued ahead of it, then the
    /// promoted guess; a cancelled guess never runs. First in first out
    /// made a step wait out every guess queued before its read.
    #[test]
    fn demand_goes_before_every_guess_queued_ahead_of_it() {
        let pool = ReadPool::spawn(1);
        let o = Order::new();
        let held = o.submit(&pool, "held", Priority::Speculative, true);
        o.wait_started(1);
        let guess = o.submit(&pool, "guess", Priority::Speculative, false);
        let stale = o.submit(&pool, "stale", Priority::Speculative, false);
        let confirmed = o.submit(&pool, "confirmed", Priority::Speculative, false);
        let demand = o.submit(&pool, "demand", Priority::Demand, false);
        pool.promote(&confirmed);
        assert!(pool.cancel(&stale), "an unstarted read cancels");
        assert!(!pool.cancel(&held), "a started read does not");
        o.release();
        for read in [&held, &demand, &confirmed, &guess] {
            assert!(finishes(read));
        }
        drop(pool);
        assert_eq!(o.started(), ["held", "demand", "confirmed", "guess"]);
    }

    /// Guesses never hold every reader of a pool that has two: with
    /// guesses queued past the readers and the running one stuck, a
    /// demand read still finishes.
    #[test]
    fn a_stuck_guess_leaves_a_reader_for_demand() {
        let pool = ReadPool::spawn(2);
        let o = Order::new();
        let stuck: Vec<_> = (0..3)
            .map(|_| o.submit(&pool, "guess", Priority::Speculative, true))
            .collect();
        o.wait_started(1);
        let demand = o.submit(&pool, "demand", Priority::Demand, false);
        let served = finishes(&demand);
        let started = o.started();
        o.release();
        assert!(served, "a demand read waited on a guess");
        assert_eq!(started, ["guess", "demand"]);
        for read in &stuck {
            assert!(finishes(read));
        }
    }
}
