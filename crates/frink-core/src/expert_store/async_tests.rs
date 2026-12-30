//! The reader pool and prefetch: reads that run at once, errors that
//! surface, pins that hold while reads are in flight, slot writes beside a
//! launch, and a prefetched expert read once.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicUsize;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use super::*;
use crate::expert_slab::HostSlotSlab;

fn key(layer: u32, expert: u32) -> ExpertKey {
    ExpertKey { layer, expert }
}

fn expected_bytes(key: ExpertKey, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (key.layer as usize * 31 + key.expert as usize * 7 + i * 13) as u8)
        .collect()
}

/// A source whose reads can be held, failed, made to meet, and counted.
#[derive(Default)]
struct Scripted {
    len: usize,
    /// Reads per key.
    reads: Mutex<HashMap<ExpertKey, usize>>,
    /// Keys whose read fails with `ErrorKind::UnexpectedEof`.
    fail: HashSet<ExpertKey>,
    /// Keys whose read waits until `open` is called.
    held: HashSet<ExpertKey>,
    opened: Mutex<bool>,
    open_cv: Condvar,
    /// Reads currently inside `read_expert`, and the most seen at once.
    inside: AtomicUsize,
    peak: AtomicUsize,
    /// When set, each read waits (up to a timeout) until this many reads
    /// are inside at once, so serial reads fail to meet.
    meet: usize,
    met: AtomicUsize,
}

impl Scripted {
    fn new(len: usize) -> Self {
        Scripted {
            len,
            ..Default::default()
        }
    }

    fn open(&self) {
        *self.opened.lock().unwrap() = true;
        self.open_cv.notify_all();
    }

    fn reads_of(&self, k: ExpertKey) -> usize {
        self.reads.lock().unwrap().get(&k).copied().unwrap_or(0)
    }

    /// Spins until `n` reads are inside the source.
    fn wait_inside(&self, n: usize) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.inside.load(Ordering::SeqCst) < n {
            assert!(Instant::now() < deadline, "reads never started");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Spins until `k` is being read, or has been.
    fn wait_reading(&self, k: ExpertKey) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.reads_of(k) == 0 {
            assert!(Instant::now() < deadline, "{k:?} was never read");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl ExpertSource for Scripted {
    fn expert_len(&self, k: ExpertKey) -> Option<usize> {
        (k.layer < 8 && k.expert < 8).then_some(self.len)
    }

    fn read_expert(&self, k: ExpertKey) -> io::Result<Vec<u8>> {
        *self.reads.lock().unwrap().entry(k).or_default() += 1;
        let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        if self.meet > 0 {
            let deadline = Instant::now() + Duration::from_secs(2);
            // `peak` only rises, so a read that leaves first cannot
            // make the others miss the meeting.
            while self.peak.load(Ordering::SeqCst) < self.meet && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            if self.peak.load(Ordering::SeqCst) >= self.meet {
                self.met.fetch_add(1, Ordering::SeqCst);
            }
        }
        if self.held.contains(&k) {
            let mut open = self.opened.lock().unwrap();
            while !*open {
                open = self.open_cv.wait(open).unwrap();
            }
        }
        let out = if self.fail.contains(&k) {
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short read"))
        } else {
            Ok(expected_bytes(k, self.len))
        };
        self.inside.fetch_sub(1, Ordering::SeqCst);
        out
    }
}

/// The misses of one top-k are read at once. Before the pool, the
/// acquire read them one after another on its own thread, so a top-8
/// with eight misses paid eight seeks in series. Each read here waits
/// for all four to be inside the source together; read serially, none
/// of them meets and the test goes red.
#[test]
fn the_misses_of_one_top_k_are_read_at_once() {
    let src = Scripted {
        meet: 4,
        ..Scripted::new(64)
    };
    let s = ExpertStore::new(src, 1 << 20).with_readers(4);
    let keys: Vec<ExpertKey> = (0..4).map(|e| key(0, e)).collect();
    let leases = s.acquire_many(&keys).unwrap();
    for (k, l) in keys.iter().zip(&leases) {
        assert_eq!(l.bytes(), expected_bytes(*k, 64), "{k:?}");
    }
    assert_eq!(
        s.source.met.load(Ordering::SeqCst),
        4,
        "reads did not overlap"
    );
    assert_eq!(s.source.peak.load(Ordering::SeqCst), 4);
    assert_eq!(s.readers_running(), 4);
    let st = s.stats();
    assert_eq!((st.misses, st.bytes_read), (4, 4 * 64));
}

/// A failing read is the acquire's error, the same `io::Error` the
/// one-thread load returned, and admits nothing: the reader must never
/// turn a failed read into a slot of zeros. A prefetched failing read
/// surfaces at the acquire the same way.
#[test]
fn a_failing_read_surfaces_as_the_error_and_admits_nothing() {
    let bad = key(0, 2);
    let src = Scripted {
        fail: [bad].into_iter().collect(),
        ..Scripted::new(64)
    };
    let s = ExpertStore::with_slots(src, Box::new(HostSlotSlab::host(8, 4, 64).unwrap()));
    let err = s
        .acquire_many(&[key(0, 1), bad, key(0, 3)])
        .err()
        .expect("a failed read must fail the acquire");
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    assert!(!s.is_resident(bad), "a failed read was admitted");

    let reads = s.prefetch(&[bad]);
    assert_eq!(reads.started(), 1);
    let err = s.acquire(bad).err().expect("a failed prefetch must fail");
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    assert!(!s.is_resident(bad));
    drop(reads);
    // The store is still usable, and serves good keys exactly.
    assert_eq!(
        s.acquire(key(0, 1)).unwrap().bytes(),
        expected_bytes(key(0, 1), 64)
    );
}

/// While an acquire waits on its reads (outside the store lock), the
/// hits it already pinned stay pinned: another thread's misses must
/// evict around them. Without the pin, the hit's slot would be reused
/// under the waiting batch and the lease it returns would read another
/// expert's bytes.
#[test]
fn a_batch_waiting_on_its_reads_keeps_its_hits_pinned() {
    let slow = key(0, 1);
    let src = Scripted {
        held: [slow].into_iter().collect(),
        ..Scripted::new(64)
    };
    let s = ExpertStore::with_slots(src, Box::new(HostSlotSlab::host(8, 2, 64).unwrap()));
    let hit = key(0, 0);
    drop(s.acquire(hit).unwrap());
    std::thread::scope(|t| {
        let waiting = t.spawn(|| s.acquire_many(&[hit, slow]).unwrap());
        s.source.wait_inside(1);
        // Churn the two slots: every one of these misses wants a slot.
        for e in 0..8 {
            let k = key(1, e);
            assert_eq!(s.acquire(k).unwrap().bytes(), expected_bytes(k, 64));
        }
        // Opened before asserting, so a red run fails rather than hangs
        // joining a reader that waits on the gate.
        let still_resident = s.is_resident(hit);
        s.source.open();
        assert!(still_resident, "a pinned hit was evicted mid-read");
        let leases = waiting.join().unwrap();
        assert_eq!(leases[0].bytes(), expected_bytes(hit, 64));
        assert_eq!(leases[1].bytes(), expected_bytes(slow, 64));
    });
    assert!(s.stats().evictions > 0, "the churn must have evicted");
}

/// An in-flight prefetch holds no slot, and the slots churned while it
/// reads are never handed out twice: every lease taken during and after
/// it reads its own expert's bytes.
#[test]
fn an_in_flight_prefetch_is_not_evicted_or_doubled() {
    let slow = key(2, 5);
    let src = Scripted {
        held: [slow].into_iter().collect(),
        ..Scripted::new(64)
    };
    let s = ExpertStore::with_slots(src, Box::new(HostSlotSlab::host(8, 2, 64).unwrap()));
    let reads = s.prefetch(&[slow]);
    s.source.wait_inside(1);
    let mut live = Vec::new();
    for e in 0..8 {
        let k = key(3, e);
        live.push((k, s.acquire(k).unwrap()));
    }
    s.source.open();
    let got = s.acquire(slow).unwrap();
    drop(reads);
    assert_eq!(got.bytes(), expected_bytes(slow, 64));
    for (k, l) in &live {
        assert_eq!(l.bytes(), expected_bytes(*k, 64), "{k:?}");
    }
    assert_eq!(
        s.source.reads_of(slow),
        1,
        "the in-flight read was repeated"
    );
}

/// A prefetch followed by the acquire reads each expert once: the
/// acquire takes the reads over. A dropped prefetch forgets its untaken
/// reads, so the next acquire reads again rather than waiting on a cell
/// nobody will fill or finding a stale buffer.
#[test]
fn prefetch_then_acquire_reads_each_expert_once() {
    let s = ExpertStore::new(Scripted::new(64), 1 << 20).with_readers(3);
    let keys = [key(4, 0), key(4, 1), key(4, 2)];
    let reads = s.prefetch(&keys);
    assert_eq!(reads.started(), 3);
    // A second prefetch of the same keys starts nothing.
    assert_eq!(s.prefetch(&keys).started(), 0);
    let leases = s.acquire_many(&keys).unwrap();
    drop(reads);
    for (k, l) in keys.iter().zip(&leases) {
        assert_eq!(l.bytes(), expected_bytes(*k, 64));
        assert_eq!(s.source.reads_of(*k), 1, "{k:?} read twice");
    }
    let st = s.stats();
    assert_eq!((st.prefetched, st.prefetch_used), (3, 3));
    assert_eq!(st.prefetch_discarded, 0);
    // Resident now: a prefetch is a no-op.
    assert_eq!(s.prefetch(&keys).started(), 0);

    let stale = key(5, 0);
    drop(s.prefetch(&[stale]));
    assert_eq!(s.stats().prefetch_discarded, 1);
    assert_eq!(s.acquire(stale).unwrap().bytes(), expected_bytes(stale, 64));
    assert!(s.inner.lock().unwrap().in_flight.is_empty());
    assert_eq!(s.inner.lock().unwrap().in_flight_bytes, 0);
}

/// Prefetch bytes in flight never pass the budget: a prefetch of more
/// than the store can hold starts what fits and leaves the rest to the
/// acquire, which still serves every key.
#[test]
fn a_prefetch_holds_no_more_than_the_budget_in_flight() {
    let s = ExpertStore::new(Scripted::new(100), 250);
    let keys: Vec<ExpertKey> = (0..5).map(|e| key(6, e)).collect();
    let reads = s.prefetch(&keys);
    assert_eq!(reads.started(), 2);
    assert!(s.inner.lock().unwrap().in_flight_bytes <= 250);
    for (k, l) in keys.iter().zip(s.acquire_many(&keys).unwrap()) {
        assert_eq!(l.bytes(), expected_bytes(*k, 100));
    }
}

/// Every reader busy with a guess is not a deadlock: the acquire's reads
/// run next, ahead of the guesses still queued, the queued guess it
/// claims among them. Dropping the handle then cancels the guess nobody
/// started, which is never read, and counts the one that ran as wasted.
#[test]
fn an_acquire_overtakes_queued_guesses_and_the_rest_are_cancelled() {
    let (stuck, right, wrong, other) = (key(0, 0), key(0, 1), key(0, 2), key(0, 3));
    let src = Scripted {
        held: [stuck].into_iter().collect(),
        ..Scripted::new(64)
    };
    let s = ExpertStore::new(src, 1 << 20).with_readers(1);
    let guesses = s.prefetch_predicted(&[stuck, wrong, right]);
    assert_eq!(guesses.started(), 3);
    s.source.wait_inside(1);
    std::thread::scope(|t| {
        // Dropped at the scope's end, after the acquire claimed `right`.
        let (tx, rx) = std::sync::mpsc::channel();
        let store = &s;
        t.spawn(move || tx.send(store.acquire_many(&[other, right]).unwrap()));
        // Both keys are claimed and queued before the reader is let go.
        let deadline = Instant::now() + Duration::from_secs(10);
        while s.stats().misses < 2 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(20));
        drop(guesses);
        s.source.open();
        let leases = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the acquire never finished");
        for (k, l) in [other, right].iter().zip(&leases) {
            assert_eq!(l.bytes(), expected_bytes(*k, 64), "{k:?}");
            assert_eq!(s.source.reads_of(*k), 1, "{k:?}");
        }
    });
    assert_eq!(s.source.reads_of(wrong), 0, "a cancelled guess was read");
    let st = s.stats();
    assert_eq!(
        (
            st.predicted,
            st.predicted_used,
            st.predicted_wasted,
            st.predicted_cancelled
        ),
        (3, 1, 1, 1)
    );
    assert_eq!((st.prefetched, st.prefetch_discarded), (0, 0));
    assert!(!s.is_resident(stuck), "a wasted guess was admitted");
}

/// The router confirms one guess of two: its prefetch takes that read
/// over, so the prediction's handle can drop before the acquire and
/// still leave the confirmed read running, read once.
#[test]
fn a_confirmed_guess_outlives_the_prediction_that_started_it() {
    let (right, wrong) = (key(1, 0), key(1, 1));
    let src = Scripted {
        held: [right, wrong].into_iter().collect(),
        ..Scripted::new(64)
    };
    let s = ExpertStore::new(src, 1 << 20).with_readers(4);
    let guesses = s.prefetch_predicted(&[right, wrong]);
    s.source.wait_inside(2);
    let chosen = s.prefetch(&[right]);
    drop(guesses);
    s.source.open();
    assert_eq!(chosen.started(), 0, "the guess is reading it already");
    assert_eq!(s.acquire(right).unwrap().bytes(), expected_bytes(right, 64));
    drop(chosen);
    assert_eq!(s.source.reads_of(right), 1, "a confirmed guess read twice");
    let st = s.stats();
    assert_eq!((st.predicted, st.predicted_used), (2, 1));
    assert_eq!((st.predicted_wasted, st.predicted_cancelled), (1, 0));
    assert!(s.inner.lock().unwrap().in_flight.is_empty());
}

/// Guesses are bounded by a quarter of the budget, counted until their
/// buffers are gone (a guess dropped while it reads still holds one),
/// and apart from the chosen experts' bound, so a guess never costs a
/// chosen expert its early read.
#[test]
fn guesses_have_their_own_byte_bound_and_a_dropped_one_counts_until_it_ends() {
    let src = Scripted {
        held: [key(2, 0)].into_iter().collect(),
        ..Scripted::new(100)
    };
    let s = ExpertStore::new(src, 800);
    let keys: Vec<ExpertKey> = (0..8).map(|e| key(2, e)).collect();
    let guesses = s.prefetch_predicted(&keys);
    // The held guess is reading before any chosen read can be the one
    // counted inside: dropped while still queued it would be cancelled,
    // and hold no buffer to count.
    s.source.wait_reading(keys[0]);
    let layer3: Vec<ExpertKey> = (0..8).map(|e| key(3, e)).collect();
    let chosen = s.prefetch(&layer3);
    let started = (guesses.started(), chosen.started());
    drop(guesses);
    let still_held = s.predicted_bytes.load(Ordering::Relaxed);
    // Opened before asserting, so a red run fails rather than hangs.
    s.source.open();
    assert_eq!(started.0, 2, "a quarter of 800 is two of 100");
    assert_eq!(started.1, 8, "guesses took the chosen reads' room");
    assert!(still_held >= 100, "a running guess was not counted");
    let deadline = Instant::now() + Duration::from_secs(10);
    while s.predicted_bytes.load(Ordering::Relaxed) > 0 {
        assert!(Instant::now() < deadline, "a dropped guess stayed charged");
        std::thread::sleep(Duration::from_millis(1));
    }
    // A budget too small for a quarter of it still admits one guess.
    let small = ExpertStore::new(Scripted::new(100), 100);
    assert_eq!(small.prefetch_predicted(&keys).started(), 1);
}

/// A launch holds its pins and reads the slab; reads go on landing beside
/// them. The launch here is held until the store has placed as many
/// experts as it has slots left, twice over, so every other slot is
/// written while it "runs", and the last placements have to evict. None
/// of them waits for it, takes a slot it pinned or writes one.
#[test]
fn reads_land_beside_a_launch_and_never_in_its_slots() {
    let slab = HostSlotSlab::host(8, 4, 64).unwrap();
    let s = ExpertStore::with_slots(Scripted::new(64), Box::new(slab)).with_readers(4);
    let read = |view: &SlabView<'_>, lease: &ExpertLease| {
        let at = lease.slot().expect("admitted") as usize * view.slot_bytes;
        let (start, len) = view.from(at).expect("inside");
        assert!(len >= 64);
        // SAFETY: a slot whose lease the caller holds: 64 bytes nobody
        // writes, inside a pool that `s` keeps.
        unsafe { std::slice::from_raw_parts(start.as_ptr(), 64) }.to_vec()
    };
    let (launched, running) = std::sync::mpsc::channel();
    let (finish, finished) = std::sync::mpsc::channel();
    std::thread::scope(|t| {
        let s = &s;
        let launch = t.spawn(move || {
            let keys = [key(7, 0), key(7, 1)];
            let pins = s.acquire_many_with(&keys, Admission::Required).unwrap();
            let view = s.slab().expect("slot mode");
            launched.send(pins[0].slot().zip(pins[1].slot())).unwrap();
            let in_time = finished.recv_timeout(Duration::from_secs(10)).is_ok();
            let got: Vec<_> = pins.iter().map(|l| read(&view, l)).collect();
            (in_time, got)
        });
        let pinned = running.recv().unwrap().expect("both in slots");
        for e in 0..4 {
            let lease = s
                .acquire_many_with(&[key(3, e)], Admission::Required)
                .unwrap();
            let slot = lease[0].slot().expect("a free or evictable slot");
            assert!(slot != pinned.0 && slot != pinned.1, "a pinned slot");
            let view = s.slab().unwrap();
            assert_eq!(read(&view, &lease[0]), expected_bytes(key(3, e), 64));
        }
        finish.send(()).unwrap();
        let (in_time, got) = launch.join().unwrap();
        assert!(in_time, "a read waited for the launch");
        for (e, got) in got.iter().enumerate() {
            assert_eq!(*got, expected_bytes(key(7, e as u32), 64));
        }
    });
    assert_eq!(s.stats().evictions, 2);
    // With every slot pinned a miss has nowhere to land, and does not wait.
    let keys: Vec<ExpertKey> = (0..4).map(|e| key(5, e)).collect();
    let pins = s.acquire_many_with(&keys, Admission::Required).unwrap();
    assert!(pins.iter().all(|l| l.slot().is_some()));
    let beside = s.acquire_many_with(&[key(6, 0)], Admission::Required);
    assert_eq!(beside.unwrap()[0].slot(), None);
}

/// [`reads_land_beside_a_launch_and_never_in_its_slots`] with a command
/// buffer in flight over one Shared buffer: the slots it did not pin are all
/// rewritten before it runs, and it reads what it pinned.
#[cfg(feature = "metal")]
#[test]
#[ignore = "needs Metal"]
fn a_metal_launch_reads_its_pins_while_every_other_slot_is_written() {
    const LEN: usize = 1 << 16;
    let slab = crate::expert_slab::MetalSlotSlab::metal(8, 4, LEN).unwrap();
    let s = ExpertStore::with_slots(Scripted::new(LEN), Box::new(slab)).with_readers(4);
    s.acquire_many(&(0..4).map(|e| key(1, e)).collect::<Vec<_>>())
        .unwrap();
    let pin = s.acquire(key(1, 2)).unwrap();
    let at = pin.slot().unwrap() as usize * LEN;
    let (start, _) = s.slab().unwrap().from(at).unwrap();
    let launch = frink_metal::expert_slab::HeldRead::start(start, LEN).unwrap();
    for e in 0..6 {
        let lease = s.acquire_many_with(&[key(3, e)], Admission::Required);
        let slot = lease.unwrap()[0].slot().expect("evicts an unpinned one");
        assert_ne!(Some(slot), pin.slot());
    }
    assert_eq!(launch.finish(), expected_bytes(key(1, 2), LEN));
}
