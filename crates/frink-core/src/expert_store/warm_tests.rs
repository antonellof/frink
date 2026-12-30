//! Filling empty slots in the background: what it reads, and that no
//! step waits for it. And the slots' lock in RAM.

use std::collections::HashSet;
use std::sync::mpsc;
use std::sync::Condvar;
use std::time::{Duration, Instant};

use super::*;
use crate::expert_slab::HostSlotSlab;

const LEN: usize = 48;
const SLOT: usize = 64;

fn key(expert: u32) -> ExpertKey {
    ExpertKey { layer: 0, expert }
}

/// Reads whose start is recorded, each held while its key is.
#[derive(Default)]
struct Held {
    started: Mutex<Vec<u32>>,
    held: Mutex<HashSet<u32>>,
    changed: Condvar,
}

impl Held {
    fn hold(&self, expert: u32) {
        self.held.lock().unwrap().insert(expert);
    }

    fn release(&self, expert: u32) {
        self.held.lock().unwrap().remove(&expert);
        self.changed.notify_all();
    }

    fn started(&self) -> Vec<u32> {
        self.started.lock().unwrap().clone()
    }
}

struct Source(Arc<Held>);

impl ExpertSource for Source {
    fn expert_len(&self, k: ExpertKey) -> Option<usize> {
        (k.layer == 0 && k.expert < 64).then_some(LEN)
    }

    fn read_expert(&self, k: ExpertKey) -> io::Result<Vec<u8>> {
        self.0.started.lock().unwrap().push(k.expert);
        let held = self.0.held.lock().unwrap();
        let free = |held: &mut HashSet<u32>| held.contains(&k.expert);
        drop(self.0.changed.wait_while(held, free).unwrap());
        Ok(vec![k.expert as u8 + 1; LEN])
    }
}

fn store(slots: usize, readers: usize) -> (Arc<ExpertStore<Source>>, Arc<Held>) {
    let held = Arc::new(Held::default());
    let slab = HostSlotSlab::host(1, slots, SLOT).unwrap();
    let store = ExpertStore::with_slots(Source(Arc::clone(&held)), Box::new(slab));
    (Arc::new(store.with_readers(readers)), held)
}

fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "never: {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `f` on a thread of its own, so that a wait that never ends fails the
/// test instead of hanging it.
fn finishes<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(10)).ok()
}

/// The most wanted experts fill the slots in order and stop there, each
/// with its own bytes, and no counter of what steps asked for moves.
#[test]
fn the_most_wanted_experts_fill_the_empty_slots_and_no_more() {
    let (store, held) = store(3, 2);
    let warm = store.warm((10..20).map(key).collect()).expect("a warmer");
    warm.join().unwrap();
    assert_eq!(held.started(), [10, 11, 12]);
    let st = store.stats();
    assert_eq!((st.warmed, st.evictions), (3, 0));
    assert_eq!((st.hits, st.misses, st.bytes_read), (0, 0, 0));
    assert_eq!(st.resident_bytes, 3 * SLOT as u64);
    for e in 10..13 {
        assert_eq!(store.acquire(key(e)).unwrap().bytes(), [e as u8 + 1; LEN]);
    }
    assert_eq!(store.stats().hits, 3);
    assert!(store.warm(vec![key(30)]).is_none(), "no slot is empty");
}

/// A warm-up read that never ends holds up no step, though the store has
/// a single reader: neither one that wants other experts nor one that
/// wants the very expert being read.
///
/// Sabotage: submit the warm-up read to the pool, and both acquires wait
/// for it.
#[test]
fn a_stuck_warm_up_read_delays_no_demand_read() {
    let (store, held) = store(4, 1);
    held.hold(1);
    let warm = store.warm(vec![key(1), key(2)]).expect("a warmer");
    until("the warm-up read starts", || held.started() == [1]);
    let other = Arc::clone(&store);
    let got = finishes(move || other.acquire(key(7)).unwrap().bytes().to_vec());
    assert_eq!(got, Some(vec![8; LEN]), "a step waited for the warm-up");

    // The step's own read of the same expert starts beside the stuck one.
    let same = Arc::clone(&store);
    let acquire = std::thread::spawn(move || same.acquire(key(1)).unwrap().bytes().to_vec());
    until("the step reads it itself", || held.started() == [1, 7, 1]);
    held.release(1);
    assert_eq!(acquire.join().unwrap(), [2; LEN]);
    warm.join().unwrap();
    assert_eq!(held.started(), [1, 7, 1, 2]);
    let st = store.stats();
    assert_eq!((st.misses, st.evictions, st.pass_throughs), (2, 0, 0));
    assert_eq!(st.resident_bytes, 3 * SLOT as u64, "one copy of each");
}

/// While a step's read is under way no warm-up read starts, though a
/// reader is free.
///
/// Sabotage: make `readers_idle` always true, and expert 20 is read
/// beside the step's.
#[test]
fn no_warm_up_read_starts_while_a_step_is_reading() {
    let (store, held) = store(4, 4);
    held.hold(5);
    let step = Arc::clone(&store);
    let step = std::thread::spawn(move || step.acquire(key(5)).map(drop));
    until("the step's read starts", || held.started() == [5]);
    let warm = store.warm(vec![key(20)]).expect("a warmer");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(held.started(), [5], "a warm-up read beside a step's");
    held.release(5);
    step.join().unwrap().unwrap();
    warm.join().unwrap();
    assert_eq!(held.started(), [5, 20]);
}

/// While a launch reads the slab, a warmed expert waits outside it and
/// the store's lock stays free, so a resident expert is lent at once.
///
/// Sabotage: take the device lock with `lock` under
/// `Admission::Vacant`, and the acquire waits for the launch.
#[test]
fn a_lent_slab_makes_the_warm_up_wait_and_nobody_else() {
    let (store, held) = store(4, 1);
    store.acquire(key(0)).unwrap();
    let hit = store.with_slab(|_| {
        let warm = store.warm(vec![key(9)]).expect("a warmer");
        until("the warm-up read", || held.started() == [0, 9]);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!warm.is_finished());
        let hit = Arc::clone(&store);
        (warm, finishes(move || hit.acquire(key(0)).is_ok()))
    });
    let (warm, hit) = hit.unwrap();
    assert_eq!(hit, Some(true), "a step waited for the warm-up");
    warm.join().unwrap();
    assert!(store.is_resident(key(9)));
}

/// Who looks on during a warm-up sees an expert held once it is, not
/// before, and no read: neither announced nor counted.
///
/// Sabotage: leave the entries out of `try_residents`' keys.
#[test]
fn an_onlooker_sees_a_warmed_expert_once_it_is_held() {
    let (store, held) = store(4, 1);
    held.hold(2);
    let warm = store.warm(vec![key(1), key(2)]).expect("a warmer");
    until("the second read", || held.started() == [1, 2]);
    let seen = store.try_residents().expect("a read holds no lock");
    assert_eq!((seen.keys, seen.reading), (vec![key(1)], vec![]));
    assert_eq!(seen.bytes, SLOT as u64);
    held.release(2);
    warm.join().unwrap();
    let mut seen = store.try_residents().unwrap();
    seen.keys.sort_unstable();
    assert_eq!((seen.keys, seen.reading), (vec![key(1), key(2)], vec![]));
    assert_eq!(StoreWatch::counters(&*store), StoreCounters::default());
}

/// A model dropped while it warms goes at once, and the warmer after it.
#[test]
fn dropping_the_store_does_not_wait_for_the_warm_up() {
    let (store, held) = store(4, 1);
    held.hold(1);
    let warm = store.warm(vec![key(1), key(2)]).expect("a warmer");
    until("the warm-up read starts", || held.started() == [1]);
    let gone = Arc::downgrade(&store);
    drop(store);
    assert!(gone.upgrade().is_none(), "the warmer holds the store");
    held.release(1);
    warm.join().unwrap();
    assert_eq!(held.started(), [1], "it went on reading for nobody");
}

/// Slots are locked once they are filled, a piece at a time, no more than
/// allowed and only while there is room. What is in them is unchanged.
///
/// Sabotage: drop `lockable` from `lock_next`'s `end` and four are locked;
/// drop the `room` call and the first is locked at once.
#[cfg(unix)]
#[test]
fn filled_slots_are_locked_in_pieces_while_there_is_room() {
    let (store, _) = store(4, 1);
    let Storage::Slots(pool) = &store.storage else {
        unreachable!("a slot store")
    };
    pool.lock_up_to(3 * SLOT + 1);
    assert!(!pool.lock_next(SLOT, &|| true), "nothing is filled yet");
    store.acquire(key(0)).unwrap();
    assert!(!pool.lock_next(SLOT, &|| false), "locked without room");
    if !pool.lock_next(SLOT, &|| true) {
        assert_eq!(store.locked_slots(), 0, "this system locks nothing");
        return;
    }
    for e in 0..12 {
        let lease = store.acquire(key(e)).unwrap();
        assert_eq!(lease.bytes(), [e as u8 + 1; LEN]);
    }
    assert_eq!(store.locked_slots(), 1);
    assert!(pool.lock_next(SLOT, &|| true));
    assert_eq!(store.locked_slots(), 2, "a piece is one slot here");
    while pool.lock_next(1 << 20, &|| true) {}
    assert_eq!(store.locked_slots(), 3, "the bound is three");
}

/// The thread that follows the slots does not keep a dropped pool.
#[test]
fn the_locker_lets_go_of_a_dropped_store() {
    let (store, _) = store(4, 1);
    let (tx, rx) = mpsc::channel::<()>();
    store.lock_in_ram(u64::MAX, move || {
        let _held_by_the_thread = &tx;
        true
    });
    store.acquire(key(0)).unwrap();
    drop(store);
    let ended = rx.recv_timeout(Duration::from_secs(10));
    assert_eq!(ended, Err(mpsc::RecvTimeoutError::Disconnected));
}
