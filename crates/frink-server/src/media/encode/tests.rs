use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::*;

fn until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < deadline, "never: {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// No two prompts are inside the encoder together, and they go in the
/// order they came.
///
/// Sabotage: never set `encoding` in `EncodeTurns::wait` (together), or
/// drop the `front()` question (the order); red.
#[test]
fn prompts_encode_one_at_a_time_in_order() {
    let turns = EncodeTurns::default();
    let inside = AtomicUsize::new(0);
    let order = Mutex::new(Vec::new());
    let first = turns.wait(None).unwrap();
    std::thread::scope(|s| {
        for i in 0..8 {
            let (turns, inside, order) = (&turns, &inside, &order);
            s.spawn(move || {
                let done = in_turn(turns, (), 1, None, |_| {
                    let others = inside.fetch_add(1, Ordering::SeqCst);
                    order.lock().unwrap().push((i, others));
                    std::thread::sleep(Duration::from_millis(5));
                    inside.fetch_sub(1, Ordering::SeqCst);
                    Ok(Vec::new())
                });
                assert!(matches!(done, Ok(ImagePrompt::Chunks(..))));
            });
            // One more in line before the next comes.
            until("it is in line", || {
                turns.waiting() == i + 1 || !order.lock().unwrap().is_empty()
            });
        }
        let early = order.lock().unwrap().len();
        drop(first);
        assert_eq!(early, 0, "one encoded while the turn was taken");
    });
    let want: Vec<_> = (0..8).map(|i| (i, 0)).collect();
    assert_eq!(*order.lock().unwrap(), want, "(prompt, others inside)");
}

/// A cancelled wait ends while the encoder is busy, and the prompt behind
/// it still gets its turn. A token cancelled before the wait ends it too.
///
/// Sabotage: leave the ticket in `waiting` on a cancel; the one behind
/// never goes.
#[test]
fn a_cancelled_wait_leaves_the_line() {
    let turns = EncodeTurns::default();
    let busy = turns.wait(None).unwrap();
    let gone = CancelToken::new();
    gone.cancel();
    assert!(turns.wait(Some(&gone)).is_none());

    let token = CancelToken::new();
    let behind_went = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        let leaver = s.spawn(|| turns.wait(Some(&token)).is_none());
        until("the first waits", || turns.waiting() == 1);
        let sent = behind_went.0.clone();
        let behind = &turns;
        s.spawn(move || {
            // A bound of its own, so a wait that never ends is a failure
            // and not a hang.
            let last = CancelToken::new();
            let alarm = last.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(20));
                alarm.cancel();
            });
            sent.send(behind.wait(Some(&last)).is_some()).unwrap();
        });
        until("the second waits", || turns.waiting() == 2);
        token.cancel();
        assert!(leaver.join().unwrap(), "cancelled while the turn was taken");
        assert_eq!(turns.waiting(), 1);
        drop(busy);
    });
    assert!(behind_went.1.recv().unwrap(), "the one behind never went");
}
