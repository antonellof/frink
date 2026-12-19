//! Request `priority` in the continuous batcher (#541).
//!
//! Priority orders admission (ahead of cache depth, inside the existing
//! window and anti-starvation bounds) and preemption (lowest-priority
//! eligible row first, never evicting a row above the waiting request's
//! priority). It is a scheduling hint only and never alters the answer.

use std::collections::VecDeque;
use std::sync::mpsc;
use std::time::Duration;

use super::super::preempt;
use super::super::queue::QueueGate;
use super::super::row::Job;
use super::super::worker::admit;
use super::preempt::{assert_preempted, run_overlapping, Gate};
use super::*;

const DEADLINE: Duration = Duration::from_secs(60);

fn priority_job(
    prompt: Vec<usize>,
    max_tokens: usize,
    priority: Option<i32>,
) -> (Job, mpsc::Receiver<BatcherEvent>) {
    let (tx, rx) = mpsc::channel();
    let mut params = greedy_params(max_tokens, 7);
    params.priority = priority;
    (
        Job {
            prompt_tokens: prompt,
            params,
            stop_tokens: StopTokens::default(),
            reply: tx,
            abort: AbortId(0),
            blocks: 1,
            skips: 0,
            waited: 0,
            answer: None,
        },
        rx,
    )
}

fn priority_admit(waiting: VecDeque<Job>) -> (VecDeque<Prefill>, VecDeque<Job>) {
    let decoder = tiny_decoder();
    let queue = QueueGate::new(512);
    for _ in 0..waiting.len() {
        queue.try_reserve().expect("cap 512");
    }
    let budget = budget(4, None);
    let batcher_config = BatcherConfig {
        max_seqs: 1,
        prefill_chunk: 64,
        ..BatcherConfig::default()
    };
    let mut prefills: VecDeque<Prefill> = VecDeque::new();
    let mut waiting = waiting;
    admit(
        &decoder,
        &mut waiting,
        &mut prefills,
        &mut Rows::default(),
        &batcher_config,
        &queue,
        &budget,
        None,
        &Counters::default(),
    );
    (prefills, waiting)
}

/// **A high-priority request is admitted ahead of a waiting low-priority
/// one**, even without a radix cache configured.
///
/// Driven through `admit` itself with distinct prompt lengths so both
/// the admitted prefill and the remaining waiter are distinguishable.
#[test]
fn a_high_priority_job_is_admitted_ahead_of_a_waiting_low_priority_one() {
    let low_prompt = vec![10usize, 11, 12];
    let high_prompt = vec![20usize, 21, 22, 23, 24];
    let (low_job, _rx_low) = priority_job(low_prompt.clone(), 2, Some(1));
    let (high_job, _rx_high) = priority_job(high_prompt.clone(), 2, Some(5));

    let mut waiting: VecDeque<Job> = VecDeque::new();
    waiting.push_back(low_job);
    waiting.push_back(high_job);

    let (prefills, waiting) = priority_admit(waiting);

    assert_eq!(prefills.len(), 1, "max_seqs is 1, so one job is admitted");
    assert_eq!(
        prefills[0].params.priority,
        Some(5),
        "the high-priority job must be admitted first"
    );
    assert_eq!(
        prefills[0].answer.prompt_tokens,
        high_prompt.len(),
        "the admitted prefill must be the high-priority job's prompt"
    );
    assert_eq!(waiting.len(), 1, "the low-priority job stays waiting");
    assert_eq!(
        waiting[0].prompt_tokens, low_prompt,
        "the low-priority job must remain in the queue"
    );
    assert_eq!(
        waiting[0].skips, 1,
        "the skipped job must increment skips so anti-starvation still bites"
    );
}

/// **The default keeps arrival order**: two unprioritised jobs admit in
/// FIFO order.
#[test]
fn unprioritised_jobs_admit_in_arrival_order() {
    let first_prompt = vec![10usize, 11, 12];
    let second_prompt = vec![20usize, 21, 22, 23, 24];
    let (first_job, _rx_first) = priority_job(first_prompt.clone(), 2, None);
    let (second_job, _rx_second) = priority_job(second_prompt.clone(), 2, None);

    let mut waiting: VecDeque<Job> = VecDeque::new();
    waiting.push_back(first_job);
    waiting.push_back(second_job);

    let (prefills, waiting) = priority_admit(waiting);

    assert_eq!(prefills.len(), 1, "max_seqs is 1, so one job is admitted");
    assert_eq!(
        prefills[0].answer.prompt_tokens,
        first_prompt.len(),
        "arrival order must admit the first job first"
    );
    assert_eq!(
        waiting[0].prompt_tokens, second_prompt,
        "the second job must remain waiting"
    );
    assert_eq!(waiting[0].skips, 0, "no job was jumped");
}

/// **Preemption evicts the lowest-priority decoding row first**, even
/// when a higher-priority row was admitted more recently.
#[test]
fn make_room_evicts_the_lowest_priority_row_first() {
    let mut rows = Rows::default();
    let (mut low_row, _rr) = test_slot(4, 1);
    low_row.params.priority = Some(1);
    let (mut high_row, _hr) = test_slot(4, 2);
    high_row.params.priority = Some(3);
    let low_uid = rows.insert(low_row);
    let high_uid = rows.insert(high_row);

    let head = priority_head(Some(5));
    let config = BatcherConfig {
        preempt_after_ticks: Some(1),
        ..budget_config(4, 2)
    };
    let budget = budget(4, Some(2));
    assert!(budget.try_reserve(1));
    assert!(budget.try_reserve(1));

    let victims = preempt::make_room(&mut rows, 0, &head, head.blocks, &budget, &config);

    assert_eq!(victims.len(), 1, "one row frees enough room");
    assert_eq!(
        victims[0].params.priority,
        Some(1),
        "the lowest-priority row must be evicted first"
    );
    assert_eq!(rows.order, vec![high_uid], "the higher-priority row stays");
    assert!(rows.get(low_uid).is_none());
    assert!(rows.get(high_uid).is_some());
}

/// **Equal-priority preemption keeps newest-first order**, both for
/// explicit ties and when priority is absent.
#[test]
fn make_room_breaks_priority_ties_newest_first() {
    for prio in [None, Some(2)] {
        let mut rows = Rows::default();
        let (mut older, _r1) = test_slot(4, 1);
        older.params.priority = prio;
        older.prompt_ids = vec![1, 2, 3];
        older.pos = older.prompt_ids.len();
        let (mut newer, _r2) = test_slot(4, 2);
        newer.params.priority = prio;
        newer.prompt_ids = vec![4, 5, 6, 7];
        newer.pos = newer.prompt_ids.len();
        let older_uid = rows.insert(older);
        let newer_uid = rows.insert(newer);

        let head = priority_head(prio);
        let config = BatcherConfig {
            preempt_after_ticks: Some(1),
            ..budget_config(4, 2)
        };
        let budget = budget(4, Some(2));
        assert!(budget.try_reserve(1));
        assert!(budget.try_reserve(1));

        let victims = preempt::make_room(&mut rows, 0, &head, head.blocks, &budget, &config);

        assert_eq!(victims.len(), 1);
        assert_eq!(
            victims[0].prompt_tokens,
            vec![4, 5, 6, 7],
            "on a priority tie ({prio:?}), the most recently admitted row goes first"
        );
        assert_eq!(rows.order, vec![older_uid]);
        assert!(rows.get(newer_uid).is_none());
    }
}

/// **A waiting request never evicts a row with strictly higher priority.**
#[test]
fn make_room_never_evicts_a_row_with_more_priority() {
    for (running_prio, waiting_prio) in [(Some(3), Some(1)), (Some(1), None), (None, Some(-1))] {
        let mut rows = Rows::default();
        let (mut row, _r) = test_slot(4, 1);
        row.params.priority = running_prio;
        let uid = rows.insert(row);

        let head = priority_head(waiting_prio);
        let config = BatcherConfig {
            preempt_after_ticks: Some(1),
            ..budget_config(4, 1)
        };
        let budget = budget(4, Some(1));
        assert!(budget.try_reserve(1));

        let victims = preempt::make_room(&mut rows, 0, &head, head.blocks, &budget, &config);

        assert!(
            victims.is_empty(),
            "running {running_prio:?} must not be evicted for waiting {waiting_prio:?}"
        );
        assert_eq!(rows.order, vec![uid]);
    }
}

/// **`eviction_order` (shared by `make_room` and block-fault eviction
/// in `growth::reserve_step`) orders lowest priority first and breaks
/// ties newest first.**
#[test]
fn eviction_order_puts_lowest_priority_first_and_breaks_ties_newest_first() {
    let mut rows = Rows::default();
    let mut insert = |prio: Option<i32>| {
        let (mut slot, _rx) = test_slot(4, 1);
        slot.params.priority = prio;
        rows.insert(slot)
    };
    let p2_old = insert(Some(2));
    let p0 = insert(None);
    let p2_new = insert(Some(2));
    let p_neg = insert(Some(-1));

    assert_eq!(
        preempt::eviction_order(&rows),
        vec![p_neg, p0, p2_new, p2_old]
    );
}

/// **End-to-end admission through `ContinuousBatcher`**: while one
/// blocker holds the single seat, a low-priority request queues first
/// and a high-priority request queues second. When the seat opens, the
/// high-priority request starts and finishes before the low-priority
/// one, and both match sequential decode token for token.
#[test]
fn high_priority_request_runs_ahead_of_waiting_low_priority_end_to_end() {
    let decoder = tiny_decoder();
    let low_prompt = vec![1usize, 2, 3];
    let high_prompt = vec![7usize, 8, 9];
    let mut low_params = greedy_params(6, 5);
    low_params.priority = Some(1);
    let mut high_params = greedy_params(6, 9);
    high_params.priority = Some(5);

    let want_low = sequential_ids(&decoder, &low_prompt, &low_params);
    let want_high = sequential_ids(&decoder, &high_prompt, &high_params);

    let gate = Gate::default();
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&decoder),
        gate.decode(),
        BatcherConfig {
            max_seqs: 1,
            prefill_chunk: 64,
            ..BatcherConfig::default()
        },
    );

    let first_token_order: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));

    // Start blocker so the single seat is occupied and held in `gate`.
    let blocker = {
        let batcher = batcher.clone();
        thread::spawn(move || {
            batcher
                .generate_streaming(
                    vec![4usize, 5],
                    greedy_params(2, 1),
                    StopTokens::default(),
                    None::<fn(&str)>,
                )
                .expect("blocker finishes")
        })
    };
    gate.wait_entered();

    let spawn_waiter = |label: &'static str, prompt: Vec<usize>, params: GenerationParams| {
        let batcher = batcher.clone();
        let order = Arc::clone(&first_token_order);
        thread::spawn(move || {
            let mut recorded = false;
            batcher
                .generate_streaming(
                    prompt,
                    params,
                    StopTokens::default(),
                    Some(|_: &str| {
                        if !recorded {
                            recorded = true;
                            order.lock().unwrap().push(label);
                        }
                    }),
                )
                .expect("waiter finishes")
        })
    };

    // Queue low-priority first, confirm it is queued, then queue high.
    let low_handle = spawn_waiter("low", low_prompt, low_params);
    let deadline = std::time::Instant::now() + DEADLINE;
    while batcher.stats().queue_depth < 1 {
        assert!(std::time::Instant::now() < deadline, "low never queued");
        thread::yield_now();
    }
    thread::sleep(Duration::from_millis(20));

    let high_handle = spawn_waiter("high", high_prompt, high_params);
    while batcher.stats().queue_depth < 2 {
        assert!(std::time::Instant::now() < deadline, "high never queued");
        thread::yield_now();
    }
    thread::sleep(Duration::from_millis(20));

    gate.open();

    let _ = blocker.join().unwrap();
    let (_, low_ids, _, _) = low_handle.join().unwrap();
    let (_, high_ids, _, _) = high_handle.join().unwrap();

    assert_eq!(
        *first_token_order.lock().unwrap(),
        vec!["high", "low"],
        "the high-priority waiter must be admitted and produce tokens before the low-priority one"
    );
    assert_eq!(low_ids, want_low, "priority must not alter low's tokens");
    assert_eq!(high_ids, want_high, "priority must not alter high's tokens");
}

/// **End-to-end preemption through `ContinuousBatcher`**: a higher-
/// priority waiter preempts a lower-priority decoding row, whereas a
/// lower-priority waiter waits without preempting a higher-priority
/// decoding row. In both cases every request produces its exact
/// sequential tokens.
#[test]
fn end_to_end_preemption_respects_priority() {
    let decoder = tiny_decoder();
    let first_prompt = vec![1usize, 2, 3];
    let second_prompt = vec![7usize, 8, 9];
    let want_first = sequential_ids(&decoder, &first_prompt, &greedy_params(21, 5));
    let want_second = sequential_ids(&decoder, &second_prompt, &greedy_params(21, 9));

    let one_seat = BatcherConfig {
        max_seqs: 1,
        preempt_after_ticks: Some(0),
        ..budget_config(4, 6)
    };

    // Case 1: high-priority waiter preempts low-priority decoding row.
    let gate = Gate::default();
    let batcher =
        ContinuousBatcher::spawn_with_config(Arc::clone(&decoder), gate.decode(), one_seat);
    let mut low = greedy_params(21, 5);
    low.priority = Some(1);
    let mut high = greedy_params(21, 9);
    high.priority = Some(5);
    let [a, b] = run_overlapping(
        &batcher,
        &gate,
        (first_prompt.clone(), low),
        (second_prompt.clone(), high),
    );
    assert_preempted(&batcher.stats());
    assert_eq!(a.ids, want_first);
    assert_eq!(b.ids, want_second);

    // Case 2: low-priority waiter does NOT preempt high-priority row.
    let gate = Gate::default();
    let batcher =
        ContinuousBatcher::spawn_with_config(Arc::clone(&decoder), gate.decode(), one_seat);
    let mut high = greedy_params(21, 5);
    high.priority = Some(5);
    let mut low = greedy_params(21, 9);
    low.priority = Some(1);
    let [a, b] = run_overlapping(&batcher, &gate, (first_prompt, high), (second_prompt, low));
    assert_eq!(
        batcher.stats().preempted,
        0,
        "a lower-priority waiter must not preempt a higher-priority decoding row"
    );
    assert_eq!(a.ids, want_first);
    assert_eq!(b.ids, want_second);
}

/// **End-to-end block-fault preemption (`growth::reserve_step`)**:
/// when an older low-priority row and a newer high-priority row grow
/// together and outgrow the block budget, `eviction_order` evicts the
/// older low-priority row rather than the newer high-priority row, so
/// the high-priority request finishes first and both match sequential
/// decode token for token.
#[test]
fn block_fault_evicts_older_low_priority_row_ahead_of_newer_high_priority_row() {
    let decoder = tiny_decoder();
    let low_prompt = vec![1usize, 2, 3];
    let high_prompt = vec![7usize, 8, 9];
    let want_low = sequential_ids(&decoder, &low_prompt, &greedy_params(21, 5));
    let want_high = sequential_ids(&decoder, &high_prompt, &greedy_params(21, 9));

    let gate = Gate::default();
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&decoder),
        gate.decode(),
        BatcherConfig {
            // Wait bound unreachable: every eviction here is a block fault.
            preempt_after_ticks: Some(u32::MAX),
            ..budget_config(4, 6)
        },
    );

    let finish_order: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let spawn = |label: &'static str, prompt: Vec<usize>, prio: i32, seed: u64| {
        let batcher = batcher.clone();
        let finish_order = Arc::clone(&finish_order);
        thread::spawn(move || {
            let mut params = greedy_params(21, seed);
            params.priority = Some(prio);
            let out = batcher
                .generate_streaming(prompt, params, StopTokens::default(), None::<fn(&str)>)
                .expect("request finishes");
            finish_order.lock().unwrap().push(label);
            out
        })
    };

    // Start low-priority first (older), hold in `gate`, then queue high-priority (newer).
    let low_handle = spawn("low", low_prompt, 1, 5);
    gate.wait_entered();
    let high_handle = spawn("high", high_prompt, 5, 9);
    let deadline = std::time::Instant::now() + DEADLINE;
    while batcher.stats().queue_depth == 0 {
        assert!(std::time::Instant::now() < deadline, "high never queued");
        thread::yield_now();
    }
    thread::sleep(Duration::from_millis(20));
    gate.open();

    let (_, low_ids, _, _) = low_handle.join().unwrap();
    let (_, high_ids, _, _) = high_handle.join().unwrap();

    assert_preempted(&batcher.stats());
    assert_eq!(
        *finish_order.lock().unwrap(),
        vec!["high", "low"],
        "block-fault eviction must evict the older low-priority row so the high-priority row finishes first"
    );
    assert_eq!(low_ids, want_low);
    assert_eq!(high_ids, want_high);
}

fn priority_head(priority: Option<i32>) -> Job {
    let (job, _rx) = priority_job(vec![10usize, 11], 2, priority);
    Job {
        skips: 0,
        waited: 2,
        ..job
    }
}

/// **A capped key cannot get ahead of one allowed more** (#880), not
/// even by leaving `priority` out: under a limit below 0 that request
/// runs at the limit, behind a later one at the default.
#[test]
fn a_capped_key_waits_behind_a_key_allowed_a_higher_priority() {
    use crate::api_keys::PriorityCap;
    for (capped, asked, other) in [
        (PriorityCap::at(1), Some(1), Some(5)),
        (PriorityCap::at(-1), None, None),
    ] {
        assert!(capped.admit(other.or(Some(0))).is_err());
        let first = capped.admit(asked).unwrap();
        let second = PriorityCap::NONE.admit(other).unwrap();
        let (first_job, _rx_first) = priority_job(vec![10usize, 11, 12], 2, first);
        let (second_job, _rx_second) = priority_job(vec![20usize, 21, 22, 23], 2, second);
        let (prefills, waiting) = priority_admit(VecDeque::from([first_job, second_job]));
        assert_eq!(prefills[0].answer.prompt_tokens, 4, "asked {asked:?}");
        assert_eq!(waiting[0].prompt_tokens, vec![10, 11, 12]);
    }
}
