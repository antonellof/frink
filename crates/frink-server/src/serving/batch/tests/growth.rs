//! Lazy KV growth (`super::super::growth`, #690): with preemption on, a
//! row reserves what its prefill writes and takes the rest as it
//! decodes, and a step that cannot get a block preempts.
//!
//! The scenario is the preemption tests' (`super::preempt`): two
//! requests, the worker held inside the first one's first token until
//! the second is queued. Here the server holds BOTH prompts but not
//! both answers, and the wait bound is set past reach, so every
//! eviction is a block fault and none is `make_room`'s.

use std::collections::BTreeSet;

use super::super::counters::BatcherStats;
use super::super::preempt::MAX_PREEMPTIONS;
use super::preempt::{assert_preempted, run_overlapping, Gate, Seen};
use super::*;

const BLOCK: usize = 4;
const MAX_TOKENS: usize = 21;
/// Three prompt tokens and 21 of answer: 24 positions, 6 blocks.
const LIFETIME_BLOCKS: usize = 6;
/// A wait bound nothing reaches: the job admission takes next never
/// waits this long, so `make_room` never evicts and every eviction
/// below is a block fault.
const NEVER: Option<u32> = Some(u32::MAX);

fn prompts() -> [Vec<usize>; 2] {
    [vec![1, 2, 3], vec![7, 8, 9]]
}

/// The unpreempted answers, from the private sequential decode, which
/// the batcher's single-token-chunk path matches token for token.
fn reference(decoder: &Decoder) -> Vec<Vec<usize>> {
    prompts()
        .iter()
        .map(|p| sequential_ids(decoder, p, &greedy_params(MAX_TOKENS, 4)))
        .collect()
}

fn run(batcher: &ContinuousBatcher, gate: &Gate) -> [Seen; 2] {
    let [a, b] = prompts();
    run_overlapping(
        batcher,
        gate,
        (a, greedy_params(MAX_TOKENS, 4)),
        (b, greedy_params(MAX_TOKENS, 4)),
    )
}

/// Both answers are the unpreempted ones, streamed whole, and the
/// evictions stayed within the bound.
fn assert_unchanged(label: &str, seen: &[Seen; 2], reference: &[Vec<usize>], stats: &BatcherStats) {
    assert_preempted(stats);
    assert!(
        stats.preempted <= 2 * u64::from(MAX_PREEMPTIONS),
        "{label}: {} evictions for two rows, past {MAX_PREEMPTIONS} each",
        stats.preempted
    );
    for (i, seen) in seen.iter().enumerate() {
        assert_eq!(seen.ids, reference[i], "{label}: row {i} changed");
        assert_eq!(seen.finish, FinishReason::Length, "{label}: row {i}");
        assert_eq!(
            seen.text,
            identity_decode_text(&reference[i]),
            "{label}: row {i} text"
        );
        assert_eq!(
            seen.deltas.concat(),
            seen.text,
            "{label}: row {i} streamed deltas"
        );
    }
    assert_eq!(
        stats.queue_depth, 0,
        "{label}: the queue gate leaked a slot"
    );
}

/// **What admission takes: the prefill's blocks for a row that may
/// grow, the whole answer for one that may not.**
///
/// A row may not grow without preemption (nothing could relieve its
/// fault), on a sliding lease (preemption refuses those), or once it
/// has been preempted `MAX_PREEMPTIONS` times (the termination bound:
/// such a row must be able to finish without faulting).
#[test]
fn a_row_reserves_its_prefill_only_while_it_can_be_preempted() {
    let ledger = budget(BLOCK, Some(16));
    let (mut job, _rx) = abortable_job(AbortId(1), vec![1, 2, 3, 4, 5]);
    job.blocks = LIFETIME_BLOCKS;
    let eager = BatcherConfig::default();
    let lazy = BatcherConfig {
        preempt_after_ticks: NEVER,
        ..BatcherConfig::default()
    };

    let r = Reservation::for_job(&job, &ledger, &eager, false);
    assert_eq!(
        (r.blocks, r.grows),
        (LIFETIME_BLOCKS, false),
        "preemption off"
    );
    let r = Reservation::for_job(&job, &ledger, &lazy, true);
    assert_eq!(
        (r.blocks, r.grows),
        (LIFETIME_BLOCKS, false),
        "a sliding lease"
    );
    let r = Reservation::for_job(&job, &ledger, &lazy, false);
    assert_eq!(
        (r.blocks, r.grows),
        (2, true),
        "five prompt positions are two blocks of four"
    );

    // A preempted job prefills its prompt AND what it had generated.
    let mut answer = Answer::fresh(&job.params, 5, None);
    answer.tokens.generated_ids = vec![9, 9, 9, 9];
    job.answer = Some(Box::new(answer));
    let r = Reservation::for_job(&job, &ledger, &lazy, false);
    assert_eq!(
        (r.blocks, r.grows),
        (3, true),
        "nine positions are three blocks"
    );

    job.answer.as_mut().unwrap().preemptions = MAX_PREEMPTIONS;
    let r = Reservation::for_job(&job, &ledger, &lazy, false);
    assert_eq!(
        (r.blocks, r.grows),
        (LIFETIME_BLOCKS, false),
        "a row past the bound runs to completion on its whole answer"
    );
}

/// **On a block budget, two rows that each fit run together, a step
/// that cannot get a block preempts, and both answers are the
/// unpreempted ones.**
///
/// The budget is one answer (6 blocks): reserving whole answers, the
/// second request would wait for the first to finish. Growing, both
/// run until they outgrow it. That they ran TOGETHER is read off the
/// decode steps: one row at a time takes one step per token, 42, and
/// any step that decoded both takes fewer.
///
/// Confirmed to FAIL when `Reservation::for_job` always reserves the
/// whole answer (nothing is preempted, and the rows take 42 steps),
/// and when `Slot::preempt` gives back the whole answer instead of what
/// the row holds (the ledger's over-release assertion).
#[test]
fn rows_grow_on_a_block_budget_and_a_block_fault_preempts() {
    let decoder = tiny_decoder();
    let want = reference(&decoder);
    let gate = Gate::default();
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&decoder),
        gate.decode(),
        BatcherConfig {
            preempt_after_ticks: NEVER,
            ..budget_config(BLOCK, LIFETIME_BLOCKS)
        },
    );
    let seen = run(&batcher, &gate);
    let stats = batcher.stats();
    assert_unchanged("block budget", &seen, &want, &stats);
    assert!(
        stats.decode_steps < 2 * MAX_TOKENS as u64,
        "{} decode steps for two answers of {MAX_TOKENS}: the rows never ran together",
        stats.decode_steps
    );
    assert_eq!(
        stats.kv_blocks_free, LIFETIME_BLOCKS,
        "a row's blocks were not all given back"
    );
}

/// A paged store of `groups` page groups of [`BLOCK`] positions.
fn paged_store(decoder: &Decoder, groups: usize, radix: bool) -> PagedKvConfig {
    PagedKvConfig {
        store: Arc::new(frink_core::cache::SharedPagedKv::new(
            decoder.layers.len(),
            BLOCK,
            groups,
            decoder.config.n_kv_heads,
            decoder.config.head_dim,
        )),
        queue_wait: std::time::Duration::ZERO,
        radix: radix.then(|| Arc::new(Mutex::new(crate::policy::radix::SaltedRadix::new(BLOCK)))),
        anchor_token: None,
        slide_interval: crate::policy::pool_budget::DEFAULT_SWA_EVICTION_INTERVAL,
    }
}

/// **On a paged store, a lease grows a page group at a time, a step the
/// store cannot serve preempts, and every page comes back.**
///
/// No block budget here: the STORE is what runs short, at 8 groups for
/// two answers of 6. With a prefix tree the eviction publishes the row
/// first, so the store is short of pages the tree holds, and growing
/// takes them back before it preempts anybody.
///
/// Every page is accounted at the end: the tree's are evicted by hand,
/// and then the store must be whole. A lease that let
/// `PagedKvCache::push` take a page by itself would leave one no lease
/// records, and it would still be missing here.
///
/// Confirmed to FAIL when `Slot::reserve_to` does not grow the lease:
/// the forward then takes pages the lease never records, until the
/// store runs dry under it mid-step.
#[test]
fn a_paged_lease_grows_and_a_store_fault_preempts() {
    const GROUPS: usize = 8;
    let decoder = tiny_decoder();
    let want = reference(&decoder);
    for radix in [false, true] {
        let label = if radix { "paged, prefix tree" } else { "paged" };
        let config = paged_store(&decoder, GROUPS, radix);
        let store = Arc::clone(&config.store);
        let tree = config.radix.clone();
        let gate = Gate::default();
        let batcher = ContinuousBatcher::spawn_with_config_paged(
            Arc::clone(&decoder),
            gate.decode(),
            BatcherConfig {
                prefill_chunk: 1,
                preempt_after_ticks: NEVER,
                ..BatcherConfig::default()
            },
            Some(config),
        );
        let seen = run(&batcher, &gate);
        let stats = batcher.stats();
        assert_unchanged(label, &seen, &want, &stats);
        assert!(
            stats.decode_steps < 2 * MAX_TOKENS as u64,
            "{label}: the rows never ran together"
        );
        if let Some(tree) = tree {
            let mut tree = tree.lock().unwrap();
            let all = tree.evictable_size();
            let groups: BTreeSet<u32> = tree.evict(all).into_iter().collect();
            for g in groups {
                store.release_group(frink_core::cache::PageGroup(g));
            }
        }
        assert_eq!(
            store.free_groups(),
            GROUPS,
            "{label}: a page the leases took did not come back"
        );
    }
}

/// A step launched while one runs writes the row after that one's, and the
/// row must hold the KV for both: nobody is evicted for it.
///
/// Sabotage: in `goes_on`, count one row; red.
#[test]
fn a_step_is_launched_ahead_only_into_blocks_the_row_holds() {
    use super::super::ahead::goes_on;
    let budget = budget(4, Some(4));
    let (mut slot, _reply) = test_slot(9, 1);
    slot.blocks = 1;
    slot.answer.tokens.generated_ids.push(5);
    for (rows, goes) in [(0, true), (2, true), (3, false), (4, false)] {
        slot.at = Cursor::default();
        slot.at.advance_tokens(rows);
        assert_eq!(goes_on(&slot, &budget), goes, "{rows} rows held");
    }
}
