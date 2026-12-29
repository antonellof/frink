//! A token's text beside the forward that feeds it, or before it: the same
//! answers (`super::super::overlap`).

use super::speculate::{paged_store, partial_draft_of, sampled_params};
use super::*;

/// Letters that repeat, so a stop string is soon met.
fn letters() -> DecodeFn {
    Arc::new(|ids: &[usize]| ids.iter().map(|id| b'X' + (id % 3) as u8).collect())
}

/// What a client sees of one answer, in order.
type Seen = (FinishReason, Vec<usize>, String, usize);

struct Setup {
    overlap: bool,
    speculate: bool,
    paged: bool,
}

/// The answers to `jobs` sent at once, and the forwards they took.
fn answers(decoder: &Arc<Decoder>, jobs: &[GenerationParams], setup: Setup) -> (Vec<Seen>, u64) {
    let config = BatcherConfig {
        overlap: setup.overlap,
        speculate: setup.speculate,
        prefill_chunk: 4,
        ..BatcherConfig::default()
    };
    let ceiling = Arc::new(ContextCeiling::new(
        config.max_context,
        frink_models::KvShape::host(&decoder.config),
    ));
    let store = setup.paged.then(|| paged_store(decoder));
    let free = store.as_ref().map(|s| s.store.free_groups());
    let batcher = ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(decoder),
        letters(),
        config,
        ceiling,
        store.clone(),
        setup
            .speculate
            .then(|| partial_draft_of(decoder.config.clone())),
    );
    let threads: Vec<_> = jobs
        .iter()
        .cloned()
        .enumerate()
        .map(|(i, params)| {
            let batcher = batcher.clone();
            let p = i.min(5);
            let prompt = vec![1 + p, 2, 3, 1 + p, 2, 3];
            thread::spawn(move || {
                let (finish, ids, text, usage) = batcher
                    .generate(prompt, params, StopTokens::default())
                    .expect("batch generate");
                (finish, ids, text, usage.completion_tokens)
            })
        })
        .collect();
    let seen = threads.into_iter().map(|t| t.join().unwrap()).collect();
    if let (Some(store), Some(free)) = (store, free) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while store.store.free_groups() != free {
            assert!(std::time::Instant::now() < deadline, "a page leaked");
            thread::yield_now();
        }
    }
    (seen, batcher.stats().decode_steps)
}

/// Rows that run to their length and rows a stop string ends, greedy and
/// seeded, plain and drafting, on both KV stores.
///
/// Sabotage: in the worker, settle a row whose answer a stop string has
/// ended instead of discarding its step; red.
#[test]
fn text_beside_the_forward_changes_no_answer() {
    let decoder = tiny_decoder();
    let stopped = |mut p: GenerationParams, stop: &str| {
        p.stop = vec![stop.to_string()];
        p
    };
    let jobs = [
        greedy_params(24, 7),
        stopped(greedy_params(40, 3), "XY"),
        sampled_params(20, 11),
        stopped(sampled_params(40, 5), "ZX"),
        stopped(sampled_params(40, 9), "YY"),
        // One of these ends on its first token, the one a drafting row is
        // fed with a block after it: later ones follow a settled block.
        stopped(greedy_params(40, 1), "X"),
        stopped(greedy_params(40, 1), "Y"),
        stopped(greedy_params(40, 1), "Z"),
    ];
    for speculate in [false, true] {
        for paged in [false, true] {
            let run = |overlap| {
                let setup = Setup {
                    overlap,
                    speculate,
                    paged,
                };
                answers(&decoder, &jobs, setup).0
            };
            let before = run(false);
            assert!(before.iter().any(|a| a.1.len() == 1), "{before:?}");
            let ended = before.iter().filter(|a| a.0 != FinishReason::Length);
            assert!(ended.count() >= 2, "too few stops met: {before:?}");
            assert_eq!(
                run(true),
                before,
                "speculate {speculate}, paged {paged}: the answers changed"
            );
        }
    }
}

/// The switch does something: a stop string is met after its token was fed,
/// so the answer costs the one forward that is thrown away.
#[test]
fn a_stop_string_met_beside_the_forward_costs_one_step() {
    let decoder = tiny_decoder();
    let mut params = sampled_params(40, 5);
    params.stop = vec!["ZX".to_string()];
    let run = |overlap| {
        let setup = Setup {
            overlap,
            speculate: false,
            paged: false,
        };
        answers(&decoder, std::slice::from_ref(&params), setup)
    };
    let ((before, steps), (beside, more)) = (run(false), run(true));
    assert!(matches!(before[0].0, FinishReason::StopSequence(_)));
    assert_eq!(beside, before);
    assert_eq!(more, steps + 1);
}
