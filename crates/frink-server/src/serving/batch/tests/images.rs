//! Prompts that hold an image, on the scheduler: the private loop's
//! tokens (`eval_chunks`, then one token at a time) whatever the prefill
//! budget and whoever shares the batch, and what becomes of an image row
//! when KV runs short. libmtmd's own tokens are held in
//! `media::tests::served::batched`; the rows here are made up, so that
//! two images can differ in nothing but their pixels.
#![cfg(not(any(feature = "cuda", feature = "rocm", feature = "vulkan")))]

use frink_models::decoder::RowAttention;
use frink_models::mmproj::cursor::CacheRows;
use frink_models::mmproj::decode::{eval_chunks, Chunk, ImageRows, ENDS_WITH_AN_IMAGE};

use super::super::growth::reserve_step;
use super::super::preempt::{eviction_order, MAX_PREEMPTIONS};
use super::preempt::{run_overlapping, Gate};
use super::*;

const MAX_TOKENS: usize = 12;

/// How a text model takes an image's rows, and a fixture that does.
const MROPE: (&str, RowAttention) = ("qwen2vl_sections", RowAttention::Causal);
const TEXT: (&str, RowAttention) = ("pixtral_text", RowAttention::Causal);
const NON_CAUSAL: (&str, RowAttention) = ("gemma3_text", RowAttention::NonCausal);

fn decoder(fixture: &str) -> Arc<Decoder> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../frink-models/tests/fixtures/{fixture}_tiny.gguf"
    ));
    let loaded = crate::model::load_from_path(path.to_str().unwrap()).unwrap();
    let crate::model::LoadedModel::Gguf(g) = loaded.model else {
        panic!("{fixture} loads on the generic decoder");
    };
    Arc::new(g.decoder)
}

/// Three tokens, a 4 by 3 image of rows drawn from `seed`, two tokens.
/// Twelve rows that advance an M-RoPE position by four.
fn prompt(decoder: &Decoder, attention: RowAttention, seed: usize) -> Arc<[Chunk]> {
    let width = decoder.embedding_row_width().unwrap();
    let data = (0..12 * width)
        .map(|i| (((i + 1) * (seed + 3) * 7919) % 2003) as f32 / 1001.5 - 1.0)
        .collect();
    Arc::new([
        Chunk::Text(vec![1, 2, 3]),
        Chunk::Image(ImageRows {
            data,
            width,
            nx: 4,
            ny: 3,
            attention,
        }),
        Chunk::Text(vec![5, 6]),
    ])
}

/// The private loop's answer.
fn alone(decoder: &Decoder, chunks: &[Chunk]) -> Vec<usize> {
    let mut caches = decoder.config.new_kv_caches();
    let at = eval_chunks(decoder, chunks, 0, N_BATCH, &mut caches).unwrap();
    let (mut logits, mut pos) = (at.logits, at.n_past);
    let mut sampler = Sampler::new(0);
    let mut out = Vec::new();
    while out.len() < MAX_TOKENS {
        let next = sampler
            .sample(
                &logits,
                &SamplingParams::default(),
                frink_models::PenaltyWindow::new(&[], &out),
            )
            .unwrap();
        out.push(next);
        logits = decoder.forward_token(next, pos, &mut caches);
        pos += 1;
    }
    out
}

fn config(prefill_chunk: usize) -> BatcherConfig {
    BatcherConfig {
        prefill_chunk,
        ..BatcherConfig::default()
    }
}

fn params() -> GenerationParams {
    greedy_params(MAX_TOKENS, 0)
}

/// The private loop's tokens at every budget, for the three ways a text
/// model takes an image, and the image's rows in the bill.
///
/// Sabotage: each of these goes red. Rows for the position in
/// `PrefillState::step_chunk` (M-RoPE); rows for the position in the
/// worker's `positions` (M-RoPE); the budget for a non-causal image in
/// `ChunkRun::next`.
#[test]
fn an_image_prompt_answers_as_the_private_loop_at_every_budget() {
    for (fixture, attention) in [MROPE, TEXT, NON_CAUSAL] {
        let decoder = decoder(fixture);
        let chunks = prompt(&decoder, attention, 1);
        let want = alone(&decoder, &chunks);
        for budget in [1, 2, 5, 11, 64] {
            let batcher = ContinuousBatcher::spawn_with_config(
                Arc::clone(&decoder),
                identity_decode(),
                config(budget),
            );
            let (finish, ids, _, usage) = batcher
                .generate(Arc::clone(&chunks), params(), StopTokens::default())
                .unwrap();
            assert_eq!(ids, want, "{fixture} at {budget} rows a tick");
            assert_eq!(finish, FinishReason::Length);
            assert_eq!(
                usage.prompt_tokens, 17,
                "{fixture}: every image row is billed"
            );
        }
    }
}

/// After an M-RoPE image the rows and the position are two numbers, and
/// each is the one the KV and the next token need.
///
/// Sabotage: swap them in `PrefillState::into_decode_start`.
#[test]
fn rows_and_position_part_at_an_mrope_image() {
    for ((fixture, attention), next) in [(MROPE, 3 + 4 + 2), (TEXT, 17), (NON_CAUSAL, 17)] {
        let decoder = decoder(fixture);
        let chunks = prompt(&decoder, attention, 1);
        let mut state = PrefillState::new_media(decoder, chunks.into(), 4, None);
        while !state.step_chunk(4, N_BATCH).unwrap() {}
        let (kv, _, at, _) = state.into_decode_start();
        assert_eq!(at.rows, CacheRows(17), "{fixture}");
        assert_eq!(kv.at(), at, "{fixture}");
        assert_eq!(at.next.0, next, "{fixture}");
    }
}

/// A non-causal image runs whole in one tick, past its budget; a causal
/// one keeps to it.
#[test]
fn only_a_non_causal_image_runs_past_the_ticks_budget() {
    for ((fixture, attention), want) in [(NON_CAUSAL, 12), (TEXT, 4), (MROPE, 4)] {
        let decoder = decoder(fixture);
        let mut state = PrefillState::new_media(
            Arc::clone(&decoder),
            prompt(&decoder, attention, 1).into(),
            4,
            None,
        );
        assert!(!state.step_chunk(4, N_BATCH).unwrap());
        assert_eq!(state.tokens_processed(), 3, "the text before the image");
        assert!(!state.step_chunk(4, N_BATCH).unwrap());
        assert_eq!(state.tokens_processed(), 3 + want, "{fixture}");
    }
}

/// Two rows in one batch with the same text and different images answer
/// each from its own, and so does an image row beside a text row.
///
/// Sabotage: give the worker's `positions` the rows; the M-RoPE rows go
/// wrong.
#[test]
fn rows_that_share_a_batch_answer_from_their_own_images() {
    for (fixture, attention) in [MROPE, TEXT, NON_CAUSAL] {
        let decoder = decoder(fixture);
        let [a, b] = [1, 2].map(|seed| prompt(&decoder, attention, seed));
        let want = [alone(&decoder, &a), alone(&decoder, &b)];
        assert_ne!(want[0], want[1], "{fixture}: the images must tell apart");
        let words = vec![4, 9, 2, 7];
        let text = sequential_ids(&decoder, &words, &params());

        let pairs: [(BatchPrompt, BatchPrompt, [&Vec<usize>; 2]); 3] = [
            (a.clone().into(), b.into(), [&want[0], &want[1]]),
            (a.clone().into(), words.clone().into(), [&want[0], &text]),
            (words.into(), a.into(), [&text, &want[0]]),
        ];
        for (i, (first, second, want)) in pairs.into_iter().enumerate() {
            let gate = Gate::default();
            let batcher = ContinuousBatcher::spawn_with_config(
                Arc::clone(&decoder),
                gate.decode(),
                config(5),
            );
            let seen = run_overlapping(&batcher, &gate, (first, params()), (second, params()));
            assert_eq!(&seen[0].ids, want[0], "{fixture}, pair {i}, first row");
            assert_eq!(&seen[1].ids, want[1], "{fixture}, pair {i}, second row");
            // Fewer steps than tokens: they did share a batch.
            assert!(batcher.stats().decode_steps < 2 * MAX_TOKENS as u64);
        }
    }
}

/// With KV for both prompts and not both answers, the text row gives way
/// and is computed again; the image row is never evicted, and both answer
/// as they do alone.
///
/// Sabotage: make `BatchPrompt::recomputable` true for an image; the
/// image row is evicted and answers without its image, or not at all.
#[test]
fn a_text_row_gives_way_to_an_image_row_and_never_the_reverse() {
    let (fixture, attention) = MROPE;
    let decoder = decoder(fixture);
    let image = prompt(&decoder, attention, 1);
    let words = vec![4, 9, 2, 7];
    let want = [
        alone(&decoder, &image),
        sequential_ids(&decoder, &words, &params()),
    ];
    // Blocks of 4: 8 for the image's 17 + 12 rows, 4 for the text's 16,
    // and 10 in all. The text prefills in one and needs a fourth.
    for image_first in [true, false] {
        let gate = Gate::default();
        let batcher = ContinuousBatcher::spawn_with_config(
            Arc::clone(&decoder),
            gate.decode(),
            BatcherConfig {
                prefill_chunk: 64,
                preempt_after_ticks: Some(u32::MAX),
                // A draft would take blocks ahead of the fault this needs.
                speculate: false,
                ..budget_config(4, 10)
            },
        );
        let image = (BatchPrompt::from(Arc::clone(&image)), params());
        let text = (BatchPrompt::from(words.clone()), params());
        let (seen, want) = if image_first {
            let seen = run_overlapping(&batcher, &gate, image, text);
            (seen, [&want[0], &want[1]])
        } else {
            let seen = run_overlapping(&batcher, &gate, text, image);
            (seen, [&want[1], &want[0]])
        };
        for (seen, want) in seen.iter().zip(want) {
            assert_eq!(&seen.ids, want, "image first: {image_first}");
        }
        let stats = batcher.stats();
        assert!(stats.preempted > 0, "nothing ran short: {stats:?}");
        assert!(stats.preempted <= u64::from(MAX_PREEMPTIONS), "{stats:?}");
        assert_eq!(stats.kv_blocks_free, 10, "{stats:?}");
    }
}

/// An image row holds its whole answer from admission, so it has no block
/// fault to relieve. Were a row short of KV with nothing to evict all the
/// same, it ends with the pool's refusal: no panic, and the batch lives.
///
/// Sabotage: drop `recomputable` from `Reservation::for_job`.
#[test]
fn an_image_row_reserves_its_answer_and_a_stuck_row_is_refused() {
    let (fixture, attention) = TEXT;
    let chunks = prompt(&decoder(fixture), attention, 1);
    let ledger = budget(4, Some(8));
    let (mut job, _rx) = abortable_job(AbortId(1), vec![1]);
    job.prompt = Arc::clone(&chunks).into();
    job.blocks = 8;
    let growing = BatcherConfig {
        preempt_after_ticks: Some(1),
        ..BatcherConfig::default()
    };
    let r = Reservation::for_job(&job, &ledger, &growing, false);
    assert_eq!((r.blocks, r.grows), (8, false));

    let (mut slot, rx) = test_slot(8, 0);
    slot.prompt = chunks.into();
    slot.at = Cursor {
        rows: CacheRows(32),
        ..Cursor::default()
    };
    slot.blocks = 8;
    assert!(ledger.try_reserve(8));
    let mut rows = Rows::default();
    rows.insert(slot);
    assert!(
        eviction_order(&rows).is_empty(),
        "an image row is no victim"
    );
    assert!(reserve_step(&mut rows, &ledger).is_empty());
    rows.flush_finished(&ledger);
    assert!(rows.is_empty());
    assert_eq!(ledger.free(), 8, "its blocks went back");
    match finished_result(rx.recv().unwrap()) {
        Err(DecodeError::KvPoolExhausted) => {}
        other => panic!("not refused by name: {other:?}"),
    }
}

/// A prompt that cannot be answered is refused by name and gives its
/// blocks back, and the next request is served.
///
/// Sabotage: drop `budget.release` from the worker's error arm.
#[test]
fn a_refused_image_prompt_frees_its_row() {
    let (fixture, attention) = TEXT;
    let decoder = decoder(fixture);
    let good = prompt(&decoder, attention, 1);
    let ends: Arc<[Chunk]> = good[..2].to_vec().into();
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&decoder),
        identity_decode(),
        BatcherConfig {
            prefill_chunk: 64,
            ..budget_config(4, 8)
        },
    );
    match batcher.generate(ends, params(), StopTokens::default()) {
        Err(DecodeError::Unsupported(why)) => assert_eq!(why, ENDS_WITH_AN_IMAGE),
        other => panic!("not refused: {other:?}"),
    }
    let want = alone(&decoder, &good);
    let (_, ids, _, _) = batcher
        .generate(good, params(), StopTokens::default())
        .unwrap();
    assert_eq!(ids, want);
}

/// A prefill that fails leaves the `running` gauge at zero (#976).
///
/// Sabotage: drop the store before the worker's `recv`.
#[test]
fn the_running_gauge_returns_to_zero_after_a_failed_prefill() {
    let (fixture, attention) = TEXT;
    let decoder = decoder(fixture);
    let ends: Arc<[Chunk]> = prompt(&decoder, attention, 1)[..2].to_vec().into();
    let batcher = ContinuousBatcher::spawn_with_config(decoder, identity_decode(), config(64));
    match batcher.generate(ends, params(), StopTokens::default()) {
        Err(DecodeError::Unsupported(why)) => assert_eq!(why, ENDS_WITH_AN_IMAGE),
        other => panic!("not refused: {other:?}"),
    }
    super::cancel::assert_nothing_seated(&batcher);
}

/// Pages held for an image prompt's forks come back when its prefill
/// fails (`super::forks` has the other ways out).
///
/// Sabotage: leave `for_forks` out of `PagedLease::drop`.
#[test]
fn a_refused_image_prompt_gives_its_forks_pages_back() {
    let (fixture, attention) = TEXT;
    let decoder = decoder(fixture);
    let good = prompt(&decoder, attention, 1);
    let ends: Arc<[Chunk]> = good[..2].to_vec().into();
    let store = super::speculate::paged_store(&decoder);
    let free = store.store.free_groups();
    let batcher = ContinuousBatcher::spawn_with_config_paged(
        Arc::clone(&decoder),
        identity_decode(),
        budget_config(4, 64),
        Some(store.clone()),
    );
    let three = GenerationParams { n: 3, ..params() };
    let none = None::<fn(usize, &str)>;
    match batcher.generate_choices(ends, three, StopTokens::default(), none) {
        Err(DecodeError::Unsupported(why)) => assert_eq!(why, ENDS_WITH_AN_IMAGE),
        other => panic!("not refused: {other:?}"),
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while (store.store.free_groups(), batcher.stats().kv_blocks_free) != (free, 64) {
        assert!(std::time::Instant::now() < deadline, "kept");
        thread::yield_now();
    }
}

/// Several answers to one image prompt, on both stores: greedy, so each
/// must be the one answer, and the image's rows are billed once.
///
/// Sabotage: `at: Cursor::default()` for a fork in `fork::seat`.
#[test]
fn several_answers_to_an_image_prompt_go_on_from_its_rows() {
    for (fixture, attention) in [MROPE, TEXT, NON_CAUSAL] {
        let decoder = decoder(fixture);
        let chunks = prompt(&decoder, attention, 1);
        let want = alone(&decoder, &chunks);
        for paged in [false, true] {
            let store = paged.then(|| super::speculate::paged_store(&decoder));
            let batcher = ContinuousBatcher::spawn_with_config_paged(
                Arc::clone(&decoder),
                identity_decode(),
                config(5),
                store,
            );
            let three = GenerationParams { n: 3, ..params() };
            let none = None::<fn(usize, &str)>;
            let chunks = Arc::clone(&chunks);
            let out = batcher
                .generate_choices(chunks, three, StopTokens::default(), none)
                .unwrap();
            for choice in &out.choices {
                assert_eq!(choice.ids, want, "{fixture}, paged {paged}");
            }
            assert_eq!(out.choices.len(), 3);
            assert_eq!(out.usage.prompt_tokens, 17);
        }
    }
}

/// Its client gone by the time it is queued, an image request ends
/// `cancelled` with its blocks back and no token generated.
#[test]
fn an_image_request_whose_client_left_frees_its_row() {
    let (fixture, attention) = TEXT;
    let decoder = decoder(fixture);
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&decoder),
        identity_decode(),
        budget_config(4, 512),
    );
    let (mut params, token) = cancellable_params(2000, 0);
    params.ignore_eos = true;
    token.cancel();
    let (finish, ids, _, usage) = batcher
        .generate(
            prompt(&decoder, attention, 1),
            params,
            StopTokens::default(),
        )
        .unwrap();
    assert_eq!(finish, FinishReason::Cancelled);
    assert!(ids.len() < 2000);
    assert_eq!(usage.prompt_tokens, 17);
    // The worker replies first and counts after.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while batcher.stats().aborted == 0 {
        assert!(std::time::Instant::now() < deadline, "never counted");
        thread::yield_now();
    }
    let stats = batcher.stats();
    assert_eq!((stats.aborted, stats.kv_blocks_free), (1, 512), "{stats:?}");
}

/// Admission counts an image's rows, which its ids do not show: 17 rows
/// and 12 of answer are 8 blocks, refused by a server of 7 and by a
/// context the rows fill.
///
/// Sabotage: count `prompt.ids()` in `generate_streaming`; both serve.
#[test]
fn admission_counts_an_images_rows() {
    let (fixture, attention) = TEXT;
    let decoder = decoder(fixture);
    let small_context = BatcherConfig {
        max_context: Some(17),
        ..BatcherConfig::default()
    };
    for config in [budget_config(4, 7), small_context] {
        let batcher =
            ContinuousBatcher::spawn_with_config(Arc::clone(&decoder), identity_decode(), config);
        let chunks = prompt(&decoder, attention, 1);
        match batcher.generate(chunks, params(), StopTokens::default()) {
            Err(DecodeError::KvBudgetExceeded { .. }) => {}
            other => panic!("not refused: {other:?}"),
        }
    }
}
