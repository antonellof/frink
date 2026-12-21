//! Several answers from one prefill (`super::super::fork`): the private
//! loop's answers, one seat and one reservation for each, and every block
//! and page back however the request ends.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use super::super::accept::{accept, Accepted};
use super::super::fork;
use super::preempt::{assert_preempted, wait_sent, watch_send, Gate};
use super::speculate::{paged_store, partial_draft_of, sampled_params};
use super::*;
use crate::generate::{acquire_paged_caches, PagedRoom};
use crate::model::ServerTokenizer;

fn byte_config() -> frink_models::ModelConfig {
    let mut cfg = one_kernel_config();
    cfg.vocab_size = 255;
    cfg
}

fn byte_decoder() -> Arc<Decoder> {
    Arc::new(Decoder::new_random_small(byte_config(), 2, 255))
}

fn bytes() -> DecodeFn {
    Arc::new(|ids: &[usize]| ids.iter().map(|&id| id as u8).collect())
}

fn several(n: usize, params: GenerationParams) -> GenerationParams {
    GenerationParams { n, ..params }
}

/// Every answer's finish reason and text, and the bill: prompt and
/// completion tokens.
type Answers = (Vec<(FinishReason, String)>, (usize, usize));

/// The private loop's.
fn private(
    decoder: &Decoder,
    prompt: &str,
    params: &GenerationParams,
    stop: &StopTokens,
) -> Answers {
    let mut texts = vec![String::new(); params.n];
    let (finishes, _, _, usage) = crate::generate::generate(
        decoder,
        &ServerTokenizer::Byte,
        stop,
        None,
        prompt,
        params,
        None,
        None,
        None,
        None,
        None,
        |choice, text| texts[choice].push_str(text),
    )
    .expect("the private loop serves it");
    let answers = finishes.into_iter().map(|(f, _)| f).zip(texts).collect();
    (answers, (usage.prompt_tokens, usage.completion_tokens))
}

/// The batch's, whose streamed pieces must spell the text it returned.
fn batched(
    batcher: &ContinuousBatcher,
    prompt: &str,
    params: &GenerationParams,
    stop: &StopTokens,
) -> Answers {
    let mut streamed = vec![String::new(); params.n];
    let ids: Vec<usize> = prompt.bytes().map(usize::from).collect();
    let sent = |choice: usize, text: &str| streamed[choice].push_str(text);
    let out = batcher
        .generate_choices(ids, params.clone(), stop.clone(), Some(sent))
        .expect("the batch serves it");
    let texts: Vec<String> = out.choices.iter().map(|c| c.text.clone()).collect();
    assert_eq!(streamed, texts, "streamed under another answer's index");
    let answers = out
        .choices
        .iter()
        .map(|c| c.finish.clone())
        .zip(texts)
        .collect();
    let bill = (out.usage.prompt_tokens, out.usage.completion_tokens);
    (answers, bill)
}

fn spawn(
    decoder: &Arc<Decoder>,
    decode: DecodeFn,
    config: BatcherConfig,
    paged: Option<PagedKvConfig>,
    draft: Option<crate::server_draft::ServerDraft>,
) -> ContinuousBatcher {
    let shape = frink_models::KvShape::host(&decoder.config);
    let ceiling = Arc::new(ContextCeiling::new(config.max_context, shape));
    ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(decoder),
        decode,
        config,
        ceiling,
        paged,
        draft,
    )
}

/// The worker answers first and lets go of the row after.
fn soon(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < deadline, "never: {what}");
        thread::yield_now();
    }
}

/// `n` answers are the private loop's `n`, the first is the answer of one,
/// and the prompt was read once: greedy and seeded, with no draft, prompt
/// lookup and a draft model, on both stores, with a prompt that ends on a
/// page and one that does not.
///
/// Sabotage: pass `params` instead of `params.for_choice(choice)` in
/// `fork::seat`. What a forked page holds is
/// `generate::tests::a_fork_predicts_exactly_what_the_original_predicts`:
/// a tiny model's text does not show it.
#[test]
fn several_answers_are_the_private_loops() {
    let decoder = byte_decoder();
    let stop = StopTokens::default();
    for prompt in ["abcabcab", "abcabcabc"] {
        for params in [greedy_params(12, 7), sampled_params(12, 7)] {
            let four = several(4, params.clone());
            let want = private(&decoder, prompt, &four, &stop);
            assert_eq!(want.1, (prompt.len(), 48));
            if params.sampling.temperature > 0.0 {
                let distinct: BTreeSet<&String> = want.0.iter().map(|(_, t)| t).collect();
                assert!(distinct.len() > 2, "one seed for all: {want:?}");
            }
            for (paged, drafts, model) in [
                (false, false, false),
                (true, false, false),
                (false, true, false),
                (true, true, false),
                (false, true, true),
                (true, true, true),
            ] {
                let at = format!("{prompt}, paged {paged}, drafts {drafts}, model {model}");
                let store = paged.then(|| paged_store(&decoder));
                let free = store.as_ref().map(|s| s.store.free_groups());
                let config = BatcherConfig {
                    speculate: drafts,
                    ..budget_config(4, 64)
                };
                let draft = model.then(|| partial_draft_of(byte_config()));
                let batcher = spawn(&decoder, bytes(), config, store.clone(), draft);
                assert_eq!(batched(&batcher, prompt, &four, &stop), want, "{at}");
                let read = batcher.stats().prefill_tokens;
                assert_eq!(read, prompt.len() as u64, "{at}: prefilled more than once");
                let one = batched(&batcher, prompt, &several(1, params.clone()), &stop);
                assert_eq!(one.0[0], want.0[0], "{at}");
                soon("every block back", || batcher.stats().kv_blocks_free == 64);
                if let (Some(store), Some(free)) = (store, free) {
                    soon("every page back", || store.store.free_groups() == free);
                }
            }
        }
    }
}

/// An answer that ends on the first token drawn ends by itself.
///
/// Sabotage: return from `generate_seated` at the first answer that ends.
#[test]
fn a_first_token_that_ends_one_answer_leaves_the_others() {
    let decoder = byte_decoder();
    let four = several(4, sampled_params(12, 7));
    let ids: Vec<usize> = "abcabcabc".bytes().map(usize::from).collect();
    let firsts: Vec<usize> = (0..4)
        .map(|c| sequential_ids(&decoder, &ids, &four.for_choice(c))[0])
        .collect();
    // Not the last, so that others are drawn after it.
    let ended = (0..3)
        .find(|&c| firsts.iter().filter(|&&t| t == firsts[c]).count() == 1)
        .expect("a first token of one answer only");
    let stop = StopTokens::from_eos(Some(firsts[ended]));
    let want = private(&decoder, "abcabcabc", &four, &stop);
    assert_eq!(want.0[ended], (FinishReason::Stop, String::new()));
    assert!(want.0.iter().filter(|(_, text)| !text.is_empty()).count() > 1);
    let batcher = spawn(&decoder, bytes(), budget_config(4, 64), None, None);
    assert_eq!(batched(&batcher, "abcabcabc", &four, &stop), want);
}

/// A grammar is each answer's own.
#[test]
fn a_grammar_constrains_every_answer_as_the_private_loop_does() {
    let decoder = byte_decoder();
    let mut params = several(3, sampled_params(12, 5));
    let grammar = frink_models::grammar::Grammar::from_str_with_root("root ::= [a-f]+", "root");
    params.grammar = Some(Arc::new(grammar.unwrap()));
    let stop = StopTokens::default();
    let want = private(&decoder, "abcabcabc", &params, &stop);
    assert!(want
        .0
        .iter()
        .all(|(_, t)| t.bytes().all(|b| b"abcdef".contains(&b))));
    assert_ne!(want.0[0], want.0[1]);
    let batcher = spawn(&decoder, bytes(), budget_config(4, 64), None, None);
    assert_eq!(batched(&batcher, "abcabcabc", &params, &stop), want);
}

/// One answer that cannot go on fails the request, as on the private loop,
/// and the others stop: an `A` here asks for a `!` no token spells, and
/// anything else could run for 4000 tokens.
///
/// Sabotage: drop the `enqueue` in `generate_seated`; the others run on.
#[test]
fn an_answer_that_fails_ends_the_request() {
    let decoder = tiny_decoder();
    let batcher = spawn(
        &decoder,
        identity_decode(),
        BatcherConfig::default(),
        None,
        None,
    );
    let mut params = several(8, sampled_params(4000, 1));
    params.sampling.temperature = 5.0;
    let grammar = r#"root ::= "A" "!" | [B-Z] [A-Z]*"#;
    let grammar = frink_models::grammar::Grammar::from_str_with_root(grammar, "root");
    params.grammar = Some(Arc::new(grammar.unwrap()));
    let fails = (1..200)
        .find(|&seed| {
            params.seed = seed;
            let first = |c| {
                let mut one = params.for_choice(c);
                one.max_tokens = 1;
                batcher
                    .generate(vec![1, 2, 3], one, StopTokens::default())
                    .unwrap()
                    .2
            };
            let firsts: Vec<String> = (0..8).map(first).collect();
            firsts.iter().filter(|t| *t == "A").count() == 1
        })
        .expect("a seed for which one answer in eight starts with A");
    params.seed = fails;
    let before = batcher.stats();
    let none = None::<fn(usize, &str)>;
    let err = batcher
        .generate_choices(vec![1, 2, 3], params, StopTokens::default(), none)
        .unwrap_err();
    assert!(
        matches!(err, DecodeError::GrammarConstraint { .. }),
        "{err}"
    );
    soon("the others have stopped", || batcher.stats().running == 0);
    let after = batcher.stats();
    assert_eq!(after.aborted, before.aborted + 1);
    assert!(after.decode_steps < before.decode_steps + 4000, "{after:?}");
}

/// A request waits for a seat for every answer, and holds them while it
/// prefills: one place in the queue, and its blocks taken together.
///
/// Sabotage: count `prefills.len()` in `admit`; the second job gets in.
#[test]
fn a_request_is_seated_once_there_is_a_seat_for_every_answer() {
    let decoder = tiny_decoder();
    let budget = budget(4, Some(16));
    let queue = QueueGate::new(8);
    let config = BatcherConfig {
        max_seqs: 3,
        ..budget_config(4, 16)
    };
    let (mut three, _rx) = abortable_job(AbortId(1), vec![1, 2, 3]);
    three.params.n = 3;
    three.blocks = 6;
    let (one, _rx) = abortable_job(AbortId(2), vec![4, 5]);
    let mut waiting = VecDeque::from([three, one]);
    queue.try_reserve().unwrap();
    queue.try_reserve().unwrap();
    let mut rows = Rows::default();
    let busy = rows.insert(test_slot(8, 0).0);
    let mut prefills = VecDeque::new();
    let mut tick = |rows: &mut Rows, waiting: &mut VecDeque<Job>| {
        admit(
            &decoder,
            waiting,
            &mut prefills,
            rows,
            &config,
            &queue,
            &budget,
            None,
            &Counters::default(),
        );
        (fork::seats(&prefills), waiting.len(), queue.depth())
    };
    assert_eq!(tick(&mut rows, &mut waiting), (0, 2, 2), "two seats free");
    rows.remove(busy);
    assert_eq!(tick(&mut rows, &mut waiting), (3, 1, 1), "three seats free");
    assert_eq!(budget.free(), 10, "the blocks of three answers");
}

/// What could never be seated is a 400 that says so, at the size it stops
/// fitting. A prompt of two pages and a token of answer: one answer holds
/// three pages, and every other one a page of its own beside the two it
/// shares. The block budget counts three blocks for each.
///
/// Sabotage: pass 1 for `choices` to either refusal in
/// `ContinuousBatcher::price`; the request is queued for ever.
#[test]
fn a_request_no_wait_would_seat_is_refused() {
    let decoder = byte_decoder();
    let ask = |config: BatcherConfig, paged: Option<PagedKvConfig>| {
        let batcher = spawn(&decoder, bytes(), config, paged, None);
        let params = several(3, sampled_params(8, 7));
        let none = None::<fn(usize, &str)>;
        let prompt: Vec<usize> = "abcabcab".bytes().map(usize::from).collect();
        let out = batcher.generate_choices(prompt, params, StopTokens::default(), none);
        assert_eq!(batcher.stats().queue_depth, 0);
        out.map(|out| out.usage.completion_tokens)
    };
    let two_seats = BatcherConfig {
        max_seqs: 2,
        ..BatcherConfig::default()
    };
    let err = ask(two_seats, None).unwrap_err();
    let (choices, limit) = (3, 2);
    assert!(
        matches!(err, DecodeError::TooManyChoices { choices: c, limit: l } if (c, l) == (choices, limit)),
        "{err}"
    );
    assert!(err.to_string().contains("-np"), "{err}");

    let too_big = |out: Result<usize, DecodeError>, knob: &str| match out {
        Err(DecodeError::KvBudgetExceeded { detail, .. }) => {
            assert!(
                detail.contains("3 answers") && detail.contains(knob),
                "{detail}"
            );
        }
        other => panic!("{knob}: not refused: {other:?}"),
    };
    // Every answer is cut to the room there is, as one answer is.
    too_big(ask(budget_config(4, 8), None), "KV budget");
    assert_eq!(ask(budget_config(4, 9), None).unwrap(), 3 * 4);
    assert_eq!(ask(budget_config(4, 11), None).unwrap(), 3 * 4);
    assert_eq!(ask(budget_config(4, 12), None).unwrap(), 3 * 8);

    let store = |pages| Some(store_of(&decoder, pages));
    for preempt_after_ticks in [None, Some(1)] {
        let config = BatcherConfig {
            preempt_after_ticks,
            ..BatcherConfig::default()
        };
        too_big(ask(config, store(4)), "FRINK_PAGED_KV_BLOCKS");
        assert_eq!(ask(config, store(5)).unwrap(), 3 * 4);
        assert_eq!(ask(config, store(7)).unwrap(), 3 * 4);
        assert_eq!(ask(config, store(8)).unwrap(), 3 * 8);
    }
}

/// The limits a server derives at load, whose ledger is one whole context,
/// and an answer length nobody asked to be shorter (`max_tokens` left out):
/// several answers share the context out instead of being refused, on both
/// stores, each as long as it can be. One answer keeps the whole of it.
///
/// Sabotage: drop either share from `ContinuousBatcher::shared_out`.
#[test]
fn answers_share_a_derived_ledger() {
    let decoder = byte_decoder();
    // 64 positions: 16 blocks of 4, and the context is the same 64.
    let shape = frink_models::KvShape::host(&decoder.config);
    let kv = frink_models::KvBudget {
        weights_bytes: 0,
        activation_headroom_bytes: 0,
        device_budget_bytes: shape.kv_bytes_for_tokens(64),
        residency: frink_models::KvResidency::keeps_everything(shape.n_layers),
        shape,
        concurrent_requests: 1,
    };
    let derived = crate::budget::derive_limits(&kv, 64, 4).expect("64 positions fit");
    let mut config = BatcherConfig {
        kv_block_size: 4,
        ..BatcherConfig::default()
    };
    crate::budget::apply_derived(&mut config, &derived);
    assert_eq!((config.max_context, config.kv_blocks), (Some(64), Some(16)));

    let completion = |config: BatcherConfig, pages: Option<usize>, n: usize| {
        let paged = pages.map(|pages| store_of(&decoder, pages));
        let batcher = spawn(&decoder, bytes(), config, paged, None);
        let params = several(n, sampled_params(32_768, 7));
        let (answers, bill) = batched(&batcher, "abcabcab", &params, &StopTokens::default());
        assert!(answers.iter().all(|(f, _)| *f == FinishReason::Length));
        bill.1
    };
    // The ledger: 16 blocks, 8 for each of two and 5 for each of three.
    for pages in [None, Some(32)] {
        assert_eq!(completion(config, pages, 1), 64 - 8, "{pages:?}");
        assert_eq!(completion(config, pages, 2), 2 * (32 - 8), "{pages:?}");
        assert_eq!(completion(config, pages, 3), 3 * (20 - 8), "{pages:?}");
    }
    // The store alone, where the prompt's two pages are held once: 2 + 2 * 7.
    let no_ledger = BatcherConfig {
        kv_blocks: None,
        ..config
    };
    assert_eq!(completion(no_ledger, Some(16), 2), 2 * 7 * 4);
}

/// A length of zero ends the request with no token, as on the private loop,
/// and gives its seats and its KV back.
///
/// Sabotage: start the row with `finish: None` in `Prefill::into_slot`.
#[test]
fn a_length_of_zero_ends() {
    let decoder = byte_decoder();
    let stop = StopTokens::default();
    for (paged, n) in [(false, 1), (false, 3), (true, 1), (true, 3)] {
        let params = several(n, greedy_params(0, 7));
        let want = private(&decoder, "abcabcab", &params, &stop);
        assert_eq!(want.1 .1, 0);
        let store = paged.then(|| paged_store(&decoder));
        let batcher = spawn(&decoder, bytes(), budget_config(4, 64), store, None);
        let batcher = Arc::new(batcher);
        let (tx, rx) = std::sync::mpsc::channel();
        let (asked, ended) = (Arc::clone(&batcher), stop.clone());
        thread::spawn(move || tx.send(batched(&asked, "abcabcab", &params, &ended)));
        let got = rx.recv_timeout(Duration::from_secs(60));
        assert_eq!(got.expect("it never ended"), want, "paged {paged}, {n}");
        soon("every block back", || batcher.stats().kv_blocks_free == 64);
    }
}

/// A share is the longest answer its own refusal lets by, at every size: one
/// position more is refused, and the share itself is not.
///
/// Sabotage: take a block off `BlockBudget::share`, or leave the shared
/// pages out of `groups_each`.
#[test]
fn a_share_is_the_longest_answer_that_fits() {
    let decoder = byte_decoder();
    let shape = frink_models::KvShape::host(&decoder.config);
    for total in 1..=24 {
        let budget = BlockBudget::new(4, Some(total), Arc::new(ContextCeiling::new(None, shape)));
        let room = PagedRoom::of(&decoder, &store_of(&decoder, total));
        for choices in 2..=5 {
            let fits = |held| budget.immovable_refusal(held, held, choices).is_none();
            let share = budget.share(choices).expect("a ledger");
            assert!(share == 0 || fits(share), "{total} {choices}");
            assert!(!fits(share + 1), "{total} {choices}");
            for prompt in 1..=40 {
                let fits = |len| room.refusal(prompt, len, choices).is_none();
                let share = room.share(prompt, choices);
                if share > prompt {
                    assert!(fits(share), "{total} {choices} {prompt}");
                }
                let next = share.max(prompt) + 1;
                assert!(!fits(next), "{total} {choices} {prompt}");
            }
        }
    }
}

fn store_of(decoder: &Decoder, pages: usize) -> PagedKvConfig {
    PagedKvConfig {
        store: Arc::new(frink_core::cache::SharedPagedKv::new(
            decoder.layers.len(),
            4,
            pages,
            decoder.config.n_kv_heads,
            decoder.config.head_dim,
        )),
        ..paged_store(decoder)
    }
}

/// A page that slides is recycled into one sequence, so such a store is
/// refused by name before anything is queued.
#[test]
fn a_sliding_store_refuses_several_answers() {
    let mut cfg = byte_config();
    cfg.sliding_window = Some(8);
    cfg.swa_layers = frink_models::swa_layers::SwaLayers::All;
    let decoder = Arc::new(Decoder::new_random_small(cfg, 2, 255));
    let store = Some(paged_store(&decoder));
    let batcher = spawn(&decoder, bytes(), BatcherConfig::default(), store, None);
    assert!(batcher.refuse_choices(1).is_ok());
    match batcher.refuse_choices(2) {
        Err(DecodeError::Unsupported(why)) => assert!(why.contains("slides a window"), "{why}"),
        other => panic!("{other:?}"),
    }
}

/// A job for three answers of two pages each to a prompt of two.
fn three_answers() -> (Job, mpsc::Receiver<BatcherEvent>) {
    let (mut job, rx) = abortable_job(AbortId(9), (1..=8).collect());
    job.params = several(3, sampled_params(8, 7));
    job.blocks = 12;
    (job, rx)
}

fn admitted(
    decoder: &Arc<Decoder>,
    store: &PagedKvConfig,
    ledger: &BlockBudget,
) -> (Option<Prefill>, mpsc::Receiver<BatcherEvent>) {
    let (job, rx) = three_answers();
    let whole = Reservation::whole(&job);
    assert!(ledger.try_reserve(whole.blocks));
    let prefill = match accept(decoder, job, 4, Some(store), whole) {
        Accepted::Prefill(prefill) => Some(*prefill),
        Accepted::Refused => None,
        Accepted::Requeue(_) => panic!("a fresh job is not put back"),
    };
    (prefill, rx)
}

/// What every answer ended as, in the order the replies came.
fn endings(rx: &mpsc::Receiver<BatcherEvent>) -> Vec<(usize, Option<FinishReason>)> {
    rx.try_iter()
        .filter_map(|event| match event {
            BatcherEvent::Finished { choice, result } => {
                Some((choice, result.ok().map(|f| f.finish)))
            }
            BatcherEvent::Chunk { .. } => None,
        })
        .collect()
}

fn cancel(
    id: AbortId,
    waiting: &mut VecDeque<Job>,
    prefills: &mut VecDeque<Prefill>,
    rows: &mut Rows,
    ledger: &BlockBudget,
) -> u64 {
    let (inbox, mut carried) = (AbortInbox::default(), HashSet::new());
    let queue = QueueGate::new(8);
    for _ in 0..waiting.len() {
        queue.requeue();
    }
    inbox.enqueue(id);
    apply_aborts(
        &inbox,
        &mut carried,
        waiting,
        prefills,
        rows,
        &queue,
        ledger,
    );
    assert!(carried.is_empty(), "the id was spent");
    assert_eq!(queue.depth(), waiting.len());
    rows.flush_finished(ledger);
    inbox.aborted()
}

const CANCELLED: Option<FinishReason> = Some(FinishReason::Cancelled);

/// The pages the forks will write are held from admission, and come back
/// when the request is cancelled before it was read to the end, and when
/// the store could not supply them all. (A prefill that fails is
/// `images::a_refused_image_prompt_gives_its_forks_pages_back`.)
///
/// Sabotage: leave `for_forks` out of `PagedLease::drop`.
#[test]
fn pages_held_for_the_forks_come_back_without_a_fork() {
    let decoder = byte_decoder();
    let (store, ledger) = (store_of(&decoder, 9), budget(4, Some(12)));
    let pages = &store.store;

    let (prefill, rx) = admitted(&decoder, &store, &ledger);
    let mut prefill = prefill.expect("eight pages of nine");
    assert_eq!(pages.free_groups(), 1);
    assert!(!prefill.state.step_chunk(4, N_BATCH).unwrap());
    let (mut waiting, mut rows) = (VecDeque::new(), Rows::default());
    let mut prefills = VecDeque::from([prefill]);
    let stopped = cancel(AbortId(9), &mut waiting, &mut prefills, &mut rows, &ledger);
    assert_eq!(stopped, 1, "one request");
    let mut ended = endings(&rx);
    ended.sort_by_key(|e| e.0);
    assert_eq!(ended, [(0, CANCELLED), (1, CANCELLED), (2, CANCELLED)]);
    assert_eq!((pages.free_groups(), ledger.free()), (9, 12), "cancelled");

    let other = acquire_paged_caches(&decoder, &store, &[1usize][..], 8, Default::default());
    let other = other.expect("two pages");
    assert_eq!(pages.free_groups(), 7);
    let (refused, rx) = admitted(&decoder, &store, &ledger);
    assert!(refused.is_none(), "one page short");
    assert_eq!(endings(&rx), [(0, None)]);
    assert_eq!(pages.free_groups(), 7, "refused");
    drop(other);
    assert_eq!(pages.free_groups(), 9);
}

/// Cancelled before it was admitted, a request still has all its answers.
#[test]
fn a_queued_request_is_cancelled_whole() {
    let (job, rx) = three_answers();
    let (mut waiting, mut prefills) = (VecDeque::from([job]), VecDeque::new());
    let ledger = no_budget();
    let mut rows = Rows::default();
    let stopped = cancel(AbortId(9), &mut waiting, &mut prefills, &mut rows, &ledger);
    assert_eq!(stopped, 1);
    assert_eq!(
        endings(&rx),
        [(0, CANCELLED), (1, CANCELLED), (2, CANCELLED)]
    );
}

/// A cancel reaches every answer wherever it is: one decoding on, one
/// preempted back into the queue. Their shares of the reservation and
/// every page are back after it.
///
/// Sabotage: `carried.remove` in the waiting loop of `apply_aborts`; the
/// rows still decoding go on.
#[test]
fn a_cancel_reaches_an_answer_that_went_back_to_the_queue() {
    let decoder = byte_decoder();
    let (store, ledger) = (store_of(&decoder, 8), budget(4, Some(12)));
    let (prefill, rx) = admitted(&decoder, &store, &ledger);
    let mut prefill = prefill.expect("eight pages");
    while !prefill.state.step_chunk(4, N_BATCH).unwrap() {}
    let mut rows = Rows::default();
    fork::seat(prefill, &decoder, None, &mut rows);
    assert_eq!((rows.len(), rows.blocks_held()), (3, 12));
    assert_eq!(store.store.free_groups(), 0, "the fork took what was held");

    let newest = *rows.order.last().unwrap();
    let job = rows.remove(newest).unwrap().preempt(&ledger);
    assert_eq!((job.params.n, job.blocks), (1, 4), "back alone");
    assert_eq!((store.store.free_groups(), ledger.free()), (2, 4));

    let (mut waiting, mut prefills) = (VecDeque::from([job]), VecDeque::new());
    let stopped = cancel(AbortId(9), &mut waiting, &mut prefills, &mut rows, &ledger);
    assert_eq!(stopped, 1, "one request");
    let mut ended = endings(&rx);
    ended.sort_by_key(|e| e.0);
    assert_eq!(ended, [(0, CANCELLED), (1, CANCELLED), (2, CANCELLED)]);
    assert!(rows.is_empty() && waiting.is_empty());
    assert_eq!((store.store.free_groups(), ledger.free()), (8, 12));
}

/// An answer evicted for another request comes back as itself.
///
/// Sabotage: `choice: 0` in `Answer::for_choice`.
#[test]
fn a_preempted_answer_is_continued_under_its_own_index() {
    let decoder = one_kernel_decoder();
    let prompt = vec![3usize, 17, 4, 30, 8, 8, 21, 2];
    let two = several(2, sampled_params(24, 5));
    let want: Vec<Vec<usize>> = (0..2)
        .map(|c| sequential_ids(&decoder, &prompt, &two.for_choice(c)))
        .collect();
    assert_ne!(want[0], want[1]);
    let gate = Gate::default();
    let config = BatcherConfig {
        preempt_after_ticks: Some(1),
        speculate: false,
        ..budget_config(4, 16)
    };
    let batcher = spawn(&decoder, gate.decode(), config, None, None);
    let run = |params: GenerationParams| {
        let (batcher, prompt) = (batcher.clone(), prompt.clone());
        thread::spawn(move || {
            let none = None::<fn(usize, &str)>;
            let out = batcher.generate_choices(prompt, params, StopTokens::default(), none);
            let choices = out.expect("served").choices;
            choices.into_iter().map(|c| c.ids).collect::<Vec<_>>()
        })
    };
    let first = run(two);
    gate.wait_entered();
    let mut later = sampled_params(8, 1);
    let sent = watch_send(&mut later);
    let alone = sequential_ids(&decoder, &prompt, &later);
    let second = run(later);
    wait_sent(&sent);
    gate.open();
    assert_eq!(first.join().unwrap(), want);
    assert_eq!(second.join().unwrap(), [alone]);
    assert_preempted(&batcher.stats());
    soon("every block back", || batcher.stats().kv_blocks_free == 16);
}

/// A prompt found in the prefix tree is shared by every answer, and what
/// they held goes back: in a store of ten pages, where each request needs
/// eight, a page kept by one round would end a later one.
///
/// Sabotage: take one group more than `fork_groups` says in
/// `acquire_paged_choices` and leave `for_forks` out of
/// `PagedLease::drop`.
#[test]
fn answers_to_a_stored_prompt_share_it_round_after_round() {
    let decoder = byte_decoder();
    let radix = Arc::new(Mutex::new(crate::policy::radix::SaltedRadix::new(4)));
    let store = PagedKvConfig {
        radix: Some(radix),
        ..store_of(&decoder, 10)
    };
    let config = BatcherConfig::default();
    let batcher = spawn(&decoder, bytes(), config, Some(store.clone()), None);
    let stop = StopTokens::default();
    let mut adopted = 0;
    for round in 0..12 {
        let prompt = ["abcabcab", "abcaxyzw"][round / 2 % 2];
        let params = several(3, sampled_params(8, round as u64));
        let want = private(&decoder, prompt, &params, &stop);
        assert_eq!(batched(&batcher, prompt, &params, &stop), want, "{round}");
        let ids: Vec<usize> = prompt.bytes().map(usize::from).collect();
        let again = batcher
            .generate(ids, several(1, params), StopTokens::default())
            .unwrap();
        adopted += again.3.cached_tokens.unwrap();
    }
    assert!(adopted > 0, "nothing was ever adopted");
}

/// Several answers make one bill: the prompt once, the tokens of all, the
/// first token any of them gave and the rounds of every drafter.
#[test]
fn the_bill_covers_every_answer() {
    let decoder = byte_decoder();
    let batcher = spawn(
        &decoder,
        bytes(),
        BatcherConfig::default(),
        None,
        Some(partial_draft_of(byte_config())),
    );
    let none = None::<fn(usize, &str)>;
    let ids: Vec<usize> = "abcabcabc".bytes().map(usize::from).collect();
    let out = batcher
        .generate_choices(
            ids,
            several(3, sampled_params(24, 7)),
            StopTokens::default(),
            none,
        )
        .unwrap();
    let (usage, choices) = (&out.usage, &out.choices);
    assert_eq!(
        (
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens
        ),
        (9, 72, 81)
    );
    let sum = |of: fn(&Usage) -> Option<usize>| -> usize {
        choices.iter().filter_map(|c| of(&c.usage)).sum()
    };
    assert!(sum(|u| u.draft_tokens) > 0, "nothing was drafted");
    assert_eq!(usage.draft_tokens, Some(sum(|u| u.draft_tokens)));
    assert_eq!(
        usage.accepted_draft_tokens,
        Some(sum(|u| u.accepted_draft_tokens))
    );
    let first = choices
        .iter()
        .filter_map(|c| c.usage.time_to_first_token_ms)
        .fold(f64::INFINITY, f64::min);
    assert!((usage.time_to_first_token_ms.unwrap() - first).abs() < 1e-6);
    assert!(usage.predicted_per_second.is_some() && usage.prompt_per_second.is_some());
}
