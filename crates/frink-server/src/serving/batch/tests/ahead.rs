//! Steps launched before the last one's tokens are read, on Metal: the
//! answers of the ordinary step, and what a row that ends costs
//! (`super::super::ahead`).
//!
//! No step here is wider than 16 rows, where the device's kernels start to
//! round to `half`.
//!
//! `cargo test -p frink-server --features metal batch::tests::ahead -- --ignored`

use std::time::{Duration, Instant};

use super::super::counters::BatcherStats;
use super::speculate::sampled_params;
use super::*;

/// `None`, with a note, where there is no device.
fn decoder() -> Option<Arc<Decoder>> {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return None;
    }
    for k in ["FRINK_METAL", "FRINK_METAL_ATTN"] {
        std::env::set_var(k, "1");
    }
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    let decoder = Arc::new(Decoder::new_random_small_q8_0(cfg, 2, 256));
    assert!(decoder.chooses_on_device(), "this run would test the host");
    Some(decoder)
}

/// Three letters, so a stop string is soon met.
fn letters() -> DecodeFn {
    Arc::new(|ids: &[usize]| ids.iter().map(|id| b'X' + (id % 3) as u8).collect())
}

fn config(overlap: bool) -> BatcherConfig {
    BatcherConfig {
        overlap,
        speculate: false,
        prefill_chunk: 4,
        ..BatcherConfig::default()
    }
}

#[derive(Clone)]
struct Ask {
    prompt: Vec<usize>,
    params: GenerationParams,
    eos: StopTokens,
}

fn ask(seed: usize, max_tokens: usize) -> Ask {
    Ask {
        prompt: (0..3 + seed % 5)
            .map(|i| 1 + (seed * 7 + i * 5) % 200)
            .collect(),
        params: greedy_params(max_tokens, seed as u64),
        eos: StopTokens::default(),
    }
}

/// What a client sees of one answer.
type Seen = (FinishReason, Vec<usize>, String, usize);

/// The answers to `asks` sent at once, and what the batch counted.
fn answers(
    decoder: &Arc<Decoder>,
    asks: &[Ask],
    config: BatcherConfig,
) -> (Vec<Seen>, BatcherStats) {
    let batcher = ContinuousBatcher::spawn_with_config(Arc::clone(decoder), letters(), config);
    let threads: Vec<_> = asks
        .iter()
        .cloned()
        .map(|a| {
            let batcher = batcher.clone();
            thread::spawn(move || {
                let mut told = String::new();
                let tell = Some(|text: &str| told.push_str(text));
                let (finish, ids, text, usage) = batcher
                    .generate_streaming(a.prompt, a.params, a.eos, tell)
                    .expect("an answer");
                assert_eq!(told, text, "what was streamed is the answer");
                (finish, ids, text, usage.completion_tokens)
            })
        })
        .collect();
    let seen = threads.into_iter().map(|t| t.join().unwrap()).collect();
    (seen, batcher.stats())
}

/// `a`, ending on the first token its answer had not used in its first
/// five.
fn ending(decoder: &Arc<Decoder>, a: &Ask) -> Ask {
    let (_, ids, ..) = answers(decoder, std::slice::from_ref(a), config(false))
        .0
        .remove(0);
    let at = (5..ids.len()).find(|&i| !ids[..i].contains(&ids[i]));
    let eos = ids[at.expect("the answer is not one loop from the start")];
    Ask {
        eos: StopTokens::from_eos(Some(eos)),
        ..a.clone()
    }
}

fn stopping(mut a: Ask, stop: &str) -> Ask {
    a.params.stop = vec![stop.to_string()];
    a
}

/// Rows that end in every way, a drawn row among them, with seats for all,
/// with a queue behind three, and with rows evicted for want of KV.
///
/// Sabotage: in `goes_on`, forget the rows that ended; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn steps_launched_ahead_change_no_answer() {
    let Some(decoder) = decoder() else { return };
    let greedy = [
        ask(1, 40),
        ask(2, 1),
        ask(3, 2),
        ending(&decoder, &ask(4, 60)),
        stopping(ask(5, 60), "XY"),
        stopping(ask(6, 60), "ZZX"),
        ask(7, 23),
        ending(&decoder, &ask(8, 60)),
    ];
    let mut drawn = greedy.to_vec();
    drawn[6].params = sampled_params(9, 7);
    let everyone = config(true);
    let queued = BatcherConfig {
        max_seqs: 3,
        ..everyone
    };
    let evicting = BatcherConfig {
        kv_block_size: 8,
        kv_blocks: Some(9),
        preempt_after_ticks: Some(2),
        ..everyone
    };
    for (what, asks) in [("greedy", &greedy[..]), ("one drawn", &drawn[..])] {
        for (how, ahead) in [
            ("everyone", everyone),
            ("queued", queued),
            ("evicting", evicting),
        ] {
            let off = BatcherConfig {
                overlap: false,
                ..ahead
            };
            let want = answers(&decoder, asks, off).0;
            for round in 0..3 {
                let (got, stats) = answers(&decoder, asks, ahead);
                assert_eq!(stats.preempted > 0, how == "evicting", "{how}: {stats:?}");
                assert_eq!(got, want, "{what}, {how}, round {round}");
            }
        }
    }
}

/// A row ends one step after the one that chose its last token at the
/// latest, and a row that ends by its length costs none. The stop token's
/// count also shows that steps were launched ahead: the ordinary step meets
/// it before it feeds it.
///
/// Sabotage: in `goes_on`, leave the budget of tokens out; red. Tell a
/// token's text after the next launch; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_row_that_ends_costs_one_step_at_most() {
    let Some(decoder) = decoder() else { return };
    let plain = ask(4, 60);
    for (what, a, wasted) in [
        ("its length", plain.clone(), 0),
        ("a stop token", ending(&decoder, &plain), 1),
        ("a stop string", stopping(ask(6, 60), "ZZX"), 1),
    ] {
        let run = |overlap| answers(&decoder, std::slice::from_ref(&a), config(overlap));
        let ((want, steps), (got, ahead)) = (run(false), run(true));
        let by_length = want[0].0 == FinishReason::Length;
        assert_eq!(by_length, wasted == 0, "{what}: {want:?}");
        assert_eq!(got, want, "{what}");
        assert_eq!(ahead.decode_steps, steps.decode_steps + wasted, "{what}");
    }
}

/// The step a stop token throws away is taken out of the row's KV and
/// counts, and the row beside it keeps its own.
///
/// Sabotage: in `ahead::run`, count the stop token as fed; red. In
/// `give_back`, take nothing back; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_step_thrown_away_leaves_the_row_as_it_was() {
    use super::super::ahead::{run, Ran};
    let Some(decoder) = decoder() else { return };
    let asks = [ending(&decoder, &ask(4, 60)), ask(2, 60)];
    let mut rows = Rows::default();
    let mut replies = Vec::new();
    let active: Vec<_> = asks
        .iter()
        .map(|a| {
            let (mut slot, reply) = test_slot(a.params.max_tokens, 1);
            replies.push(reply);
            let mut kv = decoder.config.new_kv_caches();
            let logits = decoder.forward_batch_last(&a.prompt, 0, &mut kv);
            slot.answer.tokens.generated_ids = vec![argmax(&logits)];
            slot.kv = RowKv::Contiguous(kv);
            slot.at = slot.kv.at();
            slot.stop_tokens = a.eos.clone();
            rows.insert(slot)
        })
        .collect();
    let mut steps = 0;
    let ran = run(
        &mut rows,
        &active,
        &mut Vec::new(),
        &decoder,
        &letters(),
        &budget(4, None),
        |_, _| {
            steps += 1;
            true
        },
    );
    assert!(matches!(ran, Ran::Steps));
    for (i, (&uid, a)) in active.iter().zip(&asks).enumerate() {
        let slot = rows.get(uid).unwrap();
        let ids = &slot.answer.tokens.generated_ids;
        assert_eq!(slot.at.rows.0, a.prompt.len() + ids.len(), "row {i}");
        assert_eq!(slot.kv.at().rows, slot.at.rows, "row {i}");
        assert_eq!(slot.answer.rounds.forwards, ids.len(), "row {i}");
        // The first had no part in the last step.
        assert_eq!(ids.len(), steps - usize::from(i == 0), "row {i}");
        assert_eq!(slot.finish.is_some(), i == 0, "row {i}");
        assert_eq!(slot.logits.len(), i, "row {i}'s next token");
    }
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |best, i| if row[i] > row[best] { i } else { best })
}

/// A step the device does not finish is run again, on the host's choice
/// from there on, and nothing of it or of the step after it is used.
///
/// Sabotage: in `ahead::run`, leave the newest token unfed after a failure;
/// red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_step_that_fails_on_the_device_is_run_again() {
    let Some(decoder) = decoder() else { return };
    let asks = [ask(1, 30), stopping(ask(5, 60), "XY"), ask(7, 12)];
    let want = answers(&decoder, &asks, config(false)).0;
    for step in [1, 2, 5, 11] {
        let failing = BatcherConfig {
            fail_step: Some(step),
            ..config(true)
        };
        assert_eq!(
            answers(&decoder, &asks, failing).0,
            want,
            "step {step} failed"
        );
    }
    // The failed one is counted, and nothing after it is launched ahead.
    let one = [ending(&decoder, &ask(4, 60))];
    let steps = |fail_step| {
        let config = BatcherConfig {
            fail_step,
            ..config(true)
        };
        answers(&decoder, &one, config).1.decode_steps
    };
    // One more for the failure, one fewer for the stop token.
    assert_eq!(steps(Some(3)), steps(None));
}

/// A cancellation is met while steps are in flight: the row keeps the
/// tokens it had, and the one beside it loses nothing. A request that comes
/// then is seated beside them.
///
/// Sabotage: in `ahead::run`, launch on whatever `stepped` says; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_cancellation_and_a_new_request_are_met_between_steps() {
    let Some(decoder) = decoder() else { return };
    let (long, beside, late) = (ask(1, 4000), ask(2, 400), ask(3, 20));
    let alone = |a: &Ask| {
        let one = std::slice::from_ref(a);
        answers(&decoder, one, config(false)).0.remove(0)
    };
    let whole = alone(&Ask {
        params: greedy_params(1500, 1),
        ..long.clone()
    });
    let batcher =
        ContinuousBatcher::spawn_with_config(Arc::clone(&decoder), letters(), config(true));
    let send = |a: &Ask, params: GenerationParams| {
        let (batcher, prompt) = (batcher.clone(), a.prompt.clone());
        thread::spawn(move || {
            let (finish, ids, text, usage) = batcher
                .generate(prompt, params, StopTokens::default())
                .expect("an answer");
            (finish, ids, text, usage.completion_tokens)
        })
    };
    let steps_reach = |n: u64| {
        let deadline = Instant::now() + Duration::from_secs(20);
        while batcher.stats().decode_steps < n {
            assert!(Instant::now() < deadline, "the batch stands still");
            thread::yield_now();
        }
    };
    let (params, token) = cancellable_params(4000, 1);
    let long = send(&long, params);
    let running = send(&beside, beside.params.clone());
    steps_reach(20);
    let joined = send(&late, late.params.clone());
    steps_reach(60);
    token.cancel();
    let then = batcher.stats().decode_steps as usize;
    let (finish, ids, ..) = long.join().unwrap();
    assert_eq!(finish, FinishReason::Cancelled);
    // Met by the step running then or the next, not when the run ends.
    assert!(ids.len() <= then + 3, "{} tokens, {then} steps", ids.len());
    assert_eq!(ids[..], whole.1[..ids.len()], "the tokens it had");
    assert_eq!(running.join().unwrap(), alone(&beside));
    assert_eq!(joined.join().unwrap(), alone(&late));
}

/// Where the device chooses, the scores never reach the host: the row it
/// flags ends its request, and the steps already launched beside it stand.
///
/// Sabotage: leave the flag at 0 in `argmax_rows`; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_row_the_device_flags_ends_alone() {
    let Some(clean) = decoder() else { return };
    let asks = [ask(1, 30), ask(5, 40), ask(7, 25)];
    let want = answers(&clean, &asks, config(true)).0;
    // A token the first answer reads late and nothing else reads.
    let others: HashSet<usize> = asks
        .iter()
        .zip(&want)
        .enumerate()
        .flat_map(|(i, (a, w))| {
            let ids = if i == 0 { &[][..] } else { &w.1[..] };
            [&a.prompt[..], ids].concat()
        })
        .collect();
    let ids = &want[0].1;
    let found =
        (2..ids.len() - 1).find(|&i| !others.contains(&ids[i]) && !ids[..i].contains(&ids[i]));
    let at = found.expect("a token of its own");
    let mut cfg = clean.config.clone();
    cfg.vocab_size = 256;
    let mut bad = Decoder::new_random_small_q8_0(cfg, 2, 256);
    bad.poison_token(ids[at]);
    let batcher = ContinuousBatcher::spawn_with_config(Arc::new(bad), letters(), config(true));
    let jobs: Vec<_> = asks
        .iter()
        .map(|a| (a.prompt.clone(), a.params.clone()))
        .collect();
    let got = super::unusable::outcomes(&batcher, &jobs);
    let why = got[0].0.as_ref().expect_err("a NaN");
    let position = asks[0].prompt.len() + at;
    assert!(
        why.contains(&format!("after position {position}:")),
        "{why}"
    );
    assert_eq!(got[0].1, want[0].2[..=at], "what was sent stays sent");
    for i in [1, 2] {
        assert_eq!(got[i].0.as_ref(), Ok(&want[i].1), "row {i}");
    }
    assert!(batcher.stats().decode_steps > 0);
}
