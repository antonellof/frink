//! A row whose scores hold a NaN ends its own request, by name, and the
//! batch goes on (#1205). One token's embedding is a NaN here, so a request
//! that reads it has no usable scores from there on, and the others are as
//! they were.

use super::speculate::paged_store;
use super::*;
use crate::server_draft::{DraftKind, ModelDraft, ServerDraft};

type Outcome = Result<Vec<usize>, String>;

/// What each request of `jobs`, sent at once, got and what it was sent.
pub(super) fn outcomes(
    batcher: &ContinuousBatcher,
    jobs: &[(Vec<usize>, GenerationParams)],
) -> Vec<(Outcome, String)> {
    let threads: Vec<_> = jobs
        .iter()
        .cloned()
        .map(|(prompt, params)| {
            let batcher = batcher.clone();
            thread::spawn(move || {
                let mut told = String::new();
                let tell = Some(|text: &str| told.push_str(text));
                let out = batcher.generate_streaming(prompt, params, StopTokens::default(), tell);
                let out = out.map(|(_, ids, ..)| ids).map_err(|e| {
                    assert!(matches!(e, DecodeError::DeviceFailed(_)), "{e:?}");
                    assert_eq!(e.retry_after_secs(), None);
                    e.to_string()
                });
                (out, told)
            })
        })
        .collect();
    threads.into_iter().map(|t| t.join().unwrap()).collect()
}

fn spawn(decoder: &Arc<Decoder>, paged: bool, draft: Option<ServerDraft>) -> ContinuousBatcher {
    let config = BatcherConfig {
        prefill_chunk: 1,
        ..BatcherConfig::default()
    };
    let shape = frink_models::KvShape::host(&decoder.config);
    let ceiling = Arc::new(ContextCeiling::new(config.max_context, shape));
    let store = paged.then(|| paged_store(decoder));
    ContinuousBatcher::spawn_with_ceiling(
        Arc::clone(decoder),
        identity_decode(),
        config,
        ceiling,
        store,
        draft,
    )
}

/// A prompt whose answer reads a token no other answer does, that token, and
/// how far the answer got before it.
fn poisoned(others: &[(Vec<usize>, GenerationParams)]) -> (Arc<Decoder>, Vec<usize>, usize, usize) {
    let clean = one_kernel_decoder();
    let read: HashSet<usize> = others
        .iter()
        .flat_map(|(p, par)| [p.clone(), sequential_ids(&clean, p, par)].concat())
        .collect();
    for a in 0..clean.config.vocab_size {
        for b in 0..clean.config.vocab_size {
            let prompt = vec![a, b];
            let ids = sequential_ids(&clean, &prompt, &greedy_params(12, 1));
            let fresh = |&(i, id): &(usize, &usize)| {
                i >= 2 && !read.contains(id) && !prompt.contains(id) && !ids[..i].contains(id)
            };
            if let Some((i, &id)) = ids.iter().enumerate().take(11).find(fresh) {
                let cfg = one_kernel_config();
                let vocab = cfg.vocab_size;
                let mut decoder = Decoder::new_random_small(cfg, 2, vocab);
                decoder.poison_token(id);
                return (Arc::new(decoder), prompt, id, i);
            }
        }
    }
    panic!("no answer of this decoder reads a token of its own");
}

fn others() -> Vec<(Vec<usize>, GenerationParams)> {
    vec![
        (vec![1, 2, 3], greedy_params(14, 7)),
        (vec![4, 5], greedy_params(9, 3)),
    ]
}

/// On contiguous and on paged KV, in the middle of an answer and at the
/// prompt, with prompt lookup and without.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
fn only_the_request_with_the_bad_row_ends() {
    let mut jobs = others();
    let want: Vec<Vec<usize>> = jobs
        .iter()
        .map(|(p, par)| sequential_ids(&one_kernel_decoder(), p, par))
        .collect();
    let (decoder, prompt, token, at) = poisoned(&jobs);
    // Its prompt ends in the token: nothing is ever drawn for it.
    jobs.push((vec![prompt[0], token], greedy_params(12, 1)));
    jobs.push((prompt.clone(), greedy_params(12, 1)));
    for paged in [false, true] {
        let got = outcomes(&spawn(&decoder, paged, None), &jobs);
        for (i, want) in want.iter().enumerate() {
            assert_eq!(got[i].0.as_ref(), Ok(want), "paged {paged}, row {i}");
        }
        for (i, position, sent) in [(2, 1, 0), (3, prompt.len() + at, at + 1)] {
            let why = got[i].0.as_ref().expect_err("a NaN");
            let named = format!("the model's output cannot be used after position {position}:");
            assert!(why.starts_with(&named), "paged {paged}, row {i}: {why}");
            // What it had written stays written.
            assert_eq!(got[i].1.len(), sent, "paged {paged}, row {i}");
        }
    }
}

/// A draft model whose numbers leave their range ends the request it drafts
/// for, and says that it is the drafter.
///
/// Sabotage: in the worker, take an empty draft where `draft_block` fails;
/// red. Skip the tick for the others instead; they draw a token twice, red.
#[test]
fn a_drafters_bad_row_ends_its_own_request_and_names_the_drafter() {
    let mut jobs = others();
    let decoder = one_kernel_decoder();
    let want: Vec<Vec<usize>> = jobs
        .iter()
        .map(|(p, par)| sequential_ids(&decoder, p, par))
        .collect();
    let (_, prompt, token, _) = poisoned(&jobs);
    // Drafts that do not read the token, so that only one row's fail: the
    // drafter continues a prompt with its own ids, which may hold it.
    let cfg = one_kernel_config();
    let vocab = cfg.vocab_size;
    let mut weights = Decoder::new_random_small(cfg, 2, vocab);
    weights.poison_token(token);
    let draft = ServerDraft::from(ModelDraft {
        kind: DraftKind::Model(frink_models::DraftWeights::new(weights)),
        max: 4,
        p_min: 0.0,
    });
    jobs.push((vec![prompt[0], token], greedy_params(12, 1)));
    let got = outcomes(&spawn(&decoder, false, Some(draft)), &jobs);
    for (i, want) in want.iter().enumerate() {
        assert_eq!(got[i].0.as_ref(), Ok(want), "row {i}");
    }
    let why = got[2].0.as_ref().expect_err("a NaN");
    assert!(why.starts_with("the draft model's output"), "{why}");
    assert!(why.contains("run without the drafter"), "{why}");
}

/// Every answer of a request with `n` > 1 ends with it.
///
/// Sabotage: drop the check from `Sampler::sample_inner`; red.
#[test]
fn a_bad_row_ends_a_request_for_several_answers() {
    let (decoder, prompt, token, _) = poisoned(&others());
    let mut params = sampled(8);
    params.n = 3;
    let why = spawn(&decoder, false, None)
        .generate(vec![prompt[0], token], params, StopTokens::default())
        .expect_err("a NaN");
    assert!(why.to_string().starts_with("the model's output"), "{why}");
}

fn sampled(max_tokens: usize) -> GenerationParams {
    super::speculate::sampled_params(max_tokens, 5)
}
