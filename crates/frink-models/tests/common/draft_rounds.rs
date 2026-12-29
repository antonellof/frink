//! What the tests of the drafters that read the target's stream share
//! (`mtp_graphs.rs`, `eagle3_graphs.rs`): libllama's drafting rounds, and
//! the speculative loop beside plain greedy decoding.

use frink_models::sampling::SamplingParams;
use frink_models::speculative::{speculative_decode_with, Drafter, SpeculativeOptions};
use frink_models::stream_head::{HeadDrafter, StreamHead};
use frink_models::Decoder;

use crate::common::{argmax, graph_caches, tolerance, GRAPH_PROMPT};

/// Tokens a round drafts.
pub const N_MAX: usize = 3;

struct Round {
    anchor: usize,
    draft: Vec<usize>,
    scores: Vec<f32>,
}

/// `tests/fixtures/<name>.txt`, one line per round.
fn golden(name: &str) -> Vec<Round> {
    let dir = env!("CARGO_MANIFEST_DIR");
    let text = std::fs::read_to_string(format!("{dir}/tests/fixtures/{name}.txt")).unwrap();
    fn list<T: std::str::FromStr>(text: &str) -> Vec<T> {
        let read = |v: &str| v.parse().ok().expect("a number");
        text.split_whitespace().map(read).collect()
    }
    let rounds = text.lines().filter(|line| line.starts_with("round"));
    rounds
        .map(|line| {
            let (line, scores) = line.split_once(" scores").unwrap();
            let (line, draft) = line.split_once(" draft").unwrap();
            Round {
                anchor: line.rsplit(' ').next().unwrap().parse().unwrap(),
                draft: list(draft),
                scores: list(scores),
            }
        })
        .collect()
}

/// The loop of `mtp_reference.cpp` and `eagle3_reference.cpp`. With `shown` the drafter sees the anchor and
/// the whole block before the rejected end is taken back, as the server's
/// loop does; without, only what is committed, as `frink run`'s does.
pub fn assert_rounds_are_libllamas<H: StreamHead>(
    name: &str,
    target: &Decoder,
    mut drafter: HeadDrafter<H>,
    score_tol: f32,
    shown: bool,
) {
    let taps = drafter.target_layers().to_vec();
    let mut committed = GRAPH_PROMPT.to_vec();
    let decode = |tokens: &[usize]| {
        let mut kv = graph_caches(target);
        target
            .forward_batch_with_taps(tokens, 0, &mut kv, &taps)
            .unwrap()
    };
    let seen = decode(&committed);
    drafter.observe_target(0, &committed, &seen.features);
    let mut anchor = argmax(seen.logits.last().unwrap());

    let want = golden(name);
    assert_eq!(want.len(), 6, "{name}");
    for (r, want) in want.iter().enumerate() {
        assert_eq!(anchor, want.anchor, "{name} round {r}: anchor");
        let pos = committed.len();
        if shown {
            let seen = decode(&[&committed[..], &[anchor]].concat());
            drafter.observe_target(pos, &[anchor], &seen.features[pos..]);
        }
        let got = drafter.draft_after(anchor, pos, usize::MAX);
        let tokens: Vec<usize> = got.iter().map(|&(t, _)| t).collect();
        assert_eq!(tokens, want.draft, "{name} round {r}: drafted tokens");
        for (i, (&(_, a), b)) in got.iter().zip(&want.scores).enumerate() {
            assert!(
                (a - b).abs() <= tolerance(score_tol),
                "{name} round {r} draft {i}: logit {a}, libllama's {b}"
            );
        }

        committed.push(anchor);
        committed.extend(&want.draft);
        let kept = pos + 1 + r % (N_MAX + 1);
        if shown {
            let seen = decode(&committed);
            drafter.observe_target(pos + 1, &committed[pos + 1..], &seen.features[pos + 1..]);
            drafter.rollback(kept);
        }
        committed.truncate(kept);
        let seen = decode(&committed);
        if !shown {
            drafter.observe_target(pos, &committed[pos..], &seen.features[pos..]);
        }
        anchor = argmax(seen.logits.last().unwrap());
    }
}

/// Plain greedy decoding of `n` tokens and the loop of `frink run` with the
/// head: both answers, and how many drafts the target kept.
pub fn plain_and_drafted<H: StreamHead>(
    target: &Decoder,
    mut drafter: HeadDrafter<H>,
    prompt: &[usize],
    n: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut plain = Vec::new();
    let mut kv = graph_caches(target);
    let mut logits = target.forward_batch(prompt, 0, &mut kv).pop().unwrap();
    for pos in (prompt.len()..).take(n) {
        let token = argmax(&logits);
        plain.push(token);
        logits = target.forward_token(token, pos, &mut kv);
    }
    let options = SpeculativeOptions {
        max_new_tokens: n,
        start_pos: 0,
        sampling: SamplingParams::default(),
        seed: 0,
    };
    let mut kv = graph_caches(target);
    let result = speculative_decode_with(target, prompt, &mut kv, &mut drafter, &options);
    (plain, result.generated_tokens, result.accepted_tokens)
}

/// Prompts tried until the random head is right about one, so that an
/// accepted block and a rejected one are both rolled past.
pub fn prompts() -> impl Iterator<Item = Vec<usize>> {
    (0..24).map(|i| (0..6).map(|j| 1 + (i * 7 + j * 11) % 40).collect())
}
