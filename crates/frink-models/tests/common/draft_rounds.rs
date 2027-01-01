//! What the tests of the drafters that read the target's stream share
//! (`mtp_graphs.rs`, `eagle3_graphs.rs`, `qwen4exp_mtp.rs`, `gemma4_assistant_graphs.rs`): libllama's drafting rounds, and
//! the speculative loop beside plain greedy decoding.

use frink_models::speculative::target::{DecoderSequence, TargetRows, VerifySequence};
use frink_models::speculative::{speculative_decode_drawn, Drafter, Drawn};
use frink_models::stream_head::{HeadDrafter, StreamHead};
use frink_models::{
    Decoder, Engine, Gemma4AssistantDrafter, Gemma4Engine, Gemma4Sequence, Qwen4expEngine,
    Qwen4expSequence, StepFailed,
};

use crate::common::{argmax, graph_caches, tolerance, GRAPH_PROMPT};

/// A model that is drafted for.
pub trait Target {
    /// `f` over an empty sequence.
    fn sequence<R>(&self, f: impl FnOnce(&mut dyn VerifySequence) -> R) -> R;

    /// `n` greedy tokens after `prompt`, one step at a time.
    fn plain(&self, prompt: &[usize], n: usize) -> Vec<usize>;

    /// Every row of `tokens` in one batch.
    fn rows(&self, tokens: &[usize], taps: &[usize]) -> TargetRows {
        self.sequence(|s| s.verify(tokens, taps).unwrap())
    }
}

fn greedy(
    n: usize,
    first: usize,
    mut logits: Vec<f32>,
    mut step: impl FnMut(usize, usize) -> Vec<f32>,
) -> Vec<usize> {
    let mut plain = Vec::new();
    for pos in (first..).take(n) {
        let token = argmax(&logits);
        plain.push(token);
        logits = step(token, pos);
    }
    plain
}

/// `tokens` in batches of eight, past which Metal's GEMM rounds to half
/// (`qwen4exp_metal.rs`): libllama's rounds are its CPU's.
fn rows_by_eight(
    sequence: &mut dyn VerifySequence,
    tokens: &[usize],
    taps: &[usize],
) -> TargetRows {
    let batches = tokens.chunks(8).map(|t| sequence.verify(t, taps).unwrap());
    let rows = batches.reduce(|mut all, rows| {
        all.logits.extend(rows.logits);
        all.features.extend(rows.features);
        all
    });
    rows.expect("a batch")
}

impl Target for Decoder {
    fn rows(&self, tokens: &[usize], taps: &[usize]) -> TargetRows {
        self.sequence(|s| rows_by_eight(s, tokens, taps))
    }

    fn sequence<R>(&self, f: impl FnOnce(&mut dyn VerifySequence) -> R) -> R {
        f(&mut DecoderSequence::new(self, &mut graph_caches(self)))
    }

    fn plain(&self, prompt: &[usize], n: usize) -> Vec<usize> {
        let mut kv = graph_caches(self);
        let last = self.forward_batch(prompt, 0, &mut kv).pop().unwrap();
        greedy(n, prompt.len(), last, |t, pos| {
            self.forward_token(t, pos, &mut kv)
        })
    }
}

impl Target for Qwen4expEngine {
    fn rows(&self, tokens: &[usize], taps: &[usize]) -> TargetRows {
        self.sequence(|s| rows_by_eight(s, tokens, taps))
    }

    fn sequence<R>(&self, f: impl FnOnce(&mut dyn VerifySequence) -> R) -> R {
        f(&mut Qwen4expSequence::new(self))
    }

    fn plain(&self, prompt: &[usize], n: usize) -> Vec<usize> {
        let mut state = self.new_state();
        let last = self.prefill(prompt, 0, &mut state);
        greedy(n, prompt.len(), last, |t, pos| {
            Engine::forward_token(self, t, pos, &mut state)
        })
    }
}

impl Target for Gemma4Engine {
    fn sequence<R>(&self, f: impl FnOnce(&mut dyn VerifySequence) -> R) -> R {
        f(&mut Gemma4Sequence::new(self))
    }

    fn plain(&self, prompt: &[usize], n: usize) -> Vec<usize> {
        let mut state = self.new_state();
        let last = self.prefill(prompt, 0, &mut state);
        greedy(n, prompt.len(), last, |t, pos| {
            Engine::forward_token(self, t, pos, &mut state)
        })
    }
}

/// A drafter that is shown what the target decodes.
pub trait Follower: Drafter {
    fn after(&mut self, anchor: usize, anchor_pos: usize) -> Vec<(usize, f32)>;
    fn take_back(&mut self, len: usize);
}

impl<H: StreamHead> Follower for HeadDrafter<H> {
    fn after(&mut self, anchor: usize, anchor_pos: usize) -> Vec<(usize, f32)> {
        self.draft_after(anchor, anchor_pos, usize::MAX).unwrap()
    }
    fn take_back(&mut self, len: usize) {
        self.rollback(len);
    }
}

impl Follower for Gemma4AssistantDrafter<'_> {
    fn after(&mut self, anchor: usize, anchor_pos: usize) -> Vec<(usize, f32)> {
        self.draft_after(anchor, anchor_pos, usize::MAX).unwrap()
    }
    fn take_back(&mut self, len: usize) {
        self.rollback(len);
    }
}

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
pub fn assert_rounds_are_libllamas(
    name: &str,
    target: &impl Target,
    mut drafter: impl Follower,
    score_tol: f32,
    shown: bool,
) {
    let taps = drafter.target_layers().to_vec();
    let mut committed = GRAPH_PROMPT.to_vec();
    let decode = |tokens: &[usize]| target.rows(tokens, &taps);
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
        let got = drafter.after(anchor, pos);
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
            drafter.take_back(kept);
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
pub fn plain_and_drafted(
    target: &impl Target,
    mut drafter: impl Drafter,
    prompt: &[usize],
    n: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let result = target.sequence(|sequence| {
        speculative_decode_drawn(sequence, prompt, n, &mut drafter, |row, _| {
            Ok::<_, StepFailed>(Drawn::Live(argmax(row)))
        })
    });
    let result = result.unwrap();
    let plain = target.plain(prompt, n);
    (plain, result.generated_tokens, result.accepted_tokens)
}

/// Prompts tried until the random head is right about one, so that an
/// accepted block and a rejected one are both rolled past.
pub fn prompts() -> impl Iterator<Item = Vec<usize>> {
    (0..24).map(|i| (0..6).map(|j| 1 + (i * 7 + j * 11) % 40).collect())
}
