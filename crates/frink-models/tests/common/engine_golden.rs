//! What the dedicated host engines' golden tests share: libllama's
//! decode goldens and the greedy loop that is held to them.

use super::{argmax, tolerance, worst_vs};
use frink_models::Engine;

/// Steps per golden.
pub const STEPS: usize = 32;

/// `long_prompt()` in `tools/oracle/goldens.py`.
pub fn long_prompt() -> Vec<usize> {
    (0..230).map(|i| 3 + (i * 7919 + 13) % 45).collect()
}

pub struct Golden {
    pub prompt: Vec<usize>,
    pub tokens: Vec<usize>,
    pub logits: Vec<Vec<f32>>,
}

pub fn read_golden(name: &str) -> Golden {
    let path = format!(
        "{}/tests/fixtures/decode_steps/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut g = Golden {
        prompt: Vec::new(),
        tokens: Vec::new(),
        logits: Vec::new(),
    };
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split_whitespace();
        match words.next().unwrap_or_default() {
            "prompt" => g.prompt = words.map(|w| w.parse().unwrap()).collect(),
            "tokens" => g.tokens = words.map(|w| w.parse().unwrap()).collect(),
            "logits" => g.logits.push(words.map(|w| w.parse().unwrap()).collect()),
            other => panic!("{path}: unknown line tag {other:?}"),
        }
    }
    assert_eq!(g.tokens.len(), STEPS, "{path}: token count");
    assert_eq!(g.logits.len(), STEPS, "{path}: logit row count");
    g
}

/// The prompt in the given batches, then `steps - 1` tokens one by one,
/// each the argmax of the row before.
pub fn greedy<E: Engine>(
    engine: &E,
    prompt: &[usize],
    batches: &[usize],
    steps: usize,
) -> Vec<Vec<f32>> {
    let mut state = engine.new_state();
    let (mut at, mut logits) = (0, Vec::new());
    for &b in batches {
        logits = engine.prefill(&prompt[at..at + b], at, &mut state);
        at += b;
    }
    assert_eq!(at, prompt.len(), "the batches cover the prompt");
    let mut out = vec![logits];
    while out.len() < steps {
        let next = argmax(&out[out.len() - 1]);
        out.push(engine.forward_token(next, prompt.len() + out.len() - 1, &mut state));
    }
    out
}

pub fn worst_rows(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0f32, super::nan_max)
}

/// `engine`'s greedy decode of golden `name`'s prompt is within `tol` of
/// libllama's, token for token.
pub fn assert_engine_matches_golden<E: Engine>(
    engine: &E,
    name: &str,
    prompt: &[usize],
    batches: &[usize],
    tol: f32,
) {
    let golden = read_golden(name);
    assert_eq!(golden.prompt, prompt, "{name}: prompt");
    let rows = greedy(engine, prompt, batches, STEPS);
    let worst = worst_rows(&rows, &golden.logits);
    eprintln!("{name}: worst |delta logit| over {STEPS} steps {worst:e}");
    assert!(worst < tolerance(tol), "{name}: {worst:e} against libllama");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{name}: greedy tokens");
}
