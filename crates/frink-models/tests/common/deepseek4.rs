//! What the DeepSeek-V4 test binaries share: the fixtures, their
//! libllama goldens and the greedy loop.

use super::{argmax, graph_fixture_path, tolerance, worst_vs};
use frink_core::kv_store::KvDtype;
use frink_models::{load_deepseek4_engine_from_path, Deepseek4Engine, Engine, ServedEngine};

/// Steps per golden.
pub const STEPS: usize = 32;

/// `deepseek4_long_prompt()` in `tools/oracle/goldens.py`.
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

pub fn load(name: &str, expert_cache_bytes: Option<u64>) -> Deepseek4Engine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Deepseek4(engine) =
        load_deepseek4_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
            .expect("fixture loads")
    else {
        panic!("{name} is not served by the DeepSeek-V4 engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine
}

/// The prompt in the given batches, then `steps - 1` tokens one by one,
/// each the argmax of the row before.
pub fn greedy(
    engine: &Deepseek4Engine,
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
        .fold(0f32, f32::max)
}

/// `fixture`'s greedy decode of golden `name`'s prompt, resident or
/// streamed, within `tol` of libllama's, token for token.
pub fn assert_matches_llama(
    name: &str,
    fixture: &str,
    prompt: &[usize],
    expert_cache_bytes: Option<u64>,
    tol: f32,
) {
    assert_batches_match_llama(
        name,
        fixture,
        prompt,
        &[prompt.len()],
        expert_cache_bytes,
        tol,
    );
}

/// [`assert_matches_llama`] with the prompt in `batches`, as the golden's.
pub fn assert_batches_match_llama(
    name: &str,
    fixture: &str,
    prompt: &[usize],
    batches: &[usize],
    expert_cache_bytes: Option<u64>,
    tol: f32,
) {
    let golden = read_golden(name);
    assert_eq!(golden.prompt, prompt, "{name}: prompt");
    let engine = load(fixture, expert_cache_bytes);
    let rows = greedy(&engine, prompt, batches, STEPS);
    let worst = worst_rows(&rows, &golden.logits);
    eprintln!("{name}: worst |delta logit| over {STEPS} steps {worst:e}");
    assert!(worst < tolerance(tol), "{name}: {worst:e} against libllama");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{name}: greedy tokens");
}
