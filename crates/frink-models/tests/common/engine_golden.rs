//! What the dedicated host engines' golden tests share: libllama's
//! decode goldens and the greedy loop that is held to them.

use super::{argmax, tolerance, worst_vs};
use frink_models::Engine;

/// Steps per golden.
pub const STEPS: usize = 32;

/// Whether this host rounds as the oracle's does: x86 with AVX2 and FMA,
/// and a C library whose `log1pf` is glibc 2.39's (Ubuntu 24.04), told by
/// one of the inputs that one does not round correctly. glibc 2.43 (26.04)
/// does.
pub fn on_the_oracles_host() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let x = std::hint::black_box(f32::from_bits(0x3f5b_a876));
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && x.ln_1p().to_bits() == 0x3f1e_98fa
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `long_prompt()` in `tools/oracle/goldens.py`.
pub fn long_prompt() -> Vec<usize> {
    (0..230).map(|i| 3 + (i * 7919 + 13) % 45).collect()
}

/// `aperiodic_prompt()` in `tools/oracle/goldens.py`, as long as
/// [`long_prompt`], which repeats after 45 tokens: in a history that
/// forgets, two equal blocks then score the same, and rounding alone
/// chooses between them.
pub fn aperiodic_prompt() -> Vec<usize> {
    aperiodic_prompt_of(230)
}

/// The first `n` tokens of [`aperiodic_prompt`]'s sequence.
pub fn aperiodic_prompt_of(n: usize) -> Vec<usize> {
    let mut x = 1u64;
    (0..n)
        .map(|_| {
            x = (x * 1_103_515_245 + 12_345) % (1 << 31);
            3 + (x >> 16) as usize % 45
        })
        .collect()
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

/// [`greedy_of`] where the engine's type says enough of what ran.
pub fn greedy<E: Engine>(
    engine: &E,
    prompt: &[usize],
    batches: &[usize],
    steps: usize,
) -> Vec<Vec<f32>> {
    greedy_of(std::any::type_name::<E>(), engine, prompt, batches, steps)
}

/// `row`, or a panic that says where a decode went wrong: a batch that
/// failed gives an empty row and keeps its reason in the state, and the
/// argmax of that row, or of a NaN, would name neither.
fn sound<E: Engine>(
    row: Vec<f32>,
    engine: &E,
    state: &E::State,
    what: &str,
    step: usize,
) -> Vec<f32> {
    if let Some(why) = engine.failure(state) {
        panic!("{what}: the batch of step {step} failed: {why}");
    }
    assert!(!row.is_empty(), "{what}: no logits at step {step}");
    if let Some(i) = row.iter().position(|x| x.is_nan()) {
        panic!("{what}: logit {i} of step {step} is NaN");
    }
    row
}

/// The prompt in the given batches, then `steps - 1` tokens one by one,
/// each the argmax of the row before. The prompt is step 0, and `what`
/// names the model.
pub fn greedy_of<E: Engine>(
    what: &str,
    engine: &E,
    prompt: &[usize],
    batches: &[usize],
    steps: usize,
) -> Vec<Vec<f32>> {
    let mut state = engine.new_state();
    // An encoder-decoder's prompt goes to its encoder, whole.
    let start = engine.encode_prompt(prompt, &mut state).expect("encodes");
    let (prompt, batches) = match &start {
        Some(start) => (std::slice::from_ref(start), &[1][..]),
        None => (prompt, batches),
    };
    let (mut at, mut logits) = (0, Vec::new());
    for &b in batches {
        logits = engine.prefill(&prompt[at..at + b], at, &mut state);
        at += b;
    }
    let logits = sound(logits, engine, &state, what, 0);
    assert_eq!(at, prompt.len(), "the batches cover the prompt");
    let mut out = vec![logits];
    while out.len() < steps {
        let next = argmax(&out[out.len() - 1]);
        let row = engine.forward_token(next, prompt.len() + out.len() - 1, &mut state);
        out.push(sound(row, engine, &state, what, out.len()));
    }
    out
}

/// The bits of every row of `prompt` in `batches` and of `steps` tokens after
/// it, from `state`.
pub fn bits_from<E: Engine>(
    engine: &E,
    mut state: E::State,
    prompt: &[usize],
    batches: &[usize],
    steps: usize,
) -> Vec<Vec<u32>> {
    let (mut at, mut out) = (0, Vec::new());
    let mut next = 0;
    for &b in batches.iter().chain(&vec![1; steps]) {
        let row = match prompt.get(at..at + b) {
            Some(batch) => engine.prefill(batch, at, &mut state),
            None => engine.forward_token(next, at, &mut state),
        };
        at += b;
        let row = sound(row, engine, &state, "a sequence", at);
        next = argmax(&row);
        out.push(row.iter().map(|x| x.to_bits()).collect());
    }
    out
}

/// A store that grows keeps its rows: `engine`'s answers to prompts of 600
/// tokens, a row a batch, are the same bits from stores that grow on the way
/// and from stores that `roomy` made long enough at the start. The batches are
/// the same, and so are the kernels.
pub fn assert_growing_keeps_the_rows<E: Engine>(engine: &E, roomy: impl Fn(usize) -> E::State) {
    const TOKENS: usize = 600;
    let stream = aperiodic_prompt_of(4 * TOKENS);
    for (p, prompt) in stream.as_chunks::<TOKENS>().0.iter().enumerate() {
        for rows in [5, 8, 40] {
            let of = |state| bits_from(engine, state, prompt, &cut(prompt, rows), 4);
            let (grown, whole) = (of(engine.new_state()), of(roomy(TOKENS + 4)));
            let parts = grown.iter().zip(&whole).position(|(a, b)| a != b);
            assert_eq!(
                parts, None,
                "prompt {p} by {rows}: the first batch to differ"
            );
        }
    }
}

/// `prompt` in batches of at most `rows`.
pub fn cut(prompt: &[usize], rows: usize) -> Vec<usize> {
    prompt.chunks(rows).map(<[usize]>::len).collect()
}

/// The rows of `tokens` fed after `prompt`, whichever ones the engine
/// would have chosen.
pub fn forced<E: Engine>(
    engine: &E,
    state: &mut E::State,
    prompt: &[usize],
    batches: &[usize],
    tokens: &[usize],
) -> Vec<Vec<f32>> {
    let (mut at, mut last) = (0, Vec::new());
    for &b in batches {
        last = engine.prefill(&prompt[at..at + b], at, state);
        at += b;
    }
    let mut rows = vec![last];
    for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
        rows.push(engine.forward_token(t, prompt.len() + i, state));
    }
    rows
}

/// The median over the steps of each row's distance. The largest is one
/// step where a rounding chose another block.
pub fn median_row(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) -> f32 {
    let mut each: Vec<f32> = got.iter().zip(want).map(|(a, b)| worst_vs(a, b)).collect();
    each.sort_by(f32::total_cmp);
    let (median, worst) = (each[each.len() / 2], each[each.len() - 1]);
    eprintln!("{what}: |delta logit| median {median:e}, worst {worst:e}");
    median
}

/// The limit a Metal golden has on this GPU, from `spread`, what the last bits
/// of the weights move libllama by. The golden is a real GPU's answer and is held
/// to the spread itself on one. On a GPU where ggml-metal multiplies nothing
/// (GitHub's virtual Mac) there is no libllama to ask, and Frink's own last bits
/// differ from a real GPU's: there it is twice the spread (ADR 0011).
#[cfg(feature = "metal")]
pub fn metal_limit(spread: f32) -> f32 {
    match frink_metal::ggml_multiplies_here() {
        true => spread,
        false => 2.0 * spread,
    }
}

pub fn worst_rows(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0f32, super::nan_max)
}

/// The limit of each prompt of [`wide_against_sevens`] on file `name`: what
/// `tools/oracle/sevens_limits.py` has from libllama.
fn sevens_limits(name: &str) -> Vec<f32> {
    let of_file: Vec<_> = include_str!("../fixtures/sevens_limits.tsv")
        .lines()
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|row| row[0] == name)
        .collect();
    let limit = |(i, row): (usize, &Vec<&str>)| {
        assert_eq!(row[1], i.to_string(), "{name}: a prompt is missing");
        row[4].parse().expect("a limit")
    };
    of_file.iter().enumerate().map(limit).collect()
}

/// 48 tokens in one batch against the same in sevens, for 40 prompts: how far
/// the last logits are apart on each, and a line for every prompt at or over
/// its limit.
///
/// A limit is twice the farthest that libllama's own Metal, in sevens, moves on
/// that prompt when the last bit of every F32 weight does, over 64 copies of the
/// file (ADR 0011). Two of the 240 prompts are near ties, where a choice turns
/// in a copy and the logits jump:
///
/// - `xing4_0_q8`, prompt 10: 29 of the 64 copies jump, by up to 1.55. Its limit
///   is twice that, which catches little more than garbage.
/// - `deepseek4_q8`, prompt 13: one copy jumps, seed 5, by 3.3. Its limit is
///   twice the largest move of the other 63.
///
/// The rule was written down before libllama was run for it, but after Frink
/// was known to miss the flat limits these tests had before (1e-2 and 2e-2) on
/// two prompts: 6 of `deepseek4_q8` and 10 of `xing4_0_q8`. Of the 240 limits
/// 197 became tighter and 43 looser.
pub fn wide_against_sevens<E: Engine>(engine: &E, name: &str) -> (Vec<f32>, Vec<String>) {
    let limits = sevens_limits(name);
    assert_eq!(limits.len(), 40, "{name}");
    let tokens = aperiodic_prompt_of(40 * 48);
    let last = |p: &[usize], batches: &[usize]| greedy(engine, p, batches, 1);
    let off: Vec<f32> = tokens
        .chunks(48)
        .map(|p| worst_rows(&last(p, &[48]), &last(p, &cut(p, 7))))
        .collect();
    eprintln!("{name}, by prompt: {off:?}");
    let over = off.iter().zip(&limits).enumerate();
    let missed = over
        .filter(|(_, (o, limit))| o.is_nan() || o >= limit)
        .map(|(i, (o, limit))| format!("{name}, prompt {i}: {o:e}, limit {limit:e}"))
        .collect();
    (off, missed)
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
    let rows = greedy_of(name, engine, prompt, batches, STEPS);
    let worst = worst_rows(&rows, &golden.logits);
    eprintln!("{name}: worst |delta logit| over {STEPS} steps {worst:e}");
    assert!(worst < tolerance(tol), "{name}: {worst:e} against libllama");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, golden.tokens, "{name}: greedy tokens");
}
