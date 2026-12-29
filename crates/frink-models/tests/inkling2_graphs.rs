//! Inkling 2, checked against llama.cpp itself: `inkling2`
//! (`src/models/inkling2.cpp`) and `inkling2_loop`
//! (`src/models/inkling2-loop.cpp`) at `ee467158`, on frink's own engine
//! (`frink_models::models::inkling2`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/inkling2{,_loop}.txt` are llama.cpp's greedy
//! 32-step decode of `GRAPH_PROMPT` over each fixture, the prompt as one
//! batch and every later token as its own one-token `llama_decode`,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built at `ee467158` (CPU, F32 KV, flash attention off):
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_inkling2_fixture.py \
//!     crates/frink-models/tests/fixtures/inkling2_tiny.gguf [--loop]
//! REF_DECODE_STEPS=32 /tmp/ref_logits \
//!     crates/frink-models/tests/fixtures/inkling2_tiny.gguf 3 7 11 19 23 5 \
//!     > crates/frink-models/tests/fixtures/decode_steps/inkling2.txt
//! ```
//!
//! The first row is the last prompt position's distribution, so these
//! files are the first-token golden AND the decode golden. What each
//! fixture makes visible is listed in `scripts/make_inkling2_fixture.py`:
//! a relative extent of 4 and a window of 3 that the 38 positions cross
//! many times over, clips that bind, a log position scale that leaves 1
//! inside the prompt, per-layer head counts, `situ` saturating, and for
//! the loop a core run three times under controllers whose gates bind.
//! `inkling2_q8_tiny` (the plain fixture written `--q8`) has no golden
//! here: its Q8_0 matmuls match libllama on the int-dot path `frink`
//! ships (bit for bit, `frink parity` with F32 K/V), which this binary,
//! on the library's f32 dequant-dot default, does not take. The oracle's
//! `frink parity` row holds it: MATCH on arm64, and WRONG on CI's x86
//! runner until #721 (the x86 matvec runs Q8_0 rows on f32 activations).
//! `inkling2_bf16_tiny` (written `--bf16`) has no golden here either:
//! `tests/inkling2_f16_exact.rs` holds it bit for bit against libllama
//! on Apple silicon, and the oracle's `frink parity` row on every host.

mod common;
use common::{argmax, graph_fixture_path, tolerance, worst_vs, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_models::{load_inkling2_engine_from_path, Engine, Inkling2Engine, ServedEngine};

/// Steps per golden.
const STEPS: usize = 32;

/// The plain fixture's tolerance: f32 accumulation order only. The
/// goldens are CI's x86 answer; Apple silicon measures 3.4e-5 against
/// them, and its own libllama differs from them by 5.3e-5.
const TOL: f32 = 1e-4;

/// The looped fixture's. Its core runs three times under controllers
/// whose gates bind, which amplifies f32 accumulation noise until the
/// reference disagrees with itself: two libllama builds on one Mac (the
/// oracle's portable one and a native one) differ on this decode by up
/// to 3.2e-4 per logit, and CI's x86 build and the Mac's by 6.7e-4.
/// Measured: frink on Apple silicon is 4.1e-4 from CI's goldens. A
/// wrong form (one pass, no controllers, shared cache slots) moves a
/// logit by more than 0.1.
const TOL_LOOP: f32 = 2e-3;

struct Golden {
    tokens: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

fn read_golden(name: &str) -> Golden {
    let path = format!(
        "{}/tests/fixtures/decode_steps/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (mut prompt, mut tokens, mut logits): (Vec<usize>, Vec<usize>, Vec<Vec<f32>>) =
        (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split_whitespace();
        match words.next().unwrap_or_default() {
            "prompt" => prompt = words.map(|w| w.parse().unwrap()).collect(),
            "tokens" => tokens = words.map(|w| w.parse().unwrap()).collect(),
            "logits" => logits.push(words.map(|w| w.parse().unwrap()).collect()),
            other => panic!("{path}: unknown line tag {other:?}"),
        }
    }
    assert_eq!(prompt, GRAPH_PROMPT, "{path}: prompt");
    assert_eq!(tokens.len(), STEPS, "{path}: token count");
    assert_eq!(logits.len(), STEPS, "{path}: logit row count");
    Golden { tokens, logits }
}

/// Every engine is built on this process's pinned backend
/// (`common::backend`, the CPU unless `FRINK_GOLDEN_BACKEND` says
/// otherwise). The goldens are libllama's CPU answer at 1e-4. Unpinned,
/// a `--features metal` build probed the GPU, so its decodes could take
/// a device matvec and the comparison would not see a host-arithmetic
/// regression (#770).
fn load(name: &str) -> Inkling2Engine {
    common::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Inkling2(engine) =
        load_inkling2_engine_from_path(std::path::Path::new(&path)).expect("fixture loads")
    else {
        panic!("{name} is not served by the Inkling 2 engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = common::golden_flash_attn();
    engine
}

/// The prompt through `prefill`, then a free-running greedy decode: row
/// `i` is the distribution the `i`-th generated token is the argmax of.
fn greedy(engine: &Inkling2Engine) -> Vec<Vec<f32>> {
    let mut state = engine.new_state();
    let mut logits = engine.prefill(&GRAPH_PROMPT, 0, &mut state);
    let mut out = Vec::with_capacity(STEPS);
    for pos in GRAPH_PROMPT.len().. {
        let next = argmax(&logits);
        out.push(std::mem::take(&mut logits));
        if out.len() == STEPS {
            break;
        }
        logits = engine.forward_token(next, pos, &mut state);
    }
    out
}

fn assert_matches_llama(name: &str, tol: f32) {
    let golden = read_golden(name);
    let engine = load(name);
    let rows = greedy(&engine);
    // After the decode, so the pin's zero-dispatch check covers it.
    let tol = tolerance(tol);
    let measured = rows
        .iter()
        .zip(&golden.logits)
        .map(|(r, w)| worst_vs(r, w))
        .fold(0f32, common::nan_max);
    eprintln!("{name}: worst |delta logit| over {STEPS} steps {measured:e}");
    for (step, (row, want)) in rows.iter().zip(&golden.logits).enumerate() {
        assert_eq!(row.len(), want.len(), "{name} step {step}: vocabulary");
        let worst = worst_vs(row, want);
        assert!(
            worst < tol,
            "{name} step {step}: worst |delta logit| {worst:e} against libllama"
        );
        assert_eq!(
            argmax(row),
            golden.tokens[step],
            "{name} step {step}: greedy token"
        );
    }
}

#[test]
fn inkling2_matches_llama_cpp_prefill_and_greedy_decode() {
    assert_matches_llama("inkling2", TOL);
}

#[test]
fn inkling2_loop_matches_llama_cpp_prefill_and_greedy_decode() {
    assert_matches_llama("inkling2_loop", TOL_LOOP);
}

/// The loop's extra passes have cache slots of their own over the shared
/// weights (`inkling2-loop.cpp:24,65-70`): 6 physical layers and a core
/// of 2 run 3 times is 10 slots.
#[test]
fn the_loop_has_a_cache_slot_per_pass() {
    let engine = load("inkling2_loop");
    assert_eq!(engine.n_slots(), 6 + 2 * 2);
    assert_eq!(
        (6..10).map(|il| engine.layer_phys(il)).collect::<Vec<_>>(),
        vec![2, 3, 2, 3]
    );
    assert_eq!(load("inkling2").n_slots(), 6);
}

/// The logits are the UNPADDED vocabulary (`inkling2.cpp:463-464`): the
/// fixture's head has 64 rows over 48 tokens.
#[test]
fn the_padded_vocabulary_is_dropped() {
    let engine = load("inkling2");
    assert_eq!(engine.hp.n_vocab_padded, 64);
    assert_eq!(engine.vocab_size(), 48);
    let mut state = engine.new_state();
    assert_eq!(engine.forward_token(3, 0, &mut state).len(), 48);
}

/// With flash attention an f32 cache is cast to f16 first, so it answers
/// as the f16 one to the bit (#908).
#[test]
fn flash_attention_over_f32_is_flash_attention_over_f16() {
    let mut engine = load("inkling2_loop");
    engine.flash_attn = Default::default();
    let wide = greedy(&engine);
    engine.kv_dtype = KvDtype::F16;
    assert!(wide == greedy(&engine));
}
