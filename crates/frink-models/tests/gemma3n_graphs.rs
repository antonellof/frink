//! Gemma 3n on Gemma 4's engine, held to libllama's 32-step greedy decode of
//! `gemma3n_tiny.gguf` (`scripts/make_gemma3n_fixture.py`), for a prompt past
//! the sliding window and one many windows long, with the goldens' usual
//! cache and with the one `frink` runs by default.
//!
//! Its 22 layers hold what no key states: K and V of their own in the first
//! 20, a sliding and a full layer that read another's, and the sparse
//! feed-forward gate in the first 10. The parts Gemma 4 has not are held to
//! ggml's bits one by one in `frink_models::models::gemma3n`'s own tests.

mod common;
use common::engine_golden::{
    aperiodic_prompt, assert_engine_matches_golden, forced, read_golden, worst_rows,
};
use common::{graph_fixture_path, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_gguf::GgufFile;
use frink_models::models::gemma3n::{LayerStreams, Streams};
use frink_models::{gemma4_gguf_loader::load_gemma4_engine, Gemma4Engine};

/// Each golden and its limit: twice what libllama's own answer moves over 64
/// copies of the file, each with every F32 tensor moved by one last bit. Set
/// before frink read the file, which libllama alone chose
/// (`scripts/make_gemma3n_fixture.py`). Its greedy answer repeats itself (one
/// token after the short prompt, two after the long), so it is the scores that
/// hold the graph: [`every_rule_of_its_own_is_visible`].
const SHORT: (&str, f32) = ("gemma3n", 1.7e-3);
const LONG: (&str, f32) = ("gemma3n_long", 1.0e-3);
const SHORT_F16: (&str, f32) = ("gemma3n_f16", 3.2e-3);
const LONG_F16: (&str, f32) = ("gemma3n_f16_long", 1.7e-3);

fn load(kv: KvDtype) -> Gemma4Engine {
    common::backend();
    let file = GgufFile::open(graph_fixture_path("gemma3n")).expect("fixture opens");
    let mut engine = load_gemma4_engine(&file).expect("fixture loads");
    engine.kv_dtype = kv;
    engine.flash_attn = match kv {
        KvDtype::F32 => common::golden_flash_attn(),
        _ => FlashAttn::Auto,
    };
    engine
}

fn check(kv: KvDtype, short: (&str, f32), long: (&str, f32)) {
    let (engine, prompt) = (load(kv), aperiodic_prompt());
    assert_engine_matches_golden(&engine, short.0, &GRAPH_PROMPT, &[6], short.1);
    assert_engine_matches_golden(&engine, long.0, &prompt, &[prompt.len()], long.1);
}

#[test]
fn gemma3n_matches_llama_cpp() {
    check(KvDtype::F32, SHORT, LONG);
}

#[test]
fn gemma3n_matches_llama_cpp_over_an_f16_cache() {
    check(KvDtype::F16, SHORT_F16, LONG_F16);
}

/// What the graph has of its own shows in the long golden, fed libllama's
/// tokens, 20 times over the limit.
#[test]
fn every_rule_of_its_own_is_visible() {
    fn streams(e: &mut Gemma4Engine) -> &mut Streams {
        e.weights.streams.as_mut().expect("the streams")
    }
    fn layers(e: &mut Gemma4Engine) -> impl Iterator<Item = &mut LayerStreams> {
        let layers = e.weights.layers.iter_mut();
        layers.map(|l| l.streams.as_mut().expect("a layer's streams"))
    }
    type Edit = fn(&mut Gemma4Engine);
    let edits: [(&str, Edit); 14] = [
        ("the common length of the streams", |e| {
            streams(e).length = |_| 1.0;
        }),
        ("the order of the streams on the way in", |e| {
            streams(e).enter.reverse();
        }),
        ("the order of the streams on the way out", |e| {
            streams(e).leave.reverse();
        }),
        ("the weights of Laurel's norm", |e| {
            layers(e).for_each(|l| l.laurel_norm = vec![1.0; l.laurel_norm.len()].into());
        }),
        ("the last sparse gate", |e| {
            layers(e).nth(9).expect("layer 9").sparse = None;
        }),
        ("the first gate that is not sparse", |e| {
            let sparse = layers(e).next().expect("layer 0").sparse;
            layers(e).nth(10).expect("layer 10").sparse = sparse;
        }),
        // 90 of 100 values in place of 95.
        ("the deviations of the sparse gate", |e| {
            layers(e).for_each(|l| l.sparse = l.sparse.map(|_| 1.2816));
        }),
        // Each as a layer of the other kind: its cache, base and window.
        ("the sliding layer that shares K and V", |e| {
            e.hp.is_swa[20] = false;
        }),
        ("the full layer that shares K and V", |e| {
            e.hp.is_swa[21] = true;
        }),
        ("the window", |e| e.hp.sliding_window += 1),
        ("the sliding layers' rope base", |e| {
            e.hp.rope_theta_swa = e.hp.rope_theta;
        }),
        ("the full layers' rope base", |e| {
            e.hp.rope_theta = e.hp.rope_theta_swa;
        }),
        ("the logit cap", |e| e.hp.final_logit_softcap = None),
        // The value of the file's key, which the graph does not read.
        ("a logit cap of 30", |e| {
            e.hp.final_logit_softcap = Some(20.0);
        }),
    ];
    let golden = read_golden(LONG.0);
    let moved = |edit: Edit| {
        let mut engine = load(KvDtype::F32);
        edit(&mut engine);
        let (mut state, n) = (engine.new_state(), golden.prompt.len());
        let rows = forced(&engine, &mut state, &golden.prompt, &[n], &golden.tokens);
        worst_rows(&rows, &golden.logits)
    };
    let moved: Vec<_> = edits.map(|(what, edit)| (what, moved(edit))).into();
    for (what, worst) in &moved {
        eprintln!("without {what}: {worst:e}");
    }
    for (what, worst) in moved {
        assert!(worst > 20.0 * LONG.1, "{what} does not show: {worst:e}");
    }
}
