//! MiniCPM3, checked against llama.cpp itself
//! (`src/models/minicpm3.cpp` at `447c7e64`, `crate::models::minicpm3`
//! for the facts) on the MLA engine: DeepSeek-2's latent attention with Q
//! always low-rank, literal multipliers, NEOX RoPE and LongRoPE's factor
//! pair. The first MLA golden with a second factor set, and the first
//! held for 32 greedy steps.
//!
//! | golden (`fixtures/decode_steps/`) | what it isolates |
//! |---|---|
//! | `minicpm3` | the converter's file at libllama's 256 context: the SHORT factors |
//! | `minicpm3_long` | the same file at a 512 context, past `context_length`: the LONG ones |
//! | `minicpm3_plain` | no factor tensors, no `output.weight`, `rope.freq_base` 5000 |
//!
//! Metal: `tests/minicpm3_metal.rs`. Refused by both engines:
//! `minicpm3_noqrank` (`:5`), `minicpm3_noqnorm` (`:35`) and
//! `minicpm3_kvheads` (K and V for more heads than the cache has).
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_minicpm3_fixture.py \
//!     crates/frink-models/tests/fixtures/minicpm3_tiny.gguf \
//!     [--plain | --q8 | --no-q-rank | --no-q-norm | --kv-heads]
//! REF_DECODE_STEPS=32 [REF_N_CTX=512] /tmp/ref_logits \
//!     crates/frink-models/tests/fixtures/minicpm3_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::engine_golden::{greedy, read_golden, STEPS};
use common::{argmax, mla, worst_vs, GRAPH_TOL};
use frink_models::config::RopeLayout;
use frink_models::mla::{MlaKvB, MlaQProj};
use frink_models::mla_arch::{mla_arch, QProjRule};
use frink_models::{Engine, LoadError, MlaEngine};

fn load(name: &str) -> Result<MlaEngine, LoadError> {
    common::backend();
    mla::load(name)
}

/// The worst logit distance over the golden's 32 rows, the tokens held
/// equal.
fn assert_matches(engine: &MlaEngine, golden: &str) {
    let want = read_golden(golden);
    let rows = greedy(engine, &want.prompt, &[want.prompt.len()], STEPS);
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, want.tokens, "{golden}: tokens");
    let worst = rows
        .iter()
        .zip(&want.logits)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0.0, f32::max);
    println!("{golden}: max |delta| over {STEPS} steps {worst:.3e}");
    assert!(worst < GRAPH_TOL, "{golden}: {worst}");
}

#[test]
fn minicpm3_matches_llama_cpp_for_32_steps() {
    assert_matches(&load("minicpm3").expect("loads"), "minicpm3");
    assert_matches(&load("minicpm3_plain").expect("loads"), "minicpm3_plain");
}

/// The run's context picks the factors, padded to 256 as llama.cpp pads
/// it, and a shorter one picks the short set again.
#[test]
fn a_context_past_the_files_own_takes_the_long_factors() {
    let mut engine = load("minicpm3").expect("loads");
    engine.apply_runtime_context(257);
    assert_matches(&engine, "minicpm3_long");
    engine.apply_runtime_context(100);
    assert_matches(&engine, "minicpm3");
}

/// What the loader built from the file.
#[test]
fn the_loaded_engine_is_the_minicpm3_row() {
    let row = mla_arch("minicpm3").expect("an MLA-engine row");
    assert_eq!(row.q_proj, QProjRule::Lora, "no lite rule: minicpm3.cpp:5");
    let engine = load("minicpm3").unwrap();
    let cfg = &engine.mla_cfg;
    assert_eq!(cfg.q_lora_rank, 20);
    assert_eq!(cfg.kv_lora_rank, 12);
    assert_eq!((cfg.qk_nope_head_dim, cfg.qk_rope_head_dim), (6, 4));
    assert_eq!(cfg.v_head_dim, 8, "n_embd / n_head: the file has no key");
    assert_eq!(cfg.rope.unwrap().layout, RopeLayout::Neox);
    let by = engine.multipliers;
    assert_eq!(by.embedding, 12.0, "minicpm3.cpp:65");
    assert_eq!(by.residual, 1.4 / 3f32.sqrt(), "minicpm3.cpp:66");
    assert_eq!(by.pre_head, 256.0 / 32.0, "minicpm3.cpp:67");
    for layer in &engine.layers {
        assert!(matches!(layer.attn.q, MlaQProj::LowRank { .. }));
        assert!(matches!(layer.attn.kv_b, MlaKvB::Combined(_)));
    }
}

/// Each thing the golden checks, changed one at a time, moves the logits
/// by far more than the tolerance.
#[test]
fn each_of_the_rows_decisions_is_visible_in_the_logits() {
    let want = read_golden("minicpm3");
    let diverges = |what: &str, change: &dyn Fn(&mut MlaEngine)| {
        let mut engine = load("minicpm3").unwrap();
        change(&mut engine);
        let rows = greedy(&engine, &want.prompt, &[want.prompt.len()], 1);
        let worst = worst_vs(&rows[0], &want.logits[0]);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    diverges("NORM layout", &|e| {
        e.mla_cfg.rope.as_mut().unwrap().layout = RopeLayout::Norm
    });
    diverges("no factors", &|e| e.pe_scaling = None);
    diverges("the long factors", &|e| e.apply_runtime_context(512));
    diverges("no embedding scale", &|e| e.multipliers.embedding = 1.0);
    diverges("no residual scale", &|e| e.multipliers.residual = 1.0);
    diverges("no scale before the head", &|e| {
        e.multipliers.pre_head = 1.0
    });
    diverges("no Q norm", &|e| {
        for l in &mut e.layers {
            if let MlaQProj::LowRank { norm, .. } = &mut l.attn.q {
                norm.fill(1.0);
            }
        }
    });
    diverges("no KV norm", &|e| {
        e.layers
            .iter_mut()
            .for_each(|l| l.attn.kv_a_layernorm.fill(1.0))
    });
}

#[test]
fn what_libllama_refuses_is_refused_by_name() {
    for (name, needles) in [
        (
            "minicpm3_noqrank",
            ["attention.q_lora_rank", "minicpm3.cpp:5"],
        ),
        ("minicpm3_noqnorm", ["blk.1.attn_q_a_norm.weight", ""]),
        ("minicpm3_kvheads", ["head_count_kv", "minicpm3.cpp:42"]),
    ] {
        let msg = load(name).err().expect(name).to_string();
        for needle in needles {
            assert!(msg.contains(needle), "{name}: {msg}");
        }
    }
}
