//! Qwen2-VL and Qwen2.5-VL text towers (`qwen2vl`), checked against
//! llama.cpp itself (`src/models/qwen2vl.cpp` at `752103e9`,
//! `crate::models::qwen2vl` for the facts, `crate::mrope` for the
//! rotation).
//!
//! Qwen2's layers under M-RoPE (`LLAMA_ROPE_TYPE_MROPE`). On a text
//! prompt the four position streams are `[p, p, p, 0]`, so a band on
//! `t`, `h` or `w` is NEOX's band and a band ggml gives the fourth
//! stream `e` stays at position 0. The two fixtures tell the forms
//! apart (`each_rotation_form_is_visible_in_the_logits`):
//!
//! | fixture | sections over 6 bands | what it pins |
//! |---|---|---|
//! | `qwen2vl_text` | `[2, 2, 2, 0]`, base 10000 | no band on `e`: plain NEOX; libllama gives `[6, 0, 0, 0]` byte-identical logits (measured); split Q/K/V with biases. It is also the text model the Qwen2-VL mmproj fixture pairs with |
//! | `qwen2vl_sections` | `[1, 2, 1, 1]`, base 100 | sectors `t h h w e`, band 5 wrapping to `t`: band 4 unrotated. Plain NEOX, or the IMROPE rule (band 3 unrotated), goes WRONG on the 32-step decode |
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decodes are `fixtures/decode_steps/qwen2vl_*.txt`, run
//! by `tests/decode_step_graphs.rs` on every host body.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen2vl_text_tiny.gguf --text
//! ... crates/frink-models/tests/fixtures/qwen2vl_sections_tiny.gguf --text --sections 1,2,1,1 --freq-base 100
//! /tmp/ref_logits crates/frink-models/tests/fixtures/qwen2vl_sections_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, graph_caches, kl_vs_golden, load_graph_fixture, worst_vs,
    GRAPH_PROMPT,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::mrope::{text_band_divisors, MultiRope};
use frink_models::Decoder;

const TEXT: &str = "qwen2vl_text";
const SECTIONS: &str = "qwen2vl_sections";

const QWEN2VL_TEXT_GOLDEN: [f32; 48] = [
    -0.3942768,
    1.3566657,
    0.34622267,
    -0.87387127,
    1.0772563,
    -1.5887649,
    2.176385,
    -1.451219,
    -0.9221891,
    2.886116,
    -2.742041,
    -0.85473335,
    1.632613,
    -0.78989404,
    -0.1308899,
    1.567103,
    1.3978124,
    1.7254493,
    -0.46122923,
    1.6965486,
    2.331532,
    1.3121281,
    1.822614,
    -0.7381183,
    0.06994739,
    0.68021476,
    -0.08222623,
    -0.4590719,
    0.2081371,
    0.78181595,
    -1.4268098,
    -0.4837572,
    -0.025047243,
    -0.18103689,
    1.9834366,
    0.15687162,
    -0.7327312,
    -1.739557,
    2.4861388,
    1.768608,
    -1.9835863,
    0.3059953,
    0.314293,
    3.498968,
    -1.443182,
    0.058545947,
    -2.3523712,
    0.58271587,
];

const QWEN2VL_SECTIONS_GOLDEN: [f32; 48] = [
    -0.2026676,
    1.2690763,
    0.14731811,
    -0.5379192,
    0.92760456,
    -2.248935,
    1.5324304,
    -1.7844063,
    -0.7334579,
    2.6280568,
    -3.1746602,
    -1.2958736,
    1.1405582,
    -0.6549815,
    -0.43913454,
    1.5788513,
    1.5166566,
    1.7496803,
    -0.74480957,
    1.6581134,
    1.9241755,
    1.2590425,
    1.8229581,
    -0.90913504,
    0.31772307,
    0.71284395,
    -0.29056954,
    -0.64704686,
    0.30587146,
    0.96083987,
    -1.3207781,
    -1.4178106,
    -0.12021083,
    -0.11449069,
    1.9146035,
    0.45593303,
    -0.6532498,
    -1.4414712,
    2.8417387,
    1.4816277,
    -2.4263117,
    0.30360973,
    0.4483937,
    3.2668731,
    -1.519238,
    -0.010570347,
    -2.0261917,
    0.24976182,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn qwen2vl_text_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(TEXT, &QWEN2VL_TEXT_GOLDEN);
}

#[test]
fn qwen2vl_sections_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(SECTIONS, &QWEN2VL_SECTIONS_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (TEXT, &QWEN2VL_TEXT_GOLDEN),
        (SECTIONS, &QWEN2VL_SECTIONS_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built: NEOX pairs, and a per-band divisor only where
/// a band sits on the fourth stream.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("qwen2vl"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let text = load_graph_fixture(TEXT);
    assert!(
        text.config.rope_freqs.is_none(),
        "no band on the fourth stream"
    );
    for layer in &text.layers {
        assert!(layer.attn.q_norm.is_none() && layer.attn.k_norm.is_none());
    }
    let sections = load_graph_fixture(SECTIONS);
    let freqs = sections.config.rope_freqs.as_ref().expect("band 4 on e");
    assert_eq!(*freqs.full, [1.0, 1.0, 1.0, 1.0, f32::INFINITY, 1.0]);
}

/// The rotation forms a text prompt could be confused with each move
/// the answer, so a loader that took one of them is caught by the
/// golden rather than agreeing with it by accident.
#[test]
fn each_rotation_form_is_visible_in_the_logits() {
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &QWEN2VL_SECTIONS_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    let mut d = load_graph_fixture(SECTIONS);
    d.config.rope_freqs = None;
    diverges(&d, "plain NEOX (band 4 rotated)");
    let mut d = load_graph_fixture(SECTIONS);
    let imrope = text_band_divisors(MultiRope::Imrope, [1, 2, 1, 1], 6).expect("band 3");
    d.config.rope_freqs.as_mut().expect("divisors").full = imrope.into();
    diverges(&d, "the IMROPE rule (band 3 at 0 instead)");
}
