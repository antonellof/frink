//! The Qwen3-VL text tower (`qwen3vl`), checked against llama.cpp
//! itself (`src/models/qwen3vl.cpp` at `752103e9`,
//! `crate::models::qwen3vl` for the facts, `crate::mrope` for the
//! rotation).
//!
//! Qwen3's layers (per-head Q and K norms before RoPE) under
//! interleaved M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`), two deepstack layers
//! deep. On a text prompt the four position streams are `[p, p, p, 0]`
//! and every deepstack add is a zero slice, so the rotation is NEOX with
//! the bands on the fourth stream `e` at position 0 and the adds are
//! the identity; the goldens hold both.
//!
//! | fixture | sections over 6 bands | what it pins |
//! |---|---|---|
//! | `qwen3vl_text` | `[2, 2, 2, 0]`, base 10000 | no band on `e`; three layers, `n_deepstack_layers = 2` (libllama adds zero slices after layers 0 and 1). It is also the text model the Qwen3-VL mmproj fixture pairs with |
//! | `qwen3vl_sections` | `[3, 1, 1, 0]`, base 100 | sectors `t h w t e`, band 5 wrapping to `t`: band 4 unrotated, the shape of the real `[24, 20, 20, 0]` (bands 61 and 62 of 64). Plain NEOX, or the MROPE rule (no band on `e`), goes WRONG on the 32-step decode |
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decodes are `fixtures/decode_steps/qwen3vl_*.txt`, run
//! by `tests/decode_step_graphs.rs` on every host body.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen3vl_text_tiny.gguf --text-qwen3vl
//! ... crates/frink-models/tests/fixtures/qwen3vl_sections_tiny.gguf --text-qwen3vl --sections 3,1,1,0 --freq-base 100
//! /tmp/ref_logits crates/frink-models/tests/fixtures/qwen3vl_sections_tiny.gguf 3 7 11 19 23 5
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

const TEXT: &str = "qwen3vl_text";
const SECTIONS: &str = "qwen3vl_sections";

const QWEN3VL_TEXT_GOLDEN: [f32; 48] = [
    1.465969,
    0.6587558,
    1.9715273,
    -0.5838171,
    -0.45844367,
    1.8700672,
    -2.51822,
    -0.9174094,
    0.58940065,
    0.6781243,
    -0.25389215,
    -1.4545159,
    -0.11122209,
    0.4605658,
    2.0053413,
    -0.27439415,
    0.729462,
    1.0179777,
    -0.17806572,
    -1.3835125,
    0.12492186,
    -0.26628387,
    0.6911722,
    0.6989995,
    1.0669906,
    0.4809444,
    -0.33223894,
    -1.8583348,
    -0.58757573,
    1.8525572,
    0.56417173,
    0.36196,
    0.6071682,
    -1.6599652,
    -0.64001995,
    0.49984765,
    0.78346765,
    0.80844414,
    0.88897216,
    -0.34248355,
    0.5886891,
    0.5542984,
    -0.77139354,
    -2.6547408,
    1.1744184,
    -0.9109431,
    2.2122223,
    1.1288586,
];

const QWEN3VL_SECTIONS_GOLDEN: [f32; 48] = [
    -1.6531334,
    -0.5339521,
    2.2382245,
    -0.4846132,
    -1.4415812,
    2.4050136,
    -1.3990822,
    -1.499533,
    0.7660099,
    1.7604473,
    0.39621994,
    -0.92449594,
    -0.015720665,
    -0.032069147,
    1.2228892,
    0.610052,
    1.333962,
    -0.10822672,
    0.18779196,
    -0.71841335,
    0.043822348,
    -0.28155473,
    1.490723,
    1.7191433,
    0.06452936,
    1.1898279,
    -0.6233454,
    -1.7428278,
    1.1622313,
    2.303777,
    1.0849044,
    1.0396862,
    1.3233383,
    -0.29251844,
    -0.17140692,
    -1.1118296,
    0.75666237,
    -0.16074592,
    0.41291702,
    0.12698132,
    0.85971093,
    0.48149875,
    -3.2172122,
    -1.5734291,
    -0.17954993,
    -0.6991842,
    1.4576043,
    0.15468225,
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
fn qwen3vl_text_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(TEXT, &QWEN3VL_TEXT_GOLDEN);
}

#[test]
fn qwen3vl_sections_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(SECTIONS, &QWEN3VL_SECTIONS_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (TEXT, &QWEN3VL_TEXT_GOLDEN),
        (SECTIONS, &QWEN3VL_SECTIONS_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built: NEOX pairs, per-head Q and K norms, and a
/// per-band divisor only where a band sits on the fourth stream.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("qwen3vl"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let text = load_graph_fixture(TEXT);
    assert_eq!(text.config.n_layers, 3);
    assert!(
        text.config.rope_freqs.is_none(),
        "no band on the fourth stream"
    );
    for layer in &text.layers {
        assert_eq!(layer.attn.q_norm.as_deref().map(<[f32]>::len), Some(12));
        assert_eq!(layer.attn.k_norm.as_deref().map(<[f32]>::len), Some(12));
    }
    let sections = load_graph_fixture(SECTIONS);
    let freqs = sections.config.rope_freqs.as_ref().expect("band 4 on e");
    assert_eq!(*freqs.full, [1.0, 1.0, 1.0, 1.0, f32::INFINITY, 1.0]);
}

/// The rotation forms a text prompt could be confused with, and the Q
/// and K norms, each move the answer.
#[test]
fn each_piece_is_visible_in_the_logits() {
    let diverges = |d: &Decoder, golden: &[f32], what: &str| {
        let worst = worst_vs(&decode(d), golden);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };
    let mut d = load_graph_fixture(SECTIONS);
    d.config.rope_freqs = None;
    diverges(&d, &QWEN3VL_SECTIONS_GOLDEN, "plain NEOX (band 4 rotated)");
    let mut d = load_graph_fixture(SECTIONS);
    // The same sections contiguous put no band on `e`: plain NEOX too,
    // so the MROPE rule is the case above. Hold the table to that.
    assert_eq!(text_band_divisors(MultiRope::Mrope, [3, 1, 1, 0], 6), None);
    let band_3 = vec![1.0, 1.0, 1.0, f32::INFINITY, 1.0, 1.0];
    d.config.rope_freqs.as_mut().expect("divisors").full = band_3.into();
    diverges(
        &d,
        &QWEN3VL_SECTIONS_GOLDEN,
        "band 3 at 0 instead of band 4",
    );
    let mut d = load_graph_fixture(TEXT);
    for layer in d.layers.iter_mut() {
        layer.attn.q_norm = None;
    }
    diverges(&d, &QWEN3VL_TEXT_GOLDEN, "no Q norm");
    let mut d = load_graph_fixture(TEXT);
    for layer in d.layers.iter_mut() {
        layer.attn.k_norm = None;
    }
    diverges(&d, &QWEN3VL_TEXT_GOLDEN, "no K norm");
}
