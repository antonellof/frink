//! Limite, checked against llama.cpp itself (`src/models/limite.cpp` at
//! `752103e9`, `crate::models::limite` for the facts).
//!
//! Four pieces no other graph had, each a parameter of a seam every host
//! body shares, and the rows around them, drawn so each binds and so the
//! forms it could be confused with answer differently
//! (`each_piece_is_visible_in_the_logits`):
//!
//! - DENSE CROSS-LAYER CONNECTIONS (`:18-29,69-74,117-157`,
//!   `frink_models::mudd`): taps `[-, [0,1,1,0], -, [0,1,2,3], [1,2,3,4]]`
//!   (a repeat, a skip, a layer with none), four taps (the
//!   `ggml_dsv4_hc_pre` mix) and, in `limite_taps3`, three
//!   (`ggml_mul` and `ggml_sum_rows`);
//! - a VALUE EMBEDDING gated per KV head on layers 0, 2 and 3
//!   (`:41,59,104-106,166-172`, `frink_models::value_embd`);
//! - EXCLUSIVE SELF-ATTENTION on layers 0, 1 and 3 with alphas of both
//!   signs (`:10,60,190-204`, `frink_models::xsa`);
//! - a SIGMOID LOGIT CAP `{10, -0.5, 2.5}` with an output head wide
//!   enough that it compresses the top (`:11,255-261`,
//!   `frink_models::logit_cap`);
//! - around them: a per-head sigmoid gate on layers 1, 2 and 4, scalar
//!   stream scales at both adds that differ by layer (`:62-63,224,240`),
//!   weightless RMS norms everywhere (the embedding's and the per-head
//!   pre-RoPE QK norm's included), a partial NORM rotary (6 of 8) on the
//!   sliding layers only of a pattern array `[T, T, F, T, F]` (not the
//!   default `il % 4 == 3`), a window of 3 and `attention.scale` 0.3.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are llama.cpp's own graph over each fixture,
//! through `scripts/gptoss_reference_logits.cpp` linked against a
//! `libllama` built from llama.cpp at `752103e9` (CPU, F32 KV, flash
//! attention off); CI regenerates them (`tools/oracle/goldens.tsv`). The
//! 32-step greedy decode is `fixtures/decode_steps/limite.txt`, run by
//! `tests/decode_step_graphs.rs` on every host body.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `limite` | every piece above |
//! | `limite_taps3` | the same with three taps per mixing layer |
//! | `limite_plain` | no taps, no value-embedding gate, no alpha, no gate, no cap, no pattern array (the default period 4), no `output.weight` |
//! | `limite_nomudddown` | a tapped layer without `mudd_down` (`:71`, flag 0): refused by both |
//! | `limite_badtap` | a tap past its own layer (`:137` asserts): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_limite_fixture.py \
//!     crates/frink-models/tests/fixtures/limite_tiny.gguf \
//!     [--plain | --taps3 | --no-mudd-down | --bad-tap]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/limite_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::attn_gate::{GateAct, GateWidth};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::logit_cap::LogitCap;
use frink_models::residual_form::{ResidualForm, ScaleWidth};
use frink_models::weightless_qk_norm::WeightlessQkNorm;
use frink_models::{Decoder, ModelConfig, NormOp};

const LIMITE: &str = "limite";
const LIMITE_PLAIN: &str = "limite_plain";
const LIMITE_TAPS3: &str = "limite_taps3";
const LIMITE_NO_MUDD_DOWN: &str = "limite_nomudddown";
const LIMITE_BAD_TAP: &str = "limite_badtap";

/// The fixture's rows (`scripts/make_limite_fixture.py`).
const IS_SWA: [bool; 5] = [true, true, false, true, false];
const VE_GATE_LAYERS: [usize; 3] = [0, 2, 3];
const GATE_LAYERS: [usize; 3] = [1, 2, 4];
const XSA_LAYERS: [usize; 3] = [0, 1, 3];
const CAP: LogitCap = LogitCap::Sigmoid {
    scale: 10.0,
    shift: -0.5,
    temperature: 2.5,
};

const LIMITE_GOLDEN: [f32; 48] = [
    3.6253433,
    5.2851276,
    1.690734,
    7.294688,
    2.6551545,
    2.373564,
    8.693098,
    4.2551227,
    2.3907466,
    2.627939,
    6.187017,
    3.1885815,
    4.494179,
    7.302113,
    3.8377512,
    5.9262924,
    7.0635204,
    3.6389184,
    3.3896317,
    8.693628,
    4.805464,
    7.623139,
    3.9015744,
    4.2825537,
    8.926553,
    4.6426287,
    6.873474,
    6.000186,
    4.7054176,
    2.4123952,
    2.9947386,
    6.5301423,
    8.178484,
    7.3602047,
    1.2296371,
    6.784107,
    9.604627,
    7.4861736,
    4.0441694,
    1.8705046,
    3.2026796,
    1.9808342,
    6.136401,
    1.1693035,
    2.5804205,
    3.570901,
    8.4430065,
    7.829134,
];

const LIMITE_PLAIN_GOLDEN: [f32; 48] = [
    0.26452416,
    -0.51413125,
    -3.8893795,
    2.5259917,
    -2.712084,
    2.8947115,
    2.6279578,
    -3.6552618,
    -1.5125847,
    -0.93127686,
    6.5712404,
    0.93434817,
    3.5914488,
    1.6003524,
    -1.0781583,
    -1.1139314,
    -1.3944845,
    -1.6184311,
    0.6347337,
    -4.587881,
    -0.36938596,
    0.8667478,
    0.75602746,
    -2.3439987,
    -0.8643352,
    1.8750453,
    -2.5164232,
    0.32882693,
    1.5354328,
    2.4029238,
    -0.8902654,
    -2.4029148,
    -2.0185513,
    2.6071167,
    -2.4615862,
    6.6184583,
    -2.0246146,
    -2.1012475,
    0.35384816,
    -3.4618914,
    -4.077666,
    2.7192812,
    2.0783925,
    -3.612267,
    4.2926383,
    2.6557693,
    3.509544,
    4.9455605,
];

const LIMITE_TAPS3_GOLDEN: [f32; 48] = [
    1.4568734,
    6.714253,
    3.3041592,
    5.4337745,
    5.9796295,
    3.4583464,
    1.550666,
    0.88238007,
    7.1595693,
    9.773676,
    3.0490515,
    4.6498485,
    4.366417,
    3.5874412,
    3.4914412,
    4.858781,
    6.563197,
    2.5758717,
    5.705065,
    4.1265044,
    4.4841747,
    9.614013,
    0.9051931,
    5.5332704,
    6.5894356,
    5.5943565,
    4.720536,
    3.3518531,
    2.3417518,
    4.126175,
    1.1516876,
    1.746167,
    5.445259,
    5.6914387,
    8.516661,
    8.602552,
    4.100222,
    6.9702106,
    0.08977789,
    4.608299,
    7.4889035,
    0.9640111,
    9.274883,
    1.9291407,
    3.3742757,
    2.7481112,
    7.5054092,
    2.0286565,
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
fn limite_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(LIMITE, &LIMITE_GOLDEN);
}

/// Three taps per mixing layer: `ggml_mul` and `ggml_sum_rows` in place
/// of `ggml_dsv4_hc_pre` (`limite.cpp:143-148`).
#[test]
fn the_three_tap_file_matches_llama_cpp() {
    assert_all_three_paths_match(LIMITE_TAPS3, &LIMITE_TAPS3_GOLDEN);
}

/// None of the optional pieces: the default period, no taps, no gates,
/// no alpha, no cap, the embedding standing in for the absent
/// `output.weight`.
#[test]
fn the_plain_file_matches_llama_cpp() {
    assert_all_three_paths_match(LIMITE_PLAIN, &LIMITE_PLAIN_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    for (name, golden) in [
        (LIMITE, &LIMITE_GOLDEN),
        (LIMITE_TAPS3, &LIMITE_TAPS3_GOLDEN),
        (LIMITE_PLAIN, &LIMITE_PLAIN_GOLDEN),
    ] {
        let out = decode(&load_graph_fixture(name));
        println!(
            "{name}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
            kl_vs_golden(&out, golden),
            worst_vs(&out, golden)
        );
    }
}

/// What the loader built from each file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("limite"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Norm
        })
    ));
    let d = load_graph_fixture(LIMITE);
    let c = &d.config;
    assert_eq!(c.n_layers, 5);
    assert_eq!(c.sliding_window, Some(3), "limite.cpp:14");
    assert_eq!(c.attention_scale, Some(0.3), "limite.cpp:9");
    assert_eq!(c.final_logit_softcap, Some(CAP), "limite.cpp:11");
    assert_eq!(c.weightless_qk_norm, WeightlessQkNorm::BeforeRope);
    assert_eq!(
        c.residual_form,
        ResidualForm::StreamScaled(ScaleWidth::Scalar)
    );
    assert!(
        matches!(d.embedding_norm, NormOp::RmsNoParams),
        "limite.cpp:108"
    );
    let mudd = c.mudd.as_ref().expect("limite.cpp:18-29");
    assert_eq!((mudd.n_taps, mudd.n_ff), (4, 8));
    assert_eq!(
        mudd.layers,
        vec![
            None,
            Some(vec![0, 1, 1, 0]),
            None,
            Some(vec![0, 1, 2, 3]),
            Some(vec![1, 2, 3, 4]),
        ]
    );
    assert!(d.value_embd.is_some(), "limite.cpp:41");
    for (il, layer) in d.layers.iter().enumerate() {
        assert_eq!(c.layer_sliding_window(il).is_some(), IS_SWA[il], "blk.{il}");
        assert_eq!(c.layer_rotates(il), IS_SWA[il], "blk.{il}: limite.cpp:16");
        assert_eq!(
            layer.attn.mudd.is_some(),
            mudd.taps(il).is_some(),
            "blk.{il}"
        );
        assert_eq!(
            layer.attn.value_embd_gate.is_some(),
            VE_GATE_LAYERS.contains(&il),
            "blk.{il}"
        );
        assert_eq!(
            layer.attn.xsa.is_some(),
            XSA_LAYERS.contains(&il),
            "blk.{il}"
        );
        match &layer.attn.output_gate {
            Some(g) => {
                assert!(GATE_LAYERS.contains(&il), "blk.{il}");
                assert_eq!((g.act, g.width), (GateAct::Sigmoid, GateWidth::PerHead));
            }
            None => assert!(!GATE_LAYERS.contains(&il), "blk.{il}"),
        }
        assert!(layer.residual_gates.is_some(), "blk.{il}: limite.cpp:62-63");
    }

    let d = load_graph_fixture(LIMITE_PLAIN);
    let c = &d.config;
    assert_eq!(c.final_logit_softcap, None);
    assert_eq!(c.mudd, None);
    for (il, layer) in d.layers.iter().enumerate() {
        // `:15`: full iff `il % 4 == 3`.
        assert_eq!(c.layer_sliding_window(il).is_some(), il != 3, "blk.{il}");
        assert_eq!(c.layer_rotates(il), il != 3, "blk.{il}");
        assert!(layer.attn.mudd.is_none() && layer.attn.value_embd_gate.is_none());
        assert!(layer.attn.xsa.is_none() && layer.attn.output_gate.is_none());
    }
}

/// Each piece moves the logits on its own, so a loader or a body that
/// dropped any of them is caught by the golden rather than agreeing with
/// it by accident.
#[test]
fn each_piece_is_visible_in_the_logits() {
    let base = load_graph_fixture(LIMITE);
    assert_decoder_matches_on_all_three_paths(&base, &LIMITE_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &LIMITE_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // MUDD: off, the two halves of the bias swapped, and the weights
    // without the MLP that makes them depend on the token.
    let mut d = load_graph_fixture(LIMITE);
    d.config.mudd = None;
    for layer in d.layers.iter_mut() {
        layer.attn.mudd = None;
    }
    diverges(&d, "no MUDD");
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        if let Some(m) = layer.attn.mudd.as_mut() {
            let n = m.up_bias.len() / 2;
            m.up_bias.rotate_left(n);
        }
    }
    diverges(&d, "the attention and residual biases swapped");
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        if let Some(m) = layer.attn.mudd.as_mut() {
            let frink_core::weight_matrix::WeightMatrix::F32(up) = &mut m.up else {
                panic!("the fixture is F32");
            };
            up.data.fill(0.0);
        }
    }
    diverges(&d, "the mix weights reduced to their bias");

    // The value embedding, the exclusive self-attention (off, and its
    // sign flipped) and the gate.
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        layer.attn.value_embd_gate = None;
    }
    diverges(&d, "no value embedding");
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        layer.attn.xsa = None;
    }
    diverges(&d, "no exclusive self-attention");
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        if let Some(x) = layer.attn.xsa.as_mut() {
            x.alpha.iter_mut().for_each(|a| *a = -*a);
        }
    }
    diverges(&d, "alpha negated");
    let mut d = load_graph_fixture(LIMITE);
    for layer in d.layers.iter_mut() {
        layer.attn.output_gate = None;
    }
    diverges(&d, "no attention gate");

    // The cap: off, and the tanh form at the same scale.
    let mut d = load_graph_fixture(LIMITE);
    d.config.final_logit_softcap = None;
    diverges(&d, "no logit cap");
    let mut d = load_graph_fixture(LIMITE);
    d.config.final_logit_softcap = Some(LogitCap::Tanh(10.0));
    diverges(&d, "a tanh cap");

    // The norms, the stream scale and RoPE on every layer.
    let mut d = load_graph_fixture(LIMITE);
    d.config.weightless_qk_norm = WeightlessQkNorm::Off;
    diverges(&d, "no QK norm");
    let mut d = load_graph_fixture(LIMITE);
    d.embedding_norm = NormOp::None;
    diverges(&d, "no embedding norm");
    let mut d = load_graph_fixture(LIMITE);
    d.config.residual_form = ResidualForm::Sum;
    diverges(&d, "the stream unscaled");
    let mut d = load_graph_fixture(LIMITE);
    d.config.rope_layers = frink_models::rope_layers::RopeLayers::All;
    diverges(&d, "RoPE on the full layers too");
}

/// `limite.cpp:71` creates `mudd_down` with flag 0 on a tapped layer.
#[test]
fn a_tapped_layer_without_mudd_down_is_refused_by_name() {
    let Err(err) = common::try_load_graph_fixture(LIMITE_NO_MUDD_DOWN) else {
        panic!("a tapped layer without mudd_down loaded");
    };
    assert!(err.contains("blk.3.mudd_down.weight` is absent"), "{err}");
}

/// `limite.cpp:137` asserts every tap of a mixing layer is in `[0, il]`.
#[test]
fn a_tap_past_its_own_layer_is_refused_by_name() {
    let file =
        frink_gguf::GgufFile::open(graph_fixture_path(LIMITE_BAD_TAP)).expect("fixture opens");
    let msg = ModelConfig::from_gguf(&file)
        .expect_err("refused")
        .to_string();
    assert!(msg.contains("layer 3 taps layer 4"), "{msg}");
}
