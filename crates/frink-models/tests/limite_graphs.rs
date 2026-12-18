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
    3.6253452, 5.285125, 1.6907333, 7.294689, 2.6551507, 2.373568, 8.693098, 4.2551174, 2.39075,
    2.627939, 6.1870074, 3.1885865, 4.4941826, 7.3021116, 3.8377557, 5.926294, 7.063517, 3.638922,
    3.3896337, 8.693628, 4.8054547, 7.6231375, 3.9015708, 4.2825537, 8.926551, 4.642633, 6.873478,
    6.000186, 4.7054176, 2.412394, 2.994739, 6.530141, 8.178486, 7.3602104, 1.2296393, 6.784111,
    9.604628, 7.4861774, 4.0441666, 1.8705058, 3.2026732, 1.9808352, 6.136406, 1.169306, 2.5804222,
    3.5709023, 8.4430065, 7.829132,
];

const LIMITE_PLAIN_GOLDEN: [f32; 48] = [
    0.26452377,
    -0.51413214,
    -3.8893745,
    2.5259905,
    -2.7120867,
    2.8947103,
    2.6279597,
    -3.6552622,
    -1.5125823,
    -0.93127644,
    6.5712366,
    0.93435043,
    3.5914526,
    1.600353,
    -1.0781533,
    -1.1139312,
    -1.3944829,
    -1.6184306,
    0.6347258,
    -4.5878806,
    -0.36938304,
    0.86674774,
    0.7560252,
    -2.343996,
    -0.8643367,
    1.8750465,
    -2.5164251,
    0.32882905,
    1.5354323,
    2.402926,
    -0.8902652,
    -2.4029145,
    -2.0185547,
    2.6071236,
    -2.461587,
    6.6184635,
    -2.0246155,
    -2.101249,
    0.35384595,
    -3.4618878,
    -4.0776668,
    2.7192817,
    2.0783932,
    -3.6122675,
    4.2926407,
    2.6557677,
    3.5095453,
    4.9455585,
];

const LIMITE_TAPS3_GOLDEN: [f32; 48] = [
    1.4568744,
    6.7142506,
    3.304163,
    5.433775,
    5.9796352,
    3.4583464,
    1.5506673,
    0.8823797,
    7.1595693,
    9.773676,
    3.0490537,
    4.6498485,
    4.36642,
    3.5874417,
    3.4914384,
    4.8587837,
    6.5632005,
    2.57587,
    5.7050605,
    4.1265078,
    4.484174,
    9.614013,
    0.90519285,
    5.533271,
    6.5894384,
    5.5943604,
    4.720535,
    3.351852,
    2.3417525,
    4.126175,
    1.1516873,
    1.7461696,
    5.4452567,
    5.6914444,
    8.516663,
    8.602553,
    4.100229,
    6.970212,
    0.089778095,
    4.608298,
    7.4889064,
    0.9640111,
    9.274882,
    1.9291401,
    3.3742726,
    2.748108,
    7.505407,
    2.028655,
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
