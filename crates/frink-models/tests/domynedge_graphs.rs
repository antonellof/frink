//! Domyn Edge, checked against llama.cpp itself
//! (`src/models/domyn-edge.cpp` at `752103e9`, `crate::models::domynedge`
//! for the facts).
//!
//! One piece no other generic-path graph had, a SECOND HEAD WIDTH on the
//! sliding layers (`:42-44,87-90`, `frink_models::swa_head_dims`), and
//! the rows around it, drawn so each binds and so the forms it could be
//! confused with answer differently (`each_piece_is_visible_in_the_logits`):
//!
//! - sliding heads 8 wide against full heads 16: the Q/K/V and `wo`
//!   shapes, the K norm, RoPE's head, `1/sqrt(head)` and the cache rows
//!   all differ between the two kinds of layer;
//! - `head_count_kv` `[1, 2, 2, 1]`, different on sliding and on full
//!   layers alike;
//! - a window of 3 under the 6-token prompt, on the pattern array
//!   `[T, F, T, F]`;
//! - RoPE on the layers `attention.rope_pattern` `[T, F, T, T]` marks,
//!   so layer 1 is NoPE and layer 3 a full layer that rotates: 4 of the
//!   8-wide sliding heads (`rope.dimension_count_swa`), 12 of the 16-wide
//!   full ones, NEOX;
//! - Q normed per head with no weight and K with its `attn_k_norm`,
//!   both before RoPE, and the post-attention and post-FFN norms
//!   (`:100-105,121,145`).
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` array is llama.cpp's own graph over the fixture, through
//! `scripts/gptoss_reference_logits.cpp` linked against a `libllama`
//! built from llama.cpp at `752103e9` (CPU, F32 KV, flash attention
//! off); CI regenerates it (`tools/oracle/goldens.tsv`). The 32-step
//! greedy decode is `fixtures/decode_steps/domynedge.txt`, run by
//! `tests/decode_step_graphs.rs` on every host body.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `domynedge` | every piece above |
//! | `domynedge_norotswa` | no `rope.dimension_count_swa` (`:7`, required): refused by both |
//! | `domynedge_widerotswa` | `rope.dimension_count_swa` 10 against 8-wide sliding heads (`:9-11` throws): refused by both |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_domynedge_fixture.py \
//!     crates/frink-models/tests/fixtures/domynedge_tiny.gguf \
//!     [--no-rot-swa | --wide-rot-swa]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/domynedge_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT,
};
use frink_models::capability::{resolve_architecture, ArchPath};
use frink_models::config::RopeLayout;
use frink_models::rope_layers::RopeLayers;
use frink_models::swa_head_dims::HeadDims;
use frink_models::weightless_qk_norm::WeightlessQkNorm;
use frink_models::Decoder;

const DOMYNEDGE: &str = "domynedge";
const DOMYNEDGE_NO_ROT_SWA: &str = "domynedge_norotswa";
const DOMYNEDGE_WIDE_ROT_SWA: &str = "domynedge_widerotswa";

/// The fixture's rows (`scripts/make_domynedge_fixture.py`).
const IS_SWA: [bool; 4] = [true, false, true, false];
const ROPE: [bool; 4] = [true, false, true, true];
const N_HEAD_KV: [usize; 4] = [1, 2, 2, 1];
const FULL: HeadDims = HeadDims { k: 16, v: 16 };
const SWA: HeadDims = HeadDims { k: 8, v: 8 };

const DOMYNEDGE_GOLDEN: [f32; 48] = [
    -3.9615102,
    -1.671581,
    4.465547,
    -0.33026797,
    5.0470123,
    -8.776579,
    5.222141,
    -7.441447,
    -2.4684525,
    3.1718965,
    -3.490302,
    -1.4928656,
    8.908655,
    2.052425,
    -6.5787835,
    -0.5451119,
    -0.16174799,
    -1.4610894,
    3.4899428,
    -3.5172935,
    2.439507,
    -0.19423556,
    -1.8028132,
    -5.5111423,
    1.6650757,
    -2.820959,
    -1.5665557,
    -9.929423,
    -6.2508707,
    1.1421177,
    2.040785,
    1.6926011,
    2.4874978,
    -7.0623126,
    3.9076247,
    -3.7044964,
    4.4372797,
    2.7459013,
    -1.5543339,
    3.7878675,
    0.37509525,
    -5.661336,
    5.002845,
    0.97139096,
    -3.1895556,
    0.5229242,
    -1.6651856,
    -2.311419,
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
fn domynedge_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(DOMYNEDGE, &DOMYNEDGE_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    let out = decode(&load_graph_fixture(DOMYNEDGE));
    println!(
        "{DOMYNEDGE}: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
        kl_vs_golden(&out, &DOMYNEDGE_GOLDEN),
        worst_vs(&out, &DOMYNEDGE_GOLDEN)
    );
}

/// What the loader built from the file: each layer's own widths, head
/// counts, cache rows and rotary width.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture("domynedge"),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let d = load_graph_fixture(DOMYNEDGE);
    let c = &d.config;
    assert_eq!(c.n_layers, 4);
    assert_eq!((c.head_dim, c.v_head_dim()), (16, 16), "the full layers'");
    assert_eq!(c.head_dims_swa, Some(SWA), "domyn-edge.cpp:42,87");
    assert_eq!(c.sliding_window, Some(3), "domyn-edge.cpp:5");
    assert_eq!(c.weightless_qk_norm, WeightlessQkNorm::QBeforeRope);
    assert!(c.head_dims_vary_by_layer());
    assert!(!c.cache_geometry_uniform());
    for (il, layer) in d.layers.iter().enumerate() {
        let dims = if IS_SWA[il] { SWA } else { FULL };
        assert_eq!(c.layer_sliding_window(il).is_some(), IS_SWA[il], "blk.{il}");
        assert_eq!(c.layer_head_dims(il), dims, "blk.{il}");
        assert_eq!(
            c.layer_cache_geometry(il),
            (N_HEAD_KV[il], dims.k, dims.v),
            "blk.{il}: the cache rows are the layer's"
        );
        assert_eq!(c.layer_rotates(il), ROPE[il], "blk.{il}: domyn-edge.cpp:16");
        if ROPE[il] {
            let want = if IS_SWA[il] { 4 } else { 12 };
            assert_eq!(
                c.layer_rope(il).and_then(|r| r.rot_dim),
                Some(want),
                "blk.{il}"
            );
        }
        assert_eq!(layer.attn.k_norm.as_deref().map(<[f32]>::len), Some(dims.k));
        assert!(layer.attn.q_norm.is_none(), "domyn-edge.cpp:53");
        assert!(layer.attn.post_attn_norm.is_some() && layer.attn.post_ffn_norm.is_some());
    }
}

/// Each piece moves the logits on its own, so a loader or a body that
/// dropped any of them is caught by the golden rather than agreeing with
/// it by accident.
#[test]
fn each_piece_is_visible_in_the_logits() {
    let base = load_graph_fixture(DOMYNEDGE);
    assert_decoder_matches_on_all_three_paths(&base, &DOMYNEDGE_GOLDEN, 3e-5, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &DOMYNEDGE_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    let mut d = load_graph_fixture(DOMYNEDGE);
    d.config.weightless_qk_norm = WeightlessQkNorm::Off;
    diverges(&d, "no Q norm");
    let mut d = load_graph_fixture(DOMYNEDGE);
    d.config.weightless_qk_norm = WeightlessQkNorm::BeforeRope;
    for layer in d.layers.iter_mut() {
        layer.attn.k_norm = None;
    }
    diverges(&d, "K normed with no weight");
    let mut d = load_graph_fixture(DOMYNEDGE);
    for layer in d.layers.iter_mut() {
        layer.attn.post_attn_norm = None;
    }
    diverges(&d, "no post-attention norm");
    let mut d = load_graph_fixture(DOMYNEDGE);
    for layer in d.layers.iter_mut() {
        layer.attn.post_ffn_norm = None;
    }
    diverges(&d, "no post-FFN norm");
    let mut d = load_graph_fixture(DOMYNEDGE);
    d.config.rope_layers = RopeLayers::All;
    diverges(&d, "RoPE on the NoPE full layer too");
    let mut d = load_graph_fixture(DOMYNEDGE);
    d.config.rope_layers = RopeLayers::SlidingOnly;
    diverges(
        &d,
        "RoPE on the sliding layers only (the converter's pattern)",
    );
    let mut d = load_graph_fixture(DOMYNEDGE);
    d.config.rope_dim_swa = None;
    diverges(&d, "the sliding layers at the full rotary width");
    let mut d = load_graph_fixture(DOMYNEDGE);
    // Wider than the context rather than `None`: the window is also what
    // marks a layer as sliding, and so as one of the narrow ones.
    d.config.sliding_window = Some(64);
    diverges(&d, "a window that masks nothing");
}

/// `domyn-edge.cpp:7` reads `rope.dimension_count_swa` with `get_key`,
/// required.
#[test]
fn a_file_without_the_sliding_rotary_width_is_refused_by_name() {
    let Err(err) = common::try_load_graph_fixture(DOMYNEDGE_NO_ROT_SWA) else {
        panic!("a file without rope.dimension_count_swa loaded");
    };
    assert!(err.contains("rope.dimension_count_swa"), "{err}");
    assert!(err.contains("domyn-edge.cpp:6-7"), "{err}");
}

/// `domyn-edge.cpp:9-11` throws when the sliding rotary is wider than
/// the sliding head.
#[test]
fn a_sliding_rotary_wider_than_the_sliding_head_is_refused_by_name() {
    let Err(err) = common::try_load_graph_fixture(DOMYNEDGE_WIDE_ROT_SWA) else {
        panic!("a sliding rotary of 10 over 8-wide heads loaded");
    };
    assert!(err.contains("invalid n_rot_swa: 10, max 8"), "{err}");
}
