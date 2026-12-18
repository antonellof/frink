//! The Qwen3-VL vision tower (`qwen3vl_merger`) against libmtmd: issue
//! #407, multimodal step 3 (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`), paired
//! with a `qwen3vl` text model whose `n_embd_inp` is the rows' width:
//!
//! | golden | image | what it isolates |
//! |---|---|---|
//! | `QWEN3VL_SMALL_GOLDEN` | 31x19 | 48x36, 8x6 patches: the 10x10 position table shrunk on both axes, by different factors |
//! | `QWEN3VL_LARGE_GOLDEN` | 105x68 | 84x60, 14x10 patches: the table stretched across and resized (to its own height) down, 140 query rows (the tiled attention kernel) |
//!
//! Both through the patch bias, the fused QKV, the ungated GELU FFN and
//! deepstack mergers on blocks 0 and 2 of 3, whose rows follow the main
//! merger's in each embedding.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen3vl_mmproj_tiny.gguf --qwen3vl
//! ... crates/frink-models/tests/fixtures/qwen3vl_text_tiny.gguf --text-qwen3vl
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```
//!
//! [`TOL`] is step 1's, unchanged: the plan's step 3 section gives the
//! numbers.

mod common;

use common::mmproj::{fixture, read_ppm, refusal, variant, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, Qwen3VlVision, VisionTower};
use frink_models::mmproj::ops::NormKind;
use frink_models::mmproj::preprocess::preprocess;
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_qwen3vl_goldens.rs");

const QWEN3VL: &str = "qwen3vl_mmproj_tiny.gguf";

fn qwen3vl(path: impl AsRef<std::path::Path>) -> Qwen3VlVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Qwen3Vl(v) => v,
        other => panic!("not a Qwen3-VL tower: {other:?}"),
    }
}

fn encode(tower: &Qwen3VlVision, image: &str) -> (Vec<f32>, (usize, usize)) {
    let hp = &tower.hparams;
    let img = preprocess(&read_ppm(image), hp.resize, hp.image_mean, hp.image_std);
    let size = (img.width, img.height);
    (tower.encode(&img).unwrap(), size)
}

/// 8x6 patches against the 10x10 table: both axes resized down, by
/// 7/9 across and 5/9 down. A table read as is (its first 48 rows), or
/// resized with half-pixel centres, moves every row.
#[test]
fn the_small_image_matches_libmtmd() {
    let (got, size) = encode(&qwen3vl(fixture(QWEN3VL)), "small.ppm");
    assert_eq!(size, (48, 36));
    let d = worst(&got, &QWEN3VL_SMALL_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// 14x10 patches: the table stretched across and kept at its height
/// (the height alone does not skip the resize), 140 tokens.
#[test]
fn the_large_image_matches_libmtmd() {
    let (got, size) = encode(&qwen3vl(fixture(QWEN3VL)), "large.ppm");
    assert_eq!(size, (84, 60));
    let d = worst(&got, &QWEN3VL_LARGE_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// An embedding row is the text model's `n_embd_inp`: its `n_embd` for
/// the main merger and as much again per deepstack layer
/// (`qwen3vl.n_deepstack_layers`), which libmtmd checks before it
/// encodes anything.
#[test]
fn the_embedding_width_is_the_text_models_input_width() {
    let text = frink_gguf::GgufFile::open(fixture("qwen3vl_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("qwen3vl.embedding_length").unwrap() as usize;
    let n_ds = text.metadata_u64("qwen3vl.n_deepstack_layers").unwrap() as usize;
    let tower = qwen3vl(fixture(QWEN3VL));
    assert_eq!(tower.n_embd_text(), n_embd);
    assert_eq!(tower.deepstack.len(), n_ds);
    assert_eq!(tower.n_embd_out(), n_embd * (1 + n_ds));
}

/// What the loader read: LayerNorm and the GELU block FFN (upstream's
/// Qwen-VL arm with `clip.use_gelu`), no windows, a 10x10 table, the
/// patch bias, and deepstack on blocks 0 and 2 found by their tensors.
/// `clip.vision.is_deepstack_layers` is dead upstream (libmtmd never
/// reads it) and stays dead: the copy without it loads the same blocks.
#[test]
fn the_qwen3vl_mmproj_loads_its_own_parts() {
    let tower = qwen3vl(fixture(QWEN3VL));
    let hp = &tower.hparams;
    assert_eq!(
        (hp.projector, hp.norm, hp.ffn_op, hp.window),
        (Projector::Qwen3Vl, NormKind::Layer, FfnOp::Gelu, None)
    );
    assert_eq!(tower.pos_embd.side, 10);
    assert!(tower.patch_bias.iter().any(|&b| b != 0.0));
    let layers: Vec<usize> = tower.deepstack.iter().map(|d| d.layer).collect();
    assert_eq!(layers, [0, 2]);

    let path = variant(
        QWEN3VL,
        "nodsflags",
        &[("clip.vision.is_deepstack_layers", None)],
        &[],
        None,
    );
    let without = qwen3vl(&path);
    let _ = std::fs::remove_file(&path);
    let layers: Vec<usize> = without.deepstack.iter().map(|d| d.layer).collect();
    assert_eq!(layers, [0, 2]);
}

/// Every Qwen3-VL variant its graph would build differently, and this
/// build does not, stops by name: a block FFN other than the ungated
/// GELU the converter writes, window attention (the graph has none),
/// split Q/K/V, a gate, a partial deepstack merger, and a deepstack
/// tensor for a block the tower does not have. The unedited copy
/// loads, so each refusal is its edit's.
#[test]
fn a_qwen3vl_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(QWEN3VL, "same", &[], &[], None);
    qwen3vl(&same);
    let _ = std::fs::remove_file(&same);

    let msg = refusal(variant(
        QWEN3VL,
        "nogelu",
        &[("clip.use_gelu", None)],
        &[],
        None,
    ));
    assert!(
        msg.contains("qwen3vl_merger without clip.use_gelu"),
        "{msg}"
    );

    let silu = [
        ("clip.use_gelu", None),
        ("clip.use_silu", Some(GgufValue::Bool(true))),
    ];
    let msg = refusal(variant(QWEN3VL, "silu", &silu, &[], None));
    assert!(msg.contains("qwen3vl_merger with clip.use_silu"), "{msg}");

    let wa = [("clip.vision.n_wa_pattern", Some(GgufValue::U32(2)))];
    let msg = refusal(variant(QWEN3VL, "wa", &wa, &[], None));
    assert!(
        msg.contains("qwen3vl_merger with window attention"),
        "{msg}"
    );

    for (tag, extra, want) in [
        (
            "split",
            "v.blk.1.attn_q.weight",
            "qwen3vl_merger with tensor v.blk.1.attn_q.weight",
        ),
        (
            "gate",
            "v.blk.0.ffn_gate.weight",
            "qwen3vl_merger with a gated FFN (v.blk.0.ffn_gate.weight)",
        ),
        (
            "ds3",
            "v.deepstack.3.fc1.weight",
            "qwen3vl_merger with tensor v.deepstack.3.fc1.weight",
        ),
        (
            "ds1norm",
            "v.deepstack.1.norm.weight",
            "qwen3vl_merger with tensor v.deepstack.1.norm.weight",
        ),
    ] {
        let msg = refusal(variant(QWEN3VL, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }

    let msg = refusal(variant(
        QWEN3VL,
        "dspartial",
        &[],
        &["v.deepstack.2.fc2.bias"],
        None,
    ));
    assert!(
        msg.contains("deepstack layer 2 without v.deepstack.2.fc2.bias"),
        "{msg}"
    );

    // Heads that do not tile the width would make the fused QKV's views
    // read across Q, K and V.
    let heads = [("clip.vision.attention.head_dim", Some(GgufValue::U32(8)))];
    let msg = refusal(variant(QWEN3VL, "heads", &heads, &[], None));
    assert!(msg.contains("2 heads of 8 for a width of 32"), "{msg}");
}

/// What upstream's graph asserts (`GGML_ASSERT(model.patch_bias)`,
/// `position_embeddings`) or cannot build (no fused QKV) is a file
/// libmtmd rejects too: invalid, not refused.
#[test]
fn a_qwen3vl_mmproj_without_its_required_tensors_is_invalid() {
    for missing in [
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.blk.2.attn_qkv.weight",
    ] {
        let path = variant(QWEN3VL, "missing", &[], &[missing], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{missing}: {err}");
        assert!(err.to_string().contains(missing), "{err}");
    }
}
