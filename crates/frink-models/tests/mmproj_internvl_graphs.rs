//! The InternVL vision encoder held to libmtmd's image embeddings:
//! issue #407, docs/plans/multimodal.md, step 7.
//!
//! The goldens (`common/mmproj_internvl_goldens.rs`) are what
//! `tools/oracle/mtmd_embd.cpp` prints for a fixture and an image: every
//! row of every chunk in the order the prompt holds them, the tiles row
//! by row and the overview after them.
//!
//! Of at most 6 tiles, `large` is cut 3 across and 2 down, `tall` 2
//! across and 3 down and `strip` (150x12) 5 by 1; `small` (31x19) is no
//! larger than a tile and is its overview alone.
//!
//! Fixtures:
//!
//! ```sh
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_internvl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/internvl_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/internvl_mmproj_f16_tiny.gguf --f16
//! ... crates/frink-models/tests/fixtures/internvl_qknorm_mmproj_tiny.gguf --qk-norm
//! ... crates/frink-models/tests/fixtures/internvl_text_tiny.gguf --text
//! ```

mod common;

use common::mmproj::{
    fixture, parts, read_ppm, refusal, retyped_bf16, rewrite, variant, worst, TOL,
};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::internvl::InternVlVision;
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::Resize;
use frink_models::mmproj::projector::Projector;
use frink_models::mmproj::siglip::Positions;
use frink_models::mmproj::tiles::{ImageParts, TileResize, TileRule};

include!("common/mmproj_internvl_goldens.rs");

const INTERNVL: &str = "internvl_mmproj_tiny.gguf";
const F16: &str = "internvl_mmproj_f16_tiny.gguf";
const QKNORM: &str = "internvl_qknorm_mmproj_tiny.gguf";
const MIN_KEY: &str = "clip.vision.preproc_min_tiles";
const MAX_KEY: &str = "clip.vision.preproc_max_tiles";
const SCALE_KEY: &str = "clip.vision.projector.scale_factor";

fn internvl(path: impl AsRef<std::path::Path>) -> InternVlVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::InternVl(v) => v,
        other => panic!("not an InternVL tower: {other:?}"),
    }
}

/// Every part's rows in prompt order: the tiles, then the overview.
fn encode(tower: &InternVlVision, image: &str) -> Vec<f32> {
    let mut parts = parts(&tower.hparams, image);
    parts.rotate_left(1);
    parts
        .iter()
        .flat_map(|part| tower.encode(part).unwrap())
        .collect()
}

fn check(mmproj: &str, image: &str, golden: &[f32]) {
    let d = worst(&encode(&internvl(fixture(mmproj)), image), golden);
    eprintln!("{mmproj} {image}: worst {d:e}");
    assert!(d <= TOL, "{mmproj} {image}: max |delta| {d:e} over {TOL:e}");
}

/// 3 tiles across, 2 down.
#[test]
fn the_large_image_matches_libmtmd() {
    check(INTERNVL, "large.ppm", &INTERNVL_LARGE_GOLDEN);
}

/// 2 tiles across, 3 down.
#[test]
fn the_tall_image_matches_libmtmd() {
    check(INTERNVL, "tall.ppm", &INTERNVL_TALL_GOLDEN);
}

/// 150x12: one row of five tiles, letterboxed on black.
#[test]
fn a_very_elongated_image_matches_libmtmd() {
    check(INTERNVL, "strip.ppm", &INTERNVL_STRIP_GOLDEN);
}

/// Within a tile on both sides: the overview alone, stretched.
#[test]
fn an_image_within_one_tile_matches_libmtmd() {
    check(INTERNVL, "small.ppm", &INTERNVL_SMALL_GOLDEN);
}

/// Every weight but the position table F16, as `--outtype f16` writes
/// them, the patch kernel too.
#[test]
fn the_f16_tower_matches_libmtmd() {
    let tower = internvl(fixture(F16));
    assert!(matches!(tower.mlp.fc1.w, Matrix::F16 { .. }));
    assert!(matches!(tower.tower.patch, Matrix::F16 { .. }));
    check(F16, "large.ppm", &INTERNVL_F16_GOLDEN);
}

/// Q and K each normed over its whole row; and at least two tiles, which upstream takes as two a side: the strip is cut 3 by 2.
#[test]
fn the_tower_that_norms_q_and_k_matches_libmtmd() {
    let tower = internvl(fixture(QKNORM));
    let layer = &tower.tower.layers[0];
    let len =
        |n: &Option<frink_models::mmproj::ops::Norm>| n.as_ref().unwrap().w.as_ref().unwrap().len();
    assert_eq!((len(&layer.q_norm), len(&layer.k_norm)), (32, 32));
    check(QKNORM, "strip.ppm", &INTERNVL_QKNORM_GOLDEN);
}

#[test]
fn the_internvl_mmproj_loads_its_own_parts() {
    let tower = internvl(fixture(INTERNVL));
    let hp = &tower.hparams;
    assert_eq!(hp.projector, Projector::InternVl);
    assert_eq!((hp.norm, hp.ffn_op), (NormKind::Layer, FfnOp::Gelu));
    assert_eq!((hp.n_merge, tower.n_tokens()), (2, 9));
    assert!(tower.tower.class_embd.is_some());
    let layer = &tower.tower.layers[0];
    assert!(layer.ls1.is_some() && layer.ls2.is_some() && layer.q_norm.is_none());
    let tiles = |min, max| {
        Resize::Tiles(TileResize {
            side: 36,
            rule: TileRule::BestOf { min, max },
        })
    };
    assert_eq!(hp.resize, tiles(1, 6));
    // The F16 file names neither count: 1 to 12.
    assert_eq!(internvl(fixture(F16)).hparams.resize, tiles(1, 12));
    let text = frink_gguf::GgufFile::open(fixture("internvl_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("qwen2.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
}

/// The fixture tells the candidate forms apart: each change below misses
/// libmtmd by far more than [`TOL`].
#[test]
fn the_class_token_the_shuffle_and_the_scales_decide_the_rows() {
    let whole = internvl(fixture(INTERNVL));
    let e = whole.hparams.n_embd;
    let misses = |what: &str, tower: &InternVlVision| {
        let d = worst(&encode(tower, "large.ppm"), &INTERNVL_LARGE_GOLDEN);
        eprintln!("{what}: misses by {d:e}");
        assert!(d > 4.0 * TOL, "{what}: misses by only {d:e}");
    };

    // The class token at the end, where LLaVA's graph puts it: the
    // patches take the positions of their predecessors.
    let mut tower = whole.clone();
    let Some(Positions::PerRow(pos)) = &mut tower.tower.pos_embd else {
        panic!("a row per patch");
    };
    pos.rotate_left(e);
    misses("positions shifted by the class token", &tower);

    let mut tower = whole.clone();
    tower.tower.class_embd = Some(vec![0.0; e]);
    misses("no class token to attend to", &tower);

    // A block's patches column by column: its second and third quarters
    // trade places in the projector's norm and first matrix.
    let mut tower = whole.clone();
    let swap = |row: &mut [f32]| {
        let (left, right) = row.split_at_mut(2 * e);
        left[e..].swap_with_slice(&mut right[..e]);
    };
    swap(tower.norm.w.as_mut().unwrap());
    swap(tower.norm.b.as_mut().unwrap());
    let Matrix::F32 { data, cols, .. } = &mut tower.mlp.fc1.w else {
        panic!("F32 fixture");
    };
    data.chunks_exact_mut(*cols).for_each(swap);
    misses("blocks read column by column", &tower);

    for (what, first) in [("no ls1", true), ("no ls2", false)] {
        let mut tower = whole.clone();
        for layer in &mut tower.tower.layers {
            *(if first {
                &mut layer.ls1
            } else {
                &mut layer.ls2
            }) = None;
        }
        misses(what, &tower);
    }
}

/// What the file says about tiles stops by name before anything is
/// enumerated or allocated from it.
#[test]
fn tile_counts_that_would_not_fit_are_refused_by_name() {
    for max in [1821, u32::MAX] {
        let msg = refusal(variant(
            INTERNVL,
            "maxtiles",
            &[(MAX_KEY, Some(GgufValue::U32(max)))],
            &[],
            None,
        ));
        assert!(msg.contains(&format!("preproc_max_tiles {max}")), "{msg}");
    }
    // 1820 tiles of 36 are 65520 pixels in a row.
    let path = variant(
        INTERNVL,
        "mosttiles",
        &[(MAX_KEY, Some(GgufValue::U32(1820)))],
        &[],
        None,
    );
    internvl(&path);
    let _ = std::fs::remove_file(&path);

    // Upstream aborts on a least above the most, and when an image comes
    // on counts that allow no grid (2 to 3: two a side is already 4).
    for (min, max) in [(7, 6), (0, 6), (2, 3)] {
        let path = variant(
            INTERNVL,
            "nogrid",
            &[
                (MIN_KEY, Some(GgufValue::U32(min))),
                (MAX_KEY, Some(GgufValue::U32(max))),
            ],
            &[],
            None,
        );
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
        assert!(err.to_string().contains("no grid of tiles"), "{err}");
    }
}

/// Every InternVL variant the graph would build differently, and this
/// build does not, stops by name. The unedited copy loads, so each
/// refusal is its edit's.
#[test]
fn an_internvl_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(INTERNVL, "same", &[], &[], None);
    internvl(&same);
    let _ = std::fs::remove_file(&same);

    let silu = [
        ("clip.use_gelu", None),
        ("clip.use_silu", Some(GgufValue::Bool(true))),
    ];
    let pinpoints = [(
        "clip.vision.image_grid_pinpoints",
        Some(GgufValue::Array(vec![
            GgufValue::I32(36),
            GgufValue::I32(72),
        ])),
    )];
    for (tag, meta, want) in [
        (
            "nogelu",
            &[("clip.use_gelu", None)][..],
            "internvl without clip.use_gelu",
        ),
        ("silu", &silu, "internvl with clip.use_silu"),
        (
            "sf4",
            &[(SCALE_KEY, Some(GgufValue::U32(4)))],
            "internvl with an image of 36 in patches of 6 shuffled by 4",
        ),
        (
            "pins",
            &pinpoints,
            "internvl with clip.vision.image_grid_pinpoints",
        ),
    ] {
        let msg = refusal(variant(INTERNVL, tag, meta, &[], None));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    for (tag, extra, want) in [
        (
            "qkv",
            "v.blk.0.attn_qkv.weight",
            "internvl with a fused QKV projection (v.blk.0.attn_qkv.weight)",
        ),
        (
            "gate",
            "v.blk.0.ffn_gate.weight",
            "internvl with a gated FFN (v.blk.0.ffn_gate.weight)",
        ),
        (
            "postnorm",
            "v.blk.0.attn_post_norm.weight",
            "internvl with tensor v.blk.0.attn_post_norm.weight",
        ),
    ] {
        let msg = refusal(variant(INTERNVL, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    let msg = refusal(retyped_bf16(INTERNVL, "patchbf16", "v.patch_embd.weight"));
    assert!(msg.contains("v.patch_embd.weight stored as BF16"), "{msg}");
    // A norm as long as one head of 16.
    let msg = refusal(rewrite(QKNORM, "headnorm", &[], |tensors| {
        let q_norm = "v.blk.0.attn_q_norm.weight";
        let t = tensors.iter_mut().find(|t| t.0 == q_norm).unwrap();
        t.1 = vec![16];
        t.3.truncate(16 * 4);
    }));
    assert!(
        msg.contains("internvl with a norm per attention head"),
        "{msg}"
    );
    // The layer scales stay refused for a projector whose converter
    // writes none.
    let msg = refusal(variant(
        "idefics3_mmproj_tiny.gguf",
        "ls1",
        &[],
        &[],
        Some("v.blk.0.ls1.weight"),
    ));
    assert!(
        msg.contains("idefics3 with tensor v.blk.0.ls1.weight"),
        "{msg}"
    );
}

/// Files libmtmd fails on too: the tensors its loader requires or its
/// graph asserts, and a position table without the class token's row.
#[test]
fn an_internvl_mmproj_libmtmd_rejects_is_invalid() {
    for name in [
        "v.class_embd",
        "v.position_embd.weight",
        "mm.model.mlp.0.bias",
        "mm.model.mlp.1.bias",
        "mm.model.mlp.3.weight",
    ] {
        let path = variant(INTERNVL, "gone", &[], &[name], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
        assert!(err.to_string().contains(name), "{err}");
    }
    let path = variant(
        INTERNVL,
        "sf3",
        &[(SCALE_KEY, Some(GgufValue::U32(3)))],
        &[],
        None,
    );
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(
        err.to_string()
            .contains("mm.model.mlp.0.weight has shape [128], expected 288"),
        "{err}"
    );
}

/// What an image is planned as from its size is what the preprocessor
/// makes of its pixels, whole or cut.
///
/// Sabotage: let `Resize::plan` tile an image the grid leaves whole.
#[test]
fn an_image_is_planned_as_the_parts_it_becomes() {
    let resize = internvl(fixture(INTERNVL)).hparams.resize;
    for (image, grid) in [
        ("small", None),
        ("large", Some((3, 2))),
        ("tall", Some((2, 3))),
        ("strip", Some((5, 1))),
    ] {
        let img = read_ppm(&format!("{image}.ppm"));
        let cut = resize.apply(&img).unwrap();
        let cut = cut.try_map(|p| Ok::<_, ()>((p.width, p.height))).unwrap();
        let plan = resize.plan(img.width, img.height).unwrap();
        assert_eq!(plan, cut, "{image}");
        let got = match plan {
            ImageParts::One(_) => None,
            ImageParts::Tiled { cols, rows, .. } => Some((cols, rows)),
        };
        assert_eq!(got, grid, "{image}");
    }
}
