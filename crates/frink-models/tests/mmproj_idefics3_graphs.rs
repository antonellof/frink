//! The Idefics3 (SmolVLM) vision encoder held to libmtmd's image
//! embeddings: issue #407, docs/plans/multimodal.md, step 7.
//!
//! The goldens (`common/mmproj_idefics3_goldens.rs`) are what
//! `tools/oracle/mtmd_embd.cpp` prints for a fixture and an image:
//! preprocessing, tiling, tower, pixel shuffle and projection, every row
//! of every chunk in the order the prompt holds them, the tiles row by
//! row and the overview after them.
//!
//! `large` is cut 3 across and 2 down, `tall` 2 across and 3 down, and
//! `strip` (150x12) 3 by 1. The `noedge` file has no
//! `clip.vision.preproc_image_size`, so an image is cut at about its own
//! size: `small` is one tile beside its overview.
//!
//! Fixtures:
//!
//! ```sh
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_idefics3_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/idefics3_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/idefics3_mmproj_f16_tiny.gguf --f16
//! ... crates/frink-models/tests/fixtures/idefics3_noedge_mmproj_tiny.gguf --no-edge
//! ... crates/frink-models/tests/fixtures/idefics3_text_tiny.gguf --text
//! ```

mod common;

use common::mmproj::{fixture, parts, read_ppm, refusal, retyped_bf16, variant, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::idefics3::Idefics3Vision;
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::Resize;
use frink_models::mmproj::projector::Projector;
use frink_models::mmproj::tiles::{TileResize, TileRule};

include!("common/mmproj_idefics3_goldens.rs");

const IDEFICS3: &str = "idefics3_mmproj_tiny.gguf";
const NOEDGE: &str = "idefics3_noedge_mmproj_tiny.gguf";
const EDGE_KEY: &str = "clip.vision.preproc_image_size";
const SCALE_KEY: &str = "clip.vision.projector.scale_factor";

fn idefics3(path: impl AsRef<std::path::Path>) -> Idefics3Vision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Idefics3(v) => v,
        other => panic!("not an Idefics3 tower: {other:?}"),
    }
}

/// `mmproj` with one integer key set (or removed), loaded.
fn with_key(mmproj: &str, tag: &str, key: &str, value: Option<u32>) -> Idefics3Vision {
    let path = variant(mmproj, tag, &[(key, value.map(GgufValue::U32))], &[], None);
    let tower = idefics3(&path);
    let _ = std::fs::remove_file(&path);
    tower
}

/// Every part's rows in prompt order: the tiles, then the overview.
fn encode(tower: &Idefics3Vision, image: &str) -> Vec<f32> {
    let mut parts = parts(&tower.hparams, image);
    parts.rotate_left(1);
    parts
        .iter()
        .flat_map(|part| tower.encode(part).unwrap())
        .collect()
}

fn check(mmproj: &str, image: &str, golden: &[f32]) {
    let d = worst(&encode(&idefics3(fixture(mmproj)), image), golden);
    eprintln!("{mmproj} {image}: worst {d:e}");
    assert!(d <= TOL, "{mmproj} {image}: max |delta| {d:e} over {TOL:e}");
}

/// 3 tiles across, 2 down.
#[test]
fn the_large_image_matches_libmtmd() {
    check(IDEFICS3, "large.ppm", &IDEFICS3_LARGE_GOLDEN);
}

/// 2 tiles across, 3 down.
#[test]
fn the_tall_image_matches_libmtmd() {
    check(IDEFICS3, "tall.ppm", &IDEFICS3_TALL_GOLDEN);
}

/// 150x12, scaled to 108x8 and stretched to one row of three tiles.
#[test]
fn a_very_elongated_image_matches_libmtmd() {
    check(IDEFICS3, "strip.ppm", &IDEFICS3_STRIP_GOLDEN);
}

/// Every weight but the embeddings' F16, as `--outtype f16` writes it.
#[test]
fn the_f16_tower_matches_libmtmd() {
    let file = "idefics3_mmproj_f16_tiny.gguf";
    let tower = idefics3(fixture(file));
    assert!(matches!(tower.fc.w, Matrix::F16 { .. }));
    assert!(matches!(tower.tower.patch, Matrix::F32 { .. }));
    check(file, "small.ppm", &IDEFICS3_F16_GOLDEN);
}

/// Without the longest edge: the image that does not tile (one tile,
/// letterboxed, and the overview squeezed), and one cut 3 by 2 at its
/// own size, both bicubic.
#[test]
fn a_file_without_a_longest_edge_matches_libmtmd() {
    check(NOEDGE, "small.ppm", &IDEFICS3_NOEDGE_SMALL_GOLDEN);
    check(NOEDGE, "large.ppm", &IDEFICS3_NOEDGE_LARGE_GOLDEN);
}

#[test]
fn the_idefics3_mmproj_loads_its_own_parts() {
    let tower = idefics3(fixture(IDEFICS3));
    let hp = &tower.hparams;
    assert_eq!(hp.projector, Projector::Idefics3);
    assert_eq!((hp.norm, hp.ffn_op), (NormKind::Layer, FfnOp::Gelu));
    assert_eq!((hp.n_merge, tower.side(), tower.n_tokens()), (2, 6, 9));
    let tiles = |rule| Resize::Tiles(TileResize { side: 36, rule });
    assert_eq!(hp.resize, tiles(TileRule::LongestEdge(108)));
    assert_eq!(
        idefics3(fixture(NOEDGE)).hparams.resize,
        tiles(TileRule::Nearest)
    );
    // Written as 0 the key means what its absence does
    // (`image_longest_edge > 0`).
    let zero = with_key(IDEFICS3, "edge0", EDGE_KEY, Some(0));
    assert_eq!(zero.hparams.resize, tiles(TileRule::Nearest));
    let text = frink_gguf::GgufFile::open(fixture("idefics3_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("llama.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
}

/// The fixture tells the shuffle apart: a block's patches taken column
/// by column, which is `mm.model.fc` with its second and third quarter
/// of columns swapped, misses libmtmd by far more than [`TOL`].
#[test]
fn the_order_inside_a_shuffled_block_decides_the_rows() {
    let mut tower = idefics3(fixture(IDEFICS3));
    let e = tower.hparams.n_embd;
    let Matrix::F32 { data, cols, .. } = &mut tower.fc.w else {
        panic!("F32 fixture");
    };
    for row in data.chunks_exact_mut(*cols) {
        let (left, right) = row.split_at_mut(2 * e);
        left[e..].swap_with_slice(&mut right[..e]);
    }
    let d = worst(&encode(&tower, "large.ppm"), &IDEFICS3_LARGE_GOLDEN);
    assert!(d > 4.0 * TOL, "misses by only {d:e}");
}

/// What the file or the image says about sizes stops by name before
/// anything is allocated from it: a longest edge past the resize limit
/// at load; a thin image whose short side scales to nothing, and a grid
/// of more pixels than frink decodes, when the image is planned.
#[test]
fn sizes_that_would_not_fit_are_refused_by_name() {
    let msg = refusal(variant(
        IDEFICS3,
        "edge",
        &[(EDGE_KEY, Some(GgufValue::U32(65537)))],
        &[],
        None,
    ));
    assert!(msg.contains("preproc_image_size 65537"), "{msg}");

    let plan = |tower: Idefics3Vision, w: usize, h: usize| {
        let img = frink_models::mmproj::preprocess::RgbImage::new(w, h, vec![9; w * h * 3]);
        let err = VisionTower::Idefics3(tower).plan(&[img.unwrap()]);
        match err {
            Err(MmprojError::Refused(why)) => why,
            other => panic!("{w}x{h}: {other:?}"),
        }
    };
    let why = plan(idefics3(fixture(IDEFICS3)), 200, 1);
    assert!(
        why.contains("200x1 image") && why.contains("108x0"),
        "{why}"
    );
    let huge = with_key(IDEFICS3, "huge", EDGE_KEY, Some(65000));
    let why = plan(huge, 10, 10);
    assert!(why.contains("1806x1806 tiles of 36x36"), "{why}");

    for (key, value, want) in [
        (
            "clip.vision.image_size",
            8400,
            "image_size (8400) is too large",
        ),
        ("clip.vision.patch_size", 65536, "patch_size (65536)"),
    ] {
        let path = variant(
            IDEFICS3,
            "sane",
            &[(key, Some(GgufValue::U32(value)))],
            &[],
            None,
        );
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
        assert!(err.to_string().contains(want), "{err}");
    }
}

/// Every Idefics3 variant the graph would build differently, and this
/// build does not, stops by name. The unedited copy loads, so each
/// refusal is its edit's.
#[test]
fn an_idefics3_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(IDEFICS3, "same", &[], &[], None);
    idefics3(&same);
    let _ = std::fs::remove_file(&same);

    let silu = [
        ("clip.use_gelu", None),
        ("clip.use_silu", Some(GgufValue::Bool(true))),
    ];
    for (tag, meta, want) in [
        (
            "nogelu",
            &[("clip.use_gelu", None)][..],
            "idefics3 without clip.use_gelu",
        ),
        ("silu", &silu, "idefics3 with clip.use_silu"),
        (
            "sf4",
            &[(SCALE_KEY, Some(GgufValue::U32(4)))],
            "idefics3 with an image of 36 in patches of 6 shuffled by 4",
        ),
    ] {
        let msg = refusal(variant(IDEFICS3, tag, meta, &[], None));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    for (tag, extra, want) in [
        (
            "fcb",
            "mm.model.fc.bias",
            "idefics3 with tensor mm.model.fc.bias",
        ),
        ("cls", "v.class_embd", "idefics3 with v.class_embd"),
        (
            "gate",
            "v.blk.0.ffn_gate.weight",
            "idefics3 with a gated FFN (v.blk.0.ffn_gate.weight)",
        ),
    ] {
        let msg = refusal(variant(IDEFICS3, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    let msg = refusal(retyped_bf16(IDEFICS3, "patchbf16", "v.patch_embd.weight"));
    assert!(msg.contains("v.patch_embd.weight stored as BF16"), "{msg}");
}

/// Files libmtmd fails on too: no `mm.model.fc`, one of another width,
/// and a shuffle of 1, the loader's default, on which the graph asserts.
#[test]
fn an_idefics3_mmproj_libmtmd_rejects_is_invalid() {
    let invalid = |path: std::path::PathBuf, want: &str| {
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
        assert!(err.to_string().contains(want), "{err}");
    };
    invalid(
        variant(IDEFICS3, "nofc", &[], &["mm.model.fc.weight"], None),
        "missing tensor mm.model.fc.weight",
    );
    invalid(
        variant(
            IDEFICS3,
            "sf3",
            &[(SCALE_KEY, Some(GgufValue::U32(3)))],
            &[],
            None,
        ),
        "mm.model.fc.weight has shape [128, 24], expected 24 rows of 288",
    );
    for value in [None, Some(GgufValue::U32(1))] {
        invalid(
            variant(IDEFICS3, "sf1", &[(SCALE_KEY, value)], &[], None),
            "a pixel shuffle of 1",
        );
    }
}

/// What [`VisionTower::plan`] says of an image from its size is what the
/// preprocessor then makes of its pixels, for every way this build sizes
/// an image: the front ends check a context against the first and pay
/// for the second.
///
/// Sabotage: `cols` and `rows` swapped in `Resize::plan`.
#[test]
fn an_image_is_planned_as_the_parts_it_becomes() {
    for mmproj in [
        IDEFICS3,
        NOEDGE,
        "qwen2vl_mmproj_tiny.gguf",
        "pixtral_mmproj_tiny.gguf",
        "gemma3_mmproj_tiny.gguf",
        "llava_mmproj_tiny.gguf",
    ] {
        let tower = VisionTower::open(fixture(mmproj)).unwrap();
        let resize = &tower.hparams().resize;
        for image in ["small", "large", "tall", "strip"] {
            let img = read_ppm(&format!("{image}.ppm"));
            let cut = resize.apply(&img).unwrap();
            let cut = cut.try_map(|p| Ok::<_, ()>((p.width, p.height))).unwrap();
            let plan = resize.plan(img.width, img.height).unwrap();
            assert_eq!(plan, cut, "{mmproj} {image}");
        }
    }
}
