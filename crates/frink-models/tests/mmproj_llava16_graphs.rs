//! LLaVA 1.6 (`mlp` with `clip.vision.image_grid_pinpoints`) held to
//! libmtmd's image embeddings: issue #407, docs/plans/multimodal.md,
//! step 7. The tower and the projector are LLaVA 1.5's
//! (`mmproj_llava_graphs.rs`); what is new is how an image is cut.
//!
//! The goldens (`common/mmproj_llava16_goldens.rs`) are what
//! `tools/oracle/mtmd_embd.cpp` prints: every row of every chunk in the
//! order the prompt holds them, the tiles row by row and the overview
//! after them.
//!
//! The fixture's tiles are 36 pixels and its pinpoints, as `(columns,
//! rows)`, 1x2, 3x3, 2x3, 3x2 and 5x1.
//!
//! | golden | image | pinpoint |
//! |---|---|---|
//! | `LLAVA16_LARGE_GOLDEN` | 105x68 | 3x2: neither the first nor the largest |
//! | `LLAVA16_STRIP_GOLDEN` | 150x12 | 5x1, the last, mostly black padding |
//! | `LLAVA16_SQUARE_GOLDEN` | 60x60 | 2x3, which ties with 3x2 and comes before it |
//! | `LLAVA16_SMALL_GOLDEN` | 31x19 | none: the overview alone, stretched |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_llava_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/llava16_mmproj_tiny.gguf --anyres
//! ```

mod common;

use common::mmproj::{fixture, parts, read_ppm, refusal, variant, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{MmprojError, VisionTower};
use frink_models::mmproj::decode::TileBegin;
use frink_models::mmproj::llava::{LlavaVision, PAD_COLOR};
use frink_models::mmproj::preprocess::{
    letterbox, normalize, resize_bicubic, Resample, Resize, RgbImage,
};
use frink_models::mmproj::tiles::{ImageParts, TileResize, TileRule};

include!("common/mmproj_llava16_goldens.rs");

const LLAVA16: &str = "llava16_mmproj_tiny.gguf";
const PINPOINTS: &str = "clip.vision.image_grid_pinpoints";
const SIDE: usize = 36;

fn llava(path: impl AsRef<std::path::Path>) -> LlavaVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Llava(v) => v,
        other => panic!("not a LLaVA tower: {other:?}"),
    }
}

/// An edited copy of the fixture that still loads.
fn edited(tag: &str, pinpoints: Option<GgufValue>) -> LlavaVision {
    let path = variant(LLAVA16, tag, &[(PINPOINTS, pinpoints)], &[], None);
    let tower = llava(&path);
    let _ = std::fs::remove_file(&path);
    tower
}

fn ints(v: &[i32]) -> Option<GgufValue> {
    Some(GgufValue::Array(
        v.iter().map(|&i| GgufValue::I32(i)).collect(),
    ))
}

/// Every part's rows in prompt order: the tiles, then the overview.
fn encode(tower: &LlavaVision, image: &str) -> Vec<f32> {
    let mut parts = parts(&tower.hparams, image);
    parts.rotate_left(1);
    parts
        .iter()
        .flat_map(|part| tower.encode(part).unwrap())
        .collect()
}

fn check(image: &str, golden: &[f32]) {
    let d = worst(&encode(&llava(fixture(LLAVA16)), image), golden);
    eprintln!("{image}: worst {d:e}");
    assert!(d <= TOL, "{image}: max |delta| {d:e} over {TOL:e}");
}

/// 3 tiles across, 2 down.
#[test]
fn the_large_image_matches_libmtmd() {
    check("large.ppm", &LLAVA16_LARGE_GOLDEN);
}

/// One row of five tiles.
#[test]
fn a_very_elongated_image_matches_libmtmd() {
    check("strip.ppm", &LLAVA16_STRIP_GOLDEN);
}

/// 2 across and 3 down, where 3 across and 2 down would serve as well.
#[test]
fn an_image_two_pinpoints_tie_on_matches_libmtmd() {
    check("square.ppm", &LLAVA16_SQUARE_GOLDEN);
}

/// Within a tile on both sides: the overview alone, stretched, where
/// LLaVA 1.5 letterboxes it.
#[test]
fn an_image_within_one_tile_matches_libmtmd() {
    check("small.ppm", &LLAVA16_SMALL_GOLDEN);
}

/// The pinpoints in the file's order as `(columns, rows)`, the tower
/// LLaVA 1.5's, and the overview after the tiles with nothing between
/// them. Without the key the same file is a LLaVA 1.5 and takes an image
/// whole.
#[test]
fn the_pinpoints_make_a_llava_tile() {
    let tower = llava(fixture(LLAVA16));
    assert_eq!((tower.side(), tower.layers.len()), (4, 2));
    assert_eq!(
        tower.hparams.resize,
        Resize::Tiles(TileResize {
            side: SIDE,
            rule: TileRule::Pinpoints(vec![(1, 2), (3, 3), (2, 3), (3, 2), (5, 1)]),
        })
    );
    let markers = VisionTower::Llava(tower).image_markers();
    assert_eq!((markers.begin, markers.end), ("", ""));
    let tiles = markers.tiles.unwrap();
    assert!(!tiles.overview_first);
    assert!(matches!(tiles.tile_begin, TileBegin::Tokens([])));

    let whole = edited("nopins", None);
    assert_eq!(
        whole.hparams.resize,
        Resize::Letterbox {
            side: SIDE,
            filter: Resample::Bicubic,
            pad: PAD_COLOR,
        }
    );
    assert!(VisionTower::Llava(whole).image_markers().tiles.is_none());
}

/// The row-end embedding changes nothing, under the script's name (which
/// the fixture has) or the loader's: no `mlp` graph reads it.
#[test]
fn the_image_newline_is_not_read() {
    let whole = llava(fixture(LLAVA16));
    let both = variant(LLAVA16, "newline", &[], &[], Some("v.image_newline"));
    let neither = variant(LLAVA16, "nonewline", &[], &["model.image_newline"], None);
    for path in [both, neither] {
        let tower = llava(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(encode(&tower, "small.ppm"), encode(&whole, "small.ppm"));
    }
}

/// The fixture tells the candidate preprocessors apart: the tiles padded
/// with LLaVA 1.5's colour or stretched, the overview letterboxed, and
/// the overview in front, each miss libmtmd by far more than [`TOL`].
#[test]
fn the_padding_the_overview_and_the_order_decide_the_rows() {
    let tower = llava(fixture(LLAVA16));
    let hp = &tower.hparams;
    let img = read_ppm("large.ppm");
    let rows = |img: &RgbImage| {
        let img = normalize(img, hp.image_mean, hp.image_std);
        tower.encode(&img).unwrap()
    };
    let tiles = |refined: &RgbImage| {
        let cut = TileResize {
            side: SIDE,
            rule: TileRule::Pinpoints(vec![(3, 2)]),
        };
        // At the pinpoint's own size nothing is resampled again.
        let ImageParts::Tiled { tiles, .. } = cut.cut(refined).unwrap() else {
            panic!("not tiled");
        };
        tiles.iter().flat_map(&rows).collect::<Vec<_>>()
    };
    let refined = |pad| letterbox(&img, (108, 72), Resample::Bicubic, pad);
    let overview = rows(&resize_bicubic(&img, SIDE, SIDE));
    let black = tiles(&refined([0; 3]));
    let join = |a: &[f32], b: &[f32]| worst(&[a, b].concat(), &LLAVA16_LARGE_GOLDEN);
    assert!(join(&black, &overview) <= TOL);

    let boxed = rows(&letterbox(&img, (SIDE, SIDE), Resample::Bicubic, [0; 3]));
    for (what, d) in [
        (
            "the mean colour",
            join(&tiles(&refined(PAD_COLOR)), &overview),
        ),
        (
            "stretched tiles",
            join(&tiles(&resize_bicubic(&img, 108, 72)), &overview),
        ),
        ("a letterboxed overview", join(&black, &boxed)),
        ("the overview first", join(&overview, &black)),
    ] {
        eprintln!("{what}: misses by {d:e}");
        assert!(d > 4.0 * TOL, "{what}: misses by only {d:e}");
    }
}

/// Pinpoints upstream takes and this build does not stop by name at load:
/// one that is not whole tiles (upstream cuts smaller tiles at the edges
/// and then asserts on their number), and one larger than an image may
/// be. What is no list of sizes is invalid.
#[test]
fn pinpoints_this_build_does_not_cut_are_refused_by_name() {
    edited("same", ints(&[36, 72]));
    // 65520 is the largest whole number of tiles under the limit.
    edited("widest", ints(&[65520, 36]));
    for (tag, pins, want) in [
        ("partw", [80, 36], "80x36, which is not whole tiles"),
        ("parth", [36, 30], "36x30, which is not whole tiles"),
        ("zero", [36, 0], "36x0, which is not whole tiles"),
        ("wide", [65556, 36], "65556x36: at most 65536"),
        ("area", [36000, 36000], "36000x36000: at most 65536"),
    ] {
        let meta = [(PINPOINTS, ints(&[&[72, 72], &pins[..]].concat()))];
        let msg = refusal(variant(LLAVA16, tag, &meta, &[], None));
        assert!(msg.contains(want), "{tag}: {msg}");
        assert!(msg.contains(PINPOINTS), "{tag}: {msg}");
    }
    for (tag, value) in [
        ("odd", ints(&[36, 72, 36])),
        ("negative", ints(&[36, -36])),
        ("scalar", Some(GgufValue::U32(36))),
    ] {
        let path = variant(LLAVA16, tag, &[(PINPOINTS, value)], &[], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{tag}: {err}");
        assert!(err.to_string().contains("image_grid_pinpoints"), "{err}");
    }
}

/// What an image is planned as from its size is what the preprocessor
/// makes of its pixels, whole or cut.
#[test]
fn an_image_is_planned_as_the_parts_it_becomes() {
    let resize = llava(fixture(LLAVA16)).hparams.resize;
    for (image, grid) in [
        ("small", None),
        ("large", Some((3, 2))),
        ("tall", Some((2, 3))),
        ("strip", Some((5, 1))),
        ("square", Some((2, 3))),
        ("grid", Some((3, 3))),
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
