//! The LLaVA vision tower (`mlp`) against libmtmd: issue #407,
//! multimodal step 7 (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`), paired
//! with the text model whose `n_embd` is the rows' width:
//!
//! | golden | image | what it isolates |
//! |---|---|---|
//! | `LLAVA_SMALL_GOLDEN` | 31x19 | scaled up, centred on CLIP's mean colour in the 48 square (48x30, nine rows down); class token, `pre_ln`, quick GELU, all three blocks (`feature_layer = [3]`) |
//! | `LLAVA_LARGE_GOLDEN` | 105x68 | scaled down |
//! | `LLAVA_TALL_GOLDEN` | 40x95 | taller than wide, padded across |
//! | `LLAVA_F16_GOLDEN` | 105x68 | the tower as the script writes it by default (position table F16 too) |
//! | `LLAVA_NORM_SMALL_GOLDEN` | 31x19 | Yi-VL's normed projector; no class token, a patch bias, a `post_ln`, GELU, the last block skipped, a 40 square its 6-pixel patches do not tile |
//! | `LLAVA_NORM_TALL_GOLDEN` | 40x95 | the same, padded across |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_llava_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/llava_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/llava_mmproj_f16_tiny.gguf --f16
//! ... crates/frink-models/tests/fixtures/llava_norm_mmproj_tiny.gguf --norm
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```

mod common;

use common::mmproj::{fixture, read_ppm, refusal, rewrite, variant, whole, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::llava::{LlavaProjector, LlavaVision, PAD_COLOR};
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::{
    letterbox, normalize, resize_bicubic, Resample, Resize, RgbImage,
};
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_llava_goldens.rs");

const LLAVA: &str = "llava_mmproj_tiny.gguf";
const NORM: &str = "llava_norm_mmproj_tiny.gguf";
const FEATURE_LAYER: &str = "clip.vision.feature_layer";

fn llava(path: impl AsRef<std::path::Path>) -> LlavaVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Llava(v) => v,
        other => panic!("not a LLaVA tower: {other:?}"),
    }
}

/// An edited copy of a fixture that still loads.
fn edited(src: &str, tag: &str, meta: &[(&str, Option<GgufValue>)], drop: &[&str]) -> LlavaVision {
    let path = variant(src, tag, meta, drop, None);
    let tower = llava(&path);
    let _ = std::fs::remove_file(&path);
    tower
}

fn encode(tower: &LlavaVision, image: &str) -> Vec<f32> {
    let hp = &tower.hparams;
    let img = whole(hp, image);
    let rows = tower.encode(&img).unwrap();
    assert_eq!(rows.len(), tower.side().pow(2) * tower.n_embd_out());
    rows
}

fn check(file: &str, image: &str, golden: &[f32]) {
    let d = worst(&encode(&llava(fixture(file)), image), golden);
    eprintln!("{file} {image}: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

#[test]
fn the_small_image_matches_libmtmd() {
    check(LLAVA, "small.ppm", &LLAVA_SMALL_GOLDEN);
}

#[test]
fn the_large_image_matches_libmtmd() {
    check(LLAVA, "large.ppm", &LLAVA_LARGE_GOLDEN);
}

#[test]
fn the_tall_image_matches_libmtmd() {
    check(LLAVA, "tall.ppm", &LLAVA_TALL_GOLDEN);
}

/// The tower as the script writes it by default: every 2-D weight F16,
/// the position table included (`ggml_get_rows` widens it).
#[test]
fn the_f16_tower_matches_libmtmd() {
    let file = "llava_mmproj_f16_tiny.gguf";
    assert!(matches!(
        llava(fixture(file)).layers[0].up.w,
        Matrix::F16 { .. }
    ));
    check(file, "large.ppm", &LLAVA_F16_GOLDEN);
}

/// Yi-VL's normed projector over a tower with every optional part the
/// other way round.
#[test]
fn the_normed_projector_matches_libmtmd() {
    check(NORM, "small.ppm", &LLAVA_NORM_SMALL_GOLDEN);
    check(NORM, "tall.ppm", &LLAVA_NORM_TALL_GOLDEN);
}

/// What the loader read: the activation the file names, the blocks below
/// the feature layer (all three where the file names layer 3, two where
/// it names none), the letterbox on CLIP's mean colour, the class token
/// and its position row, and rows of the text model's width, which is
/// not the file's `projection_dim`.
#[test]
fn the_llava_mmproj_loads_its_own_parts() {
    let tower = llava(fixture(LLAVA));
    let hp = &tower.hparams;
    assert_eq!(
        (hp.projector, hp.norm, hp.ffn_op, hp.window, hp.n_merge),
        (Projector::Mlp, NormKind::Layer, FfnOp::GeluQuick, None, 1)
    );
    let resize = |side| Resize::Letterbox {
        side,
        filter: Resample::Bicubic,
        pad: PAD_COLOR,
    };
    assert_eq!(hp.resize, resize(48));
    assert_eq!((hp.n_layer, tower.layers.len(), tower.side()), (3, 3, 8));
    assert!(tower.class_embd.is_some() && tower.pre_ln.is_some());
    assert!(tower.patch_bias.is_none() && tower.post_ln.is_none());
    assert_eq!(tower.pos_embd.len(), 65 * hp.n_embd);
    assert!(matches!(tower.projector, LlavaProjector::Mlp(_)));
    let text = frink_gguf::GgufFile::open(fixture("pixtral12b_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("llama.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
    let markers = VisionTower::Llava(tower).image_markers();
    assert_eq!(
        (markers.begin, markers.end, markers.tiles.is_none()),
        ("", "", true)
    );

    let norm = llava(fixture(NORM));
    let hp = &norm.hparams;
    assert_eq!((hp.ffn_op, hp.resize), (FfnOp::Gelu, resize(40)));
    assert_eq!((hp.n_layer, norm.layers.len(), norm.side()), (3, 2, 6));
    assert!(norm.class_embd.is_none() && norm.pre_ln.is_none());
    assert!(norm.patch_bias.is_some() && norm.post_ln.is_some());
    assert!(matches!(norm.projector, LlavaProjector::MlpNorm { .. }));
    assert_eq!(norm.n_embd_out(), n_embd);
}

/// The fixture tells the preprocessing apart: the image stretched to the
/// square, padded with black, or resampled with Gemma 3's filter misses
/// libmtmd by far more than [`TOL`].
#[test]
fn the_padding_and_the_filter_decide_the_rows() {
    let tower = llava(fixture(LLAVA));
    let hp = &tower.hparams;
    let img = read_ppm("small.ppm");
    let boxed = |filter, pad| letterbox(&img, (48, 48), filter, pad);
    let forms: [(&str, RgbImage); 3] = [
        ("stretched", resize_bicubic(&img, 48, 48)),
        ("black pad", boxed(Resample::Bicubic, [0; 3])),
        ("bilinear", boxed(Resample::Bilinear, PAD_COLOR)),
    ];
    for (what, form) in forms {
        let form = normalize(&form, hp.image_mean, hp.image_std);
        let d = worst(&tower.encode(&form).unwrap(), &LLAVA_SMALL_GOLDEN);
        eprintln!("{what}: misses by {d:e}");
        assert!(d > 4.0 * TOL, "{what}: misses by only {d:e}");
    }
}

/// Where the class token goes decides the rows. At the pin libmtmd puts
/// it after the patches and still drops row 0, so the first patch is
/// lost and the class row is the last one projected
/// (`mmproj::llava`'s docs). The Hugging Face model has the class token
/// at position 0 and patch `i` at `i + 1`: those positions alone are
/// already another answer.
#[test]
fn the_class_token_is_the_last_row_and_the_first_patch_is_dropped() {
    let tower = llava(fixture(LLAVA));
    let (e, out) = (tower.hparams.n_embd, tower.n_embd_out());
    let golden = &LLAVA_SMALL_GOLDEN;
    let got = encode(&tower, "small.ppm");

    // The table rotated by one row: patch `i` takes position `i + 1` and
    // the class token 0, in the same places.
    let mut hf = tower.clone();
    hf.pos_embd.rotate_left(e);
    let rows = encode(&hf, "small.ppm");
    let d = worst(&rows, golden);
    eprintln!("class token first: misses by {d:e}");
    assert!(d > 4.0 * TOL, "misses by only {d:e}");

    // The last row is the class token's: every row sees it through
    // attention, and none moves as much when it is zeroed.
    let mut blank = tower.clone();
    blank.class_embd = Some(vec![0.0; e]);
    let rows = encode(&blank, "small.ppm");
    let moved = |r: usize| worst(&rows[r * out..][..out], &got[r * out..][..out]);
    let others = (0..63).map(moved).fold(0.0, f32::max);
    eprintln!(
        "class token zeroed: last row {}, others {others}",
        moved(63)
    );
    assert!(moved(63) > others, "the last row is not the class token's");
}

/// `clip.vision.feature_layer` decides how many blocks run: without the
/// key the last block is skipped, which is another answer on this
/// fixture, and the key naming layer 2 is that same answer. 0 is the
/// tower's input, no block at all.
#[test]
fn the_feature_layer_decides_the_blocks_that_run() {
    let layer = |v: i32| Some(GgufValue::Array(vec![GgufValue::I32(v)]));
    let none = edited(LLAVA, "nofeature", &[(FEATURE_LAYER, None)], &[]);
    assert_eq!(none.layers.len(), 2);
    let rows = encode(&none, "small.ppm");
    let d = worst(&rows, &LLAVA_SMALL_GOLDEN);
    eprintln!("the last block skipped: misses by {d:e}");
    assert!(d > 4.0 * TOL, "a skipped block misses by only {d:e}");

    let two = edited(LLAVA, "feature2", &[(FEATURE_LAYER, layer(2))], &[]);
    assert_eq!(encode(&two, "small.ppm"), rows);
    let unset = edited(LLAVA, "featureneg", &[(FEATURE_LAYER, layer(-1))], &[]);
    assert_eq!(unset.layers.len(), 2);
    let input = edited(LLAVA, "feature0", &[(FEATURE_LAYER, layer(0))], &[]);
    assert!(input.layers.is_empty());
}

/// Every `mlp` variant the graph would build differently, and this build
/// does not, stops by name: LLaVA 1.6's tiles, several feature layers
/// stacked, an FFN the script does not write, GQA, a fused QKV, and any
/// tensor the tower would not place, the image newline among them. The
/// unedited copy loads, so each refusal is its edit's.
#[test]
fn a_llava_variant_this_build_does_not_run_is_refused_by_name() {
    edited(LLAVA, "same", &[], &[]);

    let ints = |v: &[i32]| {
        Some(GgufValue::Array(
            v.iter().map(|&i| GgufValue::I32(i)).collect(),
        ))
    };
    for (tag, key, value, want) in [
        (
            "anyres",
            "clip.vision.image_grid_pinpoints",
            ints(&[48, 96, 96, 48]),
            "LLaVA 1.6's any-resolution tiles",
        ),
        (
            "stacked",
            FEATURE_LAYER,
            ints(&[1, 3]),
            "mlp with 2 vision feature layers",
        ),
        (
            "silu",
            "clip.use_silu",
            Some(GgufValue::Bool(true)),
            "mlp with clip.use_silu",
        ),
        (
            "gqa",
            "clip.vision.attention.head_count_kv",
            Some(GgufValue::U32(1)),
            "(GQA)",
        ),
    ] {
        let msg = refusal(variant(LLAVA, tag, &[(key, value)], &[], None));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
    for extra in [
        "v.image_newline",
        "model.image_newline",
        "v.blk.0.attn_qkv.weight",
        "v.blk.2.ffn_gate.weight",
        "mm.1.weight",
        "v.patch_embd.weight.1",
    ] {
        let msg = refusal(variant(LLAVA, "extra", &[], &[], Some(extra)));
        assert!(msg.contains(extra), "{extra}: {msg}");
    }
}

/// What libmtmd requires is required: both projector layers with their
/// biases, Yi-VL's norms, the position table, and a table with a row for
/// the class token. A feature layer past the last block is invalid.
#[test]
fn a_llava_mmproj_without_what_libmtmd_requires_is_invalid() {
    let invalid = |path: std::path::PathBuf, want: &str| {
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{want}: {err}");
        assert!(err.to_string().contains(want), "{want}: {err}");
    };
    for (src, missing) in [
        (LLAVA, "mm.0.bias"),
        (LLAVA, "mm.2.weight"),
        (LLAVA, "v.position_embd.weight"),
        (NORM, "mm.1.bias"),
        (NORM, "mm.4.weight"),
    ] {
        invalid(variant(src, "missing", &[], &[missing], None), missing);
    }
    let past = [(
        FEATURE_LAYER,
        Some(GgufValue::Array(vec![GgufValue::I32(4)])),
    )];
    invalid(variant(LLAVA, "past", &past, &[], None), "feature layer");
    let short = rewrite(LLAVA, "shorttable", &[], |tensors| {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == "v.position_embd.weight")
            .unwrap();
        t.1[1] = 64;
        t.3.truncate(64 * 32 * 4);
    });
    invalid(short, "v.position_embd.weight");
}
