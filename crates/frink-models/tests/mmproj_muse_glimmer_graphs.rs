//! The Muse Glimmer vision tower (`muse-glimmer`, `muse-glimmer-1.5`)
//! against libmtmd: issue #407, multimodal step 7
//! (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`):
//!
//! | golden | image | what it isolates |
//! |---|---|---|
//! | `MUSE15_SMALL_GOLDEN` | 31x19 | 30x20: 6 by 4 patches, two windows, the second cut to 2 by 4 |
//! | `MUSE15_LARGE_GOLDEN` | 105x68 | 110x70: 22 by 14 patches, 24 windows, cut on both edges |
//! | `MUSE15_TALL_GOLDEN` | 40x95 | 40x100: taller than wide |
//! | `MUSE15_Q4_1_GOLDEN` | 105x68 | the tower in the released file's types: Q4_1 and Q8_0 blocks, a BF16 projector |
//! | `MUSE10_SMALL_GOLDEN`, `MUSE10_TALL_GOLDEN` | | 1.0: the position table resized with its sides exchanged, one patch kernel |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_muse_glimmer_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/muse_glimmer15_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/muse_glimmer15_mmproj_q4_1_tiny.gguf --q4-1
//! ... crates/frink-models/tests/fixtures/muse_glimmer_mmproj_tiny.gguf --v1
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```

mod common;

use common::mmproj::{fixture, refusal, variant, whole, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::muse_glimmer::MuseGlimmerVision;
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::{CellResize, Resize};
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_muse_glimmer_goldens.rs");

const MUSE15: &str = "muse_glimmer15_mmproj_tiny.gguf";
const MUSE15_Q4_1: &str = "muse_glimmer15_mmproj_q4_1_tiny.gguf";
const MUSE10: &str = "muse_glimmer_mmproj_tiny.gguf";

fn muse(path: impl AsRef<std::path::Path>) -> MuseGlimmerVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::MuseGlimmer(v) => v,
        other => panic!("not a Muse Glimmer tower: {other:?}"),
    }
}

fn encode(tower: &MuseGlimmerVision, image: &str) -> Vec<f32> {
    let img = whole(&tower.hparams, image);
    let rows = tower.encode(&img).unwrap();
    let (nx, ny) = tower.merged_grid((img.width, img.height)).unwrap();
    assert_eq!(rows.len(), nx * ny * tower.n_embd_out());
    rows
}

fn check(file: &str, image: &str, golden: &[f32]) {
    check_within(file, image, golden, TOL);
}

fn check_within(file: &str, image: &str, golden: &[f32], tol: f32) {
    let d = worst(&encode(&muse(fixture(file)), image), golden);
    eprintln!("{file} {image}: worst {d:e}");
    assert!(d <= tol, "{file} {image}: max |delta| {d:e} over {tol:e}");
}

/// The bound for a tower whose activations are rounded to Q8_0, Q8_1 and
/// BF16 on the way: a last bit that falls the other side of a rounding
/// is a step of the coarse type, through six blocks. The goldens are a
/// baseline build's answer (`tools/oracle/llama_build.sh`) and frink
/// follows the host's instruction set, so an ARM host with i8mm reads
/// 1.33e-2 here; against a native libmtmd of the same host the
/// difference is 0 on every value (Apple M5 Max, 2026-12-29).
const QUANTIZED_TOL: f32 = 3e-2;

/// Sabotage: windows on the fourth block or none on the fifth, the rope's
/// row first, the position table at aligned corners, the tanh GELU.
#[test]
fn the_1_5_tower_matches_libmtmd() {
    check(MUSE15, "small.ppm", &MUSE15_SMALL_GOLDEN);
    check(MUSE15, "large.ppm", &MUSE15_LARGE_GOLDEN);
    check(MUSE15, "tall.ppm", &MUSE15_TALL_GOLDEN);
}

/// The released file's types: Q4_1 on Q, K, the output and `ffn_up`,
/// Q8_0 on V and `ffn_down`, BF16 on the projector.
#[test]
fn the_tower_in_the_released_types_matches_libmtmd() {
    let tower = muse(fixture(MUSE15_Q4_1));
    assert!(matches!(tower.layers[0].o.w, Matrix::Q4_1 { .. }));
    assert!(matches!(tower.mm[0].w, Matrix::Bf16 { .. }));
    check_within(MUSE15_Q4_1, "large.ppm", &MUSE15_Q4_1_GOLDEN, QUANTIZED_TOL);
    // The bound still tells the types' arithmetic from their weights
    // widened and multiplied in f32.
    let mut wide = muse(fixture(MUSE15_Q4_1));
    for layer in &mut wide.layers {
        layer.up.w = widened(&layer.up.w);
        layer.o.w = widened(&layer.o.w);
    }
    let d = worst(&encode(&wide, "large.ppm"), &MUSE15_Q4_1_GOLDEN);
    eprintln!("widened: worst {d:e}");
    assert!(
        d > 2.0 * QUANTIZED_TOL,
        "widened weights miss by only {d:e}"
    );
}

fn widened(m: &Matrix) -> Matrix {
    let Matrix::Q4_1 { rows, cols, data } = m else {
        panic!("{} is not Q4_1", m.type_name());
    };
    Matrix::F32 {
        rows: *rows,
        cols: *cols,
        data: frink_quant::dequant_q4_1(data).unwrap(),
    }
}

/// 1.0 resizes its position table to the grid with the sides exchanged;
/// read as 1.5, the same file misses.
#[test]
fn the_1_0_tower_matches_libmtmd() {
    check(MUSE10, "small.ppm", &MUSE10_SMALL_GOLDEN);
    check(MUSE10, "tall.ppm", &MUSE10_TALL_GOLDEN);
    let as_1_5 = variant(
        MUSE10,
        "as_1_5",
        &[(
            "clip.vision.projector_type",
            Some(GgufValue::String("muse-glimmer-1.5".into())),
        )],
        &[],
        None,
    );
    let d = worst(&encode(&muse(as_1_5), "tall.ppm"), &MUSE10_TALL_GOLDEN);
    assert!(d > 20.0 * TOL, "1.0 and 1.5 part by only {d:e}");
}

#[test]
fn the_muse_glimmer_mmproj_loads_its_own_parts() {
    let tower = muse(fixture(MUSE15));
    let hp = &tower.hparams;
    assert_eq!(
        (hp.projector, hp.norm, hp.ffn_op, hp.window, hp.n_merge),
        (
            Projector::MuseGlimmer15,
            NormKind::Layer,
            FfnOp::GeluErf,
            None,
            2
        )
    );
    let cells = CellResize {
        cell: 10,
        max_cells: 1024,
    };
    assert_eq!(hp.resize, Resize::Cells(cells));
    assert_eq!((tower.patch.len(), tower.pos_embd.side), (2, 4));
    assert!(tower.pre_ln.is_some() && tower.post_ln.is_some());
    let old = muse(fixture(MUSE10));
    assert_eq!(old.hparams.projector, Projector::MuseGlimmer);
    assert_eq!(old.patch.len(), 1);
}

/// What the graph would index past or never read is refused by name.
#[test]
fn a_file_the_graph_would_misread_is_refused() {
    for name in ["mm.1.weight", "v.position_embd.weight"] {
        let path = variant(MUSE15, "without", &[], &[name], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(&err, MmprojError::Invalid(m) if m.contains(name)),
            "{err}"
        );
    }
    let extra = refusal(variant(MUSE15, "extra", &[], &[], Some("mm.0.bias")));
    assert!(extra.contains("mm.0.bias"), "{extra}");
    let merge = [("clip.vision.spatial_merge_size", Some(GgufValue::U32(3)))];
    let odd = refusal(variant(MUSE15, "odd_merge", &merge, &[], None));
    assert!(odd.contains("v.patch_embd.weight.1"), "{odd}");
}
