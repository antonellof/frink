//! The Pixtral vision tower (`pixtral`) against libmtmd: issue #407,
//! multimodal step 7 (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`), paired
//! with the text model whose `n_embd` is the rows' width:
//!
//! | golden | image | what it isolates |
//! |---|---|---|
//! | `PIXTRAL_SMALL_GOLDEN` | 31x19 | scaled up to the 8-token floor, boxed to 40x30, the image 40x25 two rows down; 4 by 3 merged tokens, two breaks |
//! | `PIXTRAL_LARGE_GOLDEN` | 105x68 | boxed to 110x70 (`std::round` of 10.5 is 11, half-to-even 10); 11 by 7, six breaks |
//! | `PIXTRAL_TALL_GOLDEN` | 40x95 | taller than wide, boxed to 40x100; 4 by 10, nine breaks |
//! | `PIXTRAL_F16_GOLDEN` | 105x68 | the tower as `--outtype f16` writes it (patch kernel and merger F16 too) |
//! | `PIXTRAL12B_SMALL_GOLDEN` | 31x19 | Pixtral 12B's shape: no merger, boxed to 30x20 (align 5); 6 by 4 patches, three breaks |
//! | `PIXTRAL12B_TALL_GOLDEN` | 40x95 | no merger; 8 by 19 patches, 18 breaks |
//!
//! The patch is 5, so the im2col row (75) is not a multiple of 8: at one,
//! an F16 patch kernel takes ARM's FP16 `tinyBLAS` (accumulating in f16)
//! where x86 takes the f32 one, and the F16 golden would be one ISA's
//! answer (docs/plans/multimodal.md, step 1; a patch of 4 moved it by
//! 4.3e-2 between the two).
//!
//! All through the 2D RoPE blocks (RMS norms, the SiLU-gated FFN), the
//! patch merger where the file has one, the GELU projector and the
//! `[IMG_BREAK]` rows.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_pixtral_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/pixtral_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/pixtral_mmproj_f16_tiny.gguf --f16
//! ... crates/frink-models/tests/fixtures/pixtral12b_mmproj_tiny.gguf --no-merger
//! ... crates/frink-models/tests/fixtures/pixtral_text_tiny.gguf --text
//! ... crates/frink-models/tests/fixtures/pixtral12b_text_tiny.gguf --text-llama
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```

mod common;

use common::mmproj::{fixture, read_ppm, refusal, variant, whole, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::pixtral::PixtralVision;
use frink_models::mmproj::preprocess::{normalize, resize_bicubic, Resize, SmartResize};
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_pixtral_goldens.rs");

const PIXTRAL: &str = "pixtral_mmproj_tiny.gguf";
const PIXTRAL12B: &str = "pixtral12b_mmproj_tiny.gguf";

fn pixtral(path: impl AsRef<std::path::Path>) -> PixtralVision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Pixtral(v) => v,
        other => panic!("not a Pixtral tower: {other:?}"),
    }
}

fn encode(tower: &PixtralVision, image: &str) -> Vec<f32> {
    let hp = &tower.hparams;
    let img = whole(hp, image);
    let rows = tower.encode(&img).unwrap();
    assert_eq!(
        rows.len(),
        tower.n_tokens((img.width, img.height)).unwrap() * tower.n_embd_out()
    );
    rows
}

fn check(file: &str, image: &str, golden: &[f32]) {
    let d = worst(&encode(&pixtral(fixture(file)), image), golden);
    eprintln!("{file} {image}: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

#[test]
fn the_small_image_matches_libmtmd() {
    check(PIXTRAL, "small.ppm", &PIXTRAL_SMALL_GOLDEN);
}

#[test]
fn the_large_image_matches_libmtmd() {
    check(PIXTRAL, "large.ppm", &PIXTRAL_LARGE_GOLDEN);
}

#[test]
fn the_tall_image_matches_libmtmd() {
    check(PIXTRAL, "tall.ppm", &PIXTRAL_TALL_GOLDEN);
}

/// The tower as the converter's `--outtype f16` writes it: every 2-D
/// weight F16, the patch kernel and the merger included
/// (`MmprojModel.tensor_force_quant`).
#[test]
fn the_f16_tower_matches_libmtmd() {
    let tower = pixtral(fixture("pixtral_mmproj_f16_tiny.gguf"));
    assert!(matches!(tower.patch, Matrix::F16 { .. }));
    assert!(matches!(
        tower.merger.as_ref().unwrap().proj.w,
        Matrix::F16 { .. }
    ));
    let d = worst(&encode(&tower, "large.ppm"), &PIXTRAL_F16_GOLDEN);
    eprintln!("pixtral f16 large: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// Pixtral 12B's shape: no patch merger, so every patch is a token, and
/// the projector's biases.
#[test]
fn the_tower_without_a_merger_matches_libmtmd() {
    check(PIXTRAL12B, "small.ppm", &PIXTRAL12B_SMALL_GOLDEN);
    check(PIXTRAL12B, "tall.ppm", &PIXTRAL12B_TALL_GOLDEN);
}

/// What the loader read: RMS norms and the gated SiLU FFN, the merge
/// and the preprocessor's box (`set_limit_image_tokens(8, 1024)` over
/// patches of 5 merged by 2, `std::round`, the image letterboxed into
/// it), the merger, and rows of the text model's width (`mm.2`'s
/// `ne[1]`). Without a merger the merge is 1 and the box's side 4.
#[test]
fn the_pixtral_mmproj_loads_its_own_parts() {
    let tower = pixtral(fixture(PIXTRAL));
    let hp = &tower.hparams;
    assert_eq!(
        (hp.projector, hp.norm, hp.ffn_op, hp.window, hp.n_merge),
        (Projector::Pixtral, NormKind::Rms, FfnOp::Silu, None, 2)
    );
    let pa = 5 * 5 * 2 * 2;
    assert_eq!(
        hp.resize,
        Resize::SmartLetterbox(SmartResize {
            align: 10,
            min_pixels: 8 * pa,
            max_pixels: 1024 * pa,
            round_half_even: false,
        })
    );
    assert!(tower.merger.is_some() && tower.pre_ln.is_some());
    assert!(tower.patch_bias.is_none() && tower.post_ln.is_none());
    assert!(tower.mlp.fc1.b.is_none() && tower.mlp.fc2.b.is_none());
    let text = frink_gguf::GgufFile::open(fixture("pixtral_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("mistral3.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
    assert_eq!(tower.img_break.len(), n_embd);
    let hp = tower.hparams.clone();
    let markers = VisionTower::Pixtral(tower).image_markers();
    assert_eq!(
        (markers.begin, markers.end, markers.tiles.is_none()),
        ("", "[IMG_END]", true)
    );

    let twelve = pixtral(fixture(PIXTRAL12B));
    assert_eq!(twelve.hparams.n_merge, 1);
    assert!(twelve.merger.is_none());
    assert!(twelve.mlp.fc1.b.is_some() && twelve.mlp.fc2.b.is_some());
    let Resize::SmartLetterbox(b) = twelve.hparams.resize else {
        panic!("{:?}", twelve.hparams.resize)
    };
    assert_eq!(
        (b.align, b.min_pixels, b.max_pixels),
        (5, 8 * 25, 1024 * 25)
    );
    assert_eq!(hp.eps, 1e-5);
}

/// The fixture tells the preprocessing apart: the image stretched to its
/// box (`PAD_NONE`, Qwen-VL's form) instead of letterboxed into it
/// misses libmtmd by far more than [`TOL`].
#[test]
fn the_letterbox_into_the_box_decides_the_rows() {
    let tower = pixtral(fixture(PIXTRAL));
    let hp = &tower.hparams;
    let stretched = normalize(
        &resize_bicubic(&read_ppm("small.ppm"), 40, 30),
        hp.image_mean,
        hp.image_std,
    );
    let d = worst(&tower.encode(&stretched).unwrap(), &PIXTRAL_SMALL_GOLDEN);
    eprintln!("stretched: misses by {d:e}");
    assert!(d > 4.0 * TOL, "a stretched image misses by only {d:e}");
}

/// Every Pixtral variant the graph would build differently, and this
/// build does not, stops by name: a block FFN other than the gated SiLU
/// the converter writes, a fused QKV, GQA, a position table (the graph
/// passes none), a bias on the merger (the loader reads none), a merge
/// with no merger, and the longest-edge preprocessor. The unedited copy
/// loads, so each refusal is its edit's.
#[test]
fn a_pixtral_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(PIXTRAL, "same", &[], &[], None);
    pixtral(&same);
    let _ = std::fs::remove_file(&same);

    let gelu = [
        ("clip.use_silu", None),
        ("clip.use_gelu", Some(GgufValue::Bool(true))),
    ];
    let msg = refusal(variant(PIXTRAL, "gelu", &gelu, &[], None));
    assert!(msg.contains("pixtral with clip.use_gelu"), "{msg}");
    let msg = refusal(variant(
        PIXTRAL,
        "nosilu",
        &[("clip.use_silu", None)],
        &[],
        None,
    ));
    assert!(msg.contains("pixtral without clip.use_silu"), "{msg}");
    let gqa = [(
        "clip.vision.attention.head_count_kv",
        Some(GgufValue::U32(1)),
    )];
    let msg = refusal(variant(PIXTRAL, "gqa", &gqa, &[], None));
    assert!(msg.contains("(GQA)"), "{msg}");
    let edge = [("clip.vision.preproc_image_size", Some(GgufValue::U32(64)))];
    let msg = refusal(variant(PIXTRAL, "edge", &edge, &[], None));
    assert!(msg.contains("the longest-edge preprocessor"), "{msg}");

    let msg = refusal(variant(
        PIXTRAL,
        "ungated",
        &[],
        &["v.blk.1.ffn_gate.weight"],
        None,
    ));
    assert!(
        msg.contains("pixtral without v.blk.1.ffn_gate.weight"),
        "{msg}"
    );
    let msg = refusal(variant(
        PIXTRAL,
        "nomerger",
        &[],
        &["mm.patch_merger.weight", "mm.input_norm.weight"],
        None,
    ));
    assert!(
        msg.contains("spatial_merge_size 2 and no mm.patch_merger.weight"),
        "{msg}"
    );

    for (tag, extra, want) in [
        (
            "fused",
            "v.blk.0.attn_qkv.weight",
            "pixtral with a fused QKV projection (v.blk.0.attn_qkv.weight)",
        ),
        (
            "pos",
            "v.position_embd.weight",
            "pixtral with tensor v.position_embd.weight",
        ),
        (
            "mergerbias",
            "mm.patch_merger.bias",
            "pixtral with tensor mm.patch_merger.bias",
        ),
        ("cls", "v.class_embd", "pixtral with v.class_embd"),
    ] {
        let msg = refusal(variant(PIXTRAL, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }
}

/// What libmtmd requires is required: the `[IMG_BREAK]` row
/// (`get_tensor(TN_TOK_IMG_BREAK)`) and, with a merger, its norm (the
/// graph multiplies by it unchecked); a merge of 0 sizes nothing. A
/// file without them is invalid, not refused.
#[test]
fn a_pixtral_mmproj_without_what_libmtmd_requires_is_invalid() {
    for missing in ["v.token_embd.img_break", "mm.input_norm.weight"] {
        let path = variant(PIXTRAL, "missing", &[], &[missing], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{missing}: {err}");
        assert!(err.to_string().contains(missing), "{err}");
    }
    let zero = [("clip.vision.spatial_merge_size", Some(GgufValue::U32(0)))];
    let path = variant(PIXTRAL, "merge0", &zero, &[], None);
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
}
