//! The Qwen2-VL and Qwen2.5-VL vision tower (`qwen2vl_merger`,
//! `qwen2.5vl_merger`) against libmtmd: issue #407, multimodal steps 1
//! and 2 (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`, through
//! the public path llama-server takes), so preprocessing is part of
//! what is checked, not only the encoder:
//!
//! | golden | mmproj | image | what it isolates |
//! |---|---|---|---|
//! | `QWEN2VL_SMALL_GOLDEN` | F32 | 31x19 | smart_resize's minimum branch (Pillow bicubic upsampling to 48x36), 8x6 patches, 12 tokens |
//! | `QWEN2VL_LARGE_GOLDEN` | F32 | 105x68 | the maximum branch (`clip.vision.image_max_pixels`, the widened downsampling filter to 84x60), 14x10 patches, 35 tokens, the tiled flash-attention kernel (140 query rows) |
//! | `QWEN2VL_F16_GOLDEN` | F16 | 31x19 | F16 weights: an F16 patch kernel through im2col (`ggml_vec_dot_f16_f32` on ARM, f32 `tinyBLAS` on x86) and F16 projections |
//! | `QWEN2VL_Q8_0_SMALL_GOLDEN`, `_LARGE_` | Q8_0 | both | the converter's `--outtype q8_0`: Q8_0 projections over activations quantized to Q8_0 (`tinyBLAS_Q0_ARM` on ARM, `tinyBLAS_Q0_AVX` on x86), an F16 `ffn_down` (a row of 48 is no whole Q8_0 block), F32 patch kernels |
//! | `QWEN2VL_BF16_SMALL_GOLDEN`, `_LARGE_` | BF16 | both | `--outtype bf16`: BF16 projections over activations rounded to bf16 (`ggml_vec_dot_bf16` on ARM, BF16 `tinyBLAS` on x86), F32 patch kernels |
//! | `QWEN25VL_WIDE_GOLDEN` | 2.5, F32 | 170x60 | Qwen2.5-VL at 168x56: 12x4 patches (48 rows, the one-chunk kernel under a window mask), merged 6x2, two windows (4x2, and 2x2 clipped by the edge); RMS norms, the SwiGLU FFN, layers 0 and 2 windowed and 1 full |
//! | `QWEN25VL_GRID_GOLDEN` | 2.5, F32 | 165x143 | 168x140: 12x10 patches (120 rows, the tiled kernel), merged 6x5, four windows clipped on both edges, so the gather and its inverse are far from the identity |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen2vl_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/qwen25vl_mmproj_tiny.gguf --qwen25vl
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```
//!
//! # The tolerance
//!
//! [`TOL`] is measured, not assumed: see the plan's "Golden match"
//! section for the numbers and where the last bits come from.

mod common;

use common::mmproj::{fixture, read_ppm, refusal, retyped_bf16, variant, worst, TOL};
use frink_gguf::GgufValue;
use frink_models::mmproj::config::{MmprojError, VisionTower, WindowAttention};
use frink_models::mmproj::ops::NormKind;
use frink_models::mmproj::preprocess::preprocess;
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_qwen2vl_goldens.rs");

fn qwen2vl(mmproj: &str) -> frink_models::mmproj::config::Qwen2VlVision {
    match VisionTower::open(fixture(mmproj)).unwrap() {
        VisionTower::Qwen2Vl(v) => v,
        other => panic!("{mmproj} is not a Qwen2-VL tower: {other:?}"),
    }
}

fn encode(mmproj: &str, image: &str) -> (Vec<f32>, (usize, usize)) {
    let tower = qwen2vl(mmproj);
    let hp = &tower.hparams;
    let img = preprocess(&read_ppm(image), hp.resize, hp.image_mean, hp.image_std);
    let size = (img.width, img.height);
    (tower.encode(&img).unwrap(), size)
}

/// The image below the minimum pixel count: upsampled to 48x36, twelve
/// 2x2-merged tokens of 24.
#[test]
fn the_small_image_matches_libmtmd() {
    let (got, size) = encode("qwen2vl_mmproj_tiny.gguf", "small.ppm");
    assert_eq!(size, (48, 36));
    let d = worst(&got, &QWEN2VL_SMALL_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// The image above `clip.vision.image_max_pixels`: downsampled to
/// 84x60, 35 tokens, 140 patches (ggml's tiled attention kernel).
#[test]
fn the_large_image_matches_libmtmd() {
    let (got, size) = encode("qwen2vl_mmproj_tiny.gguf", "large.ppm");
    assert_eq!(size, (84, 60));
    let d = worst(&got, &QWEN2VL_LARGE_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// F16 weights, as the converter writes them under `--outtype f16`.
#[test]
fn the_f16_mmproj_matches_libmtmd() {
    let (got, _) = encode("qwen2vl_mmproj_f16_tiny.gguf", "small.ppm");
    let d = worst(&got, &QWEN2VL_F16_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// Q8_0 and BF16 weights, as the converter writes them under
/// `--outtype q8_0` and `--outtype bf16`: the same weights as the F32
/// file, so each golden is a fixture whose only change is the type,
/// and an encoder that multiplied the widened weights in f32 would miss
/// them by about 0.2 (libmtmd's F32 answer is that far from both).
#[test]
fn the_q8_0_and_bf16_mmprojs_match_libmtmd() {
    for (mmproj, image, golden) in [
        (
            "qwen2vl_mmproj_q8_0_tiny.gguf",
            "small.ppm",
            &QWEN2VL_Q8_0_SMALL_GOLDEN[..],
        ),
        (
            "qwen2vl_mmproj_q8_0_tiny.gguf",
            "large.ppm",
            &QWEN2VL_Q8_0_LARGE_GOLDEN[..],
        ),
        (
            "qwen2vl_mmproj_bf16_tiny.gguf",
            "small.ppm",
            &QWEN2VL_BF16_SMALL_GOLDEN[..],
        ),
        (
            "qwen2vl_mmproj_bf16_tiny.gguf",
            "large.ppm",
            &QWEN2VL_BF16_LARGE_GOLDEN[..],
        ),
    ] {
        let (got, _) = encode(mmproj, image);
        let d = worst(&got, golden);
        eprintln!("{mmproj} {image}: max |delta| {d:e}");
        assert!(d <= TOL, "{mmproj} {image}: max |delta| {d:e} over {TOL:e}");
    }
}

/// The weights load in the types the files hold: Q8_0 where a row is
/// whole blocks and F16 where it is not, BF16 throughout, and the patch
/// kernels F32 in both (the converter's `tensor_force_quant`). A BF16
/// patch kernel is a graph not built (`ggml_conv_2d` takes an F32
/// im2col for it) and is refused by name.
#[test]
fn q8_0_and_bf16_weights_load_as_stored_and_patch_kernels_stay_float() {
    use frink_models::mmproj::ops::Matrix;
    let kind = Matrix::type_name;
    let q8 = qwen2vl("qwen2vl_mmproj_q8_0_tiny.gguf");
    let l = &q8.layers[0];
    assert_eq!(
        (
            kind(&q8.patch[0]),
            kind(&l.o.w),
            kind(&l.up.w),
            kind(&l.down.w)
        ),
        ("F32", "Q8_0", "Q8_0", "F16")
    );
    assert_eq!(kind(&q8.merger.fc2.w), "Q8_0");
    let bf = qwen2vl("qwen2vl_mmproj_bf16_tiny.gguf");
    let l = &bf.layers[1];
    assert_eq!(
        (
            kind(&bf.patch[1]),
            kind(&l.o.w),
            kind(&l.down.w),
            kind(&bf.merger.fc1.w)
        ),
        ("F32", "BF16", "BF16", "BF16")
    );

    // The BF16 file with its first patch kernel stored as BF16.
    let patch = "v.patch_embd.weight";
    let msg = refusal(retyped_bf16(
        "qwen2vl_mmproj_bf16_tiny.gguf",
        "bf16patch",
        patch,
    ));
    assert!(
        msg.contains(&format!("patch kernel {patch} stored as BF16")),
        "{msg}"
    );
}

/// The embedding width is the text model's `n_embd`: libmtmd refuses a
/// pair where they differ, and the decode step will feed these rows to
/// it as token embeddings.
#[test]
fn the_embedding_width_is_the_text_models() {
    let text = frink_gguf::GgufFile::open(fixture("qwen2vl_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("qwen2vl.embedding_length").unwrap() as usize;
    assert_eq!(qwen2vl("qwen2vl_mmproj_tiny.gguf").n_embd_out(), n_embd);
}

/// Qwen2.5-Omni's projector (`qwen2.5o`, whose file also carries an
/// audio tower) is not served: its file is refused with its projector
/// string and the plan named, before any of its weights are read.
#[test]
fn a_qwen25o_mmproj_is_refused_by_its_projector_name() {
    let err = VisionTower::open(fixture("qwen25o_mmproj_refused_tiny.gguf")).unwrap_err();
    assert!(matches!(err, MmprojError::Refused(_)), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("'qwen2.5o'"), "{msg}");
    assert!(msg.contains("docs/plans/multimodal.md"), "{msg}");
}

const QWEN25VL: &str = "qwen25vl_mmproj_tiny.gguf";

/// Qwen2.5-VL at 168x56: two windows over 48 rows (the one-chunk
/// kernel), 12 tokens.
#[test]
fn the_qwen25vl_wide_image_matches_libmtmd() {
    let (got, size) = encode(QWEN25VL, "wide.ppm");
    assert_eq!(size, (168, 56));
    let d = worst(&got, &QWEN25VL_WIDE_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// Qwen2.5-VL at 168x140: four clipped windows over 120 rows (the tiled
/// kernel), 30 tokens.
#[test]
fn the_qwen25vl_grid_image_matches_libmtmd() {
    let (got, size) = encode(QWEN25VL, "grid.ppm");
    assert_eq!(size, (168, 140));
    let d = worst(&got, &QWEN25VL_GRID_GOLDEN);
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// What the loader read off the 2.5 file: the projector, RMS norms, the
/// window of 112 / 14 / 2 = 4 merged tokens (the file has no window
/// key; upstream's Qwen2.5-VL loader never reads one), and layer 1 the
/// only full-attention layer of three.
#[test]
fn the_qwen25vl_mmproj_loads_its_variant_as_parameters() {
    let hp = qwen2vl(QWEN25VL).hparams;
    assert_eq!(hp.projector, Projector::Qwen25Vl);
    assert_eq!(hp.norm, NormKind::Rms);
    let w = hp.window.expect("n_wa_pattern 2 is window attention");
    assert_eq!(
        w,
        WindowAttention {
            n_wa_pattern: 2,
            grid_window: 4
        }
    );
    let full: Vec<bool> = (0..3).map(|il| w.is_full(il)).collect();
    assert_eq!(full, [false, true, false]);
    let hp2 = qwen2vl("qwen2vl_mmproj_tiny.gguf").hparams;
    assert_eq!(
        (hp2.projector, hp2.norm, hp2.window),
        (Projector::Qwen2Vl, NormKind::Layer, None)
    );
}

/// Every Qwen2.5-VL variant the graph would build differently, and this
/// build does not, stops by name: an FFN other than the gated SiLU the
/// converter writes, a block without its gate, and a tensor the graph
/// does not read. The copy with nothing changed loads, so each refusal
/// is the edit's.
#[test]
fn a_qwen25vl_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(QWEN25VL, "same", &[], &[], None);
    VisionTower::open(&same).expect("the unedited copy loads");
    let _ = std::fs::remove_file(&same);

    let msg = refusal(variant(
        QWEN25VL,
        "nosilu",
        &[("clip.use_silu", None)],
        &[],
        None,
    ));
    assert!(
        msg.contains("qwen2.5vl_merger without clip.use_silu"),
        "{msg}"
    );

    let gelu = [
        ("clip.use_silu", None),
        ("clip.use_gelu", Some(GgufValue::Bool(true))),
    ];
    let msg = refusal(variant(QWEN25VL, "gelu", &gelu, &[], None));
    assert!(msg.contains("qwen2.5vl_merger with clip.use_gelu"), "{msg}");

    let gate = "v.blk.1.ffn_gate.weight";
    let msg = refusal(variant(
        QWEN25VL,
        "nogate",
        &[],
        &[gate, "v.blk.1.ffn_gate.bias"],
        None,
    ));
    assert!(msg.contains(&format!("without {gate}")), "{msg}");

    let norm = "v.blk.0.attn_q_norm.weight";
    let msg = refusal(variant(QWEN25VL, "extra", &[], &[], Some(norm)));
    assert!(
        msg.contains(&format!("qwen2.5vl_merger with tensor {norm}")),
        "{msg}"
    );

    // Qwen2-VL keeps its own refusals: its graph has no window index.
    let wa = [("clip.vision.n_wa_pattern", Some(GgufValue::U32(2)))];
    let msg = refusal(variant("qwen2vl_mmproj_tiny.gguf", "q2wa", &wa, &[], None));
    assert!(
        msg.contains("qwen2vl_merger with window attention"),
        "{msg}"
    );
}

/// `n_wa_pattern` is required for 2.5 (`get_u32(..., required)`), and
/// 0 means no window at all: every layer full, nothing gathered.
#[test]
fn a_qwen25vl_window_pattern_is_required_and_zero_means_full_attention() {
    let path = variant(
        QWEN25VL,
        "nowa",
        &[("clip.vision.n_wa_pattern", None)],
        &[],
        None,
    );
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(err, MmprojError::Invalid(_)), "{err}");
    assert!(
        err.to_string().contains("clip.vision.n_wa_pattern"),
        "{err}"
    );

    let wa = [("clip.vision.n_wa_pattern", Some(GgufValue::U32(0)))];
    let path = variant(QWEN25VL, "wa0", &wa, &[], None);
    let VisionTower::Qwen2Vl(tower) = VisionTower::open(&path).unwrap() else {
        panic!("a Qwen2.5-VL file loads the Qwen2-VL tower");
    };
    let _ = std::fs::remove_file(&path);
    assert_eq!(tower.hparams.window, None);
}
