//! The Qwen2-VL vision tower (`qwen2vl_merger`) against libmtmd: issue
//! #407, multimodal step 1 (docs/plans/multimodal.md).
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
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_qwen2vl_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/qwen2vl_mmproj_tiny.gguf
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```
//!
//! # The tolerance
//!
//! [`TOL`] is measured, not assumed: see the plan's "Golden match"
//! section for the numbers and where the last bits come from.

mod common;

use std::path::{Path, PathBuf};

use frink_models::mmproj::config::{MmprojError, VisionTower};
use frink_models::mmproj::preprocess::{preprocess, RgbImage};

include!("common/mmproj_qwen2vl_goldens.rs");

/// Max |frink - libmtmd| over every embedding value, values of order 10.
const TOL: f32 = 5e-3;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A binary PPM (P6, maxval 255), the oracle's image format.
fn read_ppm(name: &str) -> RgbImage {
    let bytes = std::fs::read(fixture(&format!("mmproj_images/{name}"))).unwrap();
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8(bytes[start..i].to_vec()).unwrap());
    }
    assert_eq!((fields[0].as_str(), fields[3].as_str()), ("P6", "255"));
    let (w, h) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    RgbImage::new(w, h, bytes[i + 1..].to_vec()).unwrap()
}

fn qwen2vl(mmproj: &str) -> frink_models::mmproj::config::Qwen2VlVision {
    match VisionTower::open(fixture(mmproj)).unwrap() {
        VisionTower::Qwen2Vl(v) => v,
    }
}

fn encode(mmproj: &str, image: &str) -> (Vec<f32>, (usize, usize)) {
    let tower = qwen2vl(mmproj);
    let hp = &tower.hparams;
    let img = preprocess(&read_ppm(image), hp.resize, hp.image_mean, hp.image_std);
    let size = (img.width, img.height);
    (tower.encode(&img).unwrap(), size)
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "embedding count");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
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

/// The embedding width is the text model's `n_embd`: libmtmd refuses a
/// pair where they differ, and the decode step will feed these rows to
/// it as token embeddings.
#[test]
fn the_embedding_width_is_the_text_models() {
    let text = frink_gguf::GgufFile::open(fixture("qwen2vl_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("qwen2vl.embedding_length").unwrap() as usize;
    assert_eq!(qwen2vl("qwen2vl_mmproj_tiny.gguf").n_embd_out(), n_embd);
}

/// Qwen2.5-VL's merger is the next step of the plan, not this one: its
/// file is refused with its projector string and the plan named, before
/// any of its weights are read.
#[test]
fn a_qwen25vl_mmproj_is_refused_by_its_projector_name() {
    let err = VisionTower::open(fixture("qwen25vl_mmproj_refused_tiny.gguf")).unwrap_err();
    assert!(matches!(err, MmprojError::Refused(_)), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("'qwen2.5vl_merger'"), "{msg}");
    assert!(msg.contains("docs/plans/multimodal.md"), "{msg}");
}
