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

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use frink_gguf::{GgufFile, GgufValue, GgufWriter, TensorPlan};
use frink_models::mmproj::config::{MmprojError, VisionTower, WindowAttention};
use frink_models::mmproj::ops::NormKind;
use frink_models::mmproj::preprocess::{preprocess, RgbImage};
use frink_models::mmproj::projector::Projector;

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

/// Qwen3-VL's merger is step 3 of the plan: its file is refused with
/// its projector string and the plan named, before any of its weights
/// are read.
#[test]
fn a_qwen3vl_mmproj_is_refused_by_its_projector_name() {
    let err = VisionTower::open(fixture("qwen3vl_mmproj_refused_tiny.gguf")).unwrap_err();
    assert!(matches!(err, MmprojError::Refused(_)), "{err}");
    let msg = err.to_string();
    assert!(msg.contains("'qwen3vl_merger'"), "{msg}");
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

/// `src` rewritten: `meta` edits the metadata (`None` removes a key),
/// `drop` removes tensors and `extra` adds a copy of the first tensor
/// under another name.
fn variant(
    src: &str,
    tag: &str,
    meta: &[(&str, Option<GgufValue>)],
    drop: &[&str],
    extra: Option<&str>,
) -> PathBuf {
    let file = GgufFile::open(fixture(src)).unwrap();
    let mut md: BTreeMap<String, GgufValue> = file
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (k, v) in meta {
        match v {
            Some(v) => md.insert(k.to_string(), v.clone()),
            None => md.remove(*k),
        };
    }
    let mut tensors: Vec<(String, Vec<u64>, frink_gguf::GgmlType, Vec<u8>)> = file
        .tensors
        .iter()
        .filter(|t| !drop.contains(&t.name.as_str()))
        .map(|t| {
            let bytes = file.tensor_bytes(&t.name).unwrap().to_vec();
            (t.name.clone(), t.shape.clone(), t.dtype, bytes)
        })
        .collect();
    if let Some(name) = extra {
        let mut copy = tensors[0].clone();
        copy.0 = name.to_string();
        tensors.push(copy);
    }
    let plan = tensors
        .iter()
        .map(|(name, shape, dtype, bytes)| TensorPlan {
            name: name.clone(),
            shape: shape.clone(),
            dtype: *dtype,
            byte_len: bytes.len(),
        })
        .collect();
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("mmproj_{tag}-{}.gguf", std::process::id()));
    let out = std::fs::File::create(&path).unwrap();
    let mut w = GgufWriter::create(out, &md, plan).unwrap();
    for (name, _, _, bytes) in &tensors {
        w.write_tensor(name, bytes).unwrap();
    }
    w.finish().unwrap();
    path
}

fn refusal(path: PathBuf) -> String {
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(err, MmprojError::Refused(_)), "{err}");
    err.to_string()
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
    let VisionTower::Qwen2Vl(tower) = VisionTower::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(tower.hparams.window, None);
}
