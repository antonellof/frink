//! Fixtures, images and edited copies for the mmproj suites
//! (`tests/mmproj_qwen2vl_graphs.rs`, `tests/mmproj_qwen3vl_graphs.rs`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use frink_gguf::{GgufFile, GgufValue, GgufWriter, TensorPlan};
use frink_models::mmproj::config::{MmprojError, VisionHparams, VisionTower};
use frink_models::mmproj::preprocess::{preprocess, NormalizedImage, RgbImage};

/// Max |frink - libmtmd| over every embedding value, values of order 10.
pub const TOL: f32 = 5e-3;

/// The bound for a tower whose activations are rounded to Q8_0, Q8_1 and
/// BF16 on the way: a last bit that falls the other side of a rounding
/// is a step of the coarse type, through six blocks. The goldens are a
/// baseline x86 build's answer (`tools/oracle/llama_build.sh`) and frink
/// follows the host's instruction set. libmtmd's own builds part by as
/// much: from that golden, its baseline build on a Mac is 3.13e-2 away and
/// its native one 3.51e-2, and frink equals the native one on every value
/// (Apple M5 Max, 2026-12-29).
#[allow(dead_code)]
pub const QUANTIZED_TOL: f32 = 4e-2;

pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A binary PPM (P6, maxval 255), the oracle's image format.
pub fn read_ppm(name: &str) -> RgbImage {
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

/// `image` as `tower`'s preprocessor leaves it, for a projector that
/// takes an image whole.
pub fn whole(hp: &VisionHparams, image: &str) -> NormalizedImage {
    let mut parts = parts(hp, image);
    assert_eq!(parts.len(), 1, "{image} was cut into tiles");
    parts.remove(0)
}

/// Every part of `image`, the overview first.
pub fn parts(hp: &VisionHparams, image: &str) -> Vec<NormalizedImage> {
    preprocess(&read_ppm(image), &hp.resize, hp.image_mean, hp.image_std)
        .unwrap()
        .into_vec()
}

pub fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "embedding count");
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, super::nan_max)
}

/// A tensor as [`rewrite`] hands it to an edit: name, ggml shape, type
/// and bytes.
pub type RawTensor = (String, Vec<u64>, frink_gguf::GgmlType, Vec<u8>);

/// `src` rewritten: `meta` edits the metadata (`None` removes a key),
/// `drop` removes tensors and `extra` adds a copy of the first tensor
/// under another name.
pub fn variant(
    src: &str,
    tag: &str,
    meta: &[(&str, Option<GgufValue>)],
    drop: &[&str],
    extra: Option<&str>,
) -> PathBuf {
    rewrite(src, tag, meta, |tensors| {
        tensors.retain(|t| !drop.contains(&t.0.as_str()));
        if let Some(name) = extra {
            let mut copy = tensors[0].clone();
            copy.0 = name.to_string();
            tensors.push(copy);
        }
    })
}

/// `src` with the F32 tensor `name` stored as BF16 instead (each value
/// truncated to its top sixteen bits: any bf16 will do for a refusal).
pub fn retyped_bf16(src: &str, tag: &str, name: &str) -> PathBuf {
    rewrite(src, tag, &[], |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).expect("tensor");
        assert_eq!(t.2, frink_gguf::GgmlType::F32, "{name} is not F32");
        t.2 = frink_gguf::GgmlType::BF16;
        t.3 =
            t.3.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| [c[2], c[3]])
                .collect();
    })
}

/// `src` with every Q8_0 tensor stored as the F32 values it holds
/// (`q * d`, `dequantize_row_q8_0`), every other tensor as it is.
pub fn q8_0_dequantized(src: &str, tag: &str) -> PathBuf {
    rewrite(src, tag, &[], |tensors| {
        for t in tensors
            .iter_mut()
            .filter(|t| t.2 == frink_gguf::GgmlType::Q8_0)
        {
            t.2 = frink_gguf::GgmlType::F32;
            t.3 = frink_quant::dequant_q8_0(&t.3)
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
        }
    })
}

/// `src` with its metadata edited by `meta` and its tensors by `edit`,
/// written to a scratch file.
pub fn rewrite(
    src: &str,
    tag: &str,
    meta: &[(&str, Option<GgufValue>)],
    edit: impl FnOnce(&mut Vec<RawTensor>),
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
    let mut tensors: Vec<RawTensor> = file
        .tensors
        .iter()
        .map(|t| {
            let bytes = file.tensor_bytes(&t.name).unwrap().to_vec();
            (t.name.clone(), t.shape.clone(), t.dtype, bytes)
        })
        .collect();
    edit(&mut tensors);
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

pub fn refusal(path: PathBuf) -> String {
    let err = VisionTower::open(&path).unwrap_err();
    let _ = std::fs::remove_file(&path);
    assert!(matches!(err, MmprojError::Refused(_)), "{err}");
    err.to_string()
}
