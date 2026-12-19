//! The Qwen-VL vision encoders on Metal against libmtmd and against the
//! CPU encoder: issue #407, multimodal step 6b
//! (docs/plans/multimodal.md).
//!
//! The graph is the CPU encoder's ([`frink_models::mmproj::backend`]);
//! only its ops run on the device (`frink_metal::vision`). Every golden
//! of steps 1 to 3 is encoded on Metal and held to libmtmd's embeddings
//! and to the CPU encoder's, which matches libmtmd bit for bit on this
//! host. The tolerance ([`METAL_TOL`]) is read off what the device's
//! arithmetic measures, not assumed; see its comment.

#![cfg(feature = "metal")]

mod common;

use common::mmproj::{fixture, read_ppm, worst, TOL};
use frink_models::mmproj::backend::{Host, Tap, VisionOps};
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::metal::MetalOps;
use frink_models::mmproj::preprocess::preprocess;

include!("common/mmproj_qwen2vl_goldens.rs");
include!("common/mmproj_qwen3vl_goldens.rs");

/// The worst |Metal - libmtmd| any embedding value may show (values
/// up to about 27).
///
/// Where the distance comes from: ggml-metal's arithmetic, which is
/// what libmtmd itself runs on a Mac with the projector offloaded
/// (the default). The GEMM (`kernel_mul_mm_f32_f32`, here
/// `f32_mul_mm_sg_f16`) stages BOTH operands as half with an f32
/// accumulator, where the CPU multiplies F32 weights in f32;
/// `ggml_gelu` is the tanh form in f32 where the CPU looks its input up
/// in an f16 table; the norms' and the softmax's sums run in the
/// kernels' order. Half's relative step is 2^-11, and the encoder has
/// five products between the image and a row.
///
/// Measured on an Apple M5 Max (2026-12-19), the CPU encoder matching
/// libmtmd within [`TOL`] on every golden:
///
/// | golden | max | mean |
/// |---|---|---|
/// | qwen2vl_small | 2.58e-2 | 5.31e-3 |
/// | qwen2vl_large | 4.00e-2 | 6.13e-3 |
/// | qwen2vl_f16 | 1.78e-2 | 4.18e-3 |
/// | qwen25vl_wide | 5.04e-2 | 7.88e-3 |
/// | qwen25vl_grid | 8.49e-2 | 9.60e-3 |
/// | qwen3vl_small | 1.88e-2 | 1.78e-3 |
/// | qwen3vl_large | 1.84e-2 | 1.80e-3 |
///
/// The smallest change to an op that was tried, GELU without its cubic
/// term, moves the max to 0.10 to 0.54 and the mean to 0.020 to 0.043
/// on every golden; ignoring the attention windows, swapping the
/// M-RoPE's row and column, dropping its per-section exponent and
/// dropping LayerNorm's bias each move the max past 5. The bounds sit
/// between: 1.4 times the worst max, and the mean ([`METAL_MEAN_TOL`])
/// 1.6 times the worst mean, under every sabotage's.
const METAL_TOL: f32 = 0.12;

/// The mean |Metal - libmtmd| over an image's values: rounding noise
/// averages down, a changed op shifts every value. See [`METAL_TOL`].
const METAL_MEAN_TOL: f32 = 0.015;

fn mean_abs(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "row count");
    let sum: f64 = got
        .iter()
        .zip(want)
        .map(|(g, w)| f64::from((g - w).abs()))
        .sum();
    (sum / got.len() as f64) as f32
}

/// The seven step 1 to 3 goldens: name, mmproj, image, libmtmd's rows.
fn goldens() -> [(&'static str, &'static str, &'static str, &'static [f32]); 7] {
    [
        (
            "qwen2vl_small",
            "qwen2vl_mmproj_tiny.gguf",
            "small.ppm",
            &QWEN2VL_SMALL_GOLDEN,
        ),
        (
            "qwen2vl_large",
            "qwen2vl_mmproj_tiny.gguf",
            "large.ppm",
            &QWEN2VL_LARGE_GOLDEN,
        ),
        (
            "qwen2vl_f16",
            "qwen2vl_mmproj_f16_tiny.gguf",
            "small.ppm",
            &QWEN2VL_F16_GOLDEN,
        ),
        (
            "qwen25vl_wide",
            "qwen25vl_mmproj_tiny.gguf",
            "wide.ppm",
            &QWEN25VL_WIDE_GOLDEN,
        ),
        (
            "qwen25vl_grid",
            "qwen25vl_mmproj_tiny.gguf",
            "grid.ppm",
            &QWEN25VL_GRID_GOLDEN,
        ),
        (
            "qwen3vl_small",
            "qwen3vl_mmproj_tiny.gguf",
            "small.ppm",
            &QWEN3VL_SMALL_GOLDEN,
        ),
        (
            "qwen3vl_large",
            "qwen3vl_mmproj_tiny.gguf",
            "large.ppm",
            &QWEN3VL_LARGE_GOLDEN,
        ),
    ]
}

/// `mmproj`'s tower on `b`, for `image`.
fn encode<B: VisionOps>(b: &mut B, mmproj: &str, image: &str) -> Vec<f32> {
    let tower = VisionTower::open(fixture(mmproj)).unwrap();
    let hp = tower.hparams();
    let img = preprocess(&read_ppm(image), hp.resize, hp.image_mean, hp.image_std);
    match &tower {
        VisionTower::Qwen2Vl(v) => v.encode_with(b, &img, &mut Tap::none()),
        VisionTower::Qwen3Vl(v) => v.encode_with(b, &img, &mut Tap::none()),
    }
    .unwrap()
}

fn metal() -> Option<MetalOps> {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return None;
    }
    Some(MetalOps::new().unwrap())
}

/// Every golden through the Metal encoder: within [`METAL_TOL`] of
/// libmtmd, and of the CPU encoder, which is itself within [`TOL`] of
/// libmtmd (bit for bit on Apple silicon).
#[test]
#[ignore = "needs Apple Metal GPU"]
fn every_golden_on_metal_is_libmtmds_within_rounding() {
    let Some(mut ops) = metal() else {
        return;
    };
    let mut spread = Vec::new();
    for (name, mmproj, image, golden) in goldens() {
        let gpu = encode(&mut ops, mmproj, image);
        let cpu = encode(&mut Host, mmproj, image);
        let (vs_golden, vs_cpu) = (worst(&gpu, golden), worst(&gpu, &cpu));
        let mean = mean_abs(&gpu, golden);
        eprintln!(
            "{name}: |metal - libmtmd| max {vs_golden:.3e} mean {mean:.3e}, |metal - cpu| max {vs_cpu:.3e}"
        );
        assert!(
            worst(&cpu, golden) <= TOL,
            "{name}: the CPU encoder left libmtmd"
        );
        assert!(
            vs_golden <= METAL_TOL,
            "{name}: max |metal - libmtmd| {vs_golden:e} over {METAL_TOL:e}"
        );
        assert!(
            vs_cpu <= METAL_TOL,
            "{name}: max |metal - cpu| {vs_cpu:e} over {METAL_TOL:e}"
        );
        assert!(
            mean <= METAL_MEAN_TOL,
            "{name}: mean |metal - libmtmd| {mean:e} over {METAL_MEAN_TOL:e}"
        );
        spread.push(vs_golden);
    }
    spread.sort_by(f32::total_cmp);
    eprintln!(
        "metal-mmproj: worst {:.3e}, p50 {:.3e} over {} goldens",
        spread[spread.len() - 1],
        spread[spread.len() / 2],
        spread.len()
    );
}

/// `encode_image_on(Metal)`, the call `frink run` and the server make,
/// is the Metal encoder's answer, bit for bit, and not the CPU's: the
/// decode goldens (`mtmd_decode_graphs`) cannot tell a placement that
/// fell back to the host, which is closer to libmtmd, from the device.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn encoding_on_metal_runs_the_metal_encoder() {
    use frink_models::mmproj::decode::EncoderDevice;
    let Some(mut ops) = metal() else {
        return;
    };
    for (name, mmproj, image, _) in goldens() {
        let tower = VisionTower::open(fixture(mmproj)).unwrap();
        let on = |d| tower.encode_image_on(&read_ppm(image), d).unwrap().data;
        let (gpu, cpu) = (on(EncoderDevice::Metal), on(EncoderDevice::Cpu));
        assert_eq!(
            gpu,
            encode(&mut ops, mmproj, image),
            "{name}: not the Metal encoder"
        );
        assert_ne!(gpu, cpu, "{name}: the Metal placement ran on the host");
        assert_eq!(
            cpu,
            encode(&mut Host, mmproj, image),
            "{name}: not the CPU encoder"
        );
    }
}
