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

use common::mmproj::{fixture, parts, q8_0_dequantized, read_ppm, worst, QUANTIZED_TOL, TOL};
use frink_models::mmproj::backend::{Host, Tap, VisionOps};
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{EncoderDevice, TileMarkers};
use frink_models::mmproj::metal::MetalOps;

include!("common/mmproj_qwen2vl_goldens.rs");
include!("common/mmproj_qwen3vl_goldens.rs");
include!("common/mmproj_qwen4exp_goldens.rs");
include!("common/mmproj_gemma3_goldens.rs");
include!("common/mmproj_pixtral_goldens.rs");
include!("common/mmproj_llava_goldens.rs");
include!("common/mmproj_muse_glimmer_goldens.rs");
include!("common/mmproj_llava16_goldens.rs");
include!("common/mmproj_idefics3_goldens.rs");
include!("common/mmproj_internvl_goldens.rs");
#[rustfmt::skip]
include!("common/mmproj_minicpmv_goldens.rs");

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
/// Measured on an Apple M5 Max without its tensor units (2027-01-01), the CPU encoder matching
/// libmtmd within [`TOL`] on every golden:
///
/// | golden | max | mean |
/// |---|---|---|
/// | qwen2vl_small | 2.19e-2 | 4.70e-3 |
/// | qwen2vl_large | 3.99e-2 | 6.11e-3 |
/// | qwen2vl_f16 | 1.54e-2 | 3.76e-3 |
/// | qwen25vl_wide | 5.03e-2 | 7.79e-3 |
/// | qwen25vl_grid | 8.41e-2 | 9.28e-3 |
/// | qwen3vl_small | 1.95e-2 | 1.73e-3 |
/// | qwen3vl_large | 1.88e-2 | 1.81e-3 |
///
/// The smallest change to an op that was tried, GELU without its cubic
/// term, moves the max to 0.10 to 0.54 and the mean to 0.020 to 0.043
/// on every golden; ignoring the attention windows, swapping the
/// M-RoPE's row and column, dropping its per-section exponent and
/// dropping LayerNorm's bias each move the max past 5. The bounds sit
/// between: 1.4 times the worst max, and the mean ([`METAL_MEAN_TOL`])
/// 1.6 times the worst mean, under every sabotage's.
///
/// That was without the patch kernel's cut on tensor units (#1160). With it
/// `qwen25vl_wide` was the worst there, at 0.104: farther from libmtmd's CPU
/// and nearer its Metal (0.13 before, 0.06 after), which is itself 0.13 from
/// that CPU (#1178). Without tensor units the table holds. Activations handed
/// over in f32, which the tensor units cut to 11 bits, took 45 of the 54 images
/// nearer libmtmd's Metal and 7 farther. The kernel by rows and width, and not
/// the GEMM for every product, took 37 nearer and 3 farther, by 3% at most
/// (#1200). Against a libmtmd whose flash attention covers these heads too, as
/// Frink's does, it is 40 and none. No limit here sees that change:
/// `frink-metal`'s `a_product_the_gemm_does_not_take_rounds_nothing` holds it.
///
/// With tensor units none of this judges: every tower here has heads ggml-metal
/// has no flash kernel for, and with such a kernel added libmtmd's own Metal is
/// 0.141 (max) and 0.0138 (mean) from these goldens, past GELU without its
/// cubic term (0.027 and 0.0070). The distances are printed, and two towers with
/// a head that has the kernel judge ([`held_to_libmtmds_metal`]).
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

/// The seven step 1 to 3 goldens, the two BF16 ones, step 7's four
/// Gemma 3 ones, its six Pixtral ones, its six Muse Glimmer ones,
/// its six LLaVA ones, its six
/// Idefics3 ones, its six InternVL ones and its four LLaVA 1.6 ones
/// (every tile and the overview): name, mmproj, image,
/// libmtmd's rows. The Q8_0 tower is
/// held another way ([`a_q8_0_tower_on_metal_is_its_dequantized_f32_tower`]).
fn goldens() -> [(&'static str, &'static str, &'static str, &'static [f32]); 54] {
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
            "qwen2vl_bf16_small",
            "qwen2vl_mmproj_bf16_tiny.gguf",
            "small.ppm",
            &QWEN2VL_BF16_SMALL_GOLDEN,
        ),
        (
            "qwen2vl_bf16_large",
            "qwen2vl_mmproj_bf16_tiny.gguf",
            "large.ppm",
            &QWEN2VL_BF16_LARGE_GOLDEN,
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
        (
            "qwen4exp_small",
            "qwen4exp_mmproj_tiny.gguf",
            "small.ppm",
            &QWEN4EXP_SMALL_GOLDEN,
        ),
        (
            "qwen4exp_large",
            "qwen4exp_mmproj_tiny.gguf",
            "large.ppm",
            &QWEN4EXP_LARGE_GOLDEN,
        ),
        (
            "qwen4exp_tall",
            "qwen4exp_mmproj_tiny.gguf",
            "tall.ppm",
            &QWEN4EXP_TALL_GOLDEN,
        ),
        (
            "gemma3_small",
            "gemma3_mmproj_tiny.gguf",
            "small.ppm",
            &GEMMA3_SMALL_GOLDEN,
        ),
        (
            "gemma3_large",
            "gemma3_mmproj_tiny.gguf",
            "large.ppm",
            &GEMMA3_LARGE_GOLDEN,
        ),
        (
            "gemma3_tall",
            "gemma3_mmproj_tiny.gguf",
            "tall.ppm",
            &GEMMA3_TALL_GOLDEN,
        ),
        (
            "gemma3_f16",
            "gemma3_mmproj_f16_tiny.gguf",
            "large.ppm",
            &GEMMA3_F16_GOLDEN,
        ),
        (
            "pixtral_small",
            "pixtral_mmproj_tiny.gguf",
            "small.ppm",
            &PIXTRAL_SMALL_GOLDEN,
        ),
        (
            "pixtral_large",
            "pixtral_mmproj_tiny.gguf",
            "large.ppm",
            &PIXTRAL_LARGE_GOLDEN,
        ),
        (
            "pixtral_tall",
            "pixtral_mmproj_tiny.gguf",
            "tall.ppm",
            &PIXTRAL_TALL_GOLDEN,
        ),
        (
            "pixtral_f16",
            "pixtral_mmproj_f16_tiny.gguf",
            "large.ppm",
            &PIXTRAL_F16_GOLDEN,
        ),
        (
            "pixtral12b_small",
            "pixtral12b_mmproj_tiny.gguf",
            "small.ppm",
            &PIXTRAL12B_SMALL_GOLDEN,
        ),
        (
            "pixtral12b_tall",
            "pixtral12b_mmproj_tiny.gguf",
            "tall.ppm",
            &PIXTRAL12B_TALL_GOLDEN,
        ),
        (
            "muse15_small",
            "muse_glimmer15_mmproj_tiny.gguf",
            "small.ppm",
            &MUSE15_SMALL_GOLDEN,
        ),
        (
            "muse15_large",
            "muse_glimmer15_mmproj_tiny.gguf",
            "large.ppm",
            &MUSE15_LARGE_GOLDEN,
        ),
        (
            "muse15_tall",
            "muse_glimmer15_mmproj_tiny.gguf",
            "tall.ppm",
            &MUSE15_TALL_GOLDEN,
        ),
        (
            "muse15_q4_1",
            "muse_glimmer15_mmproj_q4_1_tiny.gguf",
            "large.ppm",
            &MUSE15_Q4_1_GOLDEN,
        ),
        (
            "muse10_small",
            "muse_glimmer_mmproj_tiny.gguf",
            "small.ppm",
            &MUSE10_SMALL_GOLDEN,
        ),
        (
            "muse10_tall",
            "muse_glimmer_mmproj_tiny.gguf",
            "tall.ppm",
            &MUSE10_TALL_GOLDEN,
        ),
        (
            "llava_small",
            "llava_mmproj_tiny.gguf",
            "small.ppm",
            &LLAVA_SMALL_GOLDEN,
        ),
        (
            "llava_large",
            "llava_mmproj_tiny.gguf",
            "large.ppm",
            &LLAVA_LARGE_GOLDEN,
        ),
        (
            "llava_tall",
            "llava_mmproj_tiny.gguf",
            "tall.ppm",
            &LLAVA_TALL_GOLDEN,
        ),
        (
            "llava_f16",
            "llava_mmproj_f16_tiny.gguf",
            "large.ppm",
            &LLAVA_F16_GOLDEN,
        ),
        (
            "llava_norm_small",
            "llava_norm_mmproj_tiny.gguf",
            "small.ppm",
            &LLAVA_NORM_SMALL_GOLDEN,
        ),
        (
            "llava_norm_tall",
            "llava_norm_mmproj_tiny.gguf",
            "tall.ppm",
            &LLAVA_NORM_TALL_GOLDEN,
        ),
        (
            "llava16_large",
            "llava16_mmproj_tiny.gguf",
            "large.ppm",
            &LLAVA16_LARGE_GOLDEN,
        ),
        (
            "llava16_strip",
            "llava16_mmproj_tiny.gguf",
            "strip.ppm",
            &LLAVA16_STRIP_GOLDEN,
        ),
        (
            "llava16_square",
            "llava16_mmproj_tiny.gguf",
            "square.ppm",
            &LLAVA16_SQUARE_GOLDEN,
        ),
        (
            "llava16_small",
            "llava16_mmproj_tiny.gguf",
            "small.ppm",
            &LLAVA16_SMALL_GOLDEN,
        ),
        (
            "idefics3_large",
            "idefics3_mmproj_tiny.gguf",
            "large.ppm",
            &IDEFICS3_LARGE_GOLDEN,
        ),
        (
            "idefics3_tall",
            "idefics3_mmproj_tiny.gguf",
            "tall.ppm",
            &IDEFICS3_TALL_GOLDEN,
        ),
        (
            "idefics3_strip",
            "idefics3_mmproj_tiny.gguf",
            "strip.ppm",
            &IDEFICS3_STRIP_GOLDEN,
        ),
        (
            "idefics3_f16",
            "idefics3_mmproj_f16_tiny.gguf",
            "small.ppm",
            &IDEFICS3_F16_GOLDEN,
        ),
        (
            "idefics3_noedge_small",
            "idefics3_noedge_mmproj_tiny.gguf",
            "small.ppm",
            &IDEFICS3_NOEDGE_SMALL_GOLDEN,
        ),
        (
            "idefics3_noedge_large",
            "idefics3_noedge_mmproj_tiny.gguf",
            "large.ppm",
            &IDEFICS3_NOEDGE_LARGE_GOLDEN,
        ),
        (
            "internvl_large",
            "internvl_mmproj_tiny.gguf",
            "large.ppm",
            &INTERNVL_LARGE_GOLDEN,
        ),
        (
            "internvl_tall",
            "internvl_mmproj_tiny.gguf",
            "tall.ppm",
            &INTERNVL_TALL_GOLDEN,
        ),
        (
            "internvl_strip",
            "internvl_mmproj_tiny.gguf",
            "strip.ppm",
            &INTERNVL_STRIP_GOLDEN,
        ),
        (
            "internvl_small",
            "internvl_mmproj_tiny.gguf",
            "small.ppm",
            &INTERNVL_SMALL_GOLDEN,
        ),
        (
            "internvl_f16",
            "internvl_mmproj_f16_tiny.gguf",
            "large.ppm",
            &INTERNVL_F16_GOLDEN,
        ),
        (
            "internvl_qknorm",
            "internvl_qknorm_mmproj_tiny.gguf",
            "strip.ppm",
            &INTERNVL_QKNORM_GOLDEN,
        ),
        (
            "minicpmv_grid",
            "minicpmv26_mmproj_tiny.gguf",
            "grid.ppm",
            &MINICPMV_GRID_GOLDEN,
        ),
        (
            "minicpmv_square",
            "minicpmv26_mmproj_tiny.gguf",
            "square.ppm",
            &MINICPMV_SQUARE_GOLDEN,
        ),
        (
            "minicpmv_thread",
            "minicpmv26_mmproj_tiny.gguf",
            "thread.ppm",
            &MINICPMV_THREAD_GOLDEN,
        ),
        (
            "minicpmv_small",
            "minicpmv26_mmproj_tiny.gguf",
            "small.ppm",
            &MINICPMV_SMALL_GOLDEN,
        ),
    ]
}

/// `mmproj`'s tower on `b`, for `image`.
fn encode<B: VisionOps>(b: &mut B, mmproj: &str, image: &str) -> Vec<f32> {
    encode_file(b, &fixture(mmproj), image)
}

/// An image's parts, the overview first, as the goldens hold them: where
/// the projector's markers put the overview.
fn in_prompt_order<T>(tower: &VisionTower, mut parts: Vec<T>) -> Vec<T> {
    let overview_first = |t: TileMarkers| t.overview_first;
    if !tower.image_markers().tiles.is_some_and(overview_first) {
        parts.rotate_left(1);
    }
    parts
}

fn encode_file<B: VisionOps>(b: &mut B, mmproj: &std::path::Path, image: &str) -> Vec<f32> {
    let tower = VisionTower::open(mmproj).unwrap();
    in_prompt_order(&tower, parts(tower.hparams(), image))
        .iter()
        .flat_map(|img| tower.encode_with(b, img, &mut Tap::none()).unwrap())
        .collect()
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
/// libmtmd (bit for bit on Apple silicon). A BF16 tower has goldens of
/// its own ([`a_bf16_tower_on_metal_is_libmtmds_own_metal`]). With tensor
/// units the distances are only printed ([`METAL_TOL`]). A tower with a BF16
/// tensor is the CPU encoder's on a GPU without bfloat, and held as that.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn every_golden_on_metal_is_libmtmds_within_rounding() {
    let Some(mut ops) = metal() else {
        return;
    };
    let mut spread = Vec::new();
    // Every tower is measured before any is judged.
    let mut bad = Vec::new();
    for (name, mmproj, image, golden) in goldens() {
        let tower = VisionTower::open(fixture(mmproj)).unwrap();
        let (device, why) = tower.place(EncoderDevice::Metal);
        assert_eq!(device == EncoderDevice::Cpu, why.is_some(), "{name}");
        if device == EncoderDevice::Metal && mmproj.contains("bf16") {
            continue;
        }
        let (max_tol, mean_tol) = (METAL_TOL, METAL_MEAN_TOL);
        let cpu_tol = if mmproj.contains("q4_1") {
            QUANTIZED_TOL
        } else {
            TOL
        };
        let cpu = encode(&mut Host, mmproj, image);
        if device == EncoderDevice::Cpu {
            assert!(!frink_metal::has_bfloat() && tower.hparams().bf16, "{name}");
            let rows = tower.encode_image_on(&read_ppm(image), EncoderDevice::Metal);
            let rows = in_prompt_order(&tower, rows.unwrap().into_vec());
            let got: Vec<f32> = rows.into_iter().flat_map(|r| r.data).collect();
            let off = worst(&got, golden);
            eprintln!("{name}: on the CPU, {why:?}: max {off:.3e}");
            assert!(got == cpu && off <= cpu_tol, "{name}: {off:e}");
            continue;
        }
        let gpu = encode(&mut ops, mmproj, image);
        let (vs_golden, vs_cpu) = (worst(&gpu, golden), worst(&gpu, &cpu));
        let mean = mean_abs(&gpu, golden);
        eprintln!(
            "{name}: |metal - libmtmd| max {vs_golden:.3e} mean {mean:.3e}, |metal - cpu| max {vs_cpu:.3e}"
        );
        assert!(
            worst(&cpu, golden) <= cpu_tol,
            "{name}: the CPU encoder left libmtmd"
        );
        let judged = !frink_metal::gemm_on_tensor_units();
        for (what, d, tol) in [
            ("max |metal - libmtmd|", vs_golden, max_tol),
            ("max |metal - cpu|", vs_cpu, max_tol),
            ("mean |metal - libmtmd|", mean, mean_tol),
        ] {
            if d > tol && judged {
                bad.push(format!("{name}: {what} {d:e} over {tol:e}"));
            }
        }
        spread.push(vs_golden);
    }
    spread.sort_by(f32::total_cmp);
    eprintln!(
        "metal-mmproj: worst {:.3e}, p50 {:.3e} over {} goldens",
        spread[spread.len() - 1],
        spread[spread.len() / 2],
        spread.len()
    );
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// A BF16 tower against libmtmd's own Metal, a golden for each kind of GPU:
/// bf16 keeps eight bits of an activation and tensor units read eleven. The
/// CPU encoder keeps libmtmd's CPU goldens (`mmproj_qwen2vl_graphs.rs`).
///
/// The fixture's one head is 64 wide, a width ggml-metal has a flash
/// attention kernel for, so libmtmd ran every op on Metal.
///
/// Each limit is twice what the last bit of every f32 weight moves libmtmd's
/// answer for that image by (`tools/oracle/image_margin.py`, 12 seeds).
///
/// ggml-metal takes no BF16 operand on a GPU without bfloat. There the tower
/// says so and is the CPU encoder's, which the test above holds to libmtmd's
/// CPU goldens; the ops refuse it.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_bf16_tower_on_metal_is_libmtmds_own_metal() {
    let Some(mut ops) = metal() else {
        return;
    };
    if !frink_metal::has_bfloat() {
        let tower = VisionTower::open(fixture("qwen2vl_mmproj_bf16_tiny.gguf")).unwrap();
        let (device, why) = tower.place(EncoderDevice::Metal);
        assert_eq!(device, EncoderDevice::Cpu);
        assert!(why.is_some_and(|why| why.contains("no bfloat")), "{why:?}");
        let img = &parts(tower.hparams(), "small.ppm")[0];
        let refused = tower.encode_with(&mut ops, img, &mut Tap::none());
        let why = refused.expect_err("no BF16 tile").to_string();
        assert!(why.contains("without bfloat"), "{why}");
        return;
    }
    held_to_libmtmds_metal(
        &mut ops,
        "qwen2vl_mmproj_bf16_head64_tiny.gguf",
        "qwen2vl_bf16_head64",
        match frink_metal::gemm_on_tensor_units() {
            true => [("small", 1.07e-2), ("large", 3.63e-2)],
            false => [("small", 5.08e-2), ("large", 6.29e-2)],
        },
    );
}

/// The Qwen2.5-VL tower with one head of 64 against libmtmd's own Metal, in
/// both modes: windows, whole layers and F32 weights. With tensor units this
/// and the next test take the place of [`METAL_TOL`]; that half runs only on an
/// M5 or later, which CI has not.
///
/// The spreads are over 64 seeds, measured before Frink ran on the file.
///
/// Sabotage: round the activations to half whatever the GPU; `grid` goes red
/// with tensor units (0.23), and `wide` (0.10) does not.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_qwen25vl_tower_on_metal_is_libmtmds_own_metal() {
    let Some(mut ops) = metal() else {
        return;
    };
    held_to_libmtmds_metal(
        &mut ops,
        "qwen25vl_mmproj_head64_tiny.gguf",
        "qwen25vl_head64",
        match frink_metal::gemm_on_tensor_units() {
            true => [("wide", 8.53e-2), ("grid", 4.81e-2)],
            false => [("wide", 1.386e-1), ("grid", 7.08e-2)],
        },
    );
}

/// The MiniCPM-V tower with one head of 72 and its resampler, whose 64 queries
/// read another number of keys, against libmtmd's own Metal, in both modes: F16
/// weights and learned positions.
///
/// The spreads are over 64 seeds on a twin with the same values stored as F32,
/// whose answer is this file's to the bit: only an F32 tensor's last bit is
/// moved. They were measured before Frink ran on the file.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_minicpmv_tower_on_metal_is_libmtmds_own_metal() {
    let Some(mut ops) = metal() else {
        return;
    };
    held_to_libmtmds_metal(
        &mut ops,
        "minicpmv40_mmproj_head72_tiny.gguf",
        "minicpmv40_head72",
        match frink_metal::gemm_on_tensor_units() {
            true => [("tall", 9.45e-3), ("small", 7.99e-3)],
            false => [("tall", 3.45e-3), ("small", 3.16e-3)],
        },
    );
}

/// `mmproj`'s images on Metal within twice the spread given for each of
/// libmtmd's Metal answer on the same kind of GPU.
fn held_to_libmtmds_metal(ops: &mut MetalOps, mmproj: &str, stem: &str, images: [(&str, f32); 2]) {
    let simd = match frink_metal::gemm_on_tensor_units() {
        true => "",
        false => "_simd",
    };
    // Both are measured before either is judged.
    let far = images.map(|(image, spread)| {
        let golden = fixture(&format!("mtmd_metal/{stem}_{image}{simd}.txt"));
        let golden: Vec<f32> = std::fs::read_to_string(golden)
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let got = encode(ops, mmproj, &format!("{image}.ppm"));
        let (max, mean) = (worst(&got, &golden), mean_abs(&got, &golden));
        eprintln!("{stem} {image}{simd}: |metal - libmtmd's metal| max {max:.3e} mean {mean:.3e}");
        (image, max, 2.0 * spread)
    });
    assert!(far.iter().all(|(_, d, tol)| d <= tol), "{far:?}");
}

/// The Q8_0 tower on Metal is ggml-metal's: `kernel_mul_mm_q8_0_f32`
/// stages each weight as `half(q * d)` and the activation as half, and
/// never quantizes the activation to Q8_0 the way the CPU backend does
/// (`vec_dot_type`). So libmtmd's Q8_0 golden, a CPU answer, is not
/// what ggml-metal computes: the activation quantization alone moves
/// it by 0.24 to 0.57 (max) and 0.06 to 0.08 (mean) here, more than any op this
/// test could miss. What ggml-metal computes is its F32 product over
/// the dequantized weights, value for value: so the Q8_0 tower is held
/// bit for bit to the same tower with every Q8_0 weight stored as the
/// F32 it holds, and that tower, on Metal, to the CPU encoder within
/// [`METAL_TOL`], as every F32 golden is.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_q8_0_tower_on_metal_is_its_dequantized_f32_tower() {
    let Some(mut ops) = metal() else {
        return;
    };
    let q8 = fixture("qwen2vl_mmproj_q8_0_tiny.gguf");
    let f32s = q8_0_dequantized("qwen2vl_mmproj_q8_0_tiny.gguf", "q8_0_dequantized");
    for (image, golden) in [
        ("small.ppm", &QWEN2VL_Q8_0_SMALL_GOLDEN[..]),
        ("large.ppm", &QWEN2VL_Q8_0_LARGE_GOLDEN[..]),
    ] {
        let gpu = encode_file(&mut ops, &q8, image);
        assert_eq!(
            gpu,
            encode_file(&mut ops, &f32s, image),
            "{image}: the Q8_0 GEMM is not its dequantized F32 one"
        );
        let cpu = encode_file(&mut Host, &f32s, image);
        let (vs_cpu, mean) = (worst(&gpu, &cpu), mean_abs(&gpu, &cpu));
        eprintln!(
            "q8_0 {image}: |metal - cpu(dequantized)| max {vs_cpu:.3e} mean {mean:.3e}, \
             |metal - libmtmd(q8_0, cpu)| max {:.3e} mean {:.3e}",
            worst(&gpu, golden),
            mean_abs(&gpu, golden)
        );
        assert!(
            vs_cpu <= METAL_TOL,
            "{image}: max {vs_cpu:e} over {METAL_TOL:e}"
        );
        assert!(
            mean <= METAL_MEAN_TOL,
            "{image}: mean {mean:e} over {METAL_MEAN_TOL:e}"
        );
    }
}

/// `encode_image_on(Metal)`, the call `frink run` and the server make,
/// is the Metal encoder's answer, bit for bit, and not the CPU's: the
/// decode goldens (`mtmd_decode_graphs`) cannot tell a placement that
/// fell back to the host, which is closer to libmtmd, from the device.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn encoding_on_metal_runs_the_metal_encoder() {
    let Some(mut ops) = metal() else {
        return;
    };
    for (name, mmproj, image, _) in goldens() {
        let tower = VisionTower::open(fixture(mmproj)).unwrap();
        let on = |d| -> Vec<f32> {
            let parts = tower.encode_image_on(&read_ppm(image), d).unwrap();
            in_prompt_order(&tower, parts.into_vec())
                .into_iter()
                .flat_map(|rows| rows.data)
                .collect()
        };
        let (gpu, cpu) = (on(EncoderDevice::Metal), on(EncoderDevice::Cpu));
        // On a GPU without bfloat a BF16 tensor puts the tower on the CPU.
        if tower.place(EncoderDevice::Metal).0 == EncoderDevice::Cpu {
            assert!(!frink_metal::has_bfloat() && tower.hparams().bf16, "{name}");
            assert_eq!(gpu, cpu, "{name}");
            continue;
        }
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
