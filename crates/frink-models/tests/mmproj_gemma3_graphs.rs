//! The Gemma 3 vision tower (`gemma3`) against libmtmd: issue #407,
//! multimodal step 7 (docs/plans/multimodal.md).
//!
//! Each golden is the image embeddings `mtmd_encode_chunk` returns at
//! the pin for one fixture image (`tools/oracle/mtmd_embd.cpp`), paired
//! with the `gemma3` text model whose `n_embd` is the rows' width:
//!
//! | golden | image | what it isolates |
//! |---|---|---|
//! | `GEMMA3_SMALL_GOLDEN` | 31x19 | scaled up to 96x59 and letterboxed (18 black rows above, 19 below) |
//! | `GEMMA3_LARGE_GOLDEN` | 105x68 | scaled down to 96x63, letterboxed |
//! | `GEMMA3_TALL_GOLDEN` | 40x95 | taller than wide: scaled to 41x96 (`ceil`), letterboxed across |
//! | `GEMMA3_F16_GOLDEN` | 105x68 | the tower as `--outtype f16` writes it |
//!
//! All through the SigLIP blocks (no rotation, the learned table added
//! as it is), the 4x4 average pool over 16x16 patches, the RMS norm and
//! the input projection.
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_gemma3_mmproj_fixture.py \
//!     crates/frink-models/tests/fixtures/gemma3_mmproj_tiny.gguf
//! ... crates/frink-models/tests/fixtures/gemma3_mmproj_f16_tiny.gguf --f16
//! ... crates/frink-models/tests/fixtures/gemma3_text_tiny.gguf --text
//! tools/oracle/llama_build.sh && tools/oracle/goldens.py target/oracle/<pin>
//! ```

mod common;

use common::mmproj::{fixture, read_ppm, refusal, rewrite, variant, worst, TOL};
use frink_gguf::{GgmlType, GgufValue};
use frink_models::mmproj::config::{FfnOp, MmprojError, VisionTower};
use frink_models::mmproj::gemma3::Gemma3Vision;
use frink_models::mmproj::ops::{Matrix, NormKind};
use frink_models::mmproj::preprocess::{normalize, preprocess, resize_pillow, Resample, Resize};
use frink_models::mmproj::projector::Projector;

include!("common/mmproj_gemma3_goldens.rs");

const GEMMA3: &str = "gemma3_mmproj_tiny.gguf";

fn gemma3(path: impl AsRef<std::path::Path>) -> Gemma3Vision {
    match VisionTower::open(path).unwrap() {
        VisionTower::Gemma3(v) => v,
        other => panic!("not a Gemma 3 tower: {other:?}"),
    }
}

fn encode(tower: &Gemma3Vision, image: &str) -> Vec<f32> {
    let hp = &tower.hparams;
    let img = preprocess(&read_ppm(image), hp.resize, hp.image_mean, hp.image_std);
    assert_eq!((img.width, img.height), (96, 96), "the fixed square");
    tower.encode(&img).unwrap()
}

#[test]
fn the_small_image_matches_libmtmd() {
    let d = worst(
        &encode(&gemma3(fixture(GEMMA3)), "small.ppm"),
        &GEMMA3_SMALL_GOLDEN,
    );
    eprintln!("gemma3 small: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

#[test]
fn the_large_image_matches_libmtmd() {
    let d = worst(
        &encode(&gemma3(fixture(GEMMA3)), "large.ppm"),
        &GEMMA3_LARGE_GOLDEN,
    );
    eprintln!("gemma3 large: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

#[test]
fn the_tall_image_matches_libmtmd() {
    let d = worst(
        &encode(&gemma3(fixture(GEMMA3)), "tall.ppm"),
        &GEMMA3_TALL_GOLDEN,
    );
    eprintln!("gemma3 tall: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// The tower as the converter's `--outtype f16` writes it: the blocks
/// F16, the patch kernel, its bias and the table F32 (`.embeddings.`),
/// the input projection F16 either way.
#[test]
fn the_f16_tower_matches_libmtmd() {
    let tower = gemma3(fixture("gemma3_mmproj_f16_tiny.gguf"));
    assert!(matches!(tower.patch, Matrix::F32 { .. }));
    assert!(matches!(tower.layers[0].o.w, Matrix::F16 { .. }));
    let d = worst(&encode(&tower, "large.ppm"), &GEMMA3_F16_GOLDEN);
    eprintln!("gemma3 f16 large: worst {d:e}");
    assert!(d <= TOL, "max |delta| {d:e} over {TOL:e}");
}

/// What the loader read: LayerNorm and the ungated GELU, no windows, the
/// default pool of 4 (no `clip.vision.projector.scale_factor` in the
/// file), the letterboxed 96-pixel square, the optional tensors the
/// fixture carries, and rows of the text model's width
/// (`n_mmproj_embd`, the input projection's `ne[0]`).
#[test]
fn the_gemma3_mmproj_loads_its_own_parts() {
    let tower = gemma3(fixture(GEMMA3));
    let hp = &tower.hparams;
    assert_eq!(
        (hp.projector, hp.norm, hp.ffn_op, hp.window, hp.n_merge),
        (Projector::Gemma3, NormKind::Layer, FfnOp::Gelu, None, 4)
    );
    assert_eq!(
        hp.resize,
        Resize::Letterbox {
            side: 96,
            filter: Resample::Bilinear,
            pad: [0; 3],
        }
    );
    assert_eq!((tower.side(), tower.pooled_side()), (16, 4));
    assert!(tower.patch_bias.is_some() && tower.pos_embd.is_some());
    assert!(tower.pre_ln.is_none() && tower.post_ln.is_some());
    assert!(matches!(tower.input_projection.w, Matrix::F16 { .. }));

    let text = frink_gguf::GgufFile::open(fixture("gemma3_text_tiny.gguf")).unwrap();
    let n_embd = text.metadata_u64("gemma3.embedding_length").unwrap() as usize;
    assert_eq!(tower.n_embd_out(), n_embd);
    assert_eq!(VisionTower::Gemma3(tower).n_embd_out(), n_embd);
}

/// The fixture tells the preprocessing apart: the image stretched to the
/// square (`PAD_NONE`) instead of letterboxed misses libmtmd by far more
/// than [`TOL`], and so does the table left out.
#[test]
fn the_letterbox_and_the_position_table_decide_the_rows() {
    let tower = gemma3(fixture(GEMMA3));
    let hp = &tower.hparams;
    let stretched = normalize(
        &resize_pillow(&read_ppm("small.ppm"), 96, 96, Resample::Bilinear),
        hp.image_mean,
        hp.image_std,
    );
    let d = worst(&tower.encode(&stretched).unwrap(), &GEMMA3_SMALL_GOLDEN);
    assert!(d > 4.0 * TOL, "a stretched image misses by only {d:e}");

    let path = variant(GEMMA3, "nopos", &[], &["v.position_embd.weight"], None);
    let without = gemma3(&path);
    let _ = std::fs::remove_file(&path);
    assert!(without.pos_embd.is_none());
    let d = worst(&encode(&without, "small.ppm"), &GEMMA3_SMALL_GOLDEN);
    assert!(
        d > 4.0 * TOL,
        "the rows without the table miss by only {d:e}"
    );
}

/// `clip.vision.projector.scale_factor` is the pool's side: 4 written
/// out is the default's answer, 2 pools the 16x16 patches into 8x8
/// rows, and 3, which does not tile them, is refused (upstream's pool
/// would drop a column of patches its token count still counts).
#[test]
fn the_scale_factor_is_the_pools_side() {
    let key = "clip.vision.projector.scale_factor";
    let path = variant(GEMMA3, "sf4", &[(key, Some(GgufValue::U32(4)))], &[], None);
    let four = gemma3(&path);
    let _ = std::fs::remove_file(&path);
    let d = worst(&encode(&four, "small.ppm"), &GEMMA3_SMALL_GOLDEN);
    assert!(d <= TOL, "{d:e}");

    let path = variant(GEMMA3, "sf2", &[(key, Some(GgufValue::U32(2)))], &[], None);
    let two = gemma3(&path);
    let _ = std::fs::remove_file(&path);
    assert_eq!(two.pooled_side(), 8);
    assert_eq!(encode(&two, "small.ppm").len(), 64 * two.n_embd_out());

    let msg = refusal(variant(
        GEMMA3,
        "sf3",
        &[(key, Some(GgufValue::U32(3)))],
        &[],
        None,
    ));
    assert!(msg.contains("pooled by 3"), "{msg}");
}

/// Every Gemma 3 variant the graph would build differently, and this
/// build does not, stops by name: a block FFN other than the ungated
/// GELU the converter writes, a gate, a fused QKV, GQA, Qwen's second
/// patch kernel, and an input projection in a type the converter never
/// writes. The unedited copy loads, so each refusal is its edit's.
#[test]
fn a_gemma3_variant_this_build_does_not_run_is_refused_by_name() {
    let same = variant(GEMMA3, "same", &[], &[], None);
    gemma3(&same);
    let _ = std::fs::remove_file(&same);

    let msg = refusal(variant(
        GEMMA3,
        "nogelu",
        &[("clip.use_gelu", None)],
        &[],
        None,
    ));
    assert!(msg.contains("gemma3 without clip.use_gelu"), "{msg}");
    let silu = [
        ("clip.use_gelu", None),
        ("clip.use_silu", Some(GgufValue::Bool(true))),
    ];
    let msg = refusal(variant(GEMMA3, "silu", &silu, &[], None));
    assert!(msg.contains("gemma3 with clip.use_silu"), "{msg}");
    let gqa = [(
        "clip.vision.attention.head_count_kv",
        Some(GgufValue::U32(1)),
    )];
    let msg = refusal(variant(GEMMA3, "gqa", &gqa, &[], None));
    assert!(msg.contains("(GQA)"), "{msg}");

    for (tag, extra, want) in [
        (
            "gate",
            "v.blk.0.ffn_gate.weight",
            "gemma3 with a gated FFN (v.blk.0.ffn_gate.weight)",
        ),
        (
            "fused",
            "v.blk.1.attn_qkv.weight",
            "gemma3 with a fused QKV projection (v.blk.1.attn_qkv.weight)",
        ),
        (
            "patch1",
            "v.patch_embd.weight.1",
            "gemma3 with tensor v.patch_embd.weight.1",
        ),
        ("cls", "v.class_embd", "gemma3 with v.class_embd"),
    ] {
        let msg = refusal(variant(GEMMA3, tag, &[], &[], Some(extra)));
        assert!(msg.contains(want), "{tag}: {msg}");
    }

    // The F16 projection's values as BF16: a type the converter does
    // not write (`tensor_force_quant` pins F16).
    let path = rewrite(GEMMA3, "projbf16", &[], |tensors| {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == "mm.input_projection.weight")
            .unwrap();
        assert_eq!(t.2, GgmlType::F16);
        t.2 = GgmlType::BF16;
        t.3 =
            t.3.as_chunks::<2>()
                .0
                .iter()
                .flat_map(|c| {
                    let v = half::f16::from_le_bytes(*c).to_f32();
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
    });
    let msg = refusal(path);
    assert!(
        msg.contains("gemma3 mm.input_projection.weight stored as BF16"),
        "{msg}"
    );
}

/// The projector's two tensors are required (`get_tensor(..., true)`):
/// a file without either is one libmtmd rejects too, invalid rather
/// than refused.
#[test]
fn a_gemma3_mmproj_without_its_projector_is_invalid() {
    for missing in ["mm.input_projection.weight", "mm.soft_emb_norm.weight"] {
        let path = variant(GEMMA3, "missing", &[], &[missing], None);
        let err = VisionTower::open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err, MmprojError::Invalid(_)), "{missing}: {err}");
        assert!(err.to_string().contains(missing), "{err}");
    }
}
