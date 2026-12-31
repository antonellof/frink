//! An mmproj GGUF read into a typed vision tower: the `clip.*` keys
//! `mtmd-model.cpp`'s `load_hparams` reads for the projector, and the
//! `v.*` / `mm.*` tensors its `load_tensors` takes, at the pin.
//!
//! Two projectors load into one tower (`models/qwen2vl.cpp` builds
//! both upstream): `qwen2vl_merger` and `qwen2.5vl_merger`, whose
//! differences are parameters of [`VisionHparams`] (the norm kind, the
//! block FFN, window attention) and of [`VisionLayer`] (the gate).
//! `qwen3vl_merger` has its own graph upstream (`models/qwen3vl.cpp`)
//! and its own tower here ([`Qwen3VlVision`]), read by the same loader
//! (`load_tower`): its blocks are [`VisionLayer`]s with a fused QKV
//! ([`Qkv::Fused`]) and an ungated GELU ([`BlockFfn::Gelu`]), and what
//! only it has (the patch bias, the learned position table, the
//! deepstack mergers) are its own fields. `gemma3` (SigLIP,
//! `models/siglip.cpp`) has its own tower and loader in
//! [`super::gemma3`], over the same hyperparameters ([`hparams`]'s
//! Gemma 3 arm) and tensor reader ([`super::reader`]); `pixtral`
//! (`models/pixtral.cpp`) likewise in [`super::pixtral`], and `mlp`
//! (LLaVA 1.5 and 1.6, `models/llava.cpp`) in [`super::llava`], and `idefics3`
//! (SigLIP again) in [`super::idefics3`], `internvl` in
//! [`super::internvl`] and `resampler` (MiniCPM-V, SigLIP too) in
//! [`super::minicpmv`], and `muse-glimmer` and `muse-glimmer-1.5` in
//! [`super::muse_glimmer`].
//!
//! Everything this build does not encode stops here, by name
//! (ADR 0002): another projector type, a key that would change the
//! graph into one not built (window attention on Qwen2-VL, a GELU or
//! ungated FFN on Qwen2.5-VL, a quick-GELU or SiLU FFN on Qwen3-VL or
//! Gemma 3, GQA), a weight in a type other than F32,
//! F16, BF16, Q8_0 or Q4_1 (a patch kernel other than F32 or F16), or a
//! tensor the graph would read and this build would not. Keys that are dead for
//! the served projectors upstream stay dead here (`image_grid_pinpoints`
//! for all but `mlp`, `mm_patch_merge_type`, `max_slice_nums`, the MiniCPM-V keys, and for
//! Qwen2.5-VL `clip.vision.window_size` and `wa_layer_indexes`, which
//! its loader never reads): upstream validates two of them for every
//! projector, and so does this loader.

use std::path::Path;

use frink_gguf::{GgmlType, GgufFile, GgufValue, TensorSource};

use super::ops::{Linear, Matrix, Norm, NormKind};
use super::preprocess::{Resample, Resize, SmartResize};
use super::projector::{classify, Projector, ProjectorVerdict};
use super::reader::{f32_array, required_u32, u32_key, BlockShape, Reader};

/// Where the plan for everything refused here lives.
pub const PLAN_DOC: &str = "docs/plans/multimodal.md";

/// Why an mmproj does not load.
#[derive(Debug, thiserror::Error)]
pub enum MmprojError {
    /// A valid file this build does not encode. The string names what.
    #[error("{0} (not implemented; see {PLAN_DOC})")]
    Refused(String),
    /// A file libmtmd would reject too.
    #[error("invalid mmproj: {0}")]
    Invalid(String),
    #[error("{0}")]
    Gguf(#[from] frink_gguf::GgufError),
    /// The device the encoder was placed on failed to run it.
    #[error("vision encoder on the device: {0}")]
    Device(String),
    /// The caller asked to stop before every image was encoded.
    #[error("stopped before every image was encoded")]
    Stopped,
}

pub(super) fn refused(what: impl Into<String>) -> MmprojError {
    MmprojError::Refused(what.into())
}

pub(super) fn invalid(what: impl Into<String>) -> MmprojError {
    MmprojError::Invalid(what.into())
}

/// The block FFN's activation (`ffn_op_type`), from `clip.use_gelu` /
/// `clip.use_silu`. Each served one comes with its gate or without it,
/// and [`BlockFfn`] holds the gate, so the two cannot disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnOp {
    /// Neither key: `FFN_GELU_QUICK`, Qwen2-VL's `quick_gelu`, ungated.
    GeluQuick,
    /// `clip.use_gelu`: `FFN_GELU` without a gate, Qwen3-VL's
    /// `gelu_pytorch_tanh` (`ggml_gelu`).
    Gelu,
    /// `FFN_GELU_ERF` without a gate, whatever the keys say: Muse
    /// Glimmer's graph names it itself (`ggml_gelu_erf`).
    GeluErf,
    /// `clip.use_silu`: `FFN_SILU` with `ffn_gate`, Qwen2.5-VL's
    /// SwiGLU (`ggml_swiglu_split(gate, up)`).
    Silu,
}

/// The window attention of Qwen2.5-VL (`hparams.n_wa_pattern > 0`):
/// which layers see only their window, and how big a window is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowAttention {
    /// `clip.vision.n_wa_pattern`: layer `il` attends fully when
    /// `(il + 1) % n_wa_pattern == 0` and within its window otherwise.
    pub n_wa_pattern: usize,
    /// The window's side in merged (2x2) tokens: `attn_window_size /
    /// patch_size / 2`, with `attn_window_size` upstream's default 112
    /// (its Qwen2.5-VL loader never reads `clip.vision.window_size`).
    pub grid_window: usize,
}

impl WindowAttention {
    /// `full_attn` in the graph: whether layer `il` sees every token.
    pub fn is_full(&self, il: usize) -> bool {
        (il + 1).is_multiple_of(self.n_wa_pattern)
    }
}

/// `attn_window_size`'s fallback in `mtmd-subcontext.cpp` (Qwen2.5-VL's
/// 112 pixels, eight 14-pixel patches).
pub const DEFAULT_ATTN_WINDOW_SIZE: usize = 112;

/// A served tower's vision hyperparameters, resolved as libmtmd
/// resolves them.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionHparams {
    /// Which served projector the file names.
    pub projector: Projector,
    /// `NORM_TYPE_RMS` for Qwen2.5-VL and Pixtral, `NORM_TYPE_NORMAL`
    /// for Qwen2-VL, Qwen3-VL, Gemma 3, LLaVA and Idefics3: the graph
    /// picks it by projector, not by a key, and InternVL's by the
    /// tower's size.
    pub norm: NormKind,
    /// `Some` when the file's `n_wa_pattern` is above 0 (Qwen2.5-VL).
    pub window: Option<WindowAttention>,
    pub n_embd: usize,
    pub n_head: usize,
    /// `clip.vision.attention.head_dim`, else `n_embd / n_head`.
    pub d_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub eps: f32,
    pub patch_size: usize,
    /// Qwen-VL's 2x2 merge (2), Gemma 3's pool side, or Pixtral's
    /// `spatial_merge_size` (1 when absent: no patch merger), or
    /// Idefics3's and InternVL's pixel shuffle factor; 1 for LLaVA.
    pub n_merge: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub ffn_op: FfnOp,
    /// Whether the file holds a BF16 tensor ([`VisionTower::place`]).
    pub bf16: bool,
    /// The preprocessor's sizing: for Qwen-VL `smart_resize`'s bounds
    /// after `set_limit_image_tokens(8, 4096)`, the file's optional pixel
    /// keys and `set_default_max_tokens(46*46)`; for Pixtral the same box
    /// after `set_limit_image_tokens(8, 1024)`, the image letterboxed
    /// into it; for Gemma 3 and LLaVA 1.5 the image letterboxed into
    /// `clip.vision.image_size`; for Idefics3, InternVL and LLaVA 1.6 tiles of that
    /// size; for MiniCPM-V slices of about as many pixels; for Muse Glimmer
    /// whole merged tokens near the image's own aspect.
    pub resize: Resize,
}

/// The block FFN between `up` and `down`, with the gate when it has
/// one ([`FfnOp`]).
#[derive(Debug, Clone)]
pub enum BlockFfn {
    /// `gelu_quick(up(x))`.
    GeluQuick,
    /// `gelu(up(x))` (`ggml_gelu`, the f16 table).
    Gelu,
    /// `gelu_erf(up(x))` (`ggml_gelu_erf`, libm's `erff`).
    GeluErf,
    /// `silu(gate(x)) * up(x)`.
    SwiGlu { gate: Linear },
}

/// How a block projects Q, K and V: three products (Qwen2-VL and 2.5,
/// whose converter splits HF's `qkv`), or one whose rows are Q, then K,
/// then V (Qwen3-VL's `attn_qkv`, which `models/qwen3vl.cpp` views at
/// offsets 0, `n_embd` and `2 * n_embd`).
#[derive(Debug, Clone)]
pub enum Qkv {
    Split { q: Linear, k: Linear, v: Linear },
    Fused(Linear),
}

impl Qkv {
    /// Q, K and V for `n` tokens, each `n` contiguous rows of `width`.
    pub fn forward(&self, x: &[f32], n: usize, width: usize) -> [Vec<f32>; 3] {
        match self {
            Self::Split { q, k, v } => [q.forward(x, n), k.forward(x, n), v.forward(x, n)],
            Self::Fused(qkv) => {
                let y = qkv.forward(x, n);
                std::array::from_fn(|part| {
                    y.chunks_exact(3 * width)
                        .flat_map(|row| &row[part * width..(part + 1) * width])
                        .copied()
                        .collect()
                })
            }
        }
    }
}

/// One ViT block's tensors.
#[derive(Debug, Clone)]
pub struct VisionLayer {
    pub ln1: Norm,
    pub qkv: Qkv,
    /// `attn_q_norm` and `attn_k_norm`: InternVL's larger ViT normalises
    /// Q and K, each over its whole row.
    pub q_norm: Option<Norm>,
    pub k_norm: Option<Norm>,
    pub o: Linear,
    /// `ls1` and `ls2`: what the attention's and the FFN's output are
    /// multiplied by before they are added back (InternVL).
    pub ls1: Option<Vec<f32>>,
    pub ls2: Option<Vec<f32>>,
    pub ln2: Norm,
    pub up: Linear,
    pub ffn: BlockFfn,
    pub down: Linear,
}

/// A loaded `qwen2vl_merger` or `qwen2.5vl_merger` mmproj: one tower,
/// the projector's differences in [`VisionHparams`] and [`BlockFfn`].
#[derive(Debug, Clone)]
pub struct Qwen2VlVision {
    pub hparams: VisionHparams,
    /// The two halves of Qwen2-VL's Conv3D, `[n_embd, 3 * p * p]` each
    /// (`v.patch_embd.weight`, `v.patch_embd.weight.1`).
    pub patch: [Matrix; 2],
    pub pre_ln: Option<Norm>,
    pub layers: Vec<VisionLayer>,
    pub post_ln: Option<Norm>,
    /// `mm.0`, GELU, `mm.2`.
    pub merger: MergerMlp,
}

impl Qwen2VlVision {
    /// The width of one image embedding: the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.merger.fc2.w.rows()
    }
}

/// A merger MLP: `build_ffn(x, fc1, fc1_b, NULL, NULL, fc2, fc2_b,
/// FFN_GELU)`, Qwen's `mm.0` and `mm.2` and each deepstack merger.
#[derive(Debug, Clone)]
pub struct MergerMlp {
    pub fc1: Linear,
    pub fc2: Linear,
}

/// One Qwen3-VL deepstack merger (`v.deepstack.<il>.*`): a LayerNorm
/// over the 2x2-merged features of block `il`'s output, then its own
/// GELU MLP into the text model's width.
#[derive(Debug, Clone)]
pub struct Deepstack {
    /// The block whose output (`layer_out-<il>`) it reads.
    pub layer: usize,
    /// `norm`, over `4 * n_embd`.
    pub norm: Norm,
    pub mlp: MergerMlp,
}

/// Qwen3-VL's learned absolute position table (`v.position_embd.weight`):
/// `side * side` rows of `n_embd`, row `y * side + x`, resized per image
/// (`resize_position_embeddings`).
#[derive(Debug, Clone)]
pub struct PositionTable {
    pub side: usize,
    pub data: Vec<f32>,
}

/// A loaded `qwen3vl_merger` mmproj (`models/qwen3vl.cpp`).
#[derive(Debug, Clone)]
pub struct Qwen3VlVision {
    pub hparams: VisionHparams,
    pub patch: [Matrix; 2],
    /// `v.patch_embd.bias`: the graph asserts it is present.
    pub patch_bias: Vec<f32>,
    pub pos_embd: PositionTable,
    pub pre_ln: Option<Norm>,
    pub layers: Vec<VisionLayer>,
    /// The merger's norm (`merger.norm` in HF), over `n_embd`.
    pub post_ln: Option<Norm>,
    pub merger: MergerMlp,
    /// In block order, as upstream concatenates them.
    pub deepstack: Vec<Deepstack>,
}

impl Qwen3VlVision {
    /// The width of the main merger's rows: the text model's `n_embd`.
    pub fn n_embd_text(&self) -> usize {
        self.merger.fc2.w.rows()
    }

    /// The width of one image embedding row (`n_mmproj_embd`): the main
    /// merger's output and each deepstack merger's, side by side. The
    /// text model's `n_embd_inp` (`n_embd * (1 + n_deepstack_layers)`).
    pub fn n_embd_out(&self) -> usize {
        self.n_embd_text() * (1 + self.deepstack.len())
    }
}

/// A loaded mmproj, one variant per served tower.
#[derive(Debug, Clone)]
pub enum VisionTower {
    /// `qwen2vl_merger` and `qwen2.5vl_merger`
    /// ([`VisionHparams::projector`] says which).
    Qwen2Vl(Qwen2VlVision),
    /// `qwen3vl_merger`.
    Qwen3Vl(Qwen3VlVision),
    /// `gemma3` ([`super::gemma3`]).
    Gemma3(super::gemma3::Gemma3Vision),
    /// `pixtral` ([`super::pixtral`]).
    Pixtral(super::pixtral::PixtralVision),
    /// `mlp` ([`super::llava`]).
    Llava(super::llava::LlavaVision),
    /// `idefics3` ([`super::idefics3`]).
    Idefics3(super::idefics3::Idefics3Vision),
    /// `internvl` ([`super::internvl`]).
    InternVl(super::internvl::InternVlVision),
    /// `resampler` ([`super::minicpmv`]).
    MiniCpm(Box<super::minicpmv::MiniCpmVision>),
    /// `muse-glimmer` and `muse-glimmer-1.5` ([`super::muse_glimmer`]).
    MuseGlimmer(super::muse_glimmer::MuseGlimmerVision),
}

impl VisionTower {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MmprojError> {
        let file = GgufFile::open(path)?;
        Self::from_gguf(&file)
    }

    pub fn from_gguf(file: &GgufFile) -> Result<Self, MmprojError> {
        match projector_of(file)? {
            p @ (Projector::Qwen2Vl | Projector::Qwen25Vl) => {
                Ok(Self::Qwen2Vl(load_qwen2vl(file, p)?))
            }
            Projector::Qwen3Vl => Ok(Self::Qwen3Vl(load_qwen3vl(file)?)),
            Projector::Gemma3 => Ok(Self::Gemma3(super::gemma3::load_gemma3(file)?)),
            Projector::Pixtral => Ok(Self::Pixtral(super::pixtral::load_pixtral(file)?)),
            Projector::Mlp => Ok(Self::Llava(super::llava::load_llava(file)?)),
            Projector::Idefics3 => Ok(Self::Idefics3(super::idefics3::load_idefics3(file)?)),
            Projector::InternVl => Ok(Self::InternVl(super::internvl::load_internvl(file)?)),
            Projector::Resampler => Ok(Self::MiniCpm(Box::new(super::minicpmv::load_minicpmv(
                file,
            )?))),
            p @ (Projector::MuseGlimmer | Projector::MuseGlimmer15) => Ok(Self::MuseGlimmer(
                super::muse_glimmer::load_muse_glimmer(file, p)?,
            )),
        }
    }
}

/// The projector the file names (`clip.projector_type`, else
/// `clip.vision.projector_type`), refused unless served.
pub fn projector_of(file: &impl TensorSource) -> Result<Projector, MmprojError> {
    let name = file
        .metadata_str("clip.projector_type")
        .or_else(|| file.metadata_str("clip.vision.projector_type"))
        .unwrap_or("");
    if file.metadata_bool("clip.has_vision_encoder") != Some(true) {
        return Err(refused(format!(
            "mmproj without a vision encoder (clip.has_vision_encoder not true, projector '{name}'): audio projectors"
        )));
    }
    match classify(name) {
        ProjectorVerdict::Served(p) => Ok(p),
        ProjectorVerdict::Refused(n) => Err(refused(format!("mmproj projector type '{n}'"))),
        ProjectorVerdict::Unknown(n) => Err(invalid(format!("unknown projector type: '{n}'"))),
    }
}

/// `load_hparams`: the keys every projector reads, then the arm of the
/// projector's own (`PROJECTOR_TYPE_QWEN2VL`, `_QWEN25VL` and
/// `_QWEN3VL` share one upstream, `_GEMMA3` has its own).
pub(super) fn hparams(file: &GgufFile, projector: Projector) -> Result<VisionHparams, MmprojError> {
    let name = projector.name();
    let n_embd = required_u32(file, "clip.vision.embedding_length")?;
    let n_head = required_u32(file, "clip.vision.attention.head_count")?;
    let n_ff = required_u32(file, "clip.vision.feed_forward_length")?;
    let n_layer = required_u32(file, "clip.vision.block_count")?;
    required_u32(file, "clip.vision.projection_dim")?;
    let eps = file
        .metadata("clip.vision.attention.layer_norm_epsilon")
        .and_then(GgufValue::as_f32)
        .ok_or_else(|| invalid("missing key clip.vision.attention.layer_norm_epsilon"))?;
    let image_size = required_u32(file, "clip.vision.image_size")?;
    let patch_size = required_u32(file, "clip.vision.patch_size")?;
    if n_head == 0 || patch_size == 0 {
        return Err(invalid("head count and patch size must be positive"));
    }
    // The sanity checks at the end of `load_hparams`
    // (`mtmd-model.cpp:1487-1501`; the merge's below).
    if image_size > 8192 {
        return Err(invalid(format!(
            "image_size ({image_size}) is too large (max 8192)"
        )));
    }
    if patch_size >= 65536 {
        return Err(invalid(format!(
            "patch_size ({patch_size}) must be less than 65536"
        )));
    }
    let d_head = u32_key(file, "clip.vision.attention.head_dim")?
        .filter(|&d| d > 0)
        .unwrap_or(n_embd / n_head);
    if let Some(kv) = u32_key(file, "clip.vision.attention.head_count_kv")? {
        if kv != n_head {
            return Err(refused(format!(
                "vision attention with {kv} KV heads for {n_head} query heads (GQA)"
            )));
        }
    }
    if d_head == 0 {
        return Err(invalid("vision head width 0"));
    }

    // Dead for every projector but `mlp` (whose arm reads them),
    // validated for all as upstream does.
    if let Some(GgufValue::Array(p)) = file.metadata("clip.vision.image_grid_pinpoints") {
        if p.len() % 2 != 0 {
            return Err(invalid(
                "image_grid_pinpoints must have an even number of elements",
            ));
        }
    }
    if let Some(GgufValue::Array(layers)) = file.metadata("clip.vision.feature_layer") {
        for l in layers {
            if l.as_u64().is_some_and(|v| v as usize > n_layer) {
                return Err(invalid("feature layer index out of range"));
            }
        }
    }

    let use_gelu = file.metadata_bool("clip.use_gelu").unwrap_or(false);
    let use_silu = file.metadata_bool("clip.use_silu").unwrap_or(false);
    // Each projector's converter writes one FFN, but for `mlp`, whose
    // script writes the activation the checkpoint names (CLIP's quick
    // GELU, or `gelu`); the others are graphs
    // this build does not run (a GELU-gated or quick-GELU-gated 2.5, a
    // GELU or SiLU Qwen2-VL, a quick-GELU or SiLU Qwen3-VL or Gemma 3).
    let ffn_op = match (projector, use_gelu, use_silu) {
        (_, true, true) => return Err(invalid("both use_gelu and use_silu are set to true")),
        // `build_vit(.., FFN_GELU_ERF, ..)`: the keys are dead.
        (Projector::MuseGlimmer | Projector::MuseGlimmer15, _, _) => FfnOp::GeluErf,
        (Projector::Qwen2Vl | Projector::Mlp, false, false) => FfnOp::GeluQuick,
        (Projector::Qwen25Vl | Projector::Pixtral, false, true) => FfnOp::Silu,
        (
            Projector::Qwen3Vl
            | Projector::Gemma3
            | Projector::Idefics3
            | Projector::InternVl
            | Projector::Resampler
            | Projector::Mlp,
            true,
            false,
        ) => FfnOp::Gelu,
        (
            Projector::Qwen3Vl
            | Projector::Gemma3
            | Projector::Idefics3
            | Projector::InternVl
            | Projector::Resampler,
            false,
            false,
        ) => {
            return Err(refused(format!(
                "{name} without clip.use_gelu (an FFN_GELU_QUICK block FFN)"
            )))
        }
        (
            Projector::Qwen3Vl
            | Projector::Gemma3
            | Projector::Idefics3
            | Projector::InternVl
            | Projector::Resampler
            | Projector::Qwen2Vl
            | Projector::Mlp,
            false,
            true,
        ) => return Err(refused(format!("{name} with clip.use_silu (FFN_SILU)"))),
        (Projector::Qwen2Vl | Projector::Qwen25Vl | Projector::Pixtral, true, false) => {
            return Err(refused(format!("{name} with clip.use_gelu (FFN_GELU)")))
        }
        (Projector::Qwen25Vl | Projector::Pixtral, false, false) => {
            return Err(refused(format!(
                "{name} without clip.use_silu (an FFN_GELU_QUICK block FFN)"
            )))
        }
    };

    let mean = f32_array(file, "clip.vision.image_mean")?;
    let std = f32_array(file, "clip.vision.image_std")?;
    if mean.len() < 3 || std.len() < 3 {
        return Err(invalid(format!(
            "image_mean/image_std arrays must have at least 3 elements, got {} and {}",
            mean.len(),
            std.len()
        )));
    }

    let arm = match projector {
        Projector::Qwen2Vl | Projector::Qwen25Vl | Projector::Qwen3Vl => {
            qwen_arm(file, projector, n_embd, n_head, d_head, patch_size)?
        }
        Projector::Gemma3 => gemma3_arm(file, image_size, patch_size)?,
        Projector::Pixtral => super::pixtral::arm(file, patch_size, d_head)?,
        Projector::Mlp => super::llava::arm(file, image_size, patch_size)?,
        Projector::Idefics3 => super::idefics3::arm(file, image_size, patch_size)?,
        Projector::InternVl => {
            super::internvl::arm(file, image_size, patch_size, (n_embd, n_layer))?
        }
        Projector::Resampler => super::minicpmv::arm(file, image_size, patch_size)?,
        Projector::MuseGlimmer | Projector::MuseGlimmer15 => {
            super::muse_glimmer::arm(file, patch_size, d_head)?
        }
    };
    if arm.n_merge >= 65536 {
        return Err(invalid(format!(
            "n_merge ({}) must be less than 65536",
            arm.n_merge
        )));
    }

    Ok(VisionHparams {
        projector,
        norm: arm.norm,
        window: arm.window,
        n_embd,
        n_head,
        d_head,
        n_ff,
        n_layer,
        eps,
        patch_size,
        n_merge: arm.n_merge,
        image_mean: [mean[0], mean[1], mean[2]],
        image_std: [std[0], std[1], std[2]],
        ffn_op,
        bf16: file.tensors.iter().any(|t| t.dtype == GgmlType::BF16),
        resize: arm.resize,
    })
}

/// What a projector's own arm of `load_hparams` decides.
pub(super) struct Arm {
    pub(super) norm: NormKind,
    pub(super) window: Option<WindowAttention>,
    pub(super) n_merge: usize,
    pub(super) resize: Resize,
}

/// The Qwen-VL arm: the M-RoPE head split, the 2x2 merge, Qwen2.5-VL's
/// windows and `smart_resize`'s bounds.
fn qwen_arm(
    file: &impl TensorSource,
    projector: Projector,
    n_embd: usize,
    n_head: usize,
    d_head: usize,
    patch_size: usize,
) -> Result<Arm, MmprojError> {
    let name = projector.name();
    if !d_head.is_multiple_of(4) {
        return Err(invalid(format!(
            "vision head width {d_head}: the M-RoPE sections are d_head / 4"
        )));
    }
    // Qwen3-VL views the fused QKV at offsets `n_embd` and `2 * n_embd`
    // with heads of `d_head`: another head width would read across Q,
    // K and V.
    if projector == Projector::Qwen3Vl && n_head * d_head != n_embd {
        return Err(refused(format!(
            "{name} with {n_head} heads of {d_head} for a width of {n_embd} \
             (the fused QKV is viewed at multiples of the width)"
        )));
    }
    let n_merge = u32_key(file, "clip.vision.spatial_merge_size")?.unwrap_or(2);
    if n_merge != 2 {
        return Err(invalid(format!("spatial_merge_size ({n_merge}) must be 2")));
    }
    // `get_u32(KEY_WIN_ATTN_PATTERN, ..., proj_type == QWEN25VL)`: only
    // 2.5 requires it. Qwen2-VL's input setter writes no window index,
    // so upstream's Qwen2-VL graph with windows reads unset inputs.
    let wa = u32_key(file, "clip.vision.n_wa_pattern")?;
    // Neither Qwen2-VL's nor Qwen3-VL's graph has window code: a
    // pattern above 0 is a model upstream would run without its windows.
    let window = match (projector, wa) {
        (Projector::Qwen25Vl, None) => {
            return Err(invalid("missing key clip.vision.n_wa_pattern"));
        }
        (Projector::Qwen25Vl, Some(0)) => None,
        (Projector::Qwen25Vl, Some(n_wa_pattern)) => {
            let grid_window = DEFAULT_ATTN_WINDOW_SIZE / patch_size / n_merge;
            if grid_window == 0 {
                // Upstream's window loop steps by 0 and never ends.
                return Err(invalid(format!(
                    "patch size {patch_size} leaves no merged token in a \
                     {DEFAULT_ATTN_WINDOW_SIZE}-pixel attention window"
                )));
            }
            Some(WindowAttention {
                n_wa_pattern,
                grid_window,
            })
        }
        (_, Some(wa)) if wa > 0 => {
            return Err(refused(format!(
                "{name} with window attention (clip.vision.n_wa_pattern = {wa})"
            )));
        }
        _ => None,
    };
    let patch_area = patch_size * patch_size * n_merge * n_merge;
    let mut min_pixels = 8 * patch_area;
    let mut max_pixels = 4096 * patch_area;
    if let Some(v) = u32_key(file, "clip.vision.image_min_pixels")? {
        min_pixels = v;
    }
    if let Some(v) = u32_key(file, "clip.vision.image_max_pixels")? {
        max_pixels = v;
    }
    // `set_default_max_tokens(46 * 46)`.
    let cap = 46 * 46 * patch_area;
    if max_pixels == 0 || max_pixels > cap {
        max_pixels = cap;
    }
    min_pixels = min_pixels.min(max_pixels);
    Ok(Arm {
        norm: match projector {
            Projector::Qwen25Vl => NormKind::Rms,
            _ => NormKind::Layer,
        },
        window,
        n_merge,
        resize: Resize::Smart(SmartResize {
            align: patch_size * n_merge,
            min_pixels,
            max_pixels,
            // `image_round_half_even = true`: smart_resize uses Python's
            // `round()` (`mtmd-model.cpp:688-696`).
            round_half_even: true,
        }),
    })
}

/// The Gemma 3 arm (`mtmd-model.cpp:651-658`): the pool's side from
/// `clip.vision.projector.scale_factor`, 4 when absent, and the fixed
/// square preprocessor with the bilinear filter. The graph
/// (`models/siglip.cpp`) pools the square patch grid by that side, so a
/// grid it does not tile is a pool that drops patches upstream while
/// the token count (`n_patches / n_merge^2`) still counts them: refused.
fn gemma3_arm(
    file: &impl TensorSource,
    image_size: usize,
    patch_size: usize,
) -> Result<Arm, MmprojError> {
    let n_merge = u32_key(file, "clip.vision.projector.scale_factor")?.unwrap_or(4);
    square_grid(
        "gemma3",
        ("pool", "pooled"),
        image_size,
        patch_size,
        n_merge,
    )?;
    Ok(Arm {
        norm: NormKind::Layer,
        window: None,
        n_merge,
        resize: Resize::Letterbox {
            side: image_size,
            filter: Resample::Bilinear,
            pad: [0; 3],
        },
    })
}

/// That `merge` by `merge` blocks of patches tile the square patch grid
/// of an `image_size` image, for a projector `name` whose `op` merges
/// them: a pool or a shuffle over any other grid is refused.
pub(super) fn square_grid(
    name: &str,
    (op, merged): (&str, &str),
    image_size: usize,
    patch_size: usize,
    merge: usize,
) -> Result<(), MmprojError> {
    let side = image_size / patch_size;
    if merge == 0 || side == 0 {
        return Err(invalid(format!(
            "{name} with a {op} of {merge} over {side} patches a side"
        )));
    }
    if !image_size.is_multiple_of(patch_size) || !side.is_multiple_of(merge) {
        return Err(refused(format!(
            "{name} with an image of {image_size} in patches of {patch_size} {merged} by \
             {merge} (a grid the {op} does not tile)"
        )));
    }
    Ok(())
}

/// The tensors every Qwen-VL tower reads (`load_tensors` and the
/// graphs at the pin): the two patch kernels, `pre_ln` and `post_ln`,
/// the blocks, and the merger's `mm.0` / `mm.2`.
struct TowerParts {
    patch: [Matrix; 2],
    pre_ln: Option<Norm>,
    layers: Vec<VisionLayer>,
    post_ln: Option<Norm>,
    merger: MergerMlp,
}

/// `load_tensors` for the Qwen-VL towers, with the graphs' own
/// requirements (`models/qwen2vl.cpp`, `models/qwen3vl.cpp`) made
/// load-time errors. What differs by projector: Qwen3-VL's QKV is fused
/// and its FFN is never swapped (upstream's legacy swap of `ffn_up` and
/// `ffn_down` lists Qwen2-VL and 2.5 only).
fn load_tower(r: &mut Reader, hp: &VisionHparams) -> Result<TowerParts, MmprojError> {
    let name = hp.projector.name();
    let (e, p) = (hp.n_embd, hp.patch_size);
    let fused = hp.projector == Projector::Qwen3Vl;

    if r.has("v.class_embd") {
        return Err(refused(format!("{name} with v.class_embd")));
    }
    let patch = [
        r.patch_kernel("v.patch_embd.weight", e, 3 * p * p)?,
        // `build_inp_temporal_merge` reads the second half for a still
        // image too.
        r.patch_kernel("v.patch_embd.weight.1", e, 3 * p * p)?,
    ];
    let pre_ln = r
        .has("v.pre_ln.weight")
        .then(|| r.norm("v.pre_ln", e))
        .transpose()?;
    let post_ln = r
        .has("v.post_ln.weight")
        .then(|| r.norm("v.post_ln", e))
        .transpose()?;

    // `ggml_add(build_mm(q_w, cur), q_b)`: the bias is not optional (nor
    // `qkv_b` in Qwen3-VL's graph).
    let layers = r.vit_blocks(
        hp,
        BlockShape {
            fused_qkv: fused,
            qkv_bias_required: true,
            legacy_ffn_swap: !fused,
            qk_norm_and_layer_scale: false,
        },
    )?;

    // The merger MLP: `mm.0` reads 2x2 merged patches (`4 * n_embd`),
    // `mm.2` writes the text model's width; both widths are the files'.
    let merger = r.merger("mm.0", "mm.2", 4 * e)?;
    Ok(TowerParts {
        patch,
        pre_ln,
        layers,
        post_ln,
        merger,
    })
}

fn load_qwen2vl(file: &GgufFile, projector: Projector) -> Result<Qwen2VlVision, MmprojError> {
    let hp = hparams(file, projector)?;
    let mut r = Reader::new(file);
    // The graph asserts it is absent: a patch bias is another model.
    if r.has("v.patch_embd.bias") {
        return Err(refused(format!(
            "{} with v.patch_embd.bias",
            projector.name()
        )));
    }
    let TowerParts {
        patch,
        pre_ln,
        layers,
        post_ln,
        merger,
    } = load_tower(&mut r, &hp)?;
    r.refuse_unread(projector.name())?;
    Ok(Qwen2VlVision {
        hparams: hp,
        patch,
        pre_ln,
        layers,
        post_ln,
        merger,
    })
}

/// The deepstack tensors of block `il` (`TN_DEEPSTACK_*`, no `v.blk`
/// prefix): upstream counts a block as deepstack when its `fc1` weight
/// is there, and builds a norm or projection it lacks as no norm or no
/// projection. The converter writes all six; a partial set is a graph
/// this build does not run.
const DEEPSTACK_PARTS: [&str; 6] = [
    "norm.weight",
    "norm.bias",
    "fc1.weight",
    "fc1.bias",
    "fc2.weight",
    "fc2.bias",
];

fn load_qwen3vl(file: &GgufFile) -> Result<Qwen3VlVision, MmprojError> {
    let projector = Projector::Qwen3Vl;
    let name = projector.name();
    let hp = hparams(file, projector)?;
    let e = hp.n_embd;
    let mut r = Reader::new(file);
    let TowerParts {
        patch,
        pre_ln,
        layers,
        post_ln,
        merger,
    } = load_tower(&mut r, &hp)?;
    // `GGML_ASSERT(model.patch_bias != nullptr)`.
    let patch_bias = r.required_vector("v.patch_embd.bias", e)?;

    // `GGML_ASSERT(model.position_embeddings != nullptr)`, reshaped to a
    // square of `(int) sqrt(ne[1])` a side; `ggml_interpolate` takes F32
    // only, which `vector` enforces.
    let pos_name = "v.position_embd.weight";
    let n_pos = r.dim(pos_name, 1)?;
    let side = n_pos.isqrt();
    if side * side != n_pos || side == 0 {
        return Err(invalid(format!(
            "{pos_name} has {n_pos} rows, not a square grid"
        )));
    }
    let pos_embd = PositionTable {
        side,
        data: r.required_vector(pos_name, n_pos * e)?,
    };

    let out = merger.fc2.w.rows();
    let mut deepstack = Vec::new();
    for il in 0..hp.n_layer {
        let part = |p: &str| format!("v.deepstack.{il}.{p}");
        if !r.has(&part("fc1.weight")) {
            continue;
        }
        if let Some(missing) = DEEPSTACK_PARTS.iter().find(|p| !r.has(&part(p))) {
            return Err(refused(format!(
                "{name} deepstack layer {il} without {}",
                part(missing)
            )));
        }
        let norm = r.norm(&part("norm"), 4 * e)?;
        let mlp = r.merger(&part("fc1"), &part("fc2"), 4 * e)?;
        // `n_mmproj_embd` is `mm_1_b->ne[0] * (1 + n_deepstack_layers)`:
        // a deepstack row of another width would be read at the wrong
        // offsets.
        if mlp.fc2.w.rows() != out {
            return Err(invalid(format!(
                "{} writes {} values, the merger {out}",
                part("fc2.weight"),
                mlp.fc2.w.rows()
            )));
        }
        deepstack.push(Deepstack {
            layer: il,
            norm,
            mlp,
        });
    }
    r.refuse_unread(name)?;
    Ok(Qwen3VlVision {
        hparams: hp,
        patch,
        patch_bias,
        pos_embd,
        pre_ln,
        layers,
        post_ln,
        merger,
        deepstack,
    })
}
