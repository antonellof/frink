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
//! deepstack mergers) are its own fields.
//!
//! Everything this build does not encode stops here, by name
//! (ADR 0002): another projector type, a key that would change the
//! graph into one not built (window attention on Qwen2-VL, a GELU or
//! ungated FFN on Qwen2.5-VL, GQA), a weight in a type other than F32,
//! F16, BF16 or Q8_0 (a patch kernel other than F32 or F16), or a
//! tensor the graph would read and this build would not. Keys that are dead for
//! the served projectors upstream stay dead here (`image_grid_pinpoints`,
//! `mm_patch_merge_type`, `max_slice_nums`, the MiniCPM-V keys, and for
//! Qwen2.5-VL `clip.vision.window_size` and `wa_layer_indexes`, which
//! its loader never reads): upstream validates two of them for every
//! projector, and so does this loader.

use std::path::Path;

use half::f16;

use frink_gguf::{GgmlType, GgufFile, GgufValue, TensorSource};

use super::ops::{Linear, Matrix, Norm, NormKind};
use super::preprocess::SmartResize;
use super::projector::{classify, Projector, ProjectorVerdict};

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
}

fn refused(what: impl Into<String>) -> MmprojError {
    MmprojError::Refused(what.into())
}

fn invalid(what: impl Into<String>) -> MmprojError {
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

/// The Qwen-VL vision hyperparameters, resolved as libmtmd resolves
/// them.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionHparams {
    /// Which served projector the file names.
    pub projector: Projector,
    /// `NORM_TYPE_RMS` for Qwen2.5-VL, `NORM_TYPE_NORMAL` for Qwen2-VL
    /// and Qwen3-VL: the graph picks it by projector, not by a key.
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
    pub n_merge: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub ffn_op: FfnOp,
    /// `smart_resize`'s bounds after `set_limit_image_tokens(8, 4096)`,
    /// the file's optional pixel keys and `set_default_max_tokens(46*46)`.
    pub resize: SmartResize,
}

impl VisionHparams {
    /// `kq_scale`: `1.0f / sqrtf(d_head)`.
    pub fn kq_scale(&self) -> f32 {
        1.0 / (self.d_head as f32).sqrt()
    }
}

/// The block FFN between `up` and `down`, with the gate when it has
/// one ([`FfnOp`]).
#[derive(Debug, Clone)]
pub enum BlockFfn {
    /// `gelu_quick(up(x))`.
    GeluQuick,
    /// `gelu(up(x))` (`ggml_gelu`, the f16 table).
    Gelu,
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
    pub o: Linear,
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

fn u32_key(file: &impl TensorSource, key: &str) -> Result<Option<usize>, MmprojError> {
    match file.metadata(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| invalid(format!("{key} is not an integer"))),
    }
}

fn required_u32(file: &impl TensorSource, key: &str) -> Result<usize, MmprojError> {
    u32_key(file, key)?.ok_or_else(|| invalid(format!("missing key {key}")))
}

fn f32_array(file: &impl TensorSource, key: &str) -> Result<Vec<f32>, MmprojError> {
    match file.metadata(key) {
        None => Ok(Vec::new()),
        Some(GgufValue::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_f32()
                    .ok_or_else(|| invalid(format!("{key} holds a non-float")))
            })
            .collect(),
        Some(_) => Err(invalid(format!("{key} is not an array"))),
    }
}

/// `load_hparams` for `PROJECTOR_TYPE_QWEN2VL`, `_QWEN25VL` and
/// `_QWEN3VL` (one arm upstream).
fn hparams(file: &impl TensorSource, projector: Projector) -> Result<VisionHparams, MmprojError> {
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
    required_u32(file, "clip.vision.image_size")?;
    let patch_size = required_u32(file, "clip.vision.patch_size")?;
    if n_head == 0 || patch_size == 0 {
        return Err(invalid("head count and patch size must be positive"));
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
    if d_head == 0 || !d_head.is_multiple_of(4) {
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

    // Dead for this projector, validated for all as upstream does.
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
    // Each projector's converter writes one FFN; the others are graphs
    // this build does not run (a GELU-gated or quick-GELU-gated 2.5, a
    // GELU or SiLU Qwen2-VL).
    let ffn_op = match (projector, use_gelu, use_silu) {
        (_, true, true) => return Err(invalid("both use_gelu and use_silu are set to true")),
        (Projector::Qwen2Vl, false, false) => FfnOp::GeluQuick,
        (Projector::Qwen25Vl, false, true) => FfnOp::Silu,
        (Projector::Qwen3Vl, true, false) => FfnOp::Gelu,
        (Projector::Qwen3Vl, false, false) => {
            return Err(refused(format!(
                "{name} without clip.use_gelu (an FFN_GELU_QUICK block FFN)"
            )))
        }
        (Projector::Qwen3Vl, false, true) => {
            return Err(refused(format!("{name} with clip.use_silu (FFN_SILU)")))
        }
        (_, true, false) => return Err(refused(format!("{name} with clip.use_gelu (FFN_GELU)"))),
        (Projector::Qwen2Vl, false, true) => {
            return Err(refused(format!("{name} with clip.use_silu (FFN_SILU)")))
        }
        (Projector::Qwen25Vl, false, false) => {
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

    // The Qwen-VL arm.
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
        (Projector::Qwen2Vl | Projector::Qwen3Vl, Some(wa)) if wa > 0 => {
            return Err(refused(format!(
                "{name} with window attention (clip.vision.n_wa_pattern = {wa})"
            )));
        }
        (Projector::Qwen2Vl | Projector::Qwen3Vl, _) => None,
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

    Ok(VisionHparams {
        projector,
        norm: match projector {
            Projector::Qwen2Vl | Projector::Qwen3Vl => NormKind::Layer,
            Projector::Qwen25Vl => NormKind::Rms,
        },
        window,
        n_embd,
        n_head,
        d_head,
        n_ff,
        n_layer,
        eps,
        patch_size,
        n_merge,
        image_mean: [mean[0], mean[1], mean[2]],
        image_std: [std[0], std[1], std[2]],
        ffn_op,
        resize: SmartResize {
            align: patch_size * n_merge,
            min_pixels,
            max_pixels,
        },
    })
}

/// Reads tensors and remembers which, so the ones nobody read can be
/// refused by name.
struct Reader<'a> {
    file: &'a GgufFile,
    taken: std::collections::BTreeSet<String>,
}

/// A tensor as stored: its ggml shape (`ne`), type and bytes.
type RawTensor<'a> = (Vec<usize>, GgmlType, &'a [u8]);

impl<'a> Reader<'a> {
    fn has(&self, name: &str) -> bool {
        self.file.find_tensor(name).is_some()
    }

    /// A tensor's ggml shape (`ne`) and raw bytes, if present.
    fn raw(&mut self, name: &str) -> Result<Option<RawTensor<'a>>, MmprojError> {
        let Some(info) = self.file.find_tensor(name) else {
            return Ok(None);
        };
        self.taken.insert(name.to_string());
        let shape = info.shape.iter().map(|&d| d as usize).collect();
        Ok(Some((shape, info.dtype, self.file.tensor_bytes(name)?)))
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Option<Vec<f32>>, MmprojError> {
        let Some((shape, dtype, raw)) = self.raw(name)? else {
            return Ok(None);
        };
        if shape.iter().product::<usize>() != len {
            return Err(invalid(format!(
                "{name} has shape {shape:?}, expected {len} elements"
            )));
        }
        match dtype {
            GgmlType::F32 => Ok(Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )),
            other => Err(refused(format!("mmproj vector {name} stored as {other:?}"))),
        }
    }

    fn required_vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, MmprojError> {
        self.vector(name, len)?
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// A `[rows, cols]` matrix (ggml `ne = [cols, rows, ...]`, the
    /// trailing dims folded into the rows' width when `cols` asks).
    fn matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Matrix>, MmprojError> {
        let Some((shape, dtype, raw)) = self.raw(name)? else {
            return Ok(None);
        };
        let n: usize = shape.iter().product();
        if n != rows * cols || shape.last() != Some(&rows) {
            return Err(invalid(format!(
                "{name} has shape {shape:?}, expected {rows} rows of {cols}"
            )));
        }
        match dtype {
            GgmlType::F32 => Ok(Some(Matrix::F32 {
                rows,
                cols,
                data: raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            })),
            GgmlType::F16 => Ok(Some(Matrix::F16 {
                rows,
                cols,
                data: raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c))
                    .collect(),
            })),
            // A bf16 is an f32's top sixteen bits: widened exactly.
            GgmlType::BF16 => Ok(Some(Matrix::Bf16 {
                rows,
                cols,
                data: raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                    .collect(),
            })),
            GgmlType::Q8_0 => {
                let blocks = cols / frink_quant::Q8_0_BLOCK_ELEMS;
                if !cols.is_multiple_of(frink_quant::Q8_0_BLOCK_ELEMS)
                    || raw.len() != rows * blocks * frink_quant::Q8_0_BLOCK_BYTES
                {
                    return Err(invalid(format!(
                        "{name} is Q8_0 with rows of {cols}, not whole 32-value blocks"
                    )));
                }
                Ok(Some(Matrix::Q8_0 {
                    rows,
                    cols,
                    data: raw.to_vec(),
                }))
            }
            other => Err(refused(format!("mmproj weight {name} stored as {other:?}"))),
        }
    }

    /// A patch kernel: `ggml_conv_2d`'s im2col is F16 for an F16 or F32
    /// kernel and F32 for a BF16 one, and nothing multiplies an F16
    /// im2col by a Q8_0 kernel. The converter writes F32 or F16 whatever
    /// the `--outtype` (`MmprojModel.tensor_force_quant`), so those two
    /// are what is built; a BF16 kernel is a graph not built, refused by
    /// name, and so is a Q8_0 one (only a patch of 32 even has whole
    /// Q8_0 rows; any other is an invalid file before this).
    fn patch_kernel(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, MmprojError> {
        let m = self.required_matrix(name, rows, cols)?;
        match m {
            Matrix::F32 { .. } | Matrix::F16 { .. } => Ok(m),
            Matrix::Bf16 { .. } | Matrix::Q8_0 { .. } => Err(refused(format!(
                "mmproj patch kernel {name} stored as {}",
                m.type_name()
            ))),
        }
    }

    fn required_matrix(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix, MmprojError> {
        self.matrix(name, rows, cols)?
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    fn norm(&mut self, prefix: &str, n: usize) -> Result<Norm, MmprojError> {
        Ok(Norm {
            w: self.vector(&format!("{prefix}.weight"), n)?,
            b: self.vector(&format!("{prefix}.bias"), n)?,
        })
    }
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

impl Reader<'_> {
    /// `name` with an optional bias of `rows`, required when `bias_required`
    /// (`ggml_add(build_mm(w, cur), b)` with no null check).
    fn linear(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        bias_required: bool,
    ) -> Result<Linear, MmprojError> {
        let w = self.required_matrix(&format!("{name}.weight"), rows, cols)?;
        let bias = format!("{name}.bias");
        let b = if bias_required {
            Some(self.required_vector(&bias, rows)?)
        } else {
            self.vector(&bias, rows)?
        };
        Ok(Linear { w, b })
    }

    /// A tensor's `ne[dim]`, for a width the file decides.
    fn dim(&self, name: &str, dim: usize) -> Result<usize, MmprojError> {
        self.file
            .find_tensor(name)
            .and_then(|t| t.shape.get(dim).copied())
            .map(|d| d as usize)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    }

    /// A GELU merger MLP (`build_ffn(.., FFN_GELU)` with both biases)
    /// from `in_w` wide to whatever `fc2` writes.
    fn merger(&mut self, fc1: &str, fc2: &str, in_w: usize) -> Result<MergerMlp, MmprojError> {
        let hidden = self.dim(&format!("{fc1}.weight"), 1)?;
        let out = self.dim(&format!("{fc2}.weight"), 1)?;
        Ok(MergerMlp {
            fc1: self.linear(fc1, hidden, in_w, true)?,
            fc2: self.linear(fc2, out, hidden, true)?,
        })
    }

    /// Every tensor nobody read is a weight this graph would not place:
    /// refused by name. Upstream ignores most of them; a weight we
    /// cannot place is a model we do not know.
    fn refuse_unread(&self, name: &str) -> Result<(), MmprojError> {
        match self
            .file
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .find(|n| !self.taken.contains(*n))
        {
            Some(extra) => Err(refused(format!("{name} with tensor {extra}"))),
            None => Ok(()),
        }
    }
}

/// `load_tensors` for the Qwen-VL towers, with the graphs' own
/// requirements (`models/qwen2vl.cpp`, `models/qwen3vl.cpp`) made
/// load-time errors. What differs by projector: Qwen3-VL's QKV is fused
/// and its FFN is never swapped (upstream's legacy swap of `ffn_up` and
/// `ffn_down` lists Qwen2-VL and 2.5 only).
fn load_tower(r: &mut Reader, hp: &VisionHparams) -> Result<TowerParts, MmprojError> {
    let name = hp.projector.name();
    let (e, p) = (hp.n_embd, hp.patch_size);
    let attn = hp.n_head * hp.d_head;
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

    let mut layers = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        let b = format!("v.blk.{il}");
        let fused_name = format!("{b}.attn_qkv.weight");
        match (fused, r.has(&fused_name)) {
            (false, true) => {
                return Err(refused(format!(
                    "{name} with a fused QKV projection ({fused_name})"
                )));
            }
            (true, false) => {
                return Err(invalid(format!("missing tensor {fused_name}")));
            }
            (false, false) | (true, true) => {}
        }
        let gate_name = format!("{b}.ffn_gate.weight");
        match (hp.ffn_op, r.has(&gate_name)) {
            (FfnOp::GeluQuick | FfnOp::Gelu, true) => {
                return Err(refused(format!("{name} with a gated FFN ({gate_name})")));
            }
            (FfnOp::Silu, false) => {
                return Err(refused(format!(
                    "{name} without {gate_name} (an ungated FFN_SILU)"
                )));
            }
            (FfnOp::GeluQuick | FfnOp::Gelu, false) | (FfnOp::Silu, true) => {}
        }
        let ln1 = r.norm(&format!("{b}.ln1"), e)?;
        // `ggml_add(build_mm(q_w, cur), q_b)`: the bias is not optional
        // (nor `qkv_b` in Qwen3-VL's graph).
        let qkv = if fused {
            Qkv::Fused(r.linear(&format!("{b}.attn_qkv"), 3 * attn, e, true)?)
        } else {
            Qkv::Split {
                q: r.linear(&format!("{b}.attn_q"), attn, e, true)?,
                k: r.linear(&format!("{b}.attn_k"), attn, e, true)?,
                v: r.linear(&format!("{b}.attn_v"), attn, e, true)?,
            }
        };
        let o = r.linear(&format!("{b}.attn_out"), e, attn, false)?;
        let ln2 = r.norm(&format!("{b}.ln2"), e)?;
        // The legacy naming swap: upstream swaps up and down (and their
        // biases) when `ffn_down`'s `ne[0]` is `n_embd`, for Qwen2-VL
        // and 2.5 only.
        let swapped = !fused
            && r.dim(&format!("{b}.ffn_down.weight"), 0).ok() == Some(e)
            && r.has(&format!("{b}.ffn_up.weight"));
        let (up_name, down_name) = if swapped {
            ("ffn_down", "ffn_up")
        } else {
            ("ffn_up", "ffn_down")
        };
        let up = r.linear(&format!("{b}.{up_name}"), hp.n_ff, e, false)?;
        let down = r.linear(&format!("{b}.{down_name}"), e, hp.n_ff, false)?;
        let ffn = match hp.ffn_op {
            FfnOp::GeluQuick => BlockFfn::GeluQuick,
            FfnOp::Gelu => BlockFfn::Gelu,
            FfnOp::Silu => BlockFfn::SwiGlu {
                gate: r.linear(&format!("{b}.ffn_gate"), hp.n_ff, e, false)?,
            },
        };
        layers.push(VisionLayer {
            ln1,
            qkv,
            o,
            ln2,
            up,
            ffn,
            down,
        });
    }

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
    let mut r = Reader {
        file,
        taken: Default::default(),
    };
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
    let mut r = Reader {
        file,
        taken: Default::default(),
    };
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
