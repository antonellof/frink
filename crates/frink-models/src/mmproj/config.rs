//! An mmproj GGUF read into a typed vision tower: the `clip.*` keys
//! `mtmd-model.cpp`'s `load_hparams` reads for the projector, and the
//! `v.*` / `mm.*` tensors its `load_tensors` takes, at the pin.
//!
//! Two projectors load, into one tower (`models/qwen2vl.cpp` builds
//! both upstream): `qwen2vl_merger` and `qwen2.5vl_merger`, whose
//! differences are parameters of [`VisionHparams`] (the norm kind, the
//! block FFN, window attention) and of [`VisionLayer`] (the gate).
//!
//! Everything this build does not encode stops here, by name
//! (ADR 0002): another projector type, a key that would change the
//! graph into one not built (window attention on Qwen2-VL, a GELU or
//! ungated FFN on Qwen2.5-VL, GQA), a quantized weight, or a tensor the
//! graph would read and this build would not. Keys that are dead for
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
    /// `NORM_TYPE_RMS` for Qwen2.5-VL, `NORM_TYPE_NORMAL` for Qwen2-VL:
    /// the graph picks it by projector, not by a key.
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
    /// `silu(gate(x)) * up(x)`.
    SwiGlu { gate: Linear },
}

/// One ViT block's tensors.
#[derive(Debug, Clone)]
pub struct VisionLayer {
    pub ln1: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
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
    pub mm0: Linear,
    pub mm2: Linear,
}

impl Qwen2VlVision {
    /// The width of one image embedding: the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.mm2.w.rows()
    }
}

/// A loaded mmproj, one variant per served tower.
#[derive(Debug, Clone)]
pub enum VisionTower {
    /// `qwen2vl_merger` and `qwen2.5vl_merger`
    /// ([`VisionHparams::projector`] says which).
    Qwen2Vl(Qwen2VlVision),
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

/// `load_hparams` for `PROJECTOR_TYPE_QWEN2VL` and
/// `PROJECTOR_TYPE_QWEN25VL`.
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
    let window = match (projector, wa) {
        (Projector::Qwen2Vl, Some(wa)) if wa > 0 => {
            return Err(refused(format!(
                "{name} with window attention (clip.vision.n_wa_pattern = {wa})"
            )));
        }
        (Projector::Qwen2Vl, _) => None,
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
            Projector::Qwen2Vl => NormKind::Layer,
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
            other => Err(refused(format!("mmproj weight {name} stored as {other:?}"))),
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

/// `load_tensors` for `PROJECTOR_TYPE_QWEN2VL` and `_QWEN25VL`, with
/// the graph's own requirements (`models/qwen2vl.cpp`) made load-time
/// errors.
fn load_qwen2vl(file: &GgufFile, projector: Projector) -> Result<Qwen2VlVision, MmprojError> {
    let hp = hparams(file, projector)?;
    let name = projector.name();
    let mut r = Reader {
        file,
        taken: Default::default(),
    };
    let (e, p) = (hp.n_embd, hp.patch_size);
    let attn = hp.n_head * hp.d_head;

    // The graph asserts these are absent; a class token or a patch bias
    // would be another model.
    for t in ["v.patch_embd.bias", "v.class_embd"] {
        if r.has(t) {
            return Err(refused(format!("{name} with {t}")));
        }
    }
    let patch = [
        r.required_matrix("v.patch_embd.weight", e, 3 * p * p)?,
        // `build_inp_temporal_merge` reads the second half for a still
        // image too.
        r.required_matrix("v.patch_embd.weight.1", e, 3 * p * p)?,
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
        if r.has(&format!("{b}.attn_qkv.weight")) {
            return Err(refused(format!(
                "{name} with a fused QKV projection ({b}.attn_qkv.weight)"
            )));
        }
        let gate_name = format!("{b}.ffn_gate.weight");
        match (hp.ffn_op, r.has(&gate_name)) {
            (FfnOp::GeluQuick, true) => {
                return Err(refused(format!("{name} with a gated FFN ({gate_name})")));
            }
            (FfnOp::Silu, false) => {
                return Err(refused(format!(
                    "{name} without {gate_name} (an ungated FFN_SILU)"
                )));
            }
            (FfnOp::GeluQuick, false) | (FfnOp::Silu, true) => {}
        }
        let lin = |r: &mut Reader, name: &str, rows, cols, bias_required: bool| {
            let w = r.required_matrix(&format!("{b}.{name}.weight"), rows, cols)?;
            let bias = format!("{b}.{name}.bias");
            let b = if bias_required {
                Some(r.required_vector(&bias, rows)?)
            } else {
                r.vector(&bias, rows)?
            };
            Ok::<_, MmprojError>(Linear { w, b })
        };
        let ln1 = r.norm(&format!("{b}.ln1"), e)?;
        // `ggml_add(build_mm(q_w, cur), q_b)`: the bias is not optional.
        let q = lin(&mut r, "attn_q", attn, e, true)?;
        let k = lin(&mut r, "attn_k", attn, e, true)?;
        let v = lin(&mut r, "attn_v", attn, e, true)?;
        let o = lin(&mut r, "attn_out", e, attn, false)?;
        let ln2 = r.norm(&format!("{b}.ln2"), e)?;
        // The legacy naming swap: upstream swaps up and down (and their
        // biases) when `ffn_down`'s `ne[0]` is `n_embd`.
        let down_ne0 = file
            .find_tensor(&format!("{b}.ffn_down.weight"))
            .and_then(|t| t.shape.first().copied())
            .map(|d| d as usize);
        let swapped = down_ne0 == Some(e) && r.has(&format!("{b}.ffn_up.weight"));
        let (up_name, down_name) = if swapped {
            ("ffn_down", "ffn_up")
        } else {
            ("ffn_up", "ffn_down")
        };
        let up = lin(&mut r, up_name, hp.n_ff, e, false)?;
        let down = lin(&mut r, down_name, e, hp.n_ff, false)?;
        let ffn = match hp.ffn_op {
            FfnOp::GeluQuick => BlockFfn::GeluQuick,
            FfnOp::Silu => BlockFfn::SwiGlu {
                gate: lin(&mut r, "ffn_gate", hp.n_ff, e, false)?,
            },
        };
        layers.push(VisionLayer {
            ln1,
            q,
            k,
            v,
            o,
            ln2,
            up,
            ffn,
            down,
        });
    }

    // The merger MLP: `mm.0` reads 2x2 merged patches (`4 * n_embd`),
    // `mm.2` writes the text model's width; both widths are the files'.
    let rows_of = |name: &str| {
        file.find_tensor(name)
            .and_then(|t| t.shape.get(1).copied())
            .map(|d| d as usize)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))
    };
    let hidden = rows_of("mm.0.weight")?;
    let mm0 = Linear {
        w: r.required_matrix("mm.0.weight", hidden, 4 * e)?,
        b: Some(r.required_vector("mm.0.bias", hidden)?),
    };
    let out_rows = rows_of("mm.2.weight")?;
    let mm2 = Linear {
        w: r.required_matrix("mm.2.weight", out_rows, hidden)?,
        b: Some(r.required_vector("mm.2.bias", out_rows)?),
    };

    // Anything else is a tensor this graph does not read. Upstream
    // ignores most of them; a weight we cannot place is a model we do
    // not know, so it stops here by name.
    if let Some(extra) = file
        .tensors
        .iter()
        .map(|t| t.name.as_str())
        .find(|n| !r.taken.contains(*n))
    {
        return Err(refused(format!("{name} with tensor {extra}")));
    }

    Ok(Qwen2VlVision {
        hparams: hp,
        patch,
        pre_ln,
        layers,
        post_ln,
        mm0,
        mm2,
    })
}
