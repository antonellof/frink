//! The LLaVA vision encoder (`mlp`: LLaVA 1.5, LLaVA 1.6 and the
//! checkpoints that share the projector, Yi-VL's normed form included), mirroring
//! libmtmd's `tools/mtmd/models/llava.cpp` at the pin
//! (docs/plans/multimodal.md, step 7). Its own graph upstream, its own
//! file here (ADR 0003): the loader's `mlp` arm and the encoder, built
//! from the blocks the other towers use ([`super::graph`]) and written
//! once against [`VisionOps`].
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) (+ patch_embd.bias)  (raster order)
//! inp   = inp, then class_embd as the LAST row             (when present)
//! inp   = inp + position_embd                  (row i at position i)
//! inpL  = pre_ln(inp)                                      (when present)
//! per block il below the feature layer:
//!   cur   = ln1(inpL)                                        (LayerNorm)
//!   Q,K,V = W cur (+ b), no rotation
//!   cur   = attn_out(softmax(Q K^T / sqrt(d_head)) V) + inpL
//!   inpL  = cur + fc2(act(fc1(ln2(cur))))  (act: quick GELU, or GELU)
//! inpL  = post_ln(inpL)                                    (when present)
//! cur   = rows 1 ..= n_patches of inpL with a class token, else all
//! out   = mm.2 gelu(mm.0 cur + b) + b
//!   or    ln(mm.3 gelu(ln(mm.0 cur + b) * mm.1 + b) + b) * mm.4 + b
//!                                          (mm.3 in the file: Yi-VL)
//! ```
//!
//! **The class token.** `ggml_concat(inp, class_embedding, 1)` puts it
//! after the patches (`llava.cpp:36`), while the `patches` input still
//! skips row 0 as if it came first (`mtmd-subcontext.cpp:2107-2114`). So
//! at the pin the first patch is dropped, the class row is projected in
//! the last place, and every patch is one position earlier than in the
//! Hugging Face model, which puts the class token first. This follows
//! libmtmd, the oracle (ADR 0001), and the goldens hold it.
//!
//! **LLaVA 1.6** is the same tower in a file with
//! `clip.vision.image_grid_pinpoints`, the sizes an image may be cut at.
//! An image over a tile on either side becomes an overview, stretched to
//! one tile, and the tiles of the best pinpoint
//! ([`TileRule::Pinpoints`]), letterboxed on black; each is encoded alone
//! and all its rows are kept. The paper's unpadding and its row-end
//! `image_newline` are not in the pin's graph: the loader reads
//! `v.image_newline`, no `mlp` graph uses it, and the script writes it
//! under a name the loader does not look up ([`UNUSED`]).
//!
//! What ggml rounds, this rounds: the image to f16 in `im2col`, K and V
//! to f16 before flash attention, both GELUs through their f16 tables, an
//! F16 weight's activations to f16. On Metal the rows are read back where
//! the class token joins them and where the projector's are picked.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, Arm, MergerMlp, MmprojError, VisionHparams, VisionLayer};
use super::graph::{conv_patches, BlockInputs};
use super::image::MAX_PIXELS;
use super::ops::{Matrix, Norm, NormKind};
use super::preprocess::{NormalizedImage, Resample, Resize};
use super::projector::Projector;
use super::reader::{BlockShape, Reader};
use super::tiles::{TileResize, TileRule, MAX_RESIZE_SIDE};

use frink_gguf::{GgufFile, GgufValue, TensorSource};

/// `hparams.image_pad_color` for `mlp` (`mtmd-model.cpp`'s arm): CLIP's
/// mean colour, which LLaVA 1.5's `expand2square` pads with.
pub const PAD_COLOR: [u8; 3] = [122, 116, 104];

/// The learned row-end embedding, under the loader's name and the
/// conversion script's. No `mlp` graph at the pin reads either, so a file
/// with one encodes as it would without.
const UNUSED: [&str; 2] = ["v.image_newline", "model.image_newline"];

/// What follows the tower's rows.
#[derive(Debug, Clone)]
pub enum LlavaProjector {
    /// `PROJECTOR_TYPE_MLP`: `mm.0`, GELU, `mm.2`.
    Mlp(MergerMlp),
    /// `PROJECTOR_TYPE_MLP_NORM`, which the loader picks when the file
    /// has `mm.3.weight`: `mm.0`, LayerNorm `mm.1`, GELU, `mm.3`,
    /// LayerNorm `mm.4` (Yi-VL).
    MlpNorm {
        mlp: MergerMlp,
        mid_norm: Norm,
        out_norm: Norm,
    },
}

impl LlavaProjector {
    fn mlp(&self) -> &MergerMlp {
        match self {
            Self::Mlp(mlp) | Self::MlpNorm { mlp, .. } => mlp,
        }
    }
}

/// A loaded `mlp` mmproj.
#[derive(Debug, Clone)]
pub struct LlavaVision {
    pub hparams: VisionHparams,
    /// `v.patch_embd.weight`, `[n_embd, 3 * p * p]`.
    pub patch: Matrix,
    /// `v.patch_embd.bias`, added when present (`build_inp`).
    pub patch_bias: Option<Vec<f32>>,
    /// `v.class_embd`: CLIP's class token, absent in SigLIP towers.
    pub class_embd: Option<Vec<f32>>,
    /// `v.position_embd.weight`: a row per patch, then the class token's.
    pub pos_embd: Vec<f32>,
    pub pre_ln: Option<Norm>,
    /// The blocks that run: those below the feature layer. The file's
    /// later ones are read, as upstream reads them, and dropped.
    pub layers: Vec<VisionLayer>,
    pub post_ln: Option<Norm>,
    pub projector: LlavaProjector,
}

impl LlavaVision {
    /// The width of one image embedding (`n_mmproj_embd`, `mm.2`'s or
    /// `mm.3`'s rows): the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.projector.mlp().fc2.w.rows()
    }

    /// Patches a side of the square image: what the convolution fits,
    /// its remainder dropped (a 384-pixel SigLIP in patches of 14 has
    /// 27). An image is `side()^2` rows, with a class token or without.
    pub fn side(&self) -> usize {
        self.hparams.resize.square_side() / self.hparams.patch_size
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image: `side()^2` rows of [`Self::n_embd_out`], on the host CPU.
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::none())
    }

    /// [`Self::encode`], handing `tap` each intermediate: `pos_embed`,
    /// then each block's as [`super::graph`] names them, then `patches`
    /// (the rows the projector takes).
    pub fn encode_tapped(
        &self,
        img: &NormalizedImage,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::new(tap))
    }

    /// The tower on backend `b` ([`VisionOps`]).
    pub fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        img: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<Vec<f32>, MmprojError> {
        let hp = &self.hparams;
        let (e, side) = (hp.n_embd, self.side());
        let square = hp.resize.square_side();
        if img.width != square || img.height != square {
            return Err(invalid(format!(
                "mlp image {}x{}: the preprocessor makes it {square} square",
                img.width, img.height
            )));
        }
        let n_patches = side * side;
        let order: Vec<usize> = (0..n_patches).collect();
        let mut inp = conv_patches(
            b,
            std::slice::from_ref(&self.patch),
            hp.patch_size,
            img,
            (side, side),
            &order,
        )?;
        if let Some(bias) = &self.patch_bias {
            b.add_rows(&mut inp, bias)?;
        }
        let mut n = n_patches;
        if let Some(class) = &self.class_embd {
            let mut rows = b.download(inp)?;
            rows.extend_from_slice(class);
            inp = b.upload(rows)?;
            n += 1;
        }
        let pos = b.upload(self.pos_embd.clone())?;
        b.add(&mut inp, &pos)?;
        tap.emit(b, || "pos_embed".to_string(), &inp)?;

        let mut inp_l = match &self.pre_ln {
            Some(ln) => b.norm(ln, &inp, e, hp.eps, hp.norm)?,
            None => inp,
        };
        let inputs = BlockInputs::<B::Rope> {
            hp,
            n,
            rope: None,
            window_ends: None,
        };
        for (il, layer) in self.layers.iter().enumerate() {
            inp_l = layer.forward(b, &inp_l, &inputs, il, tap)?;
        }
        if let Some(ln) = &self.post_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }

        // `patches[i] = i + 1` with a class token (the module docs).
        let rows = if self.class_embd.is_some() {
            let mut all = b.download(inp_l)?;
            all.drain(..e);
            b.upload(all)?
        } else {
            inp_l
        };
        tap.emit(b, || "patches".to_string(), &rows)?;
        let out = match &self.projector {
            LlavaProjector::Mlp(mlp) => mlp.forward(b, &rows, n_patches)?,
            LlavaProjector::MlpNorm {
                mlp,
                mid_norm,
                out_norm,
            } => {
                let w = mlp.fc1.w.rows();
                let hidden = b.linear(&mlp.fc1, &rows, n_patches)?;
                let mut hidden = b.norm(mid_norm, &hidden, w, hp.eps, NormKind::Layer)?;
                b.gelu(&mut hidden)?;
                let out = b.linear(&mlp.fc2, &hidden, n_patches)?;
                b.norm(out_norm, &out, self.n_embd_out(), hp.eps, NormKind::Layer)?
            }
        };
        b.download(out)
    }
}

/// The `mlp` arm of `load_hparams` (`mtmd-model.cpp:297-316`) and of
/// `init_vision` (`mtmd.cpp:1053-1067`): the fixed square, bicubic,
/// `PAD_CEIL` on [`PAD_COLOR`], or for a file with
/// `image_grid_pinpoints` (LLaVA 1.6) the tiling preprocessor.
pub(super) fn arm(
    file: &impl TensorSource,
    image_size: usize,
    patch_size: usize,
) -> Result<Arm, MmprojError> {
    if image_size < patch_size {
        return Err(invalid(format!(
            "mlp with an image of {image_size} in patches of {patch_size}"
        )));
    }
    let grids = pinpoints(file, image_size)?;
    Ok(Arm {
        norm: NormKind::Layer,
        window: None,
        n_merge: 1,
        resize: if grids.is_empty() {
            Resize::Letterbox {
                side: image_size,
                filter: Resample::Bicubic,
                pad: PAD_COLOR,
            }
        } else {
            Resize::Tiles(TileResize {
                side: image_size,
                rule: TileRule::Pinpoints(grids),
            })
        },
    })
}

/// `clip.vision.image_grid_pinpoints`, pairs of `(width, height)` pixels
/// (`mtmd-model.cpp:223-237`), as grids of `(columns, rows)` tiles of
/// `side`; none when the key is absent or empty.
///
/// Upstream takes any pair. One that is not whole tiles it cuts into
/// smaller tiles at the right and bottom edges, beside a grid counted
/// without them, which its tokenizer then asserts against
/// (`mtmd.cpp:2122`): refused here by name, as is one past what an image
/// may be resized to or past the most pixels frink decodes.
fn pinpoints(file: &impl TensorSource, side: usize) -> Result<Vec<(usize, usize)>, MmprojError> {
    let key = "clip.vision.image_grid_pinpoints";
    let sizes = match file.metadata(key) {
        None => return Ok(Vec::new()),
        Some(GgufValue::Array(sizes)) => sizes,
        Some(_) => return Err(invalid(format!("{key} is not an array"))),
    };
    sizes
        .chunks(2)
        .map(|pair| {
            let [Some(w), Some(h)] = [0, 1].map(|i| pair.get(i).and_then(GgufValue::as_u64)) else {
                return Err(invalid(format!(
                    "{key} {pair:?} is not a width and a height"
                )));
            };
            let whole = |v: u64| v > 0 && v.is_multiple_of(side as u64);
            if !whole(w) || !whole(h) {
                return Err(refused(format!(
                    "mlp with {key} {w}x{h}, which is not whole tiles of {side}x{side}"
                )));
            }
            let most = MAX_RESIZE_SIDE as u64;
            if w > most || h > most || w * h > MAX_PIXELS {
                return Err(refused(format!(
                    "mlp with {key} {w}x{h}: at most {MAX_RESIZE_SIDE} pixels a side and \
                     {MAX_PIXELS} in all"
                )));
            }
            Ok((w as usize / side, h as usize / side))
        })
        .collect()
}

/// `max_feature_layer` (`llava.cpp:11-32`): how many blocks run.
/// `clip.vision.feature_layer` counts hidden states, 0 the tower's input
/// and `k` block `k - 1`'s output, so layer `k` runs the first `k`
/// blocks; with no layer named (no key, an empty array, or only negative
/// values, upstream's "unset") the last block is skipped. Several layers
/// are stacked side by side by the same graph (Granite Vision's
/// `embedding_stack`): refused.
fn blocks_to_run(file: &impl TensorSource, n_layer: usize) -> Result<usize, MmprojError> {
    let key = "clip.vision.feature_layer";
    let layers = match file.metadata(key) {
        None => &[][..],
        Some(GgufValue::Array(v)) => &v[..],
        Some(_) => return Err(invalid(format!("{key} is not an array"))),
    };
    if layers.len() > 1 {
        return Err(refused(format!(
            "mlp with {} vision feature layers ({key}) stacked",
            layers.len()
        )));
    }
    match layers.first().and_then(GgufValue::as_u64) {
        // `hparams` refused one past `n_layer`.
        Some(layer) => Ok(layer as usize),
        None => n_layer
            .checked_sub(1)
            .ok_or_else(|| invalid("mlp tower with no blocks")),
    }
}

/// `load_tensors` for `PROJECTOR_TYPE_MLP` (`mtmd-model.cpp:2008-2030`
/// and the common ViT tensors), with the graph's own requirements made
/// load-time errors. Everything else a file carries is a weight this
/// graph would not place, refused by name, but for [`UNUSED`].
pub(super) fn load_llava(file: &GgufFile) -> Result<LlavaVision, MmprojError> {
    let projector = Projector::Mlp;
    let hp = super::config::hparams(file, projector)?;
    let run = blocks_to_run(file, hp.n_layer)?;
    let (e, p) = (hp.n_embd, hp.patch_size);
    let side = hp.resize.square_side() / p;
    let mut r = Reader::new(file);

    let patch = r.patch_kernel("v.patch_embd.weight", e, 3 * p * p)?;
    let patch_bias = r.vector("v.patch_embd.bias", e)?;
    let class_embd = r.vector("v.class_embd", e)?;
    let n_pos = side * side + usize::from(class_embd.is_some());
    let pos_embd = r.row_table("v.position_embd.weight", n_pos, e)?;
    let pre_ln = r
        .has("v.pre_ln.weight")
        .then(|| r.norm("v.pre_ln", e))
        .transpose()?;
    let post_ln = r
        .has("v.post_ln.weight")
        .then(|| r.norm("v.post_ln", e))
        .transpose()?;
    // The graph adds each of `q_b`, `k_b`, `v_b` only when present; the
    // legacy naming swap lists `mlp`, and its script always needs it.
    let mut layers = r.vit_blocks(
        &hp,
        BlockShape {
            fused_qkv: false,
            qkv_bias_required: false,
            legacy_ffn_swap: true,
            qk_norm_and_layer_scale: false,
        },
    )?;
    layers.truncate(run);

    let projector_mlp = if r.has("mm.3.weight") {
        let mlp = r.merger("mm.0", "mm.3", e)?;
        let (mid, out) = (mlp.fc1.w.rows(), mlp.fc2.w.rows());
        LlavaProjector::MlpNorm {
            mid_norm: r.required_norm("mm.1", mid)?,
            out_norm: r.required_norm("mm.4", out)?,
            mlp,
        }
    } else {
        LlavaProjector::Mlp(r.merger("mm.0", "mm.2", e)?)
    };
    UNUSED.iter().for_each(|name| r.ignore(name));
    r.refuse_unread(projector.name())?;
    Ok(LlavaVision {
        hparams: hp,
        patch,
        patch_bias,
        class_embd,
        pos_embd,
        pre_ln,
        layers,
        post_ln,
        projector: projector_mlp,
    })
}
