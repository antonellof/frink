//! The Pixtral vision encoder (`pixtral`: Pixtral 12B, Mistral Small 3.1
//! and 3.2), mirroring libmtmd's `tools/mtmd/models/pixtral.cpp` and
//! `mtmd-graph.cpp` (`build_inp`, `build_vit`, `build_rope_2d`) at the
//! pin (docs/plans/multimodal.md, step 7). Its own graph upstream, its
//! own file here (ADR 0003): the loader's Pixtral arm and the encoder,
//! built from the blocks the other towers use ([`super::graph`]) and
//! written once against [`VisionOps`].
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) (+ patch_embd.bias)  (raster order)
//! inpL  = pre_ln(inp)                                 (RMS, when present)
//! per block il:
//!   cur   = ln1(inpL)                                             (RMS)
//!   Q,K,V = W cur (+ b), each turned by the 2D RoPE at the patch's
//!           (row, column): the row on dims [0, d/2), the column on
//!           [d/2, d) at the odd frequencies (build_rope_2d)
//!   cur   = attn_out(softmax(Q K^T / sqrt(d_head)) V) + inpL
//!   inpL  = cur + ffn_down(silu(ffn_gate(ln2(cur))) * ffn_up(ln2(cur)))
//! inpL  = post_ln(inpL)                                    (when present)
//! with mm.patch_merger (Mistral Small 3.1):
//!   cur = rms_norm(inpL) * mm.input_norm
//!   cur = im2col of the patch grid by n_merge: each merged token the
//!         n_merge^2 patches' channels, channel-major (torch's unfold)
//!   cur = mm.patch_merger cur
//! cur   = mm.2 gelu(mm.1 cur (+ b)) (+ b)        (LlavaMultiModalProjector)
//! out   = the rows of the merged grid, v.token_embd.img_break after each
//!         row but the last
//! ```
//!
//! What ggml rounds, this rounds: the image to f16 in `im2col`, K and V
//! to f16 before flash attention, the GELU through its f16 table, an F16
//! weight's activations to f16. `build_mm`'s `GGML_PREC_BF16` accumulator
//! hint changes nothing on the CPU (`ggml-cpu` accumulates in f32). On
//! Metal the grid is read back for the merger's im2col (a gather, so
//! exact) and for the `[IMG_BREAK]` rows; the rest runs on the device.

use super::backend::{Host, Tap, VisionOps};
use super::config::{
    invalid, refused, Arm, BlockFfn, FfnOp, MergerMlp, MmprojError, Qkv, VisionHparams, VisionLayer,
};
use super::graph::{conv_patches, BlockInputs};
use super::ops::{Linear, Matrix, Norm, NormKind, VisionRope};
use super::preprocess::{NormalizedImage, Resize, SmartResize};
use super::projector::Projector;
use super::reader::{u32_key, Reader};

use frink_gguf::{GgufFile, TensorSource};

/// Mistral Small 3.1's patch merger: an RMS norm over each patch, then
/// one product over each `n_merge` by `n_merge` window's patches.
#[derive(Debug, Clone)]
pub struct PatchMerger {
    /// `mm.input_norm.weight`.
    pub norm: Norm,
    /// `mm.patch_merger.weight`: `[out, n_embd * n_merge^2]`, no bias.
    pub proj: Linear,
}

/// A loaded `pixtral` mmproj.
#[derive(Debug, Clone)]
pub struct PixtralVision {
    pub hparams: VisionHparams,
    /// `v.patch_embd.weight`, `[n_embd, 3 * p * p]`.
    pub patch: Matrix,
    /// `v.patch_embd.bias`, added when present (`build_inp`).
    pub patch_bias: Option<Vec<f32>>,
    pub pre_ln: Option<Norm>,
    pub layers: Vec<VisionLayer>,
    pub post_ln: Option<Norm>,
    /// Present in Mistral Small 3.1 and 3.2, absent in Pixtral 12B.
    pub merger: Option<PatchMerger>,
    /// `mm.1`, GELU, `mm.2`, each bias optional.
    pub mlp: MergerMlp,
    /// `v.token_embd.img_break`: the text model's `[IMG_BREAK]` row.
    pub img_break: Vec<f32>,
}

impl PixtralVision {
    /// The width of one image embedding (`n_mmproj_embd`, `mm.2`'s
    /// `ne[1]`): the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.mlp.fc2.w.rows()
    }

    /// The patch grid of a preprocessed image, `(across, down)`: whole
    /// `n_merge` windows of patches on both sides (the preprocessor
    /// aligns to `patch_size * n_merge`).
    pub fn grid(&self, img: &NormalizedImage) -> Result<(usize, usize), MmprojError> {
        let hp = &self.hparams;
        let align = hp.patch_size * hp.n_merge;
        if img.width == 0
            || img.height == 0
            || !img.width.is_multiple_of(align)
            || !img.height.is_multiple_of(align)
        {
            return Err(invalid(format!(
                "pixtral image {}x{} is not a multiple of {align} on both sides",
                img.width, img.height
            )));
        }
        Ok((img.width / hp.patch_size, img.height / hp.patch_size))
    }

    /// The merged grid, `(across, down)`.
    pub fn merged_grid(&self, img: &NormalizedImage) -> Result<(usize, usize), MmprojError> {
        let (px, py) = self.grid(img)?;
        Ok((px / self.hparams.n_merge, py / self.hparams.n_merge))
    }

    /// The rows an image becomes (`n_output_tokens`,
    /// `mtmd-model.cpp:5231-5241`): every merged token, and one
    /// `[IMG_BREAK]` per row of them but the last.
    pub fn n_tokens(&self, img: &NormalizedImage) -> Result<usize, MmprojError> {
        let (nx, ny) = self.merged_grid(img)?;
        Ok(nx * ny + ny - 1)
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image, on the host CPU: [`Self::n_tokens`] rows of
    /// [`Self::n_embd_out`].
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::none())
    }

    /// [`Self::encode`], handing `tap` each block's intermediates under
    /// libmtmd's names ([`super::graph`]), then `merged` and `projected`.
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
        let (e, p) = (hp.n_embd, hp.patch_size);
        let (px, py) = self.grid(img)?;
        let n = px * py;
        let order: Vec<usize> = (0..n).collect();
        let mut inp = conv_patches(
            b,
            std::slice::from_ref(&self.patch),
            p,
            img,
            (px, py),
            &order,
        )?;
        if let Some(bias) = &self.patch_bias {
            b.add_rows(&mut inp, bias)?;
        }
        let mut inp_l = match &self.pre_ln {
            Some(ln) => b.norm(ln, &inp, e, hp.eps, hp.norm)?,
            None => inp,
        };

        // `pos_h` and `pos_w` (`mtmd-subcontext.cpp:1973-1990`): patch
        // `i` at row `i / px`, column `i % px`.
        let rope = VisionRope::two_d(hp.d_head);
        let positions: Vec<(usize, usize)> = (0..n).map(|i| (i / px, i % px)).collect();
        let table = b.rope_table(&rope, &positions)?;
        let inputs = BlockInputs {
            hp,
            n,
            rope: Some((&rope, &table)),
            window_ends: None,
        };
        for (il, layer) in self.layers.iter().enumerate() {
            inp_l = layer.forward(b, &inp_l, &inputs, il, tap)?;
        }
        if let Some(ln) = &self.post_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }

        let k = hp.n_merge;
        let (nx, ny) = (px / k, py / k);
        let merged = match &self.merger {
            Some(m) => {
                let normed = b.norm(&m.norm, &inp_l, e, hp.eps, NormKind::Rms)?;
                let grid = b.download(normed)?;
                let cols = b.upload(unfold(&grid, (px, py), k, e))?;
                b.linear(&m.proj, &cols, nx * ny)?
            }
            None => inp_l,
        };
        tap.emit(b, || "merged".to_string(), &merged)?;
        let out = self.mlp.forward(b, &merged, nx * ny)?;
        tap.emit(b, || "projected".to_string(), &out)?;
        let rows = b.download(out)?;
        Ok(with_breaks(&rows, (nx, ny), &self.img_break))
    }
}

/// The merger's `ggml_im2col` of the `px` by `py` grid (rows of `e`,
/// raster order) viewed as an `e`-channel image, a `k` by `k` kernel at
/// stride `k`: one row per window in raster order, each the window's
/// values channel-major, `c * k * k + ky * k + kx` (`ggml-cpu`'s
/// `im2col_f32` index, torch's `unfold`).
pub fn unfold(grid: &[f32], (px, py): (usize, usize), k: usize, e: usize) -> Vec<f32> {
    let (nx, ny) = (px / k, py / k);
    let kk = k * k;
    let mut out = vec![0f32; nx * ny * e * kk];
    for oy in 0..ny {
        for ox in 0..nx {
            let dst = &mut out[(oy * nx + ox) * e * kk..][..e * kk];
            for ky in 0..k {
                for kx in 0..k {
                    let src = ((oy * k + ky) * px + ox * k + kx) * e;
                    for c in 0..e {
                        dst[c * kk + ky * k + kx] = grid[src + c];
                    }
                }
            }
        }
    }
    out
}

/// The merged grid's rows with `brk` after each row of `nx` but the last
/// (`pixtral.cpp:65-84`: the grid viewed `[n_embd, nx, ny]`, the break
/// concatenated to every row, the last one cut off).
pub fn with_breaks(rows: &[f32], (nx, ny): (usize, usize), brk: &[f32]) -> Vec<f32> {
    let w = brk.len();
    let mut out = Vec::with_capacity((nx * ny + ny.saturating_sub(1)) * w);
    for (y, row) in rows.chunks_exact(nx * w).take(ny).enumerate() {
        out.extend_from_slice(row);
        if y + 1 < ny {
            out.extend_from_slice(brk);
        }
    }
    out
}

/// The encoder patches `mtmd-model.cpp`'s `set_default_max_patches`
/// caps an image at (`default_max_patches`, Qwen-VL's 46 by 46 merged
/// tokens).
const DEFAULT_MAX_PATCHES: usize = 46 * 46 * 4;

/// The Pixtral arm of `load_hparams` (`mtmd-model.cpp:496-528`): the
/// merge from `clip.vision.spatial_merge_size` (1 when absent, the
/// original Pixtral), `set_limit_image_tokens(8, 1024)` and
/// `set_default_max_patches`, the bicubic `dyn_size` preprocessor with
/// the default `PAD_CEIL` and `std::round`. The longest-edge preprocessor
/// (`clip.vision.preproc_image_size`, which only the Nemotron embedding
/// conversion writes) is another preprocessor, refused by name.
pub(super) fn arm(
    file: &impl TensorSource,
    patch_size: usize,
    d_head: usize,
) -> Result<Arm, MmprojError> {
    // `build_rope_2d`: two NORM ropes of `d_head / 2` dims, each an even
    // count (`ggml_rope_ext` asserts `n_dims % 2 == 0`).
    if !d_head.is_multiple_of(4) {
        return Err(invalid(format!(
            "vision head width {d_head}: the 2D RoPE turns d_head / 2 dims per axis"
        )));
    }
    if let Some(edge) = u32_key(file, "clip.vision.preproc_image_size")? {
        return Err(refused(format!(
            "pixtral with clip.vision.preproc_image_size = {edge} (the longest-edge preprocessor)"
        )));
    }
    let n_merge = u32_key(file, "clip.vision.spatial_merge_size")?.unwrap_or(1);
    if n_merge == 0 {
        return Err(invalid("pixtral spatial_merge_size 0"));
    }
    let patch_area = patch_size * patch_size * n_merge * n_merge;
    let mut min_pixels = 8 * patch_area;
    let mut max_pixels = 1024 * patch_area;
    // `set_default_max_tokens(default_max_patches / n_merge^2)`.
    let cap = DEFAULT_MAX_PATCHES / (n_merge * n_merge) * patch_area;
    if max_pixels > cap {
        max_pixels = cap;
    }
    min_pixels = min_pixels.min(max_pixels);
    Ok(Arm {
        norm: NormKind::Rms,
        window: None,
        n_merge,
        resize: Resize::SmartLetterbox(SmartResize {
            align: patch_size * n_merge,
            min_pixels,
            max_pixels,
            round_half_even: false,
        }),
    })
}

/// `load_tensors` for `PROJECTOR_TYPE_PIXTRAL` (`mtmd-model.cpp:2587-2598`
/// and the common ViT tensors), with the graph's own requirements made
/// load-time errors. Everything else a file carries is a weight this
/// graph would not place, refused by name.
pub(super) fn load_pixtral(file: &GgufFile) -> Result<PixtralVision, MmprojError> {
    let projector = Projector::Pixtral;
    let name = projector.name();
    let hp = super::config::hparams(file, projector)?;
    let (e, p) = (hp.n_embd, hp.patch_size);
    let attn = hp.n_head * hp.d_head;
    let mut r = Reader::new(file);

    if r.has("v.class_embd") {
        return Err(refused(format!("{name} with v.class_embd")));
    }
    let patch = r.patch_kernel("v.patch_embd.weight", e, 3 * p * p)?;
    let patch_bias = r.vector("v.patch_embd.bias", e)?;
    let pre_ln = r
        .has("v.pre_ln.weight")
        .then(|| r.norm("v.pre_ln", e))
        .transpose()?;
    let post_ln = r
        .has("v.post_ln.weight")
        .then(|| r.norm("v.post_ln", e))
        .transpose()?;

    // `hparams` admits only `clip.use_silu` for Pixtral, which the
    // converter writes for `hidden_act = silu`, with the gate.
    debug_assert_eq!(hp.ffn_op, FfnOp::Silu);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        let b = format!("v.blk.{il}");
        let fused = format!("{b}.attn_qkv.weight");
        if r.has(&fused) {
            return Err(refused(format!(
                "{name} with a fused QKV projection ({fused})"
            )));
        }
        let gate = format!("{b}.ffn_gate");
        if !r.has(&format!("{gate}.weight")) {
            return Err(refused(format!(
                "{name} without {gate}.weight (an ungated FFN_SILU)"
            )));
        }
        let ln1 = r.norm(&format!("{b}.ln1"), e)?;
        // `build_vit` adds each of `q_b`, `k_b`, `v_b`, `o_b` only when
        // present; the converter writes none for Pixtral.
        let qkv = Qkv::Split {
            q: r.linear(&format!("{b}.attn_q"), attn, e, false)?,
            k: r.linear(&format!("{b}.attn_k"), attn, e, false)?,
            v: r.linear(&format!("{b}.attn_v"), attn, e, false)?,
        };
        let o = r.linear(&format!("{b}.attn_out"), e, attn, false)?;
        let ln2 = r.norm(&format!("{b}.ln2"), e)?;
        // Pixtral is not in the legacy up/down swap's list
        // (`mtmd-model.cpp:1838-1853`).
        let up = r.linear(&format!("{b}.ffn_up"), hp.n_ff, e, false)?;
        let down = r.linear(&format!("{b}.ffn_down"), e, hp.n_ff, false)?;
        let gate = r.linear(&gate, hp.n_ff, e, false)?;
        layers.push(VisionLayer {
            ln1,
            qkv,
            o,
            ln2,
            up,
            ffn: BlockFfn::SwiGlu { gate },
            down,
        });
    }

    // `if (model.mm_patch_merger_w)`: the merger runs when its weight is
    // there, and then multiplies by `mm.input_norm.weight` unchecked. With
    // no merger the graph emits every patch while `n_output_tokens`
    // divides by `n_merge`: a merge above 1 without one is a file whose
    // rows and count disagree upstream.
    let merger_name = "mm.patch_merger.weight";
    let k = hp.n_merge;
    let merger = if r.has(merger_name) {
        let out = r.dim(merger_name, 1)?;
        let norm = Norm {
            w: Some(r.required_vector("mm.input_norm.weight", e)?),
            b: None,
        };
        let proj = Linear {
            w: r.required_matrix(merger_name, out, e * k * k)?,
            b: None,
        };
        Some(PatchMerger { norm, proj })
    } else if k > 1 {
        return Err(refused(format!(
            "{name} with spatial_merge_size {k} and no {merger_name}"
        )));
    } else {
        None
    };
    let merged_w = merger.as_ref().map_or(e, |m| m.proj.w.rows());
    let hidden = r.dim("mm.1.weight", 1)?;
    let out = r.dim("mm.2.weight", 1)?;
    let mlp = MergerMlp {
        fc1: r.linear("mm.1", hidden, merged_w, false)?,
        fc2: r.linear("mm.2", out, hidden, false)?,
    };
    // Required by the loader (`get_tensor(TN_TOK_IMG_BREAK)`), and
    // concatenated to rows of `mm.2`'s width.
    let img_break = r.required_vector("v.token_embd.img_break", out)?;
    r.refuse_unread(name)?;
    Ok(PixtralVision {
        hparams: hp,
        patch,
        patch_bias,
        pre_ln,
        layers,
        post_ln,
        merger,
        mlp,
        img_break,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The merger's im2col over a 4 by 2 grid of two channels, windows of
    /// 2: each merged row holds its window's first channel (rows then
    /// columns), then its second. A patch-major order (channels
    /// interleaved) or a column-major window gives other rows.
    #[test]
    fn the_merger_unfolds_each_window_channel_major() {
        // Patch (y, x) has channels (10y + x, -(10y + x)).
        let grid: Vec<f32> = (0..2)
            .flat_map(|y| (0..4).flat_map(move |x| [(10 * y + x) as f32, -((10 * y + x) as f32)]))
            .collect();
        let out = unfold(&grid, (4, 2), 2, 2);
        assert_eq!(
            out,
            [
                0.0, 1.0, 10.0, 11.0, -0.0, -1.0, -10.0, -11.0, // window (0, 0)
                2.0, 3.0, 12.0, 13.0, -2.0, -3.0, -12.0, -13.0, // window (0, 1)
            ]
        );
    }

    /// A 2 by 3 grid gets a break after its first two rows, not after the
    /// last: 6 + 2 rows.
    #[test]
    fn a_break_follows_every_row_but_the_last() {
        let rows: Vec<f32> = (0..6).map(|v| v as f32).collect();
        assert_eq!(
            with_breaks(&rows, (2, 3), &[9.0]),
            [0.0, 1.0, 9.0, 2.0, 3.0, 9.0, 4.0, 5.0]
        );
        assert_eq!(with_breaks(&[1.0, 2.0], (2, 1), &[9.0]), [1.0, 2.0]);
    }
}
