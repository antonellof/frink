//! The Muse Glimmer vision encoder (`muse-glimmer` and
//! `muse-glimmer-1.5`), mirroring libmtmd's
//! `tools/mtmd/models/muse-glimmer.cpp`, its inputs
//! (`mtmd-subcontext.cpp`'s arm) and `mtmd-graph.cpp` (`build_vit`,
//! `build_rope_2d`) at the pin (docs/plans/multimodal.md, step 7). Its
//! own graph upstream, its own file here (ADR 0003), built from the
//! blocks the other towers use ([`super::graph`]) and written once
//! against [`VisionOps`].
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) (+ conv2d(patch_embd.weight.1, img))
//! inp   = inp + position_embd, resized to the patch grid at pixel centres
//! inp   = inp in window order: windows of `side` by `side` patches (the
//!         table's side), raster order inside and between
//! inpL  = pre_ln(inp)
//! per block il:
//!   cur   = ln1(inpL)                                        (LayerNorm)
//!   Q,K,V = W cur + b, Q and K turned by the 2D RoPE: the column (from
//!           1) on dims [0, d/2), the row (from 1) on [d/2, d), both at
//!           the same frequencies
//!   cur   = attn_out(attention(Q, K, V)) + inpL, within the window but
//!           for every fourth block and the last
//!   inpL  = cur + ffn_down(gelu_erf(ffn_up(ln2(cur))))
//! inpL  = post_ln(inpL), back in raster order
//! cur   = each n_merge by n_merge block's patches, channel-major
//! out   = mm.2 gelu_erf(mm.1 gelu_erf(mm.0 cur))              (no bias)
//! ```
//!
//! The two versions differ in one thing for a still image: 1.0 lays the
//! position table with its width and height exchanged
//! (`swap_pos_wh`), so on an image that is not square its rows are
//! another resize of the table. 1.5's other changes are video's (two
//! frames through the two patch kernels, a 2 by 2 pool), which this
//! build does not take. A file converted before the kernels were split
//! has their sum as its one kernel, for a still image the same product.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, Arm, MmprojError, PositionTable, VisionHparams, VisionLayer};
use super::graph::{conv_patches, BlockInputs};
use super::ops::{interpolate_bilinear, GridAlign, Linear, Matrix, Norm, NormKind, VisionRope};
use super::pixtral::unfold;
use super::preprocess::{CellResize, NormalizedImage, Resize};
use super::projector::Projector;
use super::reader::{u32_key, BlockShape, Reader};

use frink_gguf::{GgufFile, TensorSource};

/// `muse_glimmer_sparse_factor`: three blocks in windows, then one that
/// sees every patch.
const SPARSE_FACTOR: usize = 4;

/// The most tokens an image becomes: `set_limit_image_tokens(1, 4096)`,
/// then `set_default_max_tokens(32 * 32)`.
const MAX_TOKENS: usize = 32 * 32;

/// A loaded Muse Glimmer mmproj.
#[derive(Debug, Clone)]
pub struct MuseGlimmerVision {
    pub hparams: VisionHparams,
    /// `v.patch_embd.weight` and, in a file that splits the two frames'
    /// kernels, `v.patch_embd.weight.1`; `[n_embd, 3 * p * p]` each.
    pub patch: Vec<Matrix>,
    /// `v.position_embd.weight`; its side is the attention window's too.
    pub pos_embd: PositionTable,
    pub pre_ln: Option<Norm>,
    pub layers: Vec<VisionLayer>,
    pub post_ln: Option<Norm>,
    /// `mm.0`, `mm.1` and `mm.2`, a GELU between each two.
    pub mm: [Linear; 3],
}

/// The patches of a `gw` by `gh` grid window by window: the raster index
/// of each, and where each window ends.
fn windows((gw, gh): (usize, usize), side: usize) -> (Vec<usize>, Vec<usize>) {
    let mut order = Vec::with_capacity(gw * gh);
    let mut ends = Vec::new();
    for wy in (0..gh).step_by(side) {
        for wx in (0..gw).step_by(side) {
            for y in wy..(wy + side).min(gh) {
                order.extend((wx..(wx + side).min(gw)).map(|x| y * gw + x));
            }
            ends.push(order.len());
        }
    }
    (order, ends)
}

impl MuseGlimmerVision {
    /// The width of one image embedding (`mm.2`'s `ne[1]`): the text
    /// model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.mm[2].w.rows()
    }

    /// The patch grid of a preprocessed image, `(across, down)`.
    pub fn grid(&self, (width, height): (usize, usize)) -> Result<(usize, usize), MmprojError> {
        let hp = &self.hparams;
        let cell = hp.patch_size * hp.n_merge;
        if width == 0
            || height == 0
            || !width.is_multiple_of(cell)
            || !height.is_multiple_of(cell)
        {
            return Err(invalid(format!(
                "{} image {width}x{height} is not a multiple of {cell} on both sides",
                hp.projector.name()
            )));
        }
        Ok((width / hp.patch_size, height / hp.patch_size))
    }

    /// The tokens an image becomes, `(across, down)`.
    pub fn merged_grid(&self, size: (usize, usize)) -> Result<(usize, usize), MmprojError> {
        let (px, py) = self.grid(size)?;
        Ok((px / self.hparams.n_merge, py / self.hparams.n_merge))
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image, on the host CPU.
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::none())
    }

    /// The position rows of a `px` by `py` grid, one a patch in raster
    /// order. 1.0 resizes to `py` across and `px` down and reads that
    /// grid's rows on (`swap_pos_wh`).
    fn position_rows(&self, (px, py): (usize, usize)) -> Vec<f32> {
        let t = &self.pos_embd;
        let out = match self.hparams.projector {
            Projector::MuseGlimmer => (py, px),
            _ => (px, py),
        };
        let e = self.hparams.n_embd;
        interpolate_bilinear(&t.data, (t.side, t.side), out, e, GridAlign::PixelCentres)
    }

    /// The tower on backend `b` ([`VisionOps`]).
    pub fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        img: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<Vec<f32>, MmprojError> {
        let hp = &self.hparams;
        let e = hp.n_embd;
        let (px, py) = self.grid((img.width, img.height))?;
        let n = px * py;
        let (order, ends) = windows((px, py), self.pos_embd.side);

        // The sum and the window order commute: both are row by row.
        let mut inp = conv_patches(b, &self.patch, hp.patch_size, img, (px, py), &order)?;
        let pos = self.position_rows((px, py));
        let pos = b.upload(gather(&pos, &order, e))?;
        b.add(&mut inp, &pos)?;
        tap.emit(b, || "after_sp_perm".to_string(), &inp)?;

        let mut inp_l = match &self.pre_ln {
            Some(ln) => b.norm(ln, &inp, e, hp.eps, hp.norm)?,
            None => inp,
        };
        let rope = VisionRope::two_d_same_frequencies(hp.d_head);
        let positions: Vec<(usize, usize)> =
            order.iter().map(|&at| (at % px + 1, at / px + 1)).collect();
        let table = b.rope_table(&rope, &positions)?;
        for (il, layer) in self.layers.iter().enumerate() {
            let whole = (il + 1).is_multiple_of(SPARSE_FACTOR) || il + 1 == self.layers.len();
            let inputs = BlockInputs {
                hp,
                n,
                rope: Some((&rope, &table)),
                window_ends: (!whole).then_some(ends.as_slice()),
            };
            inp_l = layer.forward(b, &inp_l, &inputs, il, tap)?;
        }
        if let Some(ln) = &self.post_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }

        let windowed = b.download(inp_l)?;
        let mut raster = vec![0f32; windowed.len()];
        for (row, &at) in windowed.chunks_exact(e).zip(&order) {
            raster[at * e..(at + 1) * e].copy_from_slice(row);
        }
        let mut cur = b.upload(unfold(&raster, (px, py), hp.n_merge, e))?;
        tap.emit(b, || "encoder_out".to_string(), &cur)?;
        let m = n / (hp.n_merge * hp.n_merge);
        for (i, fc) in self.mm.iter().enumerate() {
            if i > 0 {
                b.gelu_erf(&mut cur)?;
            }
            cur = b.linear(fc, &cur, m)?;
        }
        tap.emit(b, || "projected".to_string(), &cur)?;
        b.download(cur)
    }
}

/// `ggml_get_rows` over rows of `e`.
fn gather(rows: &[f32], order: &[usize], e: usize) -> Vec<f32> {
    order
        .iter()
        .flat_map(|&at| &rows[at * e..(at + 1) * e])
        .copied()
        .collect()
}

/// The Muse Glimmer arm of `load_hparams`: the merge from
/// `clip.vision.spatial_merge_size` (2 when absent) and the sizing's cap.
pub(super) fn arm(
    file: &impl TensorSource,
    patch_size: usize,
    d_head: usize,
) -> Result<Arm, MmprojError> {
    // `build_rope_2d`: two NORM ropes of `d_head / 2` dims, each even.
    if !d_head.is_multiple_of(4) {
        return Err(invalid(format!(
            "vision head width {d_head}: the 2D RoPE turns d_head / 2 dims per axis"
        )));
    }
    let n_merge = u32_key(file, "clip.vision.spatial_merge_size")?.unwrap_or(2);
    if n_merge == 0 {
        return Err(invalid("muse-glimmer spatial_merge_size 0"));
    }
    Ok(Arm {
        norm: NormKind::Layer,
        window: None,
        n_merge,
        resize: Resize::Cells(CellResize {
            cell: patch_size * n_merge,
            max_cells: MAX_TOKENS,
        }),
    })
}

/// `load_tensors` for both projector types, with the graph's own
/// requirements made load-time errors. Everything else a file carries is
/// a weight this graph would not place, refused by name.
pub(super) fn load_muse_glimmer(
    file: &GgufFile,
    projector: Projector,
) -> Result<MuseGlimmerVision, MmprojError> {
    let name = projector.name();
    let hp = super::config::hparams(file, projector)?;
    let (e, p) = (hp.n_embd, hp.patch_size);
    let mut r = Reader::new(file);

    let mut patch = vec![r.patch_kernel("v.patch_embd.weight", e, 3 * p * p)?];
    let second = "v.patch_embd.weight.1";
    if r.has(second) {
        // `build_inp_temporal_merge` asserts whole 2 by 2 blocks of
        // patches; a merge that is not even sizes images it stops on.
        if !hp.n_merge.is_multiple_of(2) {
            return Err(refused(format!(
                "{name} with {second} and spatial_merge_size {}",
                hp.n_merge
            )));
        }
        patch.push(r.patch_kernel(second, e, 3 * p * p)?);
    }
    let pos_name = "v.position_embd.weight";
    let n_pos = r.dim(pos_name, 1)?;
    let side = n_pos.isqrt();
    if side == 0 || side * side != n_pos {
        return Err(invalid(format!(
            "{pos_name} has {n_pos} rows, not a square grid"
        )));
    }
    let pos_embd = PositionTable {
        side,
        data: r.required_vector(pos_name, n_pos * e)?,
    };
    let pre_ln = r
        .has("v.pre_ln.weight")
        .then(|| r.norm("v.pre_ln", e))
        .transpose()?;
    let post_ln = r
        .has("v.post_ln.weight")
        .then(|| r.norm("v.post_ln", e))
        .transpose()?;
    let layers = r.vit_blocks(
        &hp,
        BlockShape {
            fused_qkv: false,
            qkv_bias_required: false,
            legacy_ffn_swap: false,
            qk_norm_and_layer_scale: false,
        },
    )?;

    let mut width = e * hp.n_merge * hp.n_merge;
    let mut fc = |i: usize| -> Result<Linear, MmprojError> {
        let w = format!("mm.{i}.weight");
        let out = r.dim(&w, 1)?;
        let w = r.required_matrix(&w, out, width)?;
        width = out;
        Ok(Linear { w, b: None })
    };
    let mm = [fc(0)?, fc(1)?, fc(2)?];
    r.refuse_unread(name)?;
    Ok(MuseGlimmerVision {
        hparams: hp,
        patch,
        pos_embd,
        pre_ln,
        layers,
        post_ln,
        mm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 5 by 3 grid in windows of 2: whole windows first across, the
    /// ragged last column and row their own, every patch once.
    ///
    /// Sabotage: end each window at `side * side` more.
    #[test]
    fn windows_walk_the_grid_and_end_where_it_does() {
        let (order, ends) = windows((5, 3), 2);
        assert_eq!(
            order,
            [0, 1, 5, 6, 2, 3, 7, 8, 4, 9, 10, 11, 12, 13, 14]
        );
        assert_eq!(ends, [4, 8, 10, 12, 14, 15]);
        // An image no larger than a window is one window, in raster order.
        let (order, ends) = windows((3, 2), 32);
        assert_eq!((order, ends), ((0..6).collect(), vec![6]));
    }
}
