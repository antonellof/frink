//! The SigLIP vision tower of `tools/mtmd/models/siglip.cpp` at the pin,
//! up to the projector arms: `build_inp`, the learned positions and
//! `build_vit` over a square image. Upstream builds Gemma 3's and
//! Idefics3's projector on it in one file; here each projector has its
//! own ([`super::gemma3`], [`super::idefics3`]) and reads this.
//! InternVL's tower (`models/internvl.cpp`, [`super::internvl`]) is the
//! same `build_inp` and `build_vit` with a class token in front, and
//! reads it too, and so is MiniCPM-V's (`models/minicpmv.cpp`,
//! [`super::minicpmv`]) over slices of any shape, whose patches take
//! their positions from a fixed table ([`Positions::Buckets`]).
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) + patch_embd.bias  (raster order)
//! inp   = [class_embd; inp]                              (InternVL only)
//! inp   = inp + position_embd                  (one row per row, as is)
//! inpL  = pre_ln(inp)                                      (when present)
//! per block il:
//!   cur  = ln1(inpL)                                        (LayerNorm)
//!   Q,K,V = W cur + b, heads of d_head, no rotation
//!   cur  = attn_out(softmax(Q K^T / sqrt(d_head)) V) + inpL
//!   inpL = cur + ffn_down(gelu(ffn_up(ln2(cur))))           (no gate)
//! out   = post_ln(inpL)                                    (when present)
//! out   = out[1..]                                       (InternVL only)
//! ```

use super::backend::{Tap, VisionOps};
use super::config::{invalid, refused, MmprojError, VisionHparams, VisionLayer};
use super::graph::{conv_patches, BlockInputs};
use super::ops::{Matrix, Norm};
use super::preprocess::NormalizedImage;
use super::reader::{BlockShape, Reader};

/// `v.position_embd.weight`, and which of its rows a patch takes.
#[derive(Debug, Clone)]
pub enum Positions {
    /// One row per row of the sequence over the one square the tower
    /// reads, as they come.
    PerRow(Vec<f32>),
    /// A `side` by `side` table the image is laid over whatever its
    /// size: patch `(y, x)` of an `nx` by `ny` grid takes row
    /// `floor(side * y / ny) * side + floor(side * x / nx)`
    /// (`mtmd-subcontext.cpp:1516-1537`).
    Buckets { side: usize, data: Vec<f32> },
}

impl Positions {
    /// The rows an `nx` by `ny` grid adds, in raster order.
    fn rows(&self, (nx, ny): (usize, usize), e: usize) -> Vec<f32> {
        match self {
            Self::PerRow(data) => data.clone(),
            Self::Buckets { side, data } => bucket_rows(*side, (nx, ny))
                .flat_map(|row| &data[row * e..(row + 1) * e])
                .copied()
                .collect(),
        }
    }
}

/// The table row of each patch, in upstream's f64 arithmetic.
fn bucket_rows(side: usize, (nx, ny): (usize, usize)) -> impl Iterator<Item = usize> {
    let bucket = move |i: usize, n: usize| (side as f64 * i as f64 / n as f64).floor() as usize;
    (0..ny).flat_map(move |y| (0..nx).map(move |x| bucket(y, ny) * side + bucket(x, nx)))
}

/// The tower's tensors.
#[derive(Debug, Clone)]
pub struct Siglip {
    /// `v.patch_embd.weight`, `[n_embd, 3 * p * p]`.
    pub patch: Matrix,
    /// `v.patch_embd.bias`, added when present (`build_inp`).
    pub patch_bias: Option<Vec<f32>>,
    /// `v.class_embd`, for a projector whose graph puts a class token in
    /// front of the patches and drops it after the blocks (InternVL).
    pub class_embd: Option<Vec<f32>>,
    /// `v.position_embd.weight`: one row per patch of the square, raster
    /// order, after the class token's own when there is one, or a table
    /// to look rows up in; added when present (`build_vit`'s
    /// `learned_pos_embd`).
    pub pos_embd: Option<Positions>,
    pub pre_ln: Option<Norm>,
    pub layers: Vec<VisionLayer>,
    pub post_ln: Option<Norm>,
}

/// Patches a side of the square image the tower reads.
pub(super) fn side(hp: &VisionHparams) -> usize {
    hp.resize.square_side() / hp.patch_size
}

impl Siglip {
    /// The rows of `n_embd` the projector reads, one a patch in raster
    /// order, on backend `b`. `tap` gets each intermediate under
    /// libmtmd's name for it (`pos_embed`, then each block's as
    /// [`super::graph`] names them).
    pub(super) fn forward<B: VisionOps>(
        &self,
        hp: &VisionHparams,
        b: &mut B,
        img: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<B::Act, MmprojError> {
        let (e, p, side) = (hp.n_embd, hp.patch_size, side(hp));
        let (nx, ny) = (img.width / p, img.height / p);
        let any_size = matches!(self.pos_embd, Some(Positions::Buckets { .. }));
        if any_size && (nx == 0 || ny == 0 || (nx * p, ny * p) != (img.width, img.height)) {
            return Err(invalid(format!(
                "{} image {}x{}: not whole patches of {p}",
                hp.projector.name(),
                img.width,
                img.height,
            )));
        }
        if !any_size && (img.width != side * p || img.height != side * p) {
            return Err(invalid(format!(
                "{} image {}x{}: the preprocessor makes it {} square",
                hp.projector.name(),
                img.width,
                img.height,
                side * p
            )));
        }
        let n_patches = nx * ny;
        let order: Vec<usize> = (0..n_patches).collect();
        let mut inp = conv_patches(
            b,
            std::slice::from_ref(&self.patch),
            p,
            img,
            (nx, ny),
            &order,
        )?;
        if let Some(bias) = &self.patch_bias {
            b.add_rows(&mut inp, bias)?;
        }
        let mut n = n_patches;
        if let Some(class) = &self.class_embd {
            let mut rows = class.clone();
            rows.extend(b.download(inp)?);
            inp = b.upload(rows)?;
            n += 1;
        }
        if let Some(pos) = &self.pos_embd {
            let pos = b.upload(pos.rows((nx, ny), e))?;
            b.add(&mut inp, &pos)?;
        }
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
        if self.class_embd.is_some() {
            let rows = b.download(inp_l)?;
            inp_l = b.upload(rows[e..].to_vec())?;
        }
        Ok(inp_l)
    }
}

/// What a projector's graph asks of the tower beyond the shared tensors.
#[derive(Debug, Clone, Copy)]
pub(super) struct TowerShape {
    /// A class token in front, required (and the position table with
    /// it: `models/internvl.cpp` asserts both). Refused otherwise.
    pub(super) class_token: bool,
    /// The side of a fixed position table ([`Positions::Buckets`]),
    /// required where the graph looks rows up in it with no null check.
    pub(super) position_buckets: Option<usize>,
    pub(super) blocks: BlockShape,
}

/// SigLIP's own: no class token, and its legacy file names.
pub(super) const SIGLIP: TowerShape = TowerShape {
    class_token: false,
    position_buckets: None,
    blocks: BlockShape {
        fused_qkv: false,
        qkv_bias_required: false,
        legacy_ffn_swap: true,
        qk_norm_and_layer_scale: false,
    },
};

/// The common ViT tensors `build_vit` reads. `ggml_add(inp,
/// learned_pos_embd)` takes one row per patch of the square (siglip.cpp
/// resizes the table only for LFM2, D1Omni and Phi-4); each of the Q, K,
/// V and output biases is added only when present; and the legacy
/// `ffn_up` / `ffn_down` swap lists Gemma 3 and Idefics3 alike
/// (`mtmd-model.cpp:1836-1853`).
pub(super) fn load(
    r: &mut Reader,
    hp: &VisionHparams,
    shape: TowerShape,
) -> Result<Siglip, MmprojError> {
    let (e, p, side) = (hp.n_embd, hp.patch_size, side(hp));
    if !shape.class_token && r.has("v.class_embd") {
        return Err(refused(format!(
            "{} with v.class_embd",
            hp.projector.name()
        )));
    }
    let pos_name = "v.position_embd.weight";
    let (class_embd, pos_embd) = match shape.position_buckets {
        Some(side) => {
            let data = r.row_table(pos_name, side * side, e)?;
            (None, Some(Positions::Buckets { side, data }))
        }
        None if shape.class_token => {
            let pos = r.required_vector(pos_name, (side * side + 1) * e)?;
            let class = r.required_vector("v.class_embd", e)?;
            (Some(class), Some(Positions::PerRow(pos)))
        }
        None => {
            let pos = r.vector(pos_name, side * side * e)?;
            (None, pos.map(Positions::PerRow))
        }
    };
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
    let layers = r.vit_blocks(hp, shape.blocks)?;
    Ok(Siglip {
        patch,
        patch_bias,
        class_embd,
        pos_embd,
        pre_ln,
        layers,
        post_ln,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's bucket is a floor: over 8 patches the 70 rows are read
    /// at 0, 8, 17, 26, 35, 43, 52, 61, which is neither the patch's own
    /// index nor the nearest row (9, 18, ..), and the two sides count on
    /// their own.
    ///
    /// Sabotage: `.round()` for `.floor()`, and `nx` for `ny`.
    #[test]
    fn a_patch_takes_the_floor_of_its_place_in_the_table() {
        let rows: Vec<_> = bucket_rows(70, (8, 1)).collect();
        assert_eq!(rows, [0, 8, 17, 26, 35, 43, 52, 61]);
        let rows: Vec<_> = bucket_rows(70, (3, 4)).collect();
        assert_eq!(rows[..4], [0, 23, 46, 17 * 70]);
        assert_eq!(rows[11], 52 * 70 + 46);
        assert!(bucket_rows(70, (70, 70)).eq(0..4900));
        // More patches than rows: the table's rows repeat.
        assert_eq!(bucket_rows(70, (140, 1)).last(), Some(69));
    }
}
