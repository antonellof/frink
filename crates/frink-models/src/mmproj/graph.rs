//! The blocks the vision graphs share, as `mtmd-graph.cpp` builds them
//! for `models/qwen2vl.cpp`, `models/qwen3vl.cpp`,
//! `models/siglip.cpp`, `models/pixtral.cpp` and `models/llava.cpp` at
//! the pin: the patch embedding
//! (`build_inp_temporal_merge`'s two kernels and 2x2 merge order, or
//! `build_inp`'s one kernel in raster order), one ViT block
//! (`build_norm`, `build_attn`, `build_ffn`), the merger MLP, and
//! `resize_position_embeddings`. Each tower's file
//! ([`super::qwen2vl`], [`super::qwen3vl`], [`super::gemma3`]) is the
//! order its upstream graph calls them in; a difference between the
//! towers is a parameter here ([`Qkv`], [`BlockFfn`], the mask, the
//! rotation), never a second copy.

use half::f16;

use super::backend::{Tap, VisionOps};
use super::config::{BlockFfn, MergerMlp, MmprojError, PositionTable, VisionHparams, VisionLayer};
use super::ops::{interpolate_bilinear, GridAlign, Matrix, VisionRope};
use super::preprocess::NormalizedImage;

#[cfg(doc)]
use super::config::Qkv;

/// The patch grid of a preprocessed image and where each encoder token
/// sits on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchGrid {
    /// Patches across and down.
    pub nx: usize,
    pub ny: usize,
}

impl PatchGrid {
    /// The grid for a preprocessed image, refused unless both sides are
    /// whole 2x2 blocks of patches (`build_inp_temporal_merge` asserts
    /// it; [`super::preprocess::SmartResize`] guarantees it).
    pub fn of((width, height): (usize, usize), patch_size: usize) -> Result<Self, MmprojError> {
        let align = patch_size * 2;
        if width == 0
            || height == 0
            || !width.is_multiple_of(align)
            || !height.is_multiple_of(align)
        {
            return Err(MmprojError::Invalid(format!(
                "image {}x{} is not a multiple of {align} on both sides",
                width, height
            )));
        }
        Ok(Self {
            nx: width / patch_size,
            ny: height / patch_size,
        })
    }

    /// Token `t`'s patch `(row, column)`: tokens run over 2x2 blocks in
    /// raster order, and inside a block row-major (the graph's
    /// "second conv dimension" permutation, and the order
    /// `mtmd-subcontext.cpp` writes the positions in).
    pub fn patch_of(&self, t: usize) -> (usize, usize) {
        let (block, inner) = (t / 4, t % 4);
        let (by, bx) = (block / (self.nx / 2), block % (self.nx / 2));
        (by * 2 + inner / 2, bx * 2 + inner % 2)
    }

    pub fn n_patches(&self) -> usize {
        self.nx * self.ny
    }

    /// Embeddings the merger emits: one per 2x2 block, `nx/2` across.
    pub fn n_tokens(&self) -> usize {
        self.n_patches() / 4
    }

    /// Rows of `width` in raster order (row `y * nx + x`) put in the
    /// merge order: the `cont_4d`, `reshape_4d`, `permute(0, 2, 1, 3)`,
    /// `cont_3d` both graphs apply to the patches and Qwen3-VL to its
    /// resized position table.
    pub fn to_merge_order(&self, raster: &[f32], width: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(raster.len());
        for t in 0..self.n_patches() {
            let (y, x) = self.patch_of(t);
            let at = (y * self.nx + x) * width;
            out.extend_from_slice(&raster[at..at + width]);
        }
        out
    }
}

/// `build_inp_temporal_merge` for a still image, then the merge
/// permutation: `[n_patches, n_embd]` in token order.
///
/// `ggml_conv_2d` is `im2col` into f16 (the image's values rounded to
/// f16), then a product with each half of the kernel, the two added
/// ([`VisionOps::patches`]).
pub fn temporal_merge_patches<B: VisionOps>(
    b: &mut B,
    patch: &[Matrix; 2],
    hp: &VisionHparams,
    img: &NormalizedImage,
    grid: &PatchGrid,
) -> Result<B::Act, MmprojError> {
    let order: Vec<usize> = (0..grid.n_patches())
        .map(|t| {
            let (py, px) = grid.patch_of(t);
            py * grid.nx + px
        })
        .collect();
    conv_patches(b, patch, hp.patch_size, img, (grid.nx, grid.ny), &order)
}

/// `ggml_conv_2d` with a stride of its kernel's side over `img`, for
/// `nx` by `ny` patches: `im2col`'s rows in raster order (channel,
/// kernel row, column, each rounded to f16), each kernel's product
/// summed, rows put in `order` ([`VisionOps::patches`]).
pub fn conv_patches<B: VisionOps>(
    b: &mut B,
    kernels: &[Matrix],
    p: usize,
    img: &NormalizedImage,
    (nx, ny): (usize, usize),
    order: &[usize],
) -> Result<B::Act, MmprojError> {
    let k = 3 * p * p;
    let mut cols = Vec::with_capacity(nx * ny * k);
    for py in 0..ny {
        for px in 0..nx {
            for c in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        let (y, x) = (py * p + ky, px * p + kx);
                        cols.push(f16::from_f32(img.data[(y * img.width + x) * 3 + c]));
                    }
                }
            }
        }
    }
    b.patches(kernels, &cols, k, order)
}

/// `resize_position_embeddings(GGML_SCALE_MODE_BILINEAR |
/// GGML_SCALE_FLAG_ALIGN_CORNERS)` (`mtmd-graph.cpp`): the table as is
/// when the image's patch grid is the table's square, else resized to
/// `nx` by `ny` patches ([`interpolate_bilinear`]). Rows
/// in raster order, `y * nx + x`.
pub fn resize_position_embeddings(table: &PositionTable, grid: &PatchGrid, e: usize) -> Vec<f32> {
    let s = table.side;
    if grid.nx == s && grid.ny == s {
        return table.data.clone();
    }
    interpolate_bilinear(
        &table.data,
        (s, s),
        (grid.nx, grid.ny),
        e,
        GridAlign::Corners,
    )
}

/// Each encoder token's patch `(row, column)`, the vision M-RoPE's
/// position: `source(t)` is the merge-order token whose patch token `t`
/// is (the identity unless a window gather moved it).
pub fn rope_positions(grid: &PatchGrid, source: impl Fn(usize) -> usize) -> Vec<(usize, usize)> {
    (0..grid.n_patches())
        .map(|t| grid.patch_of(source(t)))
        .collect()
}

/// What one block needs besides its weights.
pub struct BlockInputs<'a, R> {
    pub hp: &'a VisionHparams,
    /// Tokens.
    pub n: usize,
    /// The vision M-RoPE and the tokens' angles ([`VisionOps::rope_table`]
    /// of [`rope_positions`]), or `None` where the graph turns nothing
    /// (`build_vit`'s `add_pos` null: Gemma 3, whose positions are its
    /// learned table).
    pub rope: Option<(&'a VisionRope, &'a R)>,
    /// Where each attention window ends, `None` for full attention.
    pub window_ends: Option<&'a [usize]>,
}

impl VisionLayer {
    /// One ViT block as `build_vit` builds it for the Qwen-VL graphs and
    /// SigLIP's, `inp_l` in and the block's output (`layer_out-<il>`)
    /// back:
    ///
    /// ```text
    /// cur   = ln1(inp_l)
    /// Q,K,V = W cur + b (three products, or one viewed three ways)
    /// cur   = attn_out(softmax(rope(Q) rope(K)^T / sqrt(d_head) + mask) V) + inp_l
    ///         (Gemma 3: no rope; InternVL: each of Q, K normed, the
    ///         product times ls1, where the file has them)
    /// out   = cur + ffn_down(act(ffn_up(ln2(cur))))   (2.5: gated;
    ///         InternVL: times ls2)
    /// ```
    ///
    /// `tap` receives each intermediate under libmtmd's name for it.
    pub fn forward<B: VisionOps>(
        &self,
        b: &mut B,
        inp_l: &B::Act,
        x: &BlockInputs<B::Rope>,
        il: usize,
        tap: &mut Tap,
    ) -> Result<B::Act, MmprojError> {
        let hp = x.hp;
        let (e, n) = (hp.n_embd, x.n);
        let attn_w = hp.n_head * hp.d_head;
        let cur = b.norm(&self.ln1, inp_l, e, hp.eps, hp.norm)?;
        tap.emit(b, || format!("ln1-{il}"), &cur)?;
        let [mut q, mut k, v] = b.qkv(&self.qkv, &cur, n, attn_w)?;
        for (x, norm) in [(&mut q, &self.q_norm), (&mut k, &self.k_norm)] {
            if let Some(norm) = norm {
                *x = b.norm(norm, x, attn_w, hp.eps, hp.norm)?;
            }
        }
        if let Some((rope, table)) = x.rope {
            b.rotate(&mut q, hp.n_head, rope, table)?;
            b.rotate(&mut k, hp.n_head, rope, table)?;
            tap.emit(b, || format!("Qcur_rope-{il}"), &q)?;
            tap.emit(b, || format!("Kcur_rope-{il}"), &k)?;
        } else {
            tap.emit(b, || format!("Qcur-{il}"), &q)?;
            tap.emit(b, || format!("Kcur-{il}"), &k)?;
        }
        let kqv = b.attention(&q, &k, &v, (hp.n_head, hp.d_head), (n, n), x.window_ends)?;
        tap.emit(b, || format!("kqv_out-{il}"), &kqv)?;
        let mut cur = b.linear(&self.o, &kqv, n)?;
        if let Some(scale) = &self.ls1 {
            b.mul_rows(&mut cur, scale)?;
        }
        b.add(&mut cur, inp_l)?;
        tap.emit(b, || format!("ffn_inp-{il}"), &cur)?;

        let normed = b.norm(&self.ln2, &cur, e, hp.eps, hp.norm)?;
        let mut ff = b.linear(&self.up, &normed, n)?;
        match &self.ffn {
            BlockFfn::GeluQuick => b.gelu_quick(&mut ff, self.up.w.rows())?,
            BlockFfn::Gelu => b.gelu(&mut ff)?,
            BlockFfn::GeluErf => b.gelu_erf(&mut ff)?,
            // `ggml_swiglu_split(gate, up)`: `silu(gate) * up`.
            BlockFfn::SwiGlu { gate } => {
                let g = b.linear(gate, &normed, n)?;
                ff = b.swiglu(&g, &ff)?;
            }
        }
        let mut ff = b.linear(&self.down, &ff, n)?;
        if let Some(scale) = &self.ls2 {
            b.mul_rows(&mut ff, scale)?;
        }
        b.add(&mut cur, &ff)?;
        tap.emit(b, || format!("layer_out-{il}"), &cur)?;
        Ok(cur)
    }
}

/// `build_patch_merge_permute` (`mtmd-graph.cpp:718`) over a `side` by
/// `side` grid of rows of `e` that blocks of `s` tile: one row per
/// block, blocks in raster order, each its patches' rows end to end in
/// raster order inside the block. InternVL's graph spells the same
/// permutation as two reshapes and two `permute(0, 2, 1, 3)`
/// (`models/internvl.cpp`): on the square grid both give these rows.
pub fn pixel_shuffle(grid: &[f32], side: usize, s: usize, e: usize) -> Vec<f32> {
    let blocks = side / s;
    let mut out = Vec::with_capacity(grid.len());
    for by in 0..blocks {
        for bx in 0..blocks {
            for y in by * s..(by + 1) * s {
                // The block's patches in one row of the grid are
                // contiguous.
                out.extend_from_slice(&grid[(y * side + bx * s) * e..][..s * e]);
            }
        }
    }
    out
}

impl MergerMlp {
    /// `fc2(gelu(fc1(x)))` over `m` rows, each bias added.
    pub fn forward<B: VisionOps>(
        &self,
        b: &mut B,
        x: &B::Act,
        m: usize,
    ) -> Result<B::Act, MmprojError> {
        let mut hidden = b.linear(&self.fc1, x, m)?;
        b.gelu(&mut hidden)?;
        b.linear(&self.fc2, &hidden, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The merge permutation on a 6x4 grid: tokens 0..3 are the top-left
    /// 2x2 block row by row, token 4 starts the next block to the right,
    /// and a row of blocks is `nx / 2` blocks long. A raster order (or a
    /// transposed block) puts token 2 at (0, 2) or (0, 1) instead.
    #[test]
    fn tokens_walk_two_by_two_blocks_in_raster_order() {
        let g = PatchGrid { nx: 6, ny: 4 };
        let order: Vec<_> = (0..8).map(|t| g.patch_of(t)).collect();
        assert_eq!(
            order,
            vec![
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        assert_eq!(g.patch_of(12), (2, 0));
        assert_eq!(g.patch_of(23), (3, 5));
        // Every patch exactly once.
        let mut seen: Vec<_> = (0..24).map(|t| g.patch_of(t)).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), 24);
        assert_eq!(g.n_tokens(), 6);

        // Raster rows numbered by their index land in that order.
        let raster: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let merged = g.to_merge_order(&raster, 1);
        assert_eq!(&merged[..8], &[0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 8.0, 9.0]);
    }

    /// A 4x4 grid of two channels, in blocks of 2: the first block is
    /// patches 0, 1, 4, 5 in that order with each patch's channels
    /// together, the second 2, 3, 6, 7.
    ///
    /// Sabotage: read a block column by column (0, 4, 1, 5).
    #[test]
    fn a_block_is_its_patches_end_to_end_in_raster_order() {
        let grid: Vec<f32> = (0..16).flat_map(|v| [v as f32, 100.0 + v as f32]).collect();
        let out = pixel_shuffle(&grid, 4, 2, 2);
        assert_eq!(out.len(), grid.len());
        assert_eq!(out[..8], [0.0, 100.0, 1.0, 101.0, 4.0, 104.0, 5.0, 105.0]);
        assert_eq!(out[8..16], [2.0, 102.0, 3.0, 103.0, 6.0, 106.0, 7.0, 107.0]);
        assert_eq!(out[16], 8.0, "the third block starts the second row");
    }
}
