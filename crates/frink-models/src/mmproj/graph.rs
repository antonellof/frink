//! The blocks the Qwen-VL vision graphs share, as `mtmd-graph.cpp`
//! builds them for both `models/qwen2vl.cpp` and `models/qwen3vl.cpp`
//! at the pin: the temporal-merge patch embedding and its 2x2 merge
//! order (`build_inp_temporal_merge`), one ViT block (`build_norm`,
//! `build_attn`, `build_ffn`), the merger MLP, and
//! `resize_position_embeddings`. Each tower's file
//! ([`super::qwen2vl`], [`super::qwen3vl`]) is the order its upstream
//! graph calls them in; a difference between the towers is a parameter
//! here ([`Qkv`], [`BlockFfn`], the mask), never a second copy.

use half::f16;

use frink_core::attention::ggml_fa::bidirectional::bidirectional_attention;

use super::config::{BlockFfn, MergerMlp, MmprojError, PositionTable, VisionHparams, VisionLayer};
use super::ops::{
    gelu, gelu_quick_row, interpolate_bilinear_align_corners, mul_mat_f16, Cols, Matrix, VisionRope,
};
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
    pub fn of(img: &NormalizedImage, patch_size: usize) -> Result<Self, MmprojError> {
        let align = patch_size * 2;
        if img.width == 0
            || img.height == 0
            || !img.width.is_multiple_of(align)
            || !img.height.is_multiple_of(align)
        {
            return Err(MmprojError::Invalid(format!(
                "image {}x{} is not a multiple of {align} on both sides",
                img.width, img.height
            )));
        }
        Ok(Self {
            nx: img.width / patch_size,
            ny: img.height / patch_size,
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
/// f16), then `ggml_mul_mat(im2col, kernel)`: an F16 `src0` of one row
/// per patch against the kernel's `n_embd` columns ([`mul_mat_f16`]).
/// The two halves are added (`ggml_add`).
pub fn temporal_merge_patches(
    patch: &[Matrix; 2],
    hp: &VisionHparams,
    img: &NormalizedImage,
    grid: &PatchGrid,
) -> Vec<f32> {
    let p = hp.patch_size;
    let e = hp.n_embd;
    let k = 3 * p * p;
    let n_patches = grid.n_patches();
    // `im2col`'s rows in raster order: channel, kernel row, column.
    let mut cols = Vec::with_capacity(n_patches * k);
    for py in 0..grid.ny {
        for px in 0..grid.nx {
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
    let conv = |m: &Matrix| match m {
        Matrix::F32 { data, .. } => mul_mat_f16(&cols, k, Cols::F32(data), e),
        Matrix::F16 { data, .. } => mul_mat_f16(&cols, k, Cols::F16(data), e),
    };
    let (c0, c1) = (conv(&patch[0]), conv(&patch[1]));
    let mut out = vec![0f32; n_patches * e];
    for t in 0..n_patches {
        let (py, px) = grid.patch_of(t);
        let at = py * grid.nx + px;
        for oc in 0..e {
            out[t * e + oc] = c0[oc * n_patches + at] + c1[oc * n_patches + at];
        }
    }
    out
}

/// `resize_position_embeddings(GGML_SCALE_MODE_BILINEAR |
/// GGML_SCALE_FLAG_ALIGN_CORNERS)` (`mtmd-graph.cpp`): the table as is
/// when the image's patch grid is the table's square, else resized to
/// `nx` by `ny` patches ([`interpolate_bilinear_align_corners`]). Rows
/// in raster order, `y * nx + x`.
pub fn resize_position_embeddings(table: &PositionTable, grid: &PatchGrid, e: usize) -> Vec<f32> {
    let s = table.side;
    if grid.nx == s && grid.ny == s {
        return table.data.clone();
    }
    interpolate_bilinear_align_corners(&table.data, (s, s), (grid.nx, grid.ny), e)
}

/// The vision M-RoPE angles of each encoder token: `source(t)` is the
/// merge-order token whose patch token `t` is (the identity unless a
/// window gather moved it).
pub fn rope_caches(
    rope: &VisionRope,
    grid: &PatchGrid,
    source: impl Fn(usize) -> usize,
) -> Vec<Vec<(f32, f32)>> {
    (0..grid.n_patches())
        .map(|t| {
            let (y, x) = grid.patch_of(source(t));
            rope.cache(y, x)
        })
        .collect()
}

/// What one block needs besides its weights.
pub struct BlockInputs<'a> {
    pub hp: &'a VisionHparams,
    /// Tokens.
    pub n: usize,
    pub rope: &'a VisionRope,
    /// Per token, [`rope_caches`].
    pub caches: &'a [Vec<(f32, f32)>],
    /// Where each attention window ends, `None` for full attention.
    pub window_ends: Option<&'a [usize]>,
}

impl VisionLayer {
    /// One ViT block as both Qwen-VL graphs build it, `inp_l` in and the
    /// block's output (`layer_out-<il>`) back:
    ///
    /// ```text
    /// cur   = ln1(inp_l)
    /// Q,K,V = W cur + b (three products, or one viewed three ways)
    /// cur   = attn_out(softmax(rope(Q) rope(K)^T / sqrt(d_head) + mask) V) + inp_l
    /// out   = cur + ffn_down(act(ffn_up(ln2(cur))))   (2.5: gated)
    /// ```
    ///
    /// `tap` receives each intermediate under libmtmd's name for it.
    pub fn forward(
        &self,
        inp_l: &[f32],
        x: &BlockInputs,
        il: usize,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let hp = x.hp;
        let (e, n) = (hp.n_embd, x.n);
        let attn_w = hp.n_head * hp.d_head;
        let cur = self.ln1.forward(inp_l, e, hp.eps, hp.norm);
        tap(&format!("ln1-{il}"), &cur);
        let [mut q, mut k, v] = self.qkv.forward(&cur, n, attn_w);
        for (t, cache) in x.caches.iter().enumerate() {
            for h in 0..hp.n_head {
                let at = t * attn_w + h * hp.d_head;
                x.rope.rotate(&mut q[at..at + hp.d_head], cache);
                x.rope.rotate(&mut k[at..at + hp.d_head], cache);
            }
        }
        tap(&format!("Qcur_rope-{il}"), &q);
        tap(&format!("Kcur_rope-{il}"), &k);
        let kqv = bidirectional_attention(
            &q,
            &k,
            &v,
            hp.n_head,
            hp.d_head,
            n,
            hp.kq_scale(),
            x.window_ends,
        );
        tap(&format!("kqv_out-{il}"), &kqv);
        let mut cur = self.o.forward(&kqv, n);
        for (c, r) in cur.iter_mut().zip(inp_l) {
            *c += r;
        }
        tap(&format!("ffn_inp-{il}"), &cur);

        let normed = self.ln2.forward(&cur, e, hp.eps, hp.norm);
        let mut ff = self.up.forward(&normed, n);
        match &self.ffn {
            BlockFfn::GeluQuick => {
                for row in ff.chunks_exact_mut(self.up.w.rows()) {
                    gelu_quick_row(row);
                }
            }
            BlockFfn::Gelu => {
                for v in &mut ff {
                    *v = gelu(*v);
                }
            }
            // `ggml_swiglu_split(gate, up)`: `silu(gate) * up` with
            // ggml's vector `ggml_v_silu` per ISA.
            BlockFfn::SwiGlu { gate } => {
                ff = frink_core::matmul::swiglu(&gate.forward(&normed, n), &ff);
            }
        }
        let ff = self.down.forward(&ff, n);
        for (r, f) in cur.iter_mut().zip(&ff) {
            *r += f;
        }
        tap(&format!("layer_out-{il}"), &cur);
        cur
    }
}

impl MergerMlp {
    /// `fc2(gelu(fc1(x)))` over `m` rows, each bias added.
    pub fn forward(&self, x: &[f32], m: usize) -> Vec<f32> {
        let mut hidden = self.fc1.forward(x, m);
        for v in &mut hidden {
            *v = gelu(*v);
        }
        self.fc2.forward(&hidden, m)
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
}
