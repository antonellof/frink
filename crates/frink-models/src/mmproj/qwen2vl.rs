//! The Qwen2-VL and Qwen2.5-VL vision encoder (`qwen2vl_merger`,
//! `qwen2.5vl_merger`) on the host CPU, mirroring libmtmd's
//! `tools/mtmd/models/qwen2vl.cpp` at the pin for a still image
//! (docs/plans/multimodal.md). One graph upstream, one here: what 2.5
//! changes is a parameter ([`crate::mmproj::config::VisionHparams`]).
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) + conv2d(patch_embd.weight.1, img)
//! inp   = patches reordered so each 2x2 block is four consecutive tokens
//! inpL  = pre_ln(inp)                                      (when present)
//! inpL  = 2x2 blocks gathered window by window         (2.5 with windows)
//! per block:
//!   cur  = ln1(inpL)                          (LayerNorm; 2.5: RMS norm)
//!   Q,K,V = W cur + b, heads of d_head, Q and K turned by the vision M-RoPE
//!   cur  = attn_out(softmax(Q K^T / sqrt(d_head) + mask) V) + inpL
//!          (no mask; 2.5's windowed layers: the token's window only)
//!   inpL = cur + ffn_down(gelu_quick(ffn_up(ln2(cur))))
//!          (2.5: ffn_down(silu(ffn_gate(x)) * ffn_up(x)))
//! inpL  = post_ln(inpL)                                    (the merger's ln_q)
//! out   = mm.2(gelu(mm.0(four consecutive tokens concatenated)))
//! out   = rows put back in raster order                (2.5 with windows)
//! ```
//!
//! The window order is `mtmd-subcontext.cpp`'s: the merged grid
//! (`nx/2` by `ny/2`) is cut into windows of `grid_window` merged tokens
//! a side from the top left, the last row and column of windows clipped
//! by the edge, and the windows taken in raster order, each one's
//! tokens in raster order inside it ([`WindowOrder`]).
//!
//! What ggml rounds, this rounds: the image is cast to f16 by
//! `ggml_conv_2d`'s `im2col`, K and V by `build_attn` before flash
//! attention, and `ggml_gelu` looks its result up in an f16 table
//! ([`super::ops`]).

use half::f16;

use frink_core::attention::ggml_fa::bidirectional::bidirectional_attention;

use super::config::{BlockFfn, MmprojError, Qwen2VlVision};
use super::ops::{gelu, gelu_quick_row, mul_mat_f16, Cols, Matrix, VisionRope};
use super::preprocess::NormalizedImage;

/// The patch grid of a preprocessed image and where each encoder token
/// sits on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchGrid {
    /// Patches across and down.
    pub nx: usize,
    pub ny: usize,
}

impl PatchGrid {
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
}

/// Qwen2.5-VL's window permutation of the merged (2x2) tokens:
/// `window_idx` and `inv_window_idx` as `mtmd-subcontext.cpp` fills
/// them, and where each window ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowOrder {
    /// `inv_window_idx`: the raster index of the merged token at window
    /// position `dst`.
    pub inv: Vec<usize>,
    /// Where each window ends, in window positions (merged tokens).
    pub ends: Vec<usize>,
}

impl WindowOrder {
    /// The order for `grid`'s merged tokens in windows of `grid_window`
    /// a side.
    pub fn new(grid: &PatchGrid, grid_window: usize) -> Self {
        assert!(grid_window > 0, "a window of no tokens");
        let (pw, ph) = (grid.nx / 2, grid.ny / 2);
        let mut inv = Vec::with_capacity(pw * ph);
        let mut ends = Vec::new();
        for y in (0..ph).step_by(grid_window) {
            for x in (0..pw).step_by(grid_window) {
                let (win_h, win_w) = (grid_window.min(ph - y), grid_window.min(pw - x));
                for dy in 0..win_h {
                    for dx in 0..win_w {
                        inv.push((y + dy) * pw + (x + dx));
                    }
                }
                ends.push(inv.len());
            }
        }
        Self { inv, ends }
    }

    /// The window ends in patch tokens (four per merged token): the
    /// attention mask's blocks.
    pub fn token_ends(&self) -> Vec<usize> {
        self.ends.iter().map(|e| e * 4).collect()
    }

    /// `ggml_get_rows(x viewed as rows of 4 * width, inv_window_idx)`:
    /// the encoder's input gathered window by window.
    pub fn gather(&self, x: &[f32], width: usize) -> Vec<f32> {
        let block = 4 * width;
        let mut out = Vec::with_capacity(x.len());
        for &src in &self.inv {
            out.extend_from_slice(&x[src * block..(src + 1) * block]);
        }
        out
    }

    /// `ggml_get_rows(emb, window_idx)`: the merger's rows put back in
    /// raster order, the inverse of [`Self::gather`].
    pub fn scatter(&self, emb: &[f32], width: usize) -> Vec<f32> {
        let mut out = vec![0f32; emb.len()];
        for (dst, &src) in self.inv.iter().enumerate() {
            out[src * width..(src + 1) * width]
                .copy_from_slice(&emb[dst * width..(dst + 1) * width]);
        }
        out
    }
}

impl Qwen2VlVision {
    /// The patch grid for a preprocessed image, refused unless both
    /// sides are whole 2x2 blocks of patches (`build_inp_temporal_merge`
    /// asserts it; [`super::preprocess::SmartResize`] guarantees it).
    pub fn grid(&self, img: &NormalizedImage) -> Result<PatchGrid, MmprojError> {
        let align = self.hparams.patch_size * 2;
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
        let p = self.hparams.patch_size;
        Ok(PatchGrid {
            nx: img.width / p,
            ny: img.height / p,
        })
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image: [`PatchGrid::n_tokens`] rows of [`Self::n_embd_out`].
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_tapped(img, &mut |_, _| {})
    }

    /// [`Self::encode`], handing `tap` each intermediate under the name
    /// libmtmd's graph gives it (`ln1-0`, `Qcur_rope-0`, `kqv_out-0`,
    /// `ffn_inp-0`, `layer_out-0`, ...), so a difference can be found
    /// with `MTMD_EMBD_TENSOR` (`tools/oracle/mtmd_embd.cpp`). Q and K
    /// are tapped as `[token, head, d_head]`, as ggml lays them out.
    pub fn encode_tapped(
        &self,
        img: &NormalizedImage,
        tap: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>, MmprojError> {
        let hp = &self.hparams;
        let grid = self.grid(img)?;
        let n = grid.n_patches();
        let e = hp.n_embd;

        let mut inp_l = self.patch_embed(img, &grid);
        if let Some(ln) = &self.pre_ln {
            inp_l = ln.forward(&inp_l, e, hp.eps, hp.norm);
        }
        let windows = hp.window.map(|w| WindowOrder::new(&grid, w.grid_window));
        if let Some(order) = &windows {
            inp_l = order.gather(&inp_l, e);
        }
        // Token `t` (in encoder order) was token `source(t)` of the
        // merge order: its position is that patch's.
        let source = |t: usize| match &windows {
            Some(order) => order.inv[t / 4] * 4 + t % 4,
            None => t,
        };
        let token_ends = windows.as_ref().map(WindowOrder::token_ends);

        let rope = VisionRope::new(hp.d_head);
        let caches: Vec<_> = (0..n)
            .map(|t| {
                let (y, x) = grid.patch_of(source(t));
                rope.cache(y, x)
            })
            .collect();
        let attn_w = hp.n_head * hp.d_head;

        for (il, layer) in self.layers.iter().enumerate() {
            let cur = layer.ln1.forward(&inp_l, e, hp.eps, hp.norm);
            tap(&format!("ln1-{il}"), &cur);
            let mut q = layer.q.forward(&cur, n);
            let mut k = layer.k.forward(&cur, n);
            let v = layer.v.forward(&cur, n);
            for (t, cache) in caches.iter().enumerate() {
                for h in 0..hp.n_head {
                    let at = t * attn_w + h * hp.d_head;
                    rope.rotate(&mut q[at..at + hp.d_head], cache);
                    rope.rotate(&mut k[at..at + hp.d_head], cache);
                }
            }
            tap(&format!("Qcur_rope-{il}"), &q);
            tap(&format!("Kcur_rope-{il}"), &k);
            // `full_attn ? nullptr : window_mask`.
            let mask = match (&hp.window, &token_ends) {
                (Some(w), Some(ends)) if !w.is_full(il) => Some(ends.as_slice()),
                _ => None,
            };
            let kqv =
                bidirectional_attention(&q, &k, &v, hp.n_head, hp.d_head, n, hp.kq_scale(), mask);
            tap(&format!("kqv_out-{il}"), &kqv);
            let mut cur = layer.o.forward(&kqv, n);
            for (c, r) in cur.iter_mut().zip(&inp_l) {
                *c += r;
            }
            inp_l = cur;
            tap(&format!("ffn_inp-{il}"), &inp_l);

            let normed = layer.ln2.forward(&inp_l, e, hp.eps, hp.norm);
            let mut ff = layer.up.forward(&normed, n);
            match &layer.ffn {
                BlockFfn::GeluQuick => {
                    for row in ff.chunks_exact_mut(layer.up.w.rows()) {
                        gelu_quick_row(row);
                    }
                }
                // `ggml_swiglu_split(gate, up)`: `silu(gate) * up` with
                // ggml's vector `ggml_v_silu` per ISA.
                BlockFfn::SwiGlu { gate } => {
                    ff = frink_core::matmul::swiglu(&gate.forward(&normed, n), &ff);
                }
            }
            let ff = layer.down.forward(&ff, n);
            for (r, f) in inp_l.iter_mut().zip(&ff) {
                *r += f;
            }
            tap(&format!("layer_out-{il}"), &inp_l);
        }

        if let Some(ln) = &self.post_ln {
            inp_l = ln.forward(&inp_l, e, hp.eps, hp.norm);
        }

        // Four consecutive tokens are one 2x2 block: `ggml_reshape_3d(
        // embeddings, n_embd * 4, n_pos / 4)` is a view of the same rows.
        let m = grid.n_tokens();
        let mut hidden = self.mm0.forward(&inp_l, m);
        for v in &mut hidden {
            *v = gelu(*v);
        }
        let out = self.mm2.forward(&hidden, m);
        Ok(match &windows {
            Some(order) => order.scatter(&out, self.n_embd_out()),
            None => out,
        })
    }

    /// `build_inp_temporal_merge` for a still image, then the merge
    /// permutation: `[n_patches, n_embd]` in token order.
    ///
    /// `ggml_conv_2d` is `im2col` into f16 (the image's values rounded
    /// to f16), then `ggml_mul_mat(im2col, kernel)`: an F16 `src0` of one
    /// row per patch against the kernel's `n_embd` columns
    /// ([`mul_mat_f16`]). The two halves are added (`ggml_add`).
    fn patch_embed(&self, img: &NormalizedImage, grid: &PatchGrid) -> Vec<f32> {
        let p = self.hparams.patch_size;
        let e = self.hparams.n_embd;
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
        let (c0, c1) = (conv(&self.patch[0]), conv(&self.patch[1]));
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
    }

    /// `mtmd-subcontext.cpp`'s Qwen2.5-VL loop, transcribed: `idx[src] =
    /// dst` over windows of `grid_window` merged tokens, and the four
    /// positions of each merged token written at `idx[ptr / 4] * 4 +
    /// ptr % 4`. Returns `idx` and the patch `(y, x)` at each encoder
    /// token.
    fn upstream(grid: &PatchGrid, gw: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (pw, ph) = (grid.nx / 2, grid.ny / 2);
        let mut idx = vec![0; pw * ph];
        let mut dst = 0;
        let mut y = 0;
        while y < ph {
            let mut x = 0;
            while x < pw {
                for dy in 0..gw.min(ph - y) {
                    for dx in 0..gw.min(pw - x) {
                        idx[(y + dy) * pw + (x + dx)] = dst;
                        dst += 1;
                    }
                }
                x += gw;
            }
            y += gw;
        }
        let mut pos = vec![(0, 0); grid.n_patches()];
        let mut ptr = 0;
        for ty in 0..ph {
            for tx in 0..pw {
                for dy in 0..2 {
                    for dx in 0..2 {
                        pos[idx[ptr / 4] * 4 + ptr % 4] = (ty * 2 + dy, tx * 2 + dx);
                        ptr += 1;
                    }
                }
            }
        }
        (idx, pos)
    }

    /// The window order on a 12x10 patch grid (6x5 merged) with windows
    /// of 4: four windows of 16, 8, 4 and 2 merged tokens, clipped on
    /// both edges; the second window starts at merged column 4 of row
    /// 0, and the first holds four rows of four. Each encoder token's
    /// patch is the one upstream's position table puts there, and the
    /// scatter undoes the gather.
    #[test]
    fn windows_gather_as_upstream_orders_them_and_scatter_undoes_it() {
        let g = PatchGrid { nx: 12, ny: 10 };
        let order = WindowOrder::new(&g, 4);
        assert_eq!(order.ends, vec![16, 24, 28, 30]);
        assert_eq!(order.token_ends(), vec![64, 96, 112, 120]);
        assert_eq!(&order.inv[..6], &[0, 1, 2, 3, 6, 7]);
        assert_eq!(&order.inv[16..18], &[4, 5]);
        assert_eq!(&order.inv[24..], &[24, 25, 26, 27, 28, 29]);

        let (idx, pos) = upstream(&g, 4);
        for (dst, &src) in order.inv.iter().enumerate() {
            assert_eq!(idx[src], dst, "inv_window_idx is window_idx inverted");
        }
        for (t, want) in pos.iter().enumerate() {
            let src = order.inv[t / 4] * 4 + t % 4;
            assert_eq!(g.patch_of(src), *want, "token {t}");
        }

        // Tokens of width 1 numbered by merge order: the gather puts
        // block `inv[d]` at `d`, the scatter of the blocks' first values
        // puts them back.
        let x: Vec<f32> = (0..g.n_patches()).map(|i| i as f32).collect();
        let gathered = order.gather(&x, 1);
        assert_eq!(&gathered[4..8], &[4.0, 5.0, 6.0, 7.0]);
        assert_eq!(&gathered[16..20], &[24.0, 25.0, 26.0, 27.0]);
        let firsts: Vec<f32> = gathered.chunks(4).map(|c| c[0] / 4.0).collect();
        let back = order.scatter(&firsts, 1);
        let raster: Vec<f32> = (0..g.n_tokens()).map(|i| i as f32).collect();
        assert_eq!(back, raster);
    }

    /// A window as large as the grid is the identity: one window, no
    /// reordering (the Qwen2.5-VL order on a small image).
    #[test]
    fn a_window_covering_the_grid_is_the_identity() {
        let g = PatchGrid { nx: 6, ny: 4 };
        let order = WindowOrder::new(&g, 4);
        assert_eq!(order.inv, (0..6).collect::<Vec<_>>());
        assert_eq!(order.ends, vec![6]);
    }
}
