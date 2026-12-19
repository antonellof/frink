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
//! ([`super::ops`]). The blocks are the ones `models/qwen3vl.cpp`
//! shares ([`super::graph`]).

use super::backend::{Host, Tap, VisionOps};
use super::config::{MmprojError, Qwen2VlVision};
use super::graph::{rope_positions, temporal_merge_patches, BlockInputs, PatchGrid};
use super::ops::VisionRope;
use super::preprocess::NormalizedImage;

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
    /// The patch grid for a preprocessed image of `(width,
    /// height)` ([`PatchGrid::of`]).
    pub fn grid(&self, size: (usize, usize)) -> Result<PatchGrid, MmprojError> {
        PatchGrid::of(size, self.hparams.patch_size)
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image: [`PatchGrid::n_tokens`] rows of [`Self::n_embd_out`], on
    /// the host CPU.
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::none())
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
        let grid = self.grid((img.width, img.height))?;
        let e = hp.n_embd;

        let mut inp_l = temporal_merge_patches(b, &self.patch, hp, img, &grid)?;
        if let Some(ln) = &self.pre_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }
        let windows = hp.window.map(|w| WindowOrder::new(&grid, w.grid_window));
        if let Some(order) = &windows {
            let host = b.download(inp_l)?;
            inp_l = b.upload(order.gather(&host, e))?;
        }
        // Token `t` (in encoder order) was token `source(t)` of the
        // merge order: its position is that patch's.
        let rope = VisionRope::new(hp.d_head);
        let positions = rope_positions(&grid, |t| match &windows {
            Some(order) => order.inv[t / 4] * 4 + t % 4,
            None => t,
        });
        let table = b.rope_table(&rope, &positions)?;
        let token_ends = windows.as_ref().map(WindowOrder::token_ends);

        for (il, layer) in self.layers.iter().enumerate() {
            // `full_attn ? nullptr : window_mask`.
            let window_ends = match (&hp.window, &token_ends) {
                (Some(w), Some(ends)) if !w.is_full(il) => Some(ends.as_slice()),
                _ => None,
            };
            let inputs = BlockInputs {
                hp,
                n: grid.n_patches(),
                rope: Some((&rope, &table)),
                window_ends,
            };
            inp_l = layer.forward(b, &inp_l, &inputs, il, tap)?;
        }

        if let Some(ln) = &self.post_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }

        // Four consecutive tokens are one 2x2 block: `ggml_reshape_3d(
        // embeddings, n_embd * 4, n_pos / 4)` is a view of the same rows.
        let out = self.merger.forward(b, &inp_l, grid.n_tokens())?;
        let out = b.download(out)?;
        Ok(match &windows {
            Some(order) => order.scatter(&out, self.n_embd_out()),
            None => out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
