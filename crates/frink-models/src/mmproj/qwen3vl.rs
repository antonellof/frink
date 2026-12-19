//! The Qwen3-VL vision encoder (`qwen3vl_merger`) on the host CPU,
//! mirroring libmtmd's `tools/mtmd/models/qwen3vl.cpp` at the pin for a
//! still image (docs/plans/multimodal.md, step 3). Its own graph
//! upstream, its own file here (ADR 0003), built from the blocks it
//! shares with Qwen2-VL ([`super::graph`]):
//!
//! ```text
//! inp   = conv2d(patch_embd.weight, img) + conv2d(patch_embd.weight.1, img)
//! inp   = patches reordered so each 2x2 block is four consecutive tokens
//! inp   = inp + patch_embd.bias
//! inp   = inp + position_embd resized to the patch grid (bilinear, aligned
//!         corners; the table as is when the grid is its square), same order
//! inpL  = pre_ln(inp)                                      (when present)
//! per block il:
//!   cur  = ln1(inpL)                                        (LayerNorm)
//!   Q,K,V = attn_qkv cur + b viewed at 0, n_embd, 2 n_embd; Q, K turned
//!          by the vision M-RoPE (positions as Qwen2-VL's)
//!   cur  = attn_out(softmax(Q K^T / sqrt(d_head)) V) + inpL
//!   inpL = cur + ffn_down(gelu(ffn_up(ln2(cur))))          (no gate)
//!   if deepstack.il: ds += fc2(gelu(fc1(norm(four tokens of inpL))))
//! inpL  = post_ln(inpL)                              (the merger's norm)
//! out   = mm.2(gelu(mm.0(four consecutive tokens concatenated)))
//! out   = [out | ds of the first deepstack block | ds of the next | ...]
//! ```
//!
//! One row per merged token, `n_embd_text * (1 + deepstack blocks)`
//! wide ([`Qwen3VlVision::n_embd_out`]). The text model reads the first
//! `n_embd_text` as the token's embedding and adds slice `j + 1` to the
//! hidden state after its own layer `j` (`src/models/qwen3vl.cpp`'s
//! `deepstack_out`); that is the decode step's, not this file's.

use super::backend::{Host, Tap, VisionOps};
use super::config::{MmprojError, Qwen3VlVision};
use super::graph::{
    resize_position_embeddings, rope_positions, temporal_merge_patches, BlockInputs, PatchGrid,
};
use super::ops::VisionRope;
use super::preprocess::NormalizedImage;

impl Qwen3VlVision {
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

    /// [`Self::encode`], handing `tap` each intermediate under libmtmd's
    /// name for it: `inp_pos_emb` (patches, bias and positions, in merge
    /// order), then each block's as [`super::graph`] names them.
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

        let mut inp = temporal_merge_patches(b, &self.patch, hp, img, &grid)?;
        b.add_rows(&mut inp, &self.patch_bias)?;
        let pos = grid.to_merge_order(&resize_position_embeddings(&self.pos_embd, &grid, e), e);
        let pos = b.upload(pos)?;
        b.add(&mut inp, &pos)?;
        tap.emit(b, || "inp_pos_emb".to_string(), &inp)?;

        let mut inp_l = match &self.pre_ln {
            Some(ln) => b.norm(ln, &inp, e, hp.eps, hp.norm)?,
            None => inp,
        };
        let rope = VisionRope::new(hp.d_head);
        let table = b.rope_table(&rope, &rope_positions(&grid, |t| t))?;
        let inputs = BlockInputs {
            hp,
            n: grid.n_patches(),
            rope: Some((&rope, &table)),
            window_ends: None,
        };

        // Four consecutive tokens are one 2x2 block, so a block's output
        // read as rows of `4 * n_embd` is the merged features
        // (`ggml_reshape_3d(cur, n_embd * merge_factor, n_pos / merge_factor)`).
        let m = grid.n_tokens();
        let mut deepstack = self.deepstack.iter().peekable();
        let mut features = Vec::with_capacity(self.deepstack.len());
        for (il, layer) in self.layers.iter().enumerate() {
            inp_l = layer.forward(b, &inp_l, &inputs, il, tap)?;
            if let Some(ds) = deepstack.next_if(|ds| ds.layer == il) {
                let normed = b.norm(&ds.norm, &inp_l, 4 * e, hp.eps, hp.norm)?;
                features.push(ds.mlp.forward(b, &normed, m)?);
            }
        }

        if let Some(ln) = &self.post_ln {
            inp_l = b.norm(ln, &inp_l, e, hp.eps, hp.norm)?;
        }
        let main = self.merger.forward(b, &inp_l, m)?;
        let main = b.download(main)?;
        let features = features
            .into_iter()
            .map(|f| b.download(f))
            .collect::<Result<Vec<_>, _>>()?;

        // `ggml_concat(embeddings, deepstack_features, 0)`: per merged
        // token, the main row, then each deepstack block's in order.
        let w = self.n_embd_text();
        let mut out = Vec::with_capacity(m * self.n_embd_out());
        for t in 0..m {
            out.extend_from_slice(&main[t * w..(t + 1) * w]);
            for f in &features {
                out.extend_from_slice(&f[t * w..(t + 1) * w]);
            }
        }
        Ok(out)
    }
}
