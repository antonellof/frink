//! The Gemma 3 vision encoder (`gemma3`), mirroring libmtmd's
//! `tools/mtmd/models/siglip.cpp` at the pin (docs/plans/multimodal.md,
//! step 7): the SigLIP tower ([`super::siglip`], which Idefics3 shares),
//! then Gemma 3's own projector arm, here with its loader.
//!
//! ```text
//! inpL  = siglip(img)                        (side x side rows of n_embd)
//! cur   = the side x side grid average-pooled by n_merge  (raster order)
//! cur   = rms_norm(cur) * mm.soft_emb_norm
//! out   = cur mm.input_projection             (the file's [text, n_embd])
//! ```
//!
//! What ggml rounds, this rounds: the image to f16 in `im2col`, K and V
//! to f16 before flash attention, the GELU through its f16 table, and
//! the input projection's activations to f16 (`ggml_mul_mat` of the F16
//! projection takes `vec_dot_type` F16). The pool is `ggml_pool_2d`'s
//! CPU loop (`ggml-cpu/ops.cpp`): an f32 sum over the window's rows,
//! then its columns, divided by the window's area. On Metal the grid is
//! read back for that pool and the rest runs on the device.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, MmprojError, VisionHparams};
use super::ops::{Linear, Matrix, Norm, NormKind};
use super::preprocess::NormalizedImage;
use super::projector::Projector;
use super::reader::Reader;
use super::siglip::{self, Siglip};

use frink_gguf::{GgmlType, GgufFile};
use half::f16;

/// A loaded `gemma3` mmproj.
#[derive(Debug, Clone)]
pub struct Gemma3Vision {
    pub hparams: VisionHparams,
    pub tower: Siglip,
    /// `mm.soft_emb_norm.weight`, the RMS norm's weight (the converter
    /// has added Gemma's 1).
    pub soft_emb_norm: Norm,
    /// `ggml_cont(ggml_transpose(mm.input_projection.weight))`: rows of
    /// the text model's width, columns of `n_embd`.
    pub input_projection: Linear,
}

impl Gemma3Vision {
    /// The width of one image embedding (`n_mmproj_embd`, the input
    /// projection's `ne[0]`): the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.input_projection.w.rows()
    }

    /// Patches a side of the square image.
    pub fn side(&self) -> usize {
        siglip::side(&self.hparams)
    }

    /// Tokens a side after the pool: an image is `pooled_side()^2` rows.
    pub fn pooled_side(&self) -> usize {
        self.side() / self.hparams.n_merge
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// image: `pooled_side()^2` rows of [`Self::n_embd_out`], on the
    /// host CPU.
    pub fn encode(&self, img: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, img, &mut Tap::none())
    }

    /// [`Self::encode`], handing `tap` each intermediate under libmtmd's
    /// name for it (`pos_embed`, then each block's as [`super::graph`]
    /// names them, then `pooled` and `soft_emb_norm`).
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
        let inp_l = self.tower.forward(hp, b, img, tap)?;
        let grid = b.download(inp_l)?;
        let pooled = avg_pool(&grid, side, hp.n_merge, e);
        let pooled = b.upload(pooled)?;
        tap.emit(b, || "pooled".to_string(), &pooled)?;
        let normed = b.norm(&self.soft_emb_norm, &pooled, e, hp.eps, NormKind::Rms)?;
        tap.emit(b, || "soft_emb_norm".to_string(), &normed)?;
        let m = self.pooled_side() * self.pooled_side();
        let out = b.linear(&self.input_projection, &normed, m)?;
        b.download(out)
    }
}

/// `ggml_pool_2d(GGML_OP_POOL_AVG, k, k, k, k, 0, 0)` over a `side` by
/// `side` grid of rows of `e` (raster order, row `y * side + x`), as the
/// CPU computes it: each output an f32 sum over the window's `k` rows
/// then its `k` columns, divided by `k * k`; the output `side / k` a
/// side, raster order.
pub fn avg_pool(grid: &[f32], side: usize, k: usize, e: usize) -> Vec<f32> {
    let out_side = side / k;
    let area = (k * k) as f32;
    let mut out = vec![0f32; out_side * out_side * e];
    for oy in 0..out_side {
        for ox in 0..out_side {
            let dst = &mut out[(oy * out_side + ox) * e..][..e];
            for (c, d) in dst.iter_mut().enumerate() {
                let mut res = 0f32;
                for ky in 0..k {
                    for kx in 0..k {
                        let (y, x) = (oy * k + ky, ox * k + kx);
                        res += grid[(y * side + x) * e + c];
                    }
                }
                *d = res / area;
            }
        }
    }
    out
}

/// `load_tensors` for `PROJECTOR_TYPE_GEMMA3` (`mtmd-model.cpp:2392`),
/// with the graph's own requirements made load-time errors: the SigLIP
/// tower, `mm.input_projection.weight` and
/// `mm.soft_emb_norm.weight`. Everything else a file carries is a weight
/// this graph would not place, refused by name.
pub(super) fn load_gemma3(file: &GgufFile) -> Result<Gemma3Vision, MmprojError> {
    let projector = Projector::Gemma3;
    let name = projector.name();
    let hp = super::config::hparams(file, projector)?;
    let e = hp.n_embd;
    let mut r = Reader::new(file);
    let tower = siglip::load(&mut r, &hp, siglip::SIGLIP)?;
    let soft_emb_norm = Norm {
        w: Some(r.required_vector("mm.soft_emb_norm.weight", e)?),
        b: None,
    };
    let input_projection = Linear {
        w: input_projection(&mut r, e)?,
        b: None,
    };
    r.refuse_unread(name)?;
    Ok(Gemma3Vision {
        hparams: hp,
        tower,
        soft_emb_norm,
        input_projection,
    })
}

/// `mm.input_projection.weight`, stored `ne = [n_embd_text, n_embd]`
/// (HF's `x @ W` layout), as the graph multiplies it:
/// `ggml_cont(ggml_transpose(w))`, a matrix of `n_embd_text` rows of
/// `n_embd`. The converter writes it F16 whatever `--outtype` asks
/// (`Gemma3VisionModel.tensor_force_quant`); F32 transposes the same
/// way. A BF16 or quantized one is a file the converter does not write
/// (and `ggml_cont` of a transposed Q8_0 is no ggml op): refused.
fn input_projection(r: &mut Reader, e: usize) -> Result<Matrix, MmprojError> {
    let name = "mm.input_projection.weight";
    let (shape, dtype, raw) = r
        .raw(name)?
        .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
    let text = shape.first().copied().unwrap_or(0);
    if shape.len() != 2 || shape[1] != e || text == 0 {
        return Err(invalid(format!(
            "{name} has shape {shape:?}, expected [n_embd_text, {e}]"
        )));
    }
    // Element `(row t, col v)` of the transpose is the stored `v * text + t`.
    let at = |i: usize| (i % e) * text + i / e;
    match dtype {
        GgmlType::F32 => {
            let src: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok(Matrix::F32 {
                rows: text,
                cols: e,
                data: (0..text * e).map(|i| src[at(i)]).collect(),
            })
        }
        GgmlType::F16 => {
            let src: Vec<f16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c))
                .collect();
            Ok(Matrix::F16 {
                rows: text,
                cols: e,
                data: (0..text * e).map(|i| src[at(i)]).collect(),
            })
        }
        other => Err(refused(format!("gemma3 {name} stored as {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool over a 4x4 grid of one channel numbered in raster order:
    /// each 2x2 window's mean, windows in raster order. A pool read
    /// with rows and columns swapped gives the transpose (the second
    /// output 10.5 rather than 4.5).
    #[test]
    fn the_pool_averages_each_window_in_raster_order() {
        let grid: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(avg_pool(&grid, 4, 2, 1), [2.5, 4.5, 10.5, 12.5]);
        // Two channels interleaved stay apart.
        let two: Vec<f32> = (0..16).flat_map(|v| [v as f32, -(v as f32)]).collect();
        assert_eq!(
            avg_pool(&two, 4, 4, 2),
            [7.5, -7.5],
            "one window over the whole grid"
        );
    }
}
