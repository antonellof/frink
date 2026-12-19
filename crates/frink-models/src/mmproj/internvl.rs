//! The InternVL vision encoder (`internvl`: InternVL 2.5 and 3),
//! mirroring libmtmd's `tools/mtmd/models/internvl.cpp` at the pin
//! (docs/plans/multimodal.md, step 7): the ViT of [`super::siglip`] with
//! a class token, then the projector.
//!
//! ```text
//! cur = vit([class_embd; patches] + position_embd)[1..]
//! cur = each s x s block of the grid as one row      (the "pixel shuffle")
//! cur = LayerNorm(cur, eps 1e-5) * mm.model.mlp.0 + bias
//! out = mm.model.mlp.3(gelu(mm.model.mlp.1(cur)))        (both with bias)
//! ```
//!
//! The graph norms by RMS for the tower InternVL 2.5 and 3 use from 26B
//! up and by LayerNorm for every other, and knows it by its size alone
//! ([`norm_kind`]). The blocks may norm Q and K and scale their two
//! outputs ([`super::config::VisionLayer`]).
//!
//! An image is its tiles and then an overview, or the overview alone
//! when neither side is over one tile ([`super::tiles::TileRule::BestOf`]),
//! between `<img>` and `</img>` ([`super::markers`]), decoded causally.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, square_grid, Arm, MergerMlp, MmprojError, VisionHparams};
use super::graph::pixel_shuffle;
use super::image::MAX_PIXELS;
use super::ops::{Norm, NormKind};
use super::preprocess::{NormalizedImage, Resize};
use super::projector::Projector;
use super::reader::{u32_key, BlockShape, Reader};
use super::siglip::{self, Siglip, TowerShape};
use super::tiles::{grid_candidates, TileResize, TileRule, MAX_RESIZE_SIDE};

use frink_gguf::{GgufFile, GgufValue, TensorSource};

/// The projector's own norm: "pytorch's default eps = 1e-5".
const PROJECTOR_EPS: f32 = 1e-5;

/// A loaded `internvl` mmproj.
#[derive(Debug, Clone)]
pub struct InternVlVision {
    pub hparams: VisionHparams,
    pub tower: Siglip,
    /// `mm.model.mlp.0`, over a shuffled block's `n_merge^2 * n_embd`.
    pub norm: Norm,
    /// `mm.model.mlp.1` and `mm.model.mlp.3`.
    pub mlp: MergerMlp,
}

impl InternVlVision {
    /// The width of one image embedding: the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.mlp.fc2.w.rows()
    }

    /// The rows one tile becomes (`n_output_tokens`).
    pub fn n_tokens(&self) -> usize {
        let side = siglip::side(&self.hparams) / self.hparams.n_merge;
        side * side
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// tile: [`Self::n_tokens`] rows of [`Self::n_embd_out`], on the
    /// host CPU.
    pub fn encode(&self, tile: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, tile, &mut Tap::none())
    }

    /// The tower on backend `b` ([`VisionOps`]), `tap` getting each
    /// intermediate under libmtmd's name for it (the tower's, then
    /// `pixel_shuffle`).
    pub fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        tile: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<Vec<f32>, MmprojError> {
        let hp = &self.hparams;
        let grid = self.tower.forward(hp, b, tile, tap)?;
        let grid = b.download(grid)?;
        let side = siglip::side(hp);
        let blocks = b.upload(pixel_shuffle(&grid, side, hp.n_merge, hp.n_embd))?;
        tap.emit(b, || "pixel_shuffle".to_string(), &blocks)?;
        let width = hp.n_embd * hp.n_merge * hp.n_merge;
        let cur = b.norm(&self.norm, &blocks, width, PROJECTOR_EPS, NormKind::Layer)?;
        let out = self.mlp.forward(b, &cur, self.n_tokens())?;
        b.download(out)
    }
}

/// `norm_t` (`models/internvl.cpp`): the 6B ViT is told by its width and
/// depth.
fn norm_kind(n_embd: usize, n_layer: usize) -> NormKind {
    if (n_embd, n_layer) == (3200, 45) {
        NormKind::Rms
    } else {
        NormKind::Layer
    }
}

/// The InternVL arm of `load_hparams` (`mtmd-model.cpp:357-369`): the
/// shuffle's factor, 1 when absent, and the tiling preprocessor's least
/// and most tiles, 1 and 12 when absent.
///
/// Upstream enumerates every grid up to the file's most tiles, in 32-bit
/// products of pixels. Here a file whose largest grid would pass what an
/// image may be resized to, or hold more pixels than frink decodes, is
/// refused, which bounds the enumeration and the products too.
pub(super) fn arm(
    file: &impl TensorSource,
    image_size: usize,
    patch_size: usize,
    (n_embd, n_layer): (usize, usize),
) -> Result<Arm, MmprojError> {
    let n_merge = u32_key(file, "clip.vision.projector.scale_factor")?.unwrap_or(1);
    square_grid(
        "internvl",
        ("pixel shuffle", "shuffled"),
        image_size,
        patch_size,
        n_merge,
    )?;
    // The common loader puts these in front of the arm's own grids.
    if let Some(GgufValue::Array(p)) = file.metadata("clip.vision.image_grid_pinpoints") {
        if !p.is_empty() {
            return Err(refused("internvl with clip.vision.image_grid_pinpoints"));
        }
    }
    let min = u32_key(file, "clip.vision.preproc_min_tiles")?.unwrap_or(1);
    let max = u32_key(file, "clip.vision.preproc_max_tiles")?.unwrap_or(12);
    let pixels = (max as u64).saturating_mul((image_size * image_size) as u64);
    if max.saturating_mul(image_size) > MAX_RESIZE_SIDE || pixels > MAX_PIXELS {
        return Err(refused(format!(
            "internvl with clip.vision.preproc_max_tiles {max} of {image_size}x{image_size} \
             pixels: at most {MAX_RESIZE_SIDE} pixels a side and {MAX_PIXELS} in all"
        )));
    }
    if min == 0 || min > max || grid_candidates(min, max).next().is_none() {
        return Err(invalid(format!(
            "internvl with clip.vision.preproc_min_tiles {min} and preproc_max_tiles {max}: \
             no grid of tiles"
        )));
    }
    Ok(Arm {
        norm: norm_kind(n_embd, n_layer),
        window: None,
        n_merge,
        resize: Resize::Tiles(TileResize {
            side: image_size,
            rule: TileRule::BestOf { min, max },
        }),
    })
}

/// `load_tensors` for `PROJECTOR_TYPE_INTERNVL`: the tower, with the
/// class token and the position table its graph asserts, and the
/// projector's norm and MLP, every weight and bias required. Everything
/// else a file carries is refused by name.
pub(super) fn load_internvl(file: &GgufFile) -> Result<InternVlVision, MmprojError> {
    let projector = Projector::InternVl;
    let hp = super::config::hparams(file, projector)?;
    let mut r = Reader::new(file);
    let tower = siglip::load(
        &mut r,
        &hp,
        TowerShape {
            class_token: true,
            position_buckets: None,
            blocks: BlockShape {
                fused_qkv: false,
                qkv_bias_required: false,
                legacy_ffn_swap: false,
                qk_norm_and_layer_scale: true,
            },
        },
    )?;
    let width = hp.n_embd * hp.n_merge * hp.n_merge;
    let norm = r.required_norm("mm.model.mlp.0", width)?;
    let mlp = r.merger("mm.model.mlp.1", "mm.model.mlp.3", width)?;
    r.refuse_unread(projector.name())?;
    Ok(InternVlVision {
        hparams: hp,
        tower,
        norm,
        mlp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the 6B ViT (3200 wide, 45 blocks) is normed by RMS; both
    /// numbers count.
    ///
    /// Sabotage: compare the width alone.
    #[test]
    fn the_six_billion_tower_is_known_by_width_and_depth() {
        assert_eq!(norm_kind(3200, 45), NormKind::Rms);
        for (e, l) in [(3200, 24), (1024, 45), (1024, 24)] {
            assert_eq!(norm_kind(e, l), NormKind::Layer);
        }
    }
}
