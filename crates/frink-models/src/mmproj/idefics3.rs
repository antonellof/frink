//! The Idefics3 vision encoder (`idefics3`: SmolVLM and SmolVLM2),
//! mirroring libmtmd's `tools/mtmd/models/siglip.cpp` at the pin
//! (docs/plans/multimodal.md, step 7): the tower Gemma 3 uses
//! ([`super::siglip`]), then the projector's own arm.
//!
//! ```text
//! cur = siglip(img)                          (side x side rows of n_embd)
//! cur = each s x s block of the grid as one row: its patches' features
//!       end to end, row by row inside the block    (the "pixel shuffle")
//! out = mm.model.fc cur                                        (no bias)
//! ```
//!
//! The tower reads one `image_size` square, and an image is several: an
//! overview and a grid of tiles ([`super::tiles::TileResize`]), each
//! encoded alone (siglip's graph is not in `support_batch`) and decoded
//! causally as a chunk of its own, with the text
//! [`super::markers`] puts between them.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, square_grid, Arm, MmprojError, VisionHparams};
use super::graph::pixel_shuffle;
use super::ops::{Linear, NormKind};
use super::preprocess::{NormalizedImage, Resize};
use super::projector::Projector;
use super::reader::{u32_key, Reader};
use super::siglip::{self, Siglip};
use super::tiles::{TileResize, TileRule, MAX_RESIZE_SIDE};

use frink_gguf::{GgufFile, TensorSource};

/// A loaded `idefics3` mmproj.
#[derive(Debug, Clone)]
pub struct Idefics3Vision {
    pub hparams: VisionHparams,
    pub tower: Siglip,
    /// `mm.model.fc`: `n_merge^2 * n_embd` columns, rows of the text
    /// model's width.
    pub fc: Linear,
}

impl Idefics3Vision {
    /// The width of one image embedding: the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.fc.w.rows()
    }

    /// Patches a side of one tile.
    pub fn side(&self) -> usize {
        siglip::side(&self.hparams)
    }

    /// The rows one tile becomes (`n_output_tokens`: the patches over
    /// `n_merge^2`).
    pub fn n_tokens(&self) -> usize {
        let side = self.side() / self.hparams.n_merge;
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
        let blocks = b.upload(pixel_shuffle(&grid, self.side(), hp.n_merge, hp.n_embd))?;
        tap.emit(b, || "pixel_shuffle".to_string(), &blocks)?;
        let out = b.linear(&self.fc, &blocks, self.n_tokens())?;
        b.download(out)
    }
}

/// The Idefics3 arm of `load_hparams` (`mtmd-model.cpp:437`): the
/// shuffle's factor from `clip.vision.projector.scale_factor`, and the
/// tiling preprocessor with `clip.vision.preproc_image_size` as its
/// longest edge. Upstream defaults the factor to 1, on which its graph
/// asserts (`scale_factor > 1`); and it pads a grid the blocks do not
/// tile with zeros while the token count ignores the padding: refused,
/// as for Gemma 3's pool.
pub(super) fn arm(
    file: &impl TensorSource,
    image_size: usize,
    patch_size: usize,
) -> Result<Arm, MmprojError> {
    let n_merge = u32_key(file, "clip.vision.projector.scale_factor")?.unwrap_or(1);
    if n_merge == 1 {
        return Err(invalid(
            "idefics3 with a pixel shuffle of 1 (clip.vision.projector.scale_factor \
             must be above 1)",
        ));
    }
    square_grid(
        "idefics3",
        ("pixel shuffle", "shuffled"),
        image_size,
        patch_size,
        n_merge,
    )?;
    let longest_edge = u32_key(file, "clip.vision.preproc_image_size")?.filter(|&n| n > 0);
    if let Some(n) = longest_edge.filter(|&n| n > MAX_RESIZE_SIDE) {
        return Err(refused(format!(
            "idefics3 with clip.vision.preproc_image_size {n} (at most {MAX_RESIZE_SIDE})"
        )));
    }
    Ok(Arm {
        norm: NormKind::Layer,
        window: None,
        n_merge,
        resize: Resize::Tiles(TileResize {
            side: image_size,
            rule: longest_edge.map_or(TileRule::Nearest, TileRule::LongestEdge),
        }),
    })
}

/// `load_tensors` for `PROJECTOR_TYPE_IDEFICS3`: the tower and
/// `mm.model.fc.weight`. Everything else a file carries is a weight this
/// graph would not place, refused by name.
pub(super) fn load_idefics3(file: &GgufFile) -> Result<Idefics3Vision, MmprojError> {
    let projector = Projector::Idefics3;
    let hp = super::config::hparams(file, projector)?;
    let mut r = Reader::new(file);
    let tower = siglip::load(&mut r, &hp, siglip::SIGLIP)?;
    let name = "mm.model.fc.weight";
    let rows = r.dim(name, 1)?;
    let fc = Linear {
        w: r.required_matrix(name, rows, hp.n_embd * hp.n_merge * hp.n_merge)?,
        b: None,
    };
    r.refuse_unread(projector.name())?;
    Ok(Idefics3Vision {
        hparams: hp,
        tower,
        fc,
    })
}
