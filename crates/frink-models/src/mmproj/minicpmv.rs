//! The MiniCPM-V vision encoder (`resampler`: MiniCPM-V 2.5, 2.6, 4.0 and
//! 4.5, MiniCPM-o 2.6, 4.0 and 4.5's images), mirroring libmtmd's
//! `tools/mtmd/models/minicpmv.cpp` (`mtmd_graph_minicpmv`) at the pin
//! (docs/plans/multimodal.md, step 7): SigLIP's tower
//! ([`super::siglip`]) over a slice of any shape, its patches taking
//! their positions from a 70x70 table, then a resampler, one
//! cross-attention from learned queries to the patches.
//!
//! ```text
//! emb = siglip(img)                             (ny x nx rows of n_embd)
//! q   = ln_q(query)                          (n_query rows of the text's)
//! v   = ln_kv(kv emb)
//! k   = v + sincos(x, y)                    (the keys' only, not V's)
//! out = attn.out(softmax(Wq q (Wk k)^T / sqrt(128)) Wv v)
//! out = proj ln_post(out)                                      (no bias)
//! ```
//!
//! So every slice becomes `n_query` rows whatever its size. An image
//! within one slice is its overview alone, stretched to the square; any
//! other is an overview and a grid of slices that keep its aspect
//! ([`super::tiles::TileRule::Uhd`]), each encoded alone and decoded
//! causally as a chunk of its own, with the text [`super::markers`] puts
//! around them.
//!
//! `clip.minicpmv_version` changes two things: how many queries a file
//! that does not say has, and the markers ([`Version`]). The versions
//! MiniCPM-V 4.6 and later are other projectors with another graph
//! (`minicpmv4_6`, `minicpmv4_7`, `minicpm_ocr_1_0`), refused by name.

use super::backend::{Host, Tap, VisionOps};
use super::config::{invalid, refused, Arm, MmprojError, VisionHparams};
use super::ops::{Linear, Norm, NormKind};
use super::preprocess::{NormalizedImage, Resize};
use super::projector::Projector;
use super::reader::{u32_key, Reader};
use super::siglip::{self, Siglip, TowerShape, SIGLIP};
use super::tiles::{TileResize, TileRule};

use frink_gguf::{GgufFile, TensorSource};

/// `d_head` of the resampler's attention, a constant of the graph.
const D_HEAD: usize = 128;

/// The side of the position table (`70.0 * i / pos_h` in
/// `mtmd-subcontext.cpp`): SigLIP's at 980 pixels, whatever
/// `clip.vision.image_size` says.
const POSITION_BUCKETS: usize = 70;

/// `max_slice_nums` for a file that has none (`mtmd-image.cpp`).
const DEFAULT_MAX_SLICES: usize = 9;

/// What `clip.minicpmv_version` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    /// 2, or no version: MiniCPM-Llama3-V 2.5.
    V25,
    /// 3 (MiniCPM-V 2.6), 4 (MiniCPM-o 2.6), 5 (MiniCPM-V 4.0), 6
    /// (MiniCPM-o 4.0 as the converter numbers it, MiniCPM-V 4.5 as the
    /// loader's comments do) and 100045 (MiniCPM-o 4.5), which nothing
    /// upstream tells apart.
    V26,
}

impl Version {
    /// `clip.minicpmv_version`, refused where `init_vision` throws
    /// ("unsupported minicpmv version", `mtmd.cpp:1096`). 1 is
    /// MiniCPM-V 2.
    fn of(file: &impl TensorSource) -> Result<Self, MmprojError> {
        match u32_key(file, "clip.minicpmv_version")? {
            None | Some(0 | 2) => Ok(Self::V25),
            Some(3 | 4 | 5 | 6 | 100045) => Ok(Self::V26),
            Some(v) => Err(refused(format!("resampler with clip.minicpmv_version {v}"))),
        }
    }

    /// The queries of a file whose `clip.minicpmv_query_num` is absent or
    /// 0 (`mtmd-model.cpp:190-204`).
    fn default_queries(self) -> usize {
        match self {
            Self::V25 => 96,
            Self::V26 => 64,
        }
    }
}

/// A loaded `resampler` mmproj.
#[derive(Debug, Clone)]
pub struct MiniCpmVision {
    pub hparams: VisionHparams,
    pub version: Version,
    pub tower: Siglip,
    pub resampler: Resampler,
}

/// The projector: learned queries over the patches (`resampler.*`).
#[derive(Debug, Clone)]
pub struct Resampler {
    /// `resampler.query`: `n_query` rows of the text model's width.
    pub query: Vec<f32>,
    pub n_query: usize,
    /// `resampler.kv`: the tower's width to the text model's, no bias.
    pub kv: Linear,
    pub ln_q: Norm,
    pub ln_kv: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub ln_post: Norm,
    /// `resampler.proj`, no bias.
    pub proj: Linear,
}

impl Resampler {
    /// The width of the queries, the attention and the output.
    fn width(&self) -> usize {
        self.proj.w.rows()
    }

    fn forward<B: VisionOps>(
        &self,
        b: &mut B,
        patches: &B::Act,
        (nx, ny): (usize, usize),
        eps: f32,
        tap: &mut Tap,
    ) -> Result<B::Act, MmprojError> {
        let (w, n) = (self.width(), nx * ny);
        let query = b.upload(self.query.clone())?;
        let v = b.linear(&self.kv, patches, n)?;
        let q = b.norm(&self.ln_q, &query, w, eps, NormKind::Layer)?;
        let v = b.norm(&self.ln_kv, &v, w, eps, NormKind::Layer)?;
        let mut k = b.upload(sincos_positions(w, (nx, ny)))?;
        b.add(&mut k, &v)?;

        let q = b.linear(&self.q, &q, self.n_query)?;
        let k = b.linear(&self.k, &k, n)?;
        let v = b.linear(&self.v, &v, n)?;
        let heads = (w / D_HEAD, D_HEAD);
        let out = b.attention(&q, &k, &v, heads, (self.n_query, n), None)?;
        let out = b.linear(&self.o, &out, self.n_query)?;
        tap.emit(b, || "resampler_attn_out".to_string(), &out)?;
        let out = b.norm(&self.ln_post, &out, w, eps, NormKind::Layer)?;
        b.linear(&self.proj, &out, self.n_query)
    }
}

/// The 2D position of each patch of an `nx` by `ny` grid, in raster order:
/// `[sin(x w), cos(x w), sin(y w), cos(y w)]` over `width / 4` frequencies
/// `w`, the column before the row. The graph's own f32 arithmetic
/// (`omega` in `mtmd-subcontext.cpp:1553-1559`, then `ggml_mul`,
/// `ggml_sin` and `ggml_cos`, libm's `sinf` and `cosf` on the CPU),
/// computed on the host for every backend.
fn sincos_positions(width: usize, (nx, ny): (usize, usize)) -> Vec<f32> {
    let n = width / 4;
    let omega: Vec<f32> = (0..n)
        .map(|i| 1.0 / 10000f32.powf(i as f32 / n as f32))
        .collect();
    let mut out = Vec::with_capacity(nx * ny * width);
    for y in 0..ny {
        for x in 0..nx {
            for at in [x as f32, y as f32] {
                out.extend(omega.iter().map(|w| (w * at).sin()));
                out.extend(omega.iter().map(|w| (w * at).cos()));
            }
        }
    }
    out
}

impl MiniCpmVision {
    /// The width of one image embedding: the text model's `n_embd`.
    pub fn n_embd_out(&self) -> usize {
        self.resampler.width()
    }

    /// The rows one slice becomes, whatever its size (`n_output_tokens`).
    pub fn n_tokens(&self) -> usize {
        self.resampler.n_query
    }

    /// The embeddings libmtmd's `mtmd_encode_chunk` produces for one
    /// slice: [`Self::n_tokens`] rows of [`Self::n_embd_out`], on the
    /// host CPU.
    pub fn encode(&self, slice: &NormalizedImage) -> Result<Vec<f32>, MmprojError> {
        self.encode_with(&mut Host, slice, &mut Tap::none())
    }

    /// The tower on backend `b` ([`VisionOps`]), `tap` getting each
    /// intermediate under libmtmd's name for it.
    pub fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        slice: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<Vec<f32>, MmprojError> {
        let hp = &self.hparams;
        let patches = self.tower.forward(hp, b, slice, tap)?;
        let grid = (slice.width / hp.patch_size, slice.height / hp.patch_size);
        let out = self.resampler.forward(b, &patches, grid, hp.eps, tap)?;
        b.download(out)
    }
}

/// The MiniCPM-V arm of `load_hparams` (`mtmd-model.cpp:320-327`): no
/// merge, and `mtmd_image_preprocessor_llava_uhd` with its defaults and
/// no pinpoints, cutting slices of about `clip.vision.image_size` squared.
pub(super) fn arm(
    file: &impl TensorSource,
    image_size: usize,
    patch_size: usize,
) -> Result<Arm, MmprojError> {
    Version::of(file)?;
    // An image within one slice is stretched to the square, and
    // `build_inp` would drop what patches do not cover.
    if image_size == 0 || !image_size.is_multiple_of(patch_size) {
        return Err(refused(format!(
            "resampler with an image of {image_size} in patches of {patch_size}"
        )));
    }
    if file.metadata("clip.vision.image_grid_pinpoints").is_some() {
        return Err(refused(
            "resampler with clip.vision.image_grid_pinpoints (LLaVA 1.6's grids)",
        ));
    }
    let max_slices = u32_key(file, "clip.vision.max_slice_nums")?
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_SLICES);
    // Upstream keeps it in an int32.
    if max_slices > i32::MAX as usize {
        return Err(refused(format!(
            "resampler with clip.vision.max_slice_nums {max_slices}"
        )));
    }
    Ok(Arm {
        norm: NormKind::Layer,
        window: None,
        n_merge: 1,
        resize: Resize::Tiles(TileResize {
            side: image_size,
            rule: TileRule::Uhd {
                align: patch_size,
                max_slices,
            },
        }),
    })
}

/// `load_tensors` for `PROJECTOR_TYPE_MINICPMV`: the tower and
/// `resampler.*`. Everything else a file carries is a weight this graph
/// would not place, refused by name.
pub(super) fn load_minicpmv(file: &GgufFile) -> Result<MiniCpmVision, MmprojError> {
    let projector = Projector::Resampler;
    let hp = super::config::hparams(file, projector)?;
    let version = Version::of(file)?;
    let mut r = Reader::new(file);
    let shape = TowerShape {
        position_buckets: Some(POSITION_BUCKETS),
        ..SIGLIP
    };
    let tower = siglip::load(&mut r, &hp, shape)?;

    let w = r.dim("resampler.proj.weight", 1)?;
    if w == 0 || !w.is_multiple_of(D_HEAD) {
        return Err(refused(format!(
            "resampler of width {w} (its heads are {D_HEAD} wide)"
        )));
    }
    let n_query = u32_key(file, "clip.minicpmv_query_num")?
        .filter(|&n| n > 0)
        .unwrap_or(version.default_queries());
    // The graph reshapes the queries to the count the keys give.
    let held = r.dim("resampler.query", 1)?;
    if held != n_query {
        return Err(invalid(format!(
            "resampler.query holds {held} queries where the file's keys say {n_query}"
        )));
    }
    let no_bias = |w| Linear { w, b: None };
    let resampler = Resampler {
        query: r.required_vector("resampler.query", n_query * w)?,
        n_query,
        kv: no_bias(r.required_matrix("resampler.kv.weight", w, hp.n_embd)?),
        ln_q: r.required_norm("resampler.ln_q", w)?,
        ln_kv: r.required_norm("resampler.ln_kv", w)?,
        q: r.linear("resampler.attn.q", w, w, true)?,
        k: r.linear("resampler.attn.k", w, w, true)?,
        v: r.linear("resampler.attn.v", w, w, true)?,
        o: r.linear("resampler.attn.out", w, w, true)?,
        ln_post: r.required_norm("resampler.ln_post", w)?,
        proj: no_bias(r.required_matrix("resampler.proj.weight", w, w)?),
    };
    // The converter's table of the positions the graph computes: the pin
    // requires it and never reads it.
    if !r.has("resampler.pos_embed_k") {
        return Err(invalid("missing tensor resampler.pos_embed_k"));
    }
    r.ignore("resampler.pos_embed_k");
    // The older name for it, which the pin no longer knows.
    r.ignore("resampler.pos_embed");
    r.refuse_unread(projector.name())?;
    Ok(MiniCpmVision {
        hparams: hp,
        version,
        tower,
        resampler,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The column's angles come before the row's, and each half is every
    /// sine and then every cosine.
    ///
    /// Sabotage: `[y, x]` for `[x, y]`.
    #[test]
    fn a_patchs_column_comes_before_its_row() {
        let p = sincos_positions(8, (3, 2));
        assert_eq!(p.len(), 6 * 8);
        // Patch (row 1, column 2), over the frequencies 1 and 1/100.
        let at = &p[5 * 8..];
        let (slow, row) = (0.01f32, 1.0f32);
        assert_eq!(at[0], 2f32.sin());
        assert!((at[1] - (2.0 * slow).sin()).abs() < 1e-7);
        assert_eq!(at[2], 2f32.cos());
        assert_eq!(at[4], row.sin());
        assert_eq!(at[6], row.cos());
        assert_eq!(p[..8], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    }
}
