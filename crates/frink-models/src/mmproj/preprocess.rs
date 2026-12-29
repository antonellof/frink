//! Image preprocessing as libmtmd does it at the pin
//! (`tools/mtmd/mtmd-image.cpp`): a target size ([`Resize`]: Qwen-VL's
//! `smart_resize`, Pixtral's `smart_resize` box with the image
//! letterboxed into it, or Gemma 3's and LLaVA's fixed square with the
//! image letterboxed into it), Pillow's resampling on the 8-bit RGB image
//! (bicubic, but bilinear for Gemma 3 and Lanczos for Idefics3, whose
//! images are also cut into tiles: [`super::tiles`]), then the
//! f32 image `(v / 255 - mean[c]) / std[c]`.
//!
//! The input is an already decoded, interleaved RGB buffer. Decoding
//! PNG or JPEG is a later step (docs/plans/multimodal.md): llama-server
//! decodes with stb_image, and a decoder that rounds a JPEG's IDCT
//! differently changes the pixels before any of this runs.

use super::config::MmprojError;
use super::tiles::{ImageParts, TileResize, TileRule};

/// An 8-bit RGB image, rows top to bottom, `[r, g, b]` per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// `data` must hold `width * height` pixels of three bytes.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!(
                "image is {width}x{height}: both sides must be positive"
            ));
        }
        let want = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| format!("image {width}x{height} does not fit in memory"))?;
        if data.len() != want {
            return Err(format!(
                "image {width}x{height} needs {want} RGB bytes, got {}",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }
}

/// The normalised f32 image the encoder reads: interleaved RGB, the
/// same layout as [`RgbImage`].
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// `smart_resize`'s options (`calc_size_opt`) with no `longest_edge`,
/// for `mtmd_image_preprocessor_dyn_size` (Qwen-VL, Pixtral).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmartResize {
    /// `patch_size * n_merge`: both sides end a multiple of it.
    pub align: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// `hparams.image_round_half_even`: Python's `round` (half to even,
    /// `std::nearbyint`) where the arm sets it (Qwen-VL), else
    /// `std::round` (half away from zero; Pixtral, `mtmd-model.h:93`).
    pub round_half_even: bool,
}

impl SmartResize {
    /// `img_tool::calc_size_preserved_ratio` with `longest_edge = 0`,
    /// then `limit_long_edge`. Returns `(width, height)`. The arithmetic
    /// is f32 where upstream's is.
    pub fn target(&self, width: usize, height: usize) -> (usize, usize) {
        let f = self.align as f32;
        let align = self.align as i64;
        // `static_cast<int>(even ? std::nearbyint(q) : std::round(q)) * f`.
        let even = self.round_half_even;
        let round_by = |x: f32| {
            let q = x / f;
            (if even { q.round_ties_even() } else { q.round() }) as i64 * align
        };
        let ceil_by = |x: f32| (x / f).ceil() as i64 * align;
        let floor_by = |x: f32| (x / f).floor() as i64 * align;
        let (w, h) = (width as f32, height as f32);
        let mut w_bar = align.max(round_by(w));
        let mut h_bar = align.max(round_by(h));
        let (min_px, max_px) = (self.min_pixels as i64, self.max_pixels as i64);
        if max_px > 0 && h_bar * w_bar > max_px {
            let beta = (h * w / max_px as f32).sqrt();
            h_bar = align.max(floor_by(h / beta));
            w_bar = align.max(floor_by(w / beta));
        } else if min_px > 0 && h_bar * w_bar < min_px {
            let beta = (min_px as f32 / (h * w)).sqrt();
            h_bar = ceil_by(h * beta);
            w_bar = ceil_by(w * beta);
        }
        if max_px > 0 {
            (w_bar, h_bar) = limit_long_edge((w_bar, h_bar), align, max_px);
        }
        (w_bar as usize, h_bar as usize)
    }
}

/// `img_tool::limit_long_edge`: a thin image's short edge was raised to
/// `align`, so a size past `max_pixels` has its long one cut.
pub(super) fn limit_long_edge((w, h): (i64, i64), align: i64, max_pixels: i64) -> (i64, i64) {
    if w * h <= max_pixels {
        return (w, h);
    }
    let long = align.max(max_pixels / w.min(h) / align * align);
    if w > h {
        (long, h)
    } else {
        (w, long)
    }
}

/// How a preprocessor sizes the image before normalising it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resize {
    /// `mtmd_image_preprocessor_dyn_size` with `PAD_NONE` (Qwen-VL):
    /// resize with the bicubic filter to [`SmartResize::target`].
    Smart(SmartResize),
    /// `mtmd_image_preprocessor_dyn_size` with the default `PAD_CEIL`
    /// and black (Pixtral, whose arm sets `PAD_NONE` only for the
    /// longest-edge preprocessor, `mtmd-model.cpp:496-528`): the image
    /// scaled with the bicubic filter to fit the [`SmartResize::target`]
    /// box, its aspect kept, and centred on black ([`letterbox`]).
    SmartLetterbox(SmartResize),
    /// `mtmd_image_preprocessor_fixed_size` with the default `PAD_CEIL`:
    /// the image scaled with `filter` to fit a `side` square, its aspect
    /// kept, and centred on `pad` ([`letterbox`]). Gemma 3 takes
    /// `RESIZE_ALGO_BILINEAR` on black, LLaVA the default bicubic on
    /// CLIP's mean colour.
    Letterbox {
        side: usize,
        filter: Resample,
        /// `hparams.image_pad_color`.
        pad: [u8; 3],
    },
    /// `mtmd_image_preprocessor_idefics3`, `_internvl` and `_llava_uhd`
    /// (LLaVA 1.6's and MiniCPM-V's): an overview and a grid of tiles.
    Tiles(TileResize),
    /// `mtmd_image_preprocessor_muse_glimmer`: stretched with the Lanczos
    /// filter to [`CellResize::target`], no padding.
    Cells(CellResize),
}

/// Muse Glimmer's sizing (`muse_glimmer_grid_size`, transformers'
/// `get_aspect_ratio_preserving_size`): whole cells of `cell` pixels a
/// side, at most `max_cells`, near the image's own aspect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellResize {
    /// `patch_size * n_merge`: one output token's side.
    pub cell: usize,
    /// `image_max_pixels / cell^2`.
    pub max_cells: usize,
}

impl CellResize {
    /// `(width, height)` in pixels. The image's own size in cells, scaled
    /// down by its area when that is over the cap; then of the four
    /// floors and ceilings that fit, the one nearest the image's aspect
    /// (height over width, by absolute difference), the larger on a tie.
    /// The arithmetic is f64, as upstream's.
    pub fn target(&self, width: usize, height: usize) -> (usize, usize) {
        let cap = self.max_cells as f64;
        let (mut down, mut across) = (
            height as f64 / self.cell as f64,
            width as f64 / self.cell as f64,
        );
        let ratio = if down > 0.0 { across / down } else { 1.0 };
        if down * across > cap {
            down = (cap / ratio).sqrt();
            across = down * ratio;
        }
        let aspect = height as f64 / width as f64;
        let mut best: Option<(f64, usize, usize)> = None;
        for h in [down.floor(), down.ceil()] {
            for w in [across.floor(), across.ceil()] {
                if h < 1.0 || w < 1.0 || h * w > cap {
                    continue;
                }
                let off = (h / w - aspect).abs();
                let (h, w) = (h as usize, w as usize);
                if best.is_none_or(|(d, bh, bw)| off < d || (off == d && h * w > bh * bw)) {
                    best = Some((off, h, w));
                }
            }
        }
        // `std::lround`, half away from zero, and at least one cell.
        let near = |v: f64| (v.round() as usize).max(1);
        let (h, w) = best.map_or((near(down), near(across)), |(_, h, w)| (h, w));
        (w * self.cell, h * self.cell)
    }
}

impl Resize {
    /// The side of the square the tower reads, whole image or tile; 0
    /// where the preprocessor sizes each image or tile.
    pub fn square_side(&self) -> usize {
        match self {
            Self::Tiles(TileResize {
                rule: TileRule::Uhd { .. },
                ..
            }) => 0,
            Self::Letterbox { side, .. } | Self::Tiles(TileResize { side, .. }) => *side,
            Self::Smart(_) | Self::SmartLetterbox(_) | Self::Cells(_) => 0,
        }
    }

    /// The sizes [`Self::apply`] gives a `width` by `height` image's
    /// parts, worked out without touching a pixel.
    pub fn plan(
        &self,
        width: usize,
        height: usize,
    ) -> Result<ImageParts<(usize, usize)>, MmprojError> {
        Ok(match self {
            Self::Smart(smart) | Self::SmartLetterbox(smart) => {
                ImageParts::One(smart.target(width, height))
            }
            Self::Letterbox { side, .. } => ImageParts::One((*side, *side)),
            Self::Cells(cells) => ImageParts::One(cells.target(width, height)),
            Self::Tiles(tiles) => {
                let Some(grid) = tiles.grid(width, height)? else {
                    return Ok(ImageParts::One((tiles.side, tiles.side)));
                };
                ImageParts::Tiled {
                    overview: grid.overview,
                    tiles: vec![grid.tile; grid.cols * grid.rows],
                    cols: grid.cols,
                    rows: grid.rows,
                }
            }
        })
    }

    /// `img` as the tower reads it, before normalising: resized, or cut
    /// into an overview and tiles.
    pub fn apply(&self, img: &RgbImage) -> Result<ImageParts<RgbImage>, MmprojError> {
        Ok(ImageParts::One(match self {
            Self::Smart(smart) => {
                let (w, h) = smart.target(img.width, img.height);
                resize_bicubic(img, w, h)
            }
            Self::SmartLetterbox(smart) => letterbox(
                img,
                smart.target(img.width, img.height),
                Resample::Bicubic,
                [0; 3],
            ),
            Self::Letterbox { side, filter, pad } => letterbox(img, (*side, *side), *filter, *pad),
            Self::Tiles(tiles) => return tiles.cut(img),
            Self::Cells(cells) => {
                let (w, h) = cells.target(img.width, img.height);
                resize_pillow(img, w, h, Resample::Lanczos)
            }
        }))
    }
}

/// Pillow's fixed-point precision (`PRECISION_BITS`): 32 - 8 - 2.
const PRECISION_BITS: u32 = 22;

/// The resampling filter (`resize_algo`): those libmtmd's served
/// preprocessors use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resample {
    /// `RESIZE_ALGO_BILINEAR`: the triangle, support 1.
    Bilinear,
    /// `RESIZE_ALGO_BICUBIC`: Pillow's cubic, `a = -0.5`, support 2.
    Bicubic,
    /// `RESIZE_ALGO_LANCZOS`: the sinc windowed by its own first lobe,
    /// support 3.
    Lanczos,
}

impl Resample {
    /// `filter_support`.
    fn support(self) -> f64 {
        match self {
            Self::Bilinear => 1.0,
            Self::Bicubic => 2.0,
            Self::Lanczos => 3.0,
        }
    }

    /// `resample_filter`: the weight at distance `x`.
    fn weight(self, x: f64) -> f64 {
        let signed = x;
        let x = x.abs();
        match self {
            Self::Lanczos => {
                let sinc = |v: f64| {
                    if v == 0.0 {
                        return 1.0;
                    }
                    let v = v * std::f64::consts::PI;
                    v.sin() / v
                };
                if (-3.0..3.0).contains(&signed) {
                    sinc(signed) * sinc(signed / 3.0)
                } else {
                    0.0
                }
            }
            Self::Bilinear => {
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Self::Bicubic => {
                let a = -0.5;
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
        }
    }
}

/// One dimension's filter (`precompute_weights`): per output pixel, the
/// first input pixel, the count, and the fixed-point weights.
struct Filter {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn precompute(in_size: usize, out_size: usize, filter: Resample) -> Filter {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // `static_cast<int>`: truncation toward zero.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let row = &mut pre[xx * ksize..(xx + 1) * ksize];
        let mut ww = 0.0;
        for (x, w) in row.iter_mut().enumerate().take(xmax) {
            *w = filter.weight((x as f64 + xmin as f64 - center + 0.5) * ss);
            ww += *w;
        }
        if ww != 0.0 {
            for w in row.iter_mut().take(xmax) {
                *w /= ww;
            }
        }
        bounds.push((xmin, xmax));
    }
    let fxp = f64::from(1u32 << PRECISION_BITS);
    let weights = pre
        .iter()
        .map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32)
        .collect();
    Filter {
        ksize,
        bounds,
        weights,
    }
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn horizontal(src: &[u8], in_w: usize, h: usize, out_w: usize, filter: Resample) -> Vec<u8> {
    let f = precompute(in_w, out_w, filter);
    let mut out = vec![0u8; out_w * h * 3];
    for yy in 0..h {
        let row = &src[yy * in_w * 3..(yy + 1) * in_w * 3];
        for xx in 0..out_w {
            let (xmin, xcnt) = f.bounds[xx];
            let k = &f.weights[xx * f.ksize..];
            let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
            for x in 0..xcnt {
                let p = &row[(xmin + x) * 3..];
                for c in 0..3 {
                    ss[c] += i32::from(p[c]) * k[x];
                }
            }
            for c in 0..3 {
                out[(yy * out_w + xx) * 3 + c] = clip8(ss[c] >> PRECISION_BITS);
            }
        }
    }
    out
}

fn vertical(src: &[u8], w: usize, in_h: usize, out_h: usize, filter: Resample) -> Vec<u8> {
    let f = precompute(in_h, out_h, filter);
    let row_elems = w * 3;
    let mut out = vec![0u8; row_elems * out_h];
    let mut acc = vec![0i32; row_elems];
    for yy in 0..out_h {
        let (ymin, ycnt) = f.bounds[yy];
        let k = &f.weights[yy * f.ksize..];
        acc.fill(1 << (PRECISION_BITS - 1));
        for (y, &wt) in k.iter().enumerate().take(ycnt) {
            let row = &src[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a += i32::from(p) * wt;
            }
        }
        for (o, &a) in out[yy * row_elems..].iter_mut().zip(&acc) {
            *o = clip8(a >> PRECISION_BITS);
        }
    }
    out
}

/// `img_tool::resize_pillow`: Pillow's separable resampling,
/// horizontal pass first, a pass skipped when its side is unchanged.
pub fn resize_pillow(img: &RgbImage, width: usize, height: usize, filter: Resample) -> RgbImage {
    let mut data = img.data.clone();
    let (mut w, h) = (img.width, img.height);
    if width != w {
        data = horizontal(&data, w, h, width, filter);
        w = width;
    }
    if height != h {
        data = vertical(&data, w, h, height, filter);
    }
    RgbImage {
        width,
        height,
        data,
    }
}

/// `img_tool::resize` with `PAD_NONE` and `RESIZE_ALGO_BICUBIC`.
pub fn resize_bicubic(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    resize_pillow(img, width, height, Resample::Bicubic)
}

/// `img_tool::resize` to `(width, height)` with `PAD_CEIL` and `pad`
/// (`mtmd-image.cpp:98-150`): an image already that size is copied;
/// otherwise `scale = min(width / w, height / h)` in f32, each side
/// `min(ceil(w * scale), width)` (and `height`), resampled to that with
/// `filter`, and placed at `((width - new_w) / 2, (height - new_h) /
/// 2)` on `pad`.
pub fn letterbox(
    img: &RgbImage,
    (width, height): (usize, usize),
    filter: Resample,
    pad: [u8; 3],
) -> RgbImage {
    if img.width == width && img.height == height {
        return img.clone();
    }
    let scale = (width as f32 / img.width as f32).min(height as f32 / img.height as f32);
    // `static_cast<int>(std::ceil(...))`, then `std::min` with the side.
    let fit = |n: usize, side: usize| ((n as f32 * scale).ceil() as usize).min(side);
    let (new_w, new_h) = (fit(img.width, width), fit(img.height, height));
    let resized = resize_pillow(img, new_w, new_h, filter);
    let (ox, oy) = ((width - new_w) / 2, (height - new_h) / 2);
    let mut data = pad.repeat(width * height);
    for y in 0..new_h {
        let src = &resized.data[y * new_w * 3..(y + 1) * new_w * 3];
        let at = ((y + oy) * width + ox) * 3;
        data[at..at + new_w * 3].copy_from_slice(src);
    }
    RgbImage {
        width,
        height,
        data,
    }
}

/// `mtmd_image_f32::from_u8` then `normalize`: `v / 255.0f`, then
/// `(v - mean[c]) / std[c]`, each in f32.
pub fn normalize(img: &RgbImage, mean: [f32; 3], std: [f32; 3]) -> NormalizedImage {
    let data = img
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|px| (0..3).map(move |c| (f32::from(px[c]) / 255.0 - mean[c]) / std[c]))
        .collect();
    NormalizedImage {
        width: img.width,
        height: img.height,
        data,
    }
}

/// The projector's preprocessor: resized as [`Resize`] says, then
/// normalised.
pub fn preprocess(
    img: &RgbImage,
    resize: &Resize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<ImageParts<NormalizedImage>, MmprojError> {
    resize
        .apply(img)?
        .try_map(|part| Ok(normalize(&part, mean, std)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen2-VL's align with the minimum off, so only the rounding acts.
    const QWEN: SmartResize = SmartResize {
        align: 28,
        min_pixels: 0,
        max_pixels: 2116 * 28 * 28,
        round_half_even: true,
    };

    /// Muse Glimmer's sizes, worked by hand from the four candidates: an
    /// exact fit stays; 105x68 in cells of 28 (3.75 by 2.43) takes 3 by 2,
    /// whose aspect 0.667 is nearest 0.648 (4 by 3 is 0.75); over the cap
    /// the area scales first; and a strip thinner than a cell is one cell
    /// high.
    #[test]
    fn cells_keep_the_aspect_and_the_cap() {
        let c = CellResize {
            cell: 28,
            max_cells: 1024,
        };
        assert_eq!(c.target(56, 84), (56, 84));
        assert_eq!(c.target(105, 68), (84, 56));
        assert_eq!(c.target(10, 10), (28, 28));
        assert_eq!(c.target(280, 5), (280, 28));
        let (w, h) = c.target(4000, 3000);
        assert!(w / 28 * (h / 28) <= 1024 && w > h, "{w}x{h}");
        // Too long for the cap even one cell high: rounded, not refused.
        let one = CellResize {
            cell: 28,
            max_cells: 1,
        };
        assert_eq!(one.target(280, 28), (84, 28));
    }

    /// `smart_resize`'s three branches and its rounding: Python's
    /// `round` is half to even, so 42 / 28 = 1.5 rounds to 2 (56) and
    /// 70 / 28 = 2.5 rounds to 2 (56) as well; `std::round` would give
    /// 84 for the second.
    #[test]
    fn smart_resize_rounds_half_to_even_and_takes_each_branch() {
        assert_eq!(QWEN.target(70, 42), (56, 56));
        // Below the minimum: scaled up, each side ceiled.
        let tiny = SmartResize {
            align: 8,
            min_pixels: 512,
            max_pixels: 2560,
            round_half_even: true,
        };
        assert_eq!(tiny.target(21, 13), (32, 24));
        // Above the maximum: scaled down, each side floored.
        assert_eq!(tiny.target(70, 45), (56, 40));
        // A thin strip: the short side is raised to `align`, and
        // `limit_long_edge` cuts the long one back under the maximum.
        assert_eq!(tiny.target(1000, 1), (320, 8));
    }

    /// Pixtral's arm leaves `image_round_half_even` false, so a side at
    /// a half step rounds away from zero (`std::round`): 68 / 8 = 8.5
    /// is 72, where Qwen-VL's half to even gives 64.
    #[test]
    fn without_half_to_even_a_half_step_rounds_up() {
        let pixtral = SmartResize {
            align: 8,
            min_pixels: 512,
            max_pixels: 65536,
            round_half_even: false,
        };
        assert_eq!(pixtral.target(105, 68), (104, 72));
        let even = SmartResize {
            round_half_even: true,
            ..pixtral
        };
        assert_eq!(even.target(105, 68), (104, 64));
    }

    /// An unchanged size is a copy, and a constant image stays constant
    /// through both passes (the weights sum to one in fixed point).
    #[test]
    fn resizing_keeps_a_flat_image_flat_and_skips_unchanged_sides() {
        let img = RgbImage::new(5, 3, [10u8, 200, 77].repeat(15)).unwrap();
        assert_eq!(resize_bicubic(&img, 5, 3), img);
        let up = resize_bicubic(&img, 9, 7);
        assert!(up.data.chunks(3).all(|p| p == [10, 200, 77]));
        let down = resize_bicubic(&img, 2, 2);
        assert!(down.data.chunks(3).all(|p| p == [10, 200, 77]));
    }

    /// Pillow's bicubic overshoots at an edge (a = -0.5 has negative
    /// lobes) and the result is clipped to [0, 255]: a step from 0 to
    /// 255 upsampled has both a 0 and a 255 and values between, and
    /// nothing outside.
    #[test]
    fn a_step_upsampled_rings_and_is_clipped() {
        let mut data = Vec::new();
        for x in 0..6 {
            let v = if x < 3 { 0 } else { 255 };
            data.extend([v, v, v]);
        }
        let img = RgbImage::new(6, 1, data).unwrap();
        let up = resize_bicubic(&img, 15, 1);
        let r: Vec<u8> = up.data.chunks(3).map(|p| p[0]).collect();
        assert_eq!(r[0], 0);
        assert_eq!(r[14], 255);
        assert!(r.iter().any(|&v| v > 0 && v < 255), "{r:?}");
    }

    /// Pillow's triangle filter: upsampling a two-pixel row by two puts
    /// each output a quarter and three quarters of the way between its
    /// neighbours (the bicubic filter would overshoot instead), and the
    /// edges clamp to the nearest pixel.
    #[test]
    fn the_bilinear_filter_interpolates_linearly() {
        let img = RgbImage::new(2, 1, vec![0, 0, 0, 200, 200, 200]).unwrap();
        let up = resize_pillow(&img, 4, 1, Resample::Bilinear);
        let r: Vec<u8> = up.data.chunks(3).map(|p| p[0]).collect();
        assert_eq!(r, [0, 50, 150, 200]);
    }

    /// A 4x2 image into a 6x6 square: scaled by 1.5 to 6x3, centred with
    /// one black row above (`(6 - 3) / 2 = 1`, truncated) and two below.
    /// A taller image is centred across instead, and a square of the
    /// right size is copied.
    #[test]
    fn letterboxing_keeps_the_aspect_and_centres_on_black() {
        let img = RgbImage::new(4, 2, [90u8, 90, 90].repeat(8)).unwrap();
        let out = letterbox(&img, (6, 6), Resample::Bilinear, [0; 3]);
        let rows: Vec<Vec<u8>> = out
            .data
            .chunks(18)
            .map(|row| row.chunks(3).map(|p| p[0]).collect())
            .collect();
        assert_eq!(rows[0], [0; 6]);
        for row in &rows[1..4] {
            assert_eq!(row, &[90; 6]);
        }
        assert_eq!(rows[4], [0; 6]);
        assert_eq!(rows[5], [0; 6]);

        let tall = RgbImage::new(2, 4, [90u8, 90, 90].repeat(8)).unwrap();
        let out = letterbox(&tall, (6, 6), Resample::Bilinear, [0; 3]);
        let first: Vec<u8> = out.data[..18].chunks(3).map(|p| p[0]).collect();
        assert_eq!(first, [0, 90, 90, 90, 0, 0]);

        let square = RgbImage::new(6, 6, (0..108).map(|v| v as u8).collect()).unwrap();
        assert_eq!(
            letterbox(&square, (6, 6), Resample::Bilinear, [0; 3]),
            square
        );

        // The pad is the caller's colour, per channel (LLaVA's).
        let out = letterbox(&tall, (6, 6), Resample::Bicubic, [122, 116, 104]);
        assert_eq!(out.data[..6], [122, 116, 104, 90, 90, 90]);

        // Into a box that is not square (Pixtral's): a 31x19 image into
        // 32x16 is scaled by 16/19 to 27x16 (the height's `ceil` capped
        // at the box) and centred two columns in.
        let img = RgbImage::new(31, 19, [90u8, 90, 90].repeat(31 * 19)).unwrap();
        let out = letterbox(&img, (32, 16), Resample::Bicubic, [0; 3]);
        assert_eq!((out.width, out.height), (32, 16));
        let row: Vec<u8> = out.data[..32 * 3].chunks(3).map(|p| p[0]).collect();
        assert_eq!(&row[..2], &[0, 0]);
        assert!(row[2..29].iter().all(|&v| v == 90), "{row:?}");
        assert_eq!(&row[29..], &[0, 0, 0]);
    }

    /// Each channel takes its own mean and std, in that order.
    #[test]
    fn normalisation_is_per_channel_mean_then_std() {
        let img = RgbImage::new(1, 1, vec![255, 0, 51]).unwrap();
        let n = normalize(&img, [0.5, 0.25, 0.1], [0.5, 0.25, 0.2]);
        assert_eq!(n.data, vec![1.0, -1.0, (51.0f32 / 255.0 - 0.1) / 0.2]);
    }
}
