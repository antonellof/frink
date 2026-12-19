//! One image cut into several, as libmtmd's slicing preprocessors do it
//! at the pin (`mtmd_image_preproc_out` with `grid_x` and `grid_y` set,
//! `tools/mtmd/mtmd-image.cpp`), and the tilings that have a
//! user here: Idefics3's, InternVL's, LLaVA 1.6's and MiniCPM-V's
//! ([`TileResize`]).
//!
//! A projector that takes an image whole leaves [`ImageParts::One`]; one
//! that tiles leaves an overview and a grid of tiles, each of which the
//! tower encodes alone and the text model reads as an image chunk of
//! its own. Which text goes between them is the projector's
//! ([`super::markers`]).
//!
//! Every size here comes from a file's key or from an image, so the
//! grid is computed and checked before anything is allocated
//! ([`TileResize::grid`]).

use super::config::{invalid, refused, MmprojError};
use super::image::MAX_PIXELS;
use super::preprocess::{
    letterbox, limit_long_edge, resize_pillow, Resample, RgbImage, SmartResize,
};

/// What one image becomes: itself, or an overview and its tiles.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageParts<T> {
    One(T),
    Tiled {
        /// The whole image at one tile's size (`append_overview`).
        overview: T,
        /// `cols * rows` tiles, row by row (`entries`).
        tiles: Vec<T>,
        /// `grid_x`.
        cols: usize,
        /// `grid_y`.
        rows: usize,
    },
}

impl<T> ImageParts<T> {
    /// Each part through `f`, the overview first.
    pub fn try_map<U, E>(self, mut f: impl FnMut(T) -> Result<U, E>) -> Result<ImageParts<U>, E> {
        Ok(match self {
            Self::One(t) => ImageParts::One(f(t)?),
            Self::Tiled {
                overview,
                tiles,
                cols,
                rows,
            } => ImageParts::Tiled {
                overview: f(overview)?,
                tiles: tiles.into_iter().map(f).collect::<Result<_, _>>()?,
                cols,
                rows,
            },
        })
    }

    /// Every part, the overview first.
    pub fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(t) => vec![t],
            Self::Tiled {
                overview,
                mut tiles,
                ..
            } => {
                tiles.insert(0, overview);
                tiles
            }
        }
    }
}

/// The longest side `img_tool::resize` writes ("resize target ... out of
/// range (max 65536)").
pub const MAX_RESIZE_SIDE: usize = 65536;

/// How a tiling preprocessor chooses its grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileRule {
    /// `clip.vision.preproc_image_size` (Idefics3): the longer side every
    /// image is scaled to, up or down, before it is cut.
    LongestEdge(usize),
    /// Idefics3 converted before that key existed: the image cut at
    /// about its own size, each side rounded to whole tiles.
    Nearest,
    /// `mtmd_image_preprocessor_internvl`: an image no side of which is
    /// over a tile's is not cut at all; any other takes, of the grids
    /// of `min` to `max` tiles ([`grid_candidates`]), the one that keeps
    /// the most of its pixels and then wastes the least.
    BestOf { min: usize, max: usize },
    /// `mtmd_image_preprocessor_llava_uhd` with
    /// `clip.vision.image_grid_pinpoints` (LLaVA 1.6): as [`Self::BestOf`],
    /// but the grids, `(columns, rows)`, are the file's own, in its
    /// order, which decides a tie.
    Pinpoints(Vec<(usize, usize)>),
    /// The same preprocessor without pinpoints (MiniCPM-V): the grid whose
    /// aspect is nearest the image's ([`closest_grid`]), and slices and
    /// an overview that keep their own aspect, each of about `side *
    /// side` pixels with both sides a multiple of `align`
    /// ([`best_resize`]).
    Uhd {
        /// `get_slice_align`.
        align: usize,
        /// `max_slice_nums`.
        max_slices: usize,
    },
}

/// Tiles of `side`, square but for [`TileRule::Uhd`]'s, plus the whole
/// image at one tile's size (`mtmd_image_preprocessor_idefics3`,
/// `_internvl` and `_llava_uhd`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileResize {
    /// `clip.vision.image_size`.
    pub side: usize,
    pub rule: TileRule,
}

/// The sizes an image passes through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    /// The aspect-preserving first resize; `None` without a longest edge.
    pub resized: Option<(usize, usize)>,
    pub cols: usize,
    pub rows: usize,
    /// One tile's size, and the overview's.
    pub tile: (usize, usize),
    pub overview: (usize, usize),
}

/// `get_best_grid`: of the ways to split `n - 1`, `n` and `n + 1` slices
/// into columns and rows, the one whose aspect is nearest the image's,
/// the first of two that tie; `n` is the image's area over a `side`
/// square's, rounded up and at most `max_slices`. One slice is never a
/// candidate, so an image past `side` on one edge only is cut in two.
fn closest_grid((width, height): (usize, usize), side: usize, max_slices: usize) -> (usize, usize) {
    // C's `log`, in double, kept as a float.
    let log_ratio = f64::from(width as f32 / height as f32).ln() as f32;
    let ratio = width as f32 * height as f32 / (side * side) as f32;
    let n = (ratio.ceil() as usize).min(max_slices);
    let mut best = (1, 1);
    let mut least = f32::INFINITY;
    for n in n.saturating_sub(1)..=n + 1 {
        if n == 1 || n > max_slices {
            continue;
        }
        for cols in (1..=n).filter(|m| n.is_multiple_of(*m)) {
            let rows = n / cols;
            let aspect = (cols as f64 / rows as f64).ln();
            let error = (f64::from(log_ratio) - aspect).abs() as f32;
            if error < least {
                (best, least) = ((cols, rows), error);
            }
        }
    }
    best
}

/// `ensure_divide`: `length` to the nearest multiple of `unit`, a half up
/// (`std::round`), at least one.
fn snap(length: usize, unit: usize) -> usize {
    ((length as f64 / unit as f64).round() as usize * unit).max(unit)
}

/// `get_best_resize`: the size with the image's aspect and `side * side`
/// pixels, for one over that or (`upscale`) any, each side snapped to
/// `align`; a thin one keeps to the pin's pixel cap
/// (`uhd_max_pixels`) by its long edge.
fn best_resize(
    (mut width, mut height): (usize, usize),
    side: usize,
    align: usize,
    upscale: bool,
) -> (usize, usize) {
    if width * height > side * side || upscale {
        let r = width as f32 / height as f32;
        height = (side as f32 / r.sqrt()) as usize;
        width = (height as f32 * r) as usize;
    }
    let max_pixels = (side * side / 3 * 4 + align * align) as i64;
    let size = (snap(width, align) as i64, snap(height, align) as i64);
    let (w, h) = limit_long_edge(size, align as i64, max_pixels);
    (w as usize, h as usize)
}

/// `set_internvl_dhr_res_candidates` (`mtmd-model.cpp:4906`): the grids,
/// `(columns, rows)`, in its order, which decides a tie. A `min` above 1
/// bounds each side from below too, not only the product.
pub fn grid_candidates(min: usize, max: usize) -> impl Iterator<Item = (usize, usize)> {
    (min.max(1)..=max).flat_map(move |cols| {
        let lo = min.div_ceil(cols).max(min);
        (lo..=max / cols).map(move |rows| (cols, rows))
    })
}

/// `select_best_resolution` (`mtmd-image.cpp`) over `grids`, the first
/// of two that tie, in its f32 and truncating arithmetic: an image so
/// thin that it scales to no pixels in any of them takes the smallest.
/// `None` when there is no candidate.
fn best_grid(
    (width, height): (usize, usize),
    side: usize,
    grids: impl IntoIterator<Item = (usize, usize)>,
) -> Option<(usize, usize)> {
    let mut best = None;
    let (mut most_kept, mut least_wasted) = (0, i64::MAX);
    for (cols, rows) in grids {
        let (cw, ch) = (cols * side, rows * side);
        let scale = (cw as f32 / width as f32).min(ch as f32 / height as f32);
        let scaled = |v: usize| (v as f32 * scale) as i64;
        let kept = (scaled(width) * scaled(height)).min((width * height) as i64);
        let wasted = (cw * ch) as i64 - kept;
        if kept > most_kept || (kept == most_kept && wasted < least_wasted) {
            (most_kept, least_wasted) = (kept, wasted);
            best = Some((cols, rows));
        }
    }
    best
}

impl TileResize {
    /// The grid for a `width` by `height` image, `None` for one that is
    /// taken whole, as its overview alone; refused when a side of
    /// it would be 0 or over [`MAX_RESIZE_SIDE`] (upstream throws on
    /// either) or when the tiles together would hold more pixels than
    /// the largest image frink decodes ([`MAX_PIXELS`]).
    pub fn grid(&self, width: usize, height: usize) -> Result<Option<TileGrid>, MmprojError> {
        let side = self.side;
        let whole = width <= side && height <= side;
        let mut sizes = ((side, side), (side, side));
        let (resized, (w, h)) = match &self.rule {
            &TileRule::LongestEdge(longest) => {
                // `(int) (longest_edge / aspect_ratio)` in f64, then up
                // to the next even number.
                let aspect = width as f64 / height as f64;
                let even = |v: f64| {
                    let v = v as usize;
                    v + v % 2
                };
                let (w, h) = if width >= height {
                    (longest, even(longest as f64 / aspect))
                } else {
                    (even(longest as f64 * aspect), longest)
                };
                (Some((w, h)), (w, h))
            }
            TileRule::Nearest => {
                // `calc_size_preserved_ratio` with no pixel limits: each
                // side rounded to whole tiles, at least one.
                let target = SmartResize {
                    align: side,
                    min_pixels: 0,
                    max_pixels: 0,
                    round_half_even: false,
                }
                .target(width, height);
                (None, target)
            }
            TileRule::BestOf { .. } | TileRule::Pinpoints(_) | TileRule::Uhd { .. } if whole => {
                return Ok(None)
            }
            &TileRule::BestOf { min, max } => {
                let (cols, rows) = best_grid((width, height), side, grid_candidates(min, max))
                    .ok_or_else(|| {
                        invalid(format!("no grid of {min} to {max} tiles a side fits"))
                    })?;
                (None, (cols * side, rows * side))
            }
            TileRule::Pinpoints(grids) => {
                let (cols, rows) = best_grid((width, height), side, grids.iter().copied())
                    .ok_or_else(|| invalid("no pinpoint to choose a grid from"))?;
                (None, (cols * side, rows * side))
            }
            &TileRule::Uhd { align, max_slices } => {
                let (cols, rows) = closest_grid((width, height), side, max_slices);
                // `get_refine_size`: one cell of the grid, resized as an
                // image of its own.
                let cell = (snap(width, cols) / cols, snap(height, rows) / rows);
                let tile = best_resize(cell, side, align, true);
                sizes = (tile, best_resize((width, height), side, align, false));
                (None, (cols * tile.0, rows * tile.1))
            }
        };
        let (tile, overview) = sizes;
        if w == 0 || h == 0 || w > MAX_RESIZE_SIDE || h > MAX_RESIZE_SIDE {
            return Err(refused(format!(
                "a {width}x{height} image, which the projector's preprocessor scales to \
                 {w}x{h} (each side must be 1 to {MAX_RESIZE_SIDE})"
            )));
        }
        let (cols, rows) = (w.div_ceil(tile.0), h.div_ceil(tile.1));
        let (out_w, out_h) = (cols * tile.0, rows * tile.1);
        if out_w > MAX_RESIZE_SIDE
            || out_h > MAX_RESIZE_SIDE
            || (out_w as u64) * (out_h as u64) > MAX_PIXELS
        {
            return Err(refused(format!(
                "a {width}x{height} image, which the projector's preprocessor cuts into \
                 {cols}x{rows} tiles of {}x{} pixels: at most {MAX_RESIZE_SIDE} \
                 pixels a side and {MAX_PIXELS} in all",
                tile.0, tile.1
            )));
        }
        Ok(Some(TileGrid {
            resized,
            cols,
            rows,
            tile,
            overview,
        }))
    }

    /// The overview and the tiles.
    ///
    /// With a longest edge, three Lanczos resizes in a row (the aspect
    /// kept, then each side stretched up to whole tiles, then that
    /// image down to one tile for the overview). Without, `llava_uhd::
    /// slice_image`: the overview squeezed straight from the image and
    /// the tiles cut from it letterboxed on black, both bicubic.
    pub fn cut(&self, img: &RgbImage) -> Result<ImageParts<RgbImage>, MmprojError> {
        let side = self.side;
        let Some(grid) = self.grid(img.width, img.height)? else {
            let whole = resize_pillow(img, side, side, Resample::Bicubic);
            return Ok(ImageParts::One(whole));
        };
        let (tile_w, tile_h) = grid.tile;
        let (w, h) = (grid.cols * tile_w, grid.rows * tile_h);
        let (over_w, over_h) = grid.overview;
        let (overview, refined) = match grid.resized {
            Some((rw, rh)) => {
                let resized = resize_pillow(img, rw, rh, Resample::Lanczos);
                let refined = resize_pillow(&resized, w, h, Resample::Lanczos);
                let overview = resize_pillow(&refined, over_w, over_h, Resample::Lanczos);
                (overview, refined)
            }
            None => (
                resize_pillow(img, over_w, over_h, Resample::Bicubic),
                letterbox(img, (w, h), Resample::Bicubic, [0; 3]),
            ),
        };
        let tiles = (0..grid.rows)
            .flat_map(|y| (0..grid.cols).map(move |x| (x * tile_w, y * tile_h)))
            .map(|at| crop(&refined, at, grid.tile))
            .collect();
        Ok(ImageParts::Tiled {
            overview,
            tiles,
            cols: grid.cols,
            rows: grid.rows,
        })
    }
}

/// `img_tool::crop`: the `w` by `h` part of `img` whose corner is `(x, y)`.
fn crop(img: &RgbImage, (x, y): (usize, usize), (w, h): (usize, usize)) -> RgbImage {
    let data = (y..y + h)
        .flat_map(|row| &img.data[(row * img.width + x) * 3..][..w * 3])
        .copied()
        .collect();
    RgbImage {
        width: w,
        height: h,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(longest_edge: Option<usize>) -> TileResize {
        TileResize {
            side: 20,
            rule: longest_edge.map_or(TileRule::Nearest, TileRule::LongestEdge),
        }
    }

    fn cols_rows(t: &TileResize, w: usize, h: usize) -> (usize, usize) {
        let g = t.grid(w, h).unwrap().unwrap();
        (g.cols, g.rows)
    }

    /// The longer side goes to the longest edge whatever the image's
    /// size, the shorter follows its aspect truncated and then made
    /// even, and a part of a tile counts as one: 105x68 at 60 is
    /// (60, 38) so 3 by 2; 400x100 at 60 is (60, 15 + 1). A small image
    /// is scaled up and tiles like a large one.
    #[test]
    fn every_image_is_scaled_to_the_longest_edge_and_cut_into_whole_tiles() {
        let t = cut(Some(60));
        assert_eq!(t.grid(105, 68).unwrap().unwrap().resized, Some((60, 38)));
        assert_eq!(t.grid(400, 100).unwrap().unwrap().resized, Some((60, 16)));
        assert_eq!(cols_rows(&t, 105, 68), (3, 2));
        assert_eq!(cols_rows(&t, 68, 105), (2, 3));
        assert_eq!(cols_rows(&t, 3, 2), (3, 2));
        assert_eq!(cols_rows(&t, 400, 100), (3, 1));
        // One tile, which upstream still cuts (a 1x1 grid).
        assert_eq!(cols_rows(&cut(Some(20)), 105, 68), (1, 1));
    }

    /// Without the key each side rounds to whole tiles, never below one.
    #[test]
    fn a_file_without_a_longest_edge_tiles_the_image_at_its_own_size() {
        let t = cut(None);
        assert_eq!(cols_rows(&t, 105, 68), (5, 3));
        assert_eq!(cols_rows(&t, 31, 9), (2, 1));
        assert_eq!(t.grid(31, 9).unwrap().unwrap().resized, None);
    }

    /// Nothing a file or an image says reaches an allocation unchecked:
    /// an image so thin its short side truncates to 0, a side past what
    /// upstream's resize takes, and a grid of more pixels than frink
    /// decodes are each refused.
    ///
    /// Sabotage: drop the pixel bound; the third grid is admitted.
    #[test]
    fn a_grid_that_would_not_fit_is_refused_before_it_is_built() {
        let refusal = |t: TileResize, w, h| match t.grid(w, h) {
            Err(MmprojError::Refused(why)) => why,
            other => panic!("{other:?}"),
        };
        assert!(refusal(cut(Some(60)), 1000, 1).contains("scales to 60x0"));
        assert!(refusal(cut(Some(60)), 1, 1000).contains("scales to 0x60"));
        assert!(refusal(cut(None), 1 << 20, 64).contains("1 to 65536"));
        assert!(refusal(cut(Some(8200)), 9, 9).contains("410x410 tiles"));
        // The same key over a thin image is a grid that fits.
        assert_eq!(cols_rows(&cut(Some(8200)), 100, 1), (410, 5));
        // The last whole tile would pass the side limit.
        let t = TileResize {
            side: 1000,
            rule: TileRule::LongestEdge(65536),
        };
        assert!(refusal(t, 1000, 1).contains("66x1 tiles"));
    }

    /// Tiles are cut row by row, each pixel where the refined image has
    /// it. At the tiles' own size nothing is resampled, so each tile's
    /// pixels are the source's.
    ///
    /// Sabotage: swap the two `flat_map`ped ranges (column by column).
    #[test]
    fn tiles_are_cut_row_by_row() {
        let t = TileResize {
            side: 2,
            rule: TileRule::LongestEdge(6),
        };
        let data = (0..6 * 4u8).flat_map(|i| [i, 100 + i, 200]).collect();
        let img = RgbImage::new(6, 4, data).unwrap();
        let ImageParts::Tiled {
            tiles, cols, rows, ..
        } = t.cut(&img).unwrap()
        else {
            panic!("not tiled");
        };
        assert_eq!((cols, rows, tiles.len()), (3, 2, 6));
        let red = |t: &RgbImage| t.data.iter().step_by(3).copied().collect::<Vec<_>>();
        assert_eq!(red(&tiles[0]), [0, 1, 6, 7]);
        assert_eq!(red(&tiles[1]), [2, 3, 8, 9]);
        assert_eq!(red(&tiles[3]), [12, 13, 18, 19]);
    }

    /// InternVL's grids in upstream's order, columns first. From a least
    /// of 2 neither side is ever 1, so (2, 3) has no grid at all.
    ///
    /// Sabotage: bound `rows` by `min.div_ceil(cols)` alone.
    #[test]
    fn the_grids_are_upstreams_in_its_order() {
        let grids = |min, max| grid_candidates(min, max).collect::<Vec<_>>();
        assert_eq!(
            grids(1, 4),
            [
                (1, 1),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 1),
                (2, 2),
                (3, 1),
                (4, 1)
            ]
        );
        assert_eq!(grids(2, 6), [(2, 2), (2, 3), (3, 2)]);
        assert_eq!(grids(2, 3), []);
        assert_eq!(grids(1, 12).len(), 35);
    }

    /// The grid keeps the most of the image's own pixels, then wastes the
    /// least; an image within one tile is not cut, one past it by a pixel
    /// is; and one too thin to scale to a pixel takes the smallest grid,
    /// as upstream's comparison leaves it.
    ///
    /// Sabotage: the tie decided for the larger grid (`>` for `<`).
    #[test]
    fn the_best_grid_keeps_the_most_pixels_and_wastes_the_least() {
        let t = TileResize {
            side: 20,
            rule: TileRule::BestOf { min: 1, max: 6 },
        };
        assert_eq!(t.grid(20, 20).unwrap(), None);
        assert_eq!(t.grid(3, 20).unwrap(), None);
        // Wider than a tile by a pixel: two tiles keep every pixel, and
        // four would too, wasting more.
        assert_eq!(cols_rows(&t, 21, 20), (2, 1));
        assert_eq!(cols_rows(&t, 60, 40), (3, 2));
        assert_eq!(cols_rows(&t, 40, 60), (2, 3));
        assert_eq!(cols_rows(&t, 24, 6), (2, 1));
        assert_eq!(cols_rows(&t, 1000, 1), (1, 1));
        let t = TileResize {
            side: 20,
            rule: TileRule::BestOf { min: 2, max: 6 },
        };
        assert_eq!(cols_rows(&t, 120, 6), (3, 2));
    }
    /// LLaVA 1.6's grids are the file's list: the best is taken wherever
    /// it stands, here neither the first nor the largest, and of two that
    /// keep as much and waste as much, the earlier. An image within one
    /// tile is not cut though a pinpoint of one tile exists.
    ///
    /// Sabotage: the tie decided for the later grid (`<=` for `<`); and
    /// the list read as `(rows, columns)`.
    #[test]
    fn a_pinpoint_is_chosen_by_the_pixels_it_keeps_and_then_by_its_place() {
        let t = |grids: &[(usize, usize)]| TileResize {
            side: 20,
            rule: TileRule::Pinpoints(grids.to_vec()),
        };
        let list = t(&[(1, 2), (3, 3), (2, 3), (3, 2), (5, 1)]);
        assert_eq!(cols_rows(&list, 58, 38), (3, 2));
        assert_eq!(cols_rows(&list, 38, 58), (2, 3));
        assert_eq!(cols_rows(&list, 100, 10), (5, 1));
        assert_eq!(cols_rows(&list, 500, 500), (3, 3));
        // 35x35 is whole in both, which have as many pixels.
        assert_eq!(cols_rows(&t(&[(2, 3), (3, 2)]), 35, 35), (2, 3));
        assert_eq!(cols_rows(&t(&[(3, 2), (2, 3)]), 35, 35), (3, 2));
        assert_eq!(t(&[(1, 1), (2, 2)]).grid(20, 20).unwrap(), None);
        assert_eq!(cols_rows(&t(&[(1, 1)]), 21, 20), (1, 1));
    }
}
