//! One image cut into several, as libmtmd's slicing preprocessors do it
//! at the pin (`mtmd_image_preproc_out` with `grid_x` and `grid_y` set,
//! `tools/mtmd/mtmd-image.cpp`), and the tiling that has a user here:
//! Idefics3's ([`TileResize`], `mtmd_image_preprocessor_idefics3`).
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

use super::config::{refused, MmprojError};
use super::image::MAX_PIXELS;
use super::preprocess::{letterbox, resize_pillow, Resample, RgbImage, SmartResize};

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

/// `mtmd_image_preprocessor_idefics3`: square tiles of `side`, plus the
/// whole image at one tile's size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileResize {
    /// `clip.vision.image_size`.
    pub side: usize,
    /// `clip.vision.preproc_image_size`: the longer side every image is
    /// scaled to, up or down, before it is cut. `None` for a file
    /// converted before the key existed, whose images are cut at about
    /// their own size.
    pub longest_edge: Option<usize>,
}

/// The sizes an image passes through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileGrid {
    /// The aspect-preserving first resize; `None` without a longest edge.
    pub resized: Option<(usize, usize)>,
    pub cols: usize,
    pub rows: usize,
}

impl TileResize {
    /// The grid for a `width` by `height` image, refused when a side of
    /// it would be 0 or over [`MAX_RESIZE_SIDE`] (upstream throws on
    /// either) or when the tiles together would hold more pixels than
    /// the largest image frink decodes ([`MAX_PIXELS`]).
    pub fn grid(&self, width: usize, height: usize) -> Result<TileGrid, MmprojError> {
        let side = self.side;
        let (resized, (w, h)) = match self.longest_edge {
            Some(longest) => {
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
            None => {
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
        };
        if w == 0 || h == 0 || w > MAX_RESIZE_SIDE || h > MAX_RESIZE_SIDE {
            return Err(refused(format!(
                "a {width}x{height} image, which the projector's preprocessor scales to \
                 {w}x{h} (each side must be 1 to {MAX_RESIZE_SIDE})"
            )));
        }
        let (cols, rows) = (w.div_ceil(side), h.div_ceil(side));
        let (out_w, out_h) = (cols * side, rows * side);
        if out_w > MAX_RESIZE_SIDE
            || out_h > MAX_RESIZE_SIDE
            || (out_w as u64) * (out_h as u64) > MAX_PIXELS
        {
            return Err(refused(format!(
                "a {width}x{height} image, which the projector's preprocessor cuts into \
                 {cols}x{rows} tiles of {side}x{side} pixels: at most {MAX_RESIZE_SIDE} \
                 pixels a side and {MAX_PIXELS} in all"
            )));
        }
        Ok(TileGrid {
            resized,
            cols,
            rows,
        })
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
        let grid = self.grid(img.width, img.height)?;
        let (w, h) = (grid.cols * side, grid.rows * side);
        let (overview, refined) = match grid.resized {
            Some((rw, rh)) => {
                let resized = resize_pillow(img, rw, rh, Resample::Lanczos);
                let refined = resize_pillow(&resized, w, h, Resample::Lanczos);
                let overview = resize_pillow(&refined, side, side, Resample::Lanczos);
                (overview, refined)
            }
            None => (
                resize_pillow(img, side, side, Resample::Bicubic),
                letterbox(img, (w, h), Resample::Bicubic, [0; 3]),
            ),
        };
        let tiles = (0..grid.rows)
            .flat_map(|y| (0..grid.cols).map(move |x| (x * side, y * side)))
            .map(|at| crop(&refined, at, side))
            .collect();
        Ok(ImageParts::Tiled {
            overview,
            tiles,
            cols: grid.cols,
            rows: grid.rows,
        })
    }
}

/// `img_tool::crop`: the `side` square of `img` whose corner is `(x, y)`.
fn crop(img: &RgbImage, (x, y): (usize, usize), side: usize) -> RgbImage {
    let data = (y..y + side)
        .flat_map(|row| &img.data[(row * img.width + x) * 3..][..side * 3])
        .copied()
        .collect();
    RgbImage {
        width: side,
        height: side,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(longest_edge: Option<usize>) -> TileResize {
        TileResize {
            side: 20,
            longest_edge,
        }
    }

    fn cols_rows(t: TileResize, w: usize, h: usize) -> (usize, usize) {
        let g = t.grid(w, h).unwrap();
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
        assert_eq!(t.grid(105, 68).unwrap().resized, Some((60, 38)));
        assert_eq!(t.grid(400, 100).unwrap().resized, Some((60, 16)));
        assert_eq!(cols_rows(t, 105, 68), (3, 2));
        assert_eq!(cols_rows(t, 68, 105), (2, 3));
        assert_eq!(cols_rows(t, 3, 2), (3, 2));
        assert_eq!(cols_rows(t, 400, 100), (3, 1));
        // One tile, which upstream still cuts (a 1x1 grid).
        assert_eq!(cols_rows(cut(Some(20)), 105, 68), (1, 1));
    }

    /// Without the key each side rounds to whole tiles, never below one.
    #[test]
    fn a_file_without_a_longest_edge_tiles_the_image_at_its_own_size() {
        let t = cut(None);
        assert_eq!(cols_rows(t, 105, 68), (5, 3));
        assert_eq!(cols_rows(t, 31, 9), (2, 1));
        assert_eq!(t.grid(31, 9).unwrap().resized, None);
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
        assert_eq!(cols_rows(cut(Some(8200)), 100, 1), (410, 5));
        // The last whole tile would pass the side limit.
        let t = TileResize {
            side: 1000,
            longest_edge: Some(65536),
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
            longest_edge: Some(6),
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
}
