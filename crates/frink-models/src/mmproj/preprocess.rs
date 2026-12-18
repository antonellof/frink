//! Image preprocessing for the Qwen-VL family, as libmtmd does it at
//! the pin (`tools/mtmd/mtmd-image.cpp`): `smart_resize`'s target size,
//! Pillow's bicubic resampling on the 8-bit RGB image, then the f32
//! image `(v / 255 - mean[c]) / std[c]`.
//!
//! The input is an already decoded, interleaved RGB buffer. Decoding
//! PNG or JPEG is a later step (docs/plans/multimodal.md): llama-server
//! decodes with stb_image, and a decoder that rounds a JPEG's IDCT
//! differently changes the pixels before any of this runs.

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

/// `smart_resize`'s options (`calc_size_opt`), for the Qwen-VL arm:
/// no `longest_edge`, Python's `round` (half to even).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmartResize {
    /// `patch_size * n_merge`: both sides end a multiple of it.
    pub align: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl SmartResize {
    /// `img_tool::calc_size_preserved_ratio` with `longest_edge = 0`
    /// and `round_half_even = true`, then `limit_long_edge`. Returns
    /// `(width, height)`. The arithmetic is f32 where upstream's is.
    pub fn target(&self, width: usize, height: usize) -> (usize, usize) {
        let f = self.align as f32;
        let align = self.align as i64;
        // `static_cast<int>(std::nearbyint(x / f)) * f`.
        let round_by = |x: f32| (x / f).round_ties_even() as i64 * align;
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
        if max_px > 0 && w_bar * h_bar > max_px {
            // `limit_long_edge`: a thin image's short edge was raised to
            // `align`, so cut the long one.
            let long = max_px / w_bar.min(h_bar) / align * align;
            if w_bar > h_bar {
                w_bar = align.max(long);
            } else {
                h_bar = align.max(long);
            }
        }
        (w_bar as usize, h_bar as usize)
    }
}

/// Pillow's fixed-point precision (`PRECISION_BITS`): 32 - 8 - 2.
const PRECISION_BITS: u32 = 22;

/// Pillow's bicubic filter, `a = -0.5`, support 2.
fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    let a = -0.5;
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// One dimension's filter (`precompute_weights`): per output pixel, the
/// first input pixel, the count, and the fixed-point weights.
struct Filter {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

fn precompute(in_size: usize, out_size: usize) -> Filter {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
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
            *w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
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

fn horizontal(src: &[u8], in_w: usize, h: usize, out_w: usize) -> Vec<u8> {
    let f = precompute(in_w, out_w);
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

fn vertical(src: &[u8], w: usize, in_h: usize, out_h: usize) -> Vec<u8> {
    let f = precompute(in_h, out_h);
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

/// `img_tool::resize` with `PAD_NONE` and `RESIZE_ALGO_BICUBIC`:
/// Pillow's separable resampling, horizontal pass first, a pass skipped
/// when its side is unchanged.
pub fn resize_bicubic(img: &RgbImage, width: usize, height: usize) -> RgbImage {
    let mut data = img.data.clone();
    let (mut w, h) = (img.width, img.height);
    if width != w {
        data = horizontal(&data, w, h, width);
        w = width;
    }
    if height != h {
        data = vertical(&data, w, h, height);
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

/// The dyn-size preprocessor (`mtmd_image_preprocessor_dyn_size`):
/// resize to [`SmartResize::target`], then normalise.
pub fn preprocess(
    img: &RgbImage,
    resize: SmartResize,
    mean: [f32; 3],
    std: [f32; 3],
) -> NormalizedImage {
    let (w, h) = resize.target(img.width, img.height);
    normalize(&resize_bicubic(img, w, h), mean, std)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen2-VL's align with the minimum off, so only the rounding acts.
    const QWEN: SmartResize = SmartResize {
        align: 28,
        min_pixels: 0,
        max_pixels: 2116 * 28 * 28,
    };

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
        };
        assert_eq!(tiny.target(21, 13), (32, 24));
        // Above the maximum: scaled down, each side floored.
        assert_eq!(tiny.target(70, 45), (56, 40));
        // A thin strip: the short side is raised to `align`, and
        // `limit_long_edge` cuts the long one back under the maximum.
        assert_eq!(tiny.target(1000, 1), (320, 8));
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

    /// Each channel takes its own mean and std, in that order.
    #[test]
    fn normalisation_is_per_channel_mean_then_std() {
        let img = RgbImage::new(1, 1, vec![255, 0, 51]).unwrap();
        let n = normalize(&img, [0.5, 0.25, 0.1], [0.5, 0.25, 0.2]);
        assert_eq!(n.data, vec![1.0, -1.0, (51.0f32 / 255.0 - 0.1) / 0.2]);
    }
}
