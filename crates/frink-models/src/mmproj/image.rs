//! An image file's bytes to 8-bit RGB, as libmtmd decodes them
//! (docs/plans/multimodal.md, step 5).
//!
//! Upstream (`mtmd_helper_bitmap_init_from_buf`, `tools/mtmd/mtmd-helper.cpp`
//! at `752103e9`) decodes with Wuffs (`vendor/wuffs/wuffs-image.c`):
//! Wuffs' drop-in for `stbi_load_from_memory` asked for four channels
//! (non-premultiplied RGBA, checksums ignored, the first frame only),
//! then the alpha byte dropped. Its config compiles in BMP, GIF, JPEG,
//! Netpbm, PNG and TGA; WebP and video go to ffmpeg after Wuffs fails,
//! and audio is tried before any of them.
//!
//! frink decodes PNG with the `png` crate and JPEG with `zune-jpeg`, and
//! both give Wuffs' bytes exactly (`tests/image_decode.rs`, against
//! `tools/oracle/image_rgb.c`): the JPEG IDCT, chroma upsampling (h2v1,
//! h1v2, h2v2, h4v1, ...) and YCbCr conversion are libjpeg-turbo's in
//! all three. What Wuffs does that a plain decode does not is done here:
//!
//! - **16-bit samples** keep their high byte (`STRIP_16`).
//! - **Alpha** is dropped, the colour kept as it is (non-premultiplied),
//!   for an alpha channel and for a palette's tRNS alike.
//! - **A tRNS colour key** on a grey or RGB PNG makes the keyed pixels
//!   black: Wuffs turns the key into alpha 0 through a premultiplied
//!   form, so their colour is lost before the alpha is dropped.
//! - **JPEG headers** Wuffs refuses are refused here too, before
//!   `zune-jpeg` (which would decode them) sees the file: 16-bit
//!   quantisation tables, lossless, hierarchical and arithmetic coding,
//!   a precision other than 8 bits, two components, sampling factors
//!   mixing 3 with 2 or 4, and a height of 0 (DNL).
//!
//! Everything else is refused by name ([`ImageError`]): the formats
//! Wuffs decodes and frink does not (GIF, BMP, Netpbm, TGA), the ones
//! upstream hands to ffmpeg (WebP, video), audio (item 10b, #855), and
//! four-component (CMYK, YCCK) JPEGs, whose colour conversion is not
//! held to Wuffs here.

use std::io::Cursor;

use super::config::PLAN_DOC;
use super::preprocess::RgbImage;

/// The largest image decoded, in pixels: 8192 by 8192. A decoded image
/// is held in memory whole, and a header can declare far more pixels
/// than its file could hold (a progressive JPEG's end-of-band runs code
/// 32767 empty blocks in a few bits), so a header past this is refused
/// before anything is allocated. libmtmd has no such line; it is a
/// refusal, never a resize.
pub const MAX_PIXELS: u64 = 1 << 26;

/// Wuffs' own limit on a side (`wuffs_drop_in__stb__load1`).
const MAX_SIDE: u64 = 0xFF_FFFF;

/// Deflate's best compression: one 258-byte match per two bits, about
/// 1032 bytes out per byte in. A PNG whose declared rows need more than
/// this from the whole file cannot be decoded by anyone.
const DEFLATE_MAX_RATIO: u64 = 1032;

/// Why an image file does not decode.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ImageError {
    /// A file libmtmd decodes and frink does not. The string names what.
    #[error("{0} (not implemented; see {PLAN_DOC})")]
    Refused(String),
    /// A file libmtmd does not decode either.
    #[error("cannot decode image: {0}")]
    Invalid(String),
}

fn refused(what: impl Into<String>) -> ImageError {
    ImageError::Refused(what.into())
}

fn invalid(what: impl Into<String>) -> ImageError {
    ImageError::Invalid(what.into())
}

/// What a file's first bytes say it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sniffed {
    Png,
    Jpeg,
    /// Decoded by libmtmd and not by frink; the name says which.
    Other(&'static str),
    Unknown,
}

/// The format of `bytes`, by magic number: Wuffs' `guess_fourcc` for the
/// image formats, `audio_helpers::is_audio_file` and the ffmpeg fallback
/// for the rest. Only PNG and JPEG are decoded.
pub fn sniff(bytes: &[u8]) -> Sniffed {
    let at = |i: usize, magic: &[u8]| bytes.get(i..i + magic.len()) == Some(magic);
    if at(0, b"\x89PNG\r\n\x1a\n") {
        Sniffed::Png
    } else if at(0, b"\xFF\xD8\xFF") {
        Sniffed::Jpeg
    } else if at(0, b"GIF87a") || at(0, b"GIF89a") {
        Sniffed::Other("GIF")
    } else if at(0, b"BM") {
        Sniffed::Other("BMP")
    } else if bytes.len() >= 3
        && bytes[0] == b'P'
        && (b'1'..=b'7').contains(&bytes[1])
        && bytes[2].is_ascii_whitespace()
    {
        Sniffed::Other("Netpbm (PBM, PGM, PPM, PAM)")
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        Sniffed::Other("WebP")
    } else if (at(0, b"RIFF") && at(8, b"WAVE")) || at(0, b"ID3") || at(0, b"fLaC") {
        Sniffed::Other("audio")
    } else if at(4, b"ftyp") || at(0, b"\x1A\x45\xDF\xA3") {
        Sniffed::Other("video")
    } else {
        Sniffed::Unknown
    }
}

/// An image file's bytes to RGB, as `wuffs_image_load_rgb_from_memory`
/// decodes them.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, ImageError> {
    match sniff(bytes) {
        Sniffed::Png => decode_png(bytes),
        Sniffed::Jpeg => decode_jpeg(bytes),
        Sniffed::Other("audio") => Err(refused(
            "audio input (an audio file was given as an image; audio is item 10b, #855)",
        )),
        Sniffed::Other(name) => Err(refused(format!(
            "{name} images (libmtmd decodes them; frink decodes PNG and JPEG only)"
        ))),
        Sniffed::Unknown => Err(invalid(
            "not a PNG or JPEG file, nor any other format libmtmd decodes",
        )),
    }
}

/// The side and pixel-count checks every format shares.
fn check_size(width: u64, height: u64) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(invalid(format!("image is {width}x{height}")));
    }
    if width > MAX_SIDE || height > MAX_SIDE {
        return Err(invalid(format!(
            "image is {width}x{height}; libmtmd's decoder takes at most {MAX_SIDE} a side"
        )));
    }
    if width.saturating_mul(height) > MAX_PIXELS {
        return Err(refused(format!(
            "an image of {width}x{height} pixels: frink decodes at most {MAX_PIXELS} pixels \
             (8192x8192)"
        )));
    }
    Ok(())
}

fn rgb(width: usize, height: usize, data: Vec<u8>) -> Result<RgbImage, ImageError> {
    RgbImage::new(width, height, data).map_err(invalid)
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage, ImageError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    // Wuffs' drop-in sets WUFFS_BASE__QUIRK_IGNORE_CHECKSUM.
    decoder.ignore_checksums(true);
    // The sizes are checked below against the file, so the crate's own
    // 64 MiB default is not the line.
    decoder.set_limits(png::Limits { bytes: usize::MAX });
    let mut reader = decoder
        .read_info()
        .map_err(|e| invalid(format!("PNG: {e}")))?;
    let info = reader.info();
    let (w, h) = (u64::from(info.width), u64::from(info.height));
    check_size(w, h)?;
    // Wuffs' `decode_plte` calls this a bad chunk; `png` 0.18.1 panics
    // on it when it expands the palette.
    let palette = info.palette.as_ref().map_or(0, |p| p.len());
    if info.color_type == png::ColorType::Indexed && palette % 3 != 0 {
        return Err(invalid(format!(
            "PNG palette of {palette} bytes is not a whole number of colours"
        )));
    }
    // Each row is a filter byte and its packed samples, all inflated
    // from the file's IDAT chunks.
    let bits = info.bits_per_pixel() as u64;
    let raw = h.saturating_mul(1 + (w.saturating_mul(bits)).div_ceil(8));
    let ceiling = (bytes.len() as u64).saturating_mul(DEFLATE_MAX_RATIO);
    if raw > ceiling {
        return Err(invalid(format!(
            "PNG of {w}x{h} needs {raw} bytes of image data, more than deflate can produce \
             from a {}-byte file",
            bytes.len()
        )));
    }
    let keyed = info.trns.is_some()
        && matches!(
            info.color_type,
            png::ColorType::Grayscale | png::ColorType::Rgb
        );
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| invalid("PNG too large for this host"))?;
    let mut buf = vec![0u8; size];
    let out = reader
        .next_frame(&mut buf)
        .map_err(|e| invalid(format!("PNG: {e}")))?;
    let (w, h) = (out.width as usize, out.height as usize);
    let buf = &buf[..out.buffer_size()];
    // After EXPAND and STRIP_16 every sample is a byte, and a palette is
    // RGB or RGBA.
    let data = match out.color_type {
        png::ColorType::Rgb => buf.to_vec(),
        png::ColorType::Rgba => pixels(buf, 4, |p| key(keyed, p[3], [p[0], p[1], p[2]])),
        png::ColorType::Grayscale => pixels(buf, 1, |p| [p[0]; 3]),
        png::ColorType::GrayscaleAlpha => pixels(buf, 2, |p| key(keyed, p[1], [p[0]; 3])),
        png::ColorType::Indexed => {
            return Err(invalid("PNG palette left unexpanded"));
        }
    };
    rgb(w, h, data)
}

/// A pixel keyed out by a grey or RGB tRNS chunk is black in Wuffs'
/// output; any other alpha is dropped and the colour kept.
fn key(keyed: bool, alpha: u8, colour: [u8; 3]) -> [u8; 3] {
    if keyed && alpha == 0 {
        [0; 3]
    } else {
        colour
    }
}

fn pixels(buf: &[u8], stride: usize, f: impl Fn(&[u8]) -> [u8; 3]) -> Vec<u8> {
    buf.chunks_exact(stride).flat_map(f).collect()
}

fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, ImageError> {
    let frame = jpeg_frame(bytes)?;
    check_size(u64::from(frame.width), u64::from(frame.height))?;
    use zune_jpeg::zune_core::{
        bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions,
    };
    // Strict: a corrupt stream is an error, as in Wuffs, not a picture
    // with its missing blocks filled in.
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_strict_mode(true)
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX));
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    let data = decoder
        .decode()
        .map_err(|e| invalid(format!("JPEG: {e}")))?;
    let (w, h) = decoder
        .dimensions()
        .ok_or_else(|| invalid("JPEG without dimensions"))?;
    rgb(w, h, data)
}

/// What [`jpeg_frame`] reads from the frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct JpegFrame {
    width: u16,
    height: u16,
}

/// Walks every marker segment (the entropy-coded data between them
/// skipped) and refuses what Wuffs' JPEG decoder refuses and
/// `zune-jpeg` would decode, with Wuffs' reasons
/// (`wuffs_jpeg__decoder__do_decode_image_config`, `decode_sof`,
/// `decode_dqt`). Returns the frame's size.
fn jpeg_frame(bytes: &[u8]) -> Result<JpegFrame, ImageError> {
    let mut frame = None;
    let mut i = 2; // past SOI
    while i < bytes.len() {
        if bytes[i] != 0xFF {
            i += 1; // entropy-coded data
            continue;
        }
        let Some(&marker) = bytes.get(i + 1) else {
            break;
        };
        i += 2;
        match marker {
            // Stuffed zero, fill byte, restart markers: no segment.
            0x00 | 0xFF | 0xD0..=0xD7 | 0x01 => {
                if marker == 0xFF {
                    i -= 1;
                }
                continue;
            }
            0xD9 => break, // EOI
            _ => {}
        }
        let len = match bytes.get(i..i + 2) {
            Some(l) => usize::from(u16::from_be_bytes([l[0], l[1]])),
            None => return Err(invalid("JPEG truncated in a marker segment")),
        };
        let body = bytes
            .get(i + 2..i + len.max(2))
            .ok_or_else(|| invalid("JPEG truncated in a marker segment"))?;
        match marker {
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err(invalid("JPEG: bad SOF marker (a second frame)"));
                }
                frame = Some(jpeg_sof(body)?);
            }
            0xC3 => return Err(invalid("JPEG: unsupported lossless coding")),
            0xC5..=0xC7 => return Err(invalid("JPEG: unsupported hierarchical coding")),
            0xC8 => return Err(invalid("JPEG: unsupported marker (JPG)")),
            // SOF9 to SOF15 and DAC (0xCC).
            0xC9..=0xCF => return Err(invalid("JPEG: unsupported arithmetic coding")),
            0xDB => jpeg_dqt(body)?,
            _ => {}
        }
        i += len;
    }
    frame.ok_or_else(|| invalid("JPEG without a frame header"))
}

fn jpeg_sof(body: &[u8]) -> Result<JpegFrame, ImageError> {
    let bad = || invalid("JPEG: bad SOF marker");
    if body.len() < 6 {
        return Err(bad());
    }
    match body[0] {
        8 => {}
        12 | 16 => {
            return Err(invalid(format!(
                "JPEG: unsupported precision ({} bits)",
                body[0]
            )))
        }
        _ => return Err(invalid("JPEG: unsupported precision")),
    }
    let height = u16::from_be_bytes([body[1], body[2]]);
    let width = u16::from_be_bytes([body[3], body[4]]);
    if height == 0 {
        return Err(invalid("JPEG: unsupported implicit height (DNL)"));
    }
    let n = body[5];
    if n == 0 || n > 4 || body.len() != 6 + 3 * usize::from(n) {
        return Err(bad());
    }
    if n == 2 {
        return Err(invalid("JPEG: unsupported color model (two components)"));
    }
    let (comps, _) = body[6..].as_chunks::<3>();
    let (mut h24, mut h3, mut v24, mut v3) = (false, false, false, false);
    for (k, c) in comps.iter().enumerate() {
        let (h, v) = (c[1] >> 4, c[1] & 15);
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) || c[2] >= 4 {
            return Err(bad());
        }
        if comps[..k].iter().any(|p| p[0] == c[0]) {
            return Err(bad());
        }
        h24 |= h == 2 || h == 4;
        h3 |= h == 3;
        v24 |= v == 2 || v == 4;
        v3 |= v == 3;
    }
    if n > 1 && ((h24 && h3) || (v24 && v3)) {
        return Err(invalid("JPEG: unsupported fractional sampling"));
    }
    if n == 4 {
        return Err(refused(
            "four-component (CMYK or YCCK) JPEGs: libmtmd decodes them, and frink's colour \
             conversion for them is not held to it",
        ));
    }
    Ok(JpegFrame { width, height })
}

fn jpeg_dqt(mut body: &[u8]) -> Result<(), ImageError> {
    while let Some(&pq_tq) = body.first() {
        if pq_tq & 15 > 3 {
            return Err(invalid("JPEG: bad DQT marker"));
        }
        match pq_tq >> 4 {
            0 => {}
            1 => {
                return Err(invalid(
                    "JPEG: unsupported precision (16-bit quantization table)",
                ))
            }
            _ => return Err(invalid("JPEG: bad DQT marker")),
        }
        body = body
            .get(65..)
            .ok_or_else(|| invalid("JPEG: bad DQT marker"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-pixel PNG of `colour` type and `depth` with `extra` chunks
    /// before IDAT; `row` is the filtered scanline.
    fn png_file(colour: u8, depth: u8, extra: &[(&[u8; 4], &[u8])], row: &[u8]) -> Vec<u8> {
        fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend((data.len() as u32).to_be_bytes());
            out.extend(kind);
            out.extend(data);
            out.extend([0; 4]); // checksums are ignored, as Wuffs ignores them
        }
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = vec![0, 0, 0, 1, 0, 0, 0, 1, depth, colour, 0, 0, 0];
        ihdr.truncate(13);
        chunk(&mut out, b"IHDR", &ihdr);
        for (k, d) in extra {
            chunk(&mut out, k, d);
        }
        // A stored deflate block: zlib header, BFINAL + stored, LEN, NLEN.
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend((row.len() as u16).to_le_bytes());
        z.extend((!(row.len() as u16)).to_le_bytes());
        z.extend(row);
        z.extend([0; 4]); // Adler-32, ignored
        chunk(&mut out, b"IDAT", &z);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Wuffs makes a tRNS-keyed grey or RGB pixel black, and keeps the
    /// colour of a pixel whose alpha channel is 0. Both shipped wrong in
    /// the first draft of this decoder (the key's colour kept, as a
    /// plain alpha drop would), 87 pixels of `rgb_trns16.png` off by
    /// 255.
    #[test]
    fn a_colour_keyed_pixel_is_black_and_an_alpha_zero_pixel_keeps_its_colour() {
        let keyed = png_file(2, 8, &[(b"tRNS", &[0, 9, 0, 8, 0, 7])], &[0, 9, 8, 7]);
        assert_eq!(decode_image(&keyed).unwrap().data, [0, 0, 0]);
        let unkeyed = png_file(2, 8, &[(b"tRNS", &[0, 9, 0, 8, 0, 6])], &[0, 9, 8, 7]);
        assert_eq!(decode_image(&unkeyed).unwrap().data, [9, 8, 7]);
        let grey = png_file(0, 8, &[(b"tRNS", &[0, 5])], &[0, 5]);
        assert_eq!(decode_image(&grey).unwrap().data, [0, 0, 0]);
        let alpha = png_file(6, 8, &[], &[0, 9, 8, 7, 0]);
        assert_eq!(decode_image(&alpha).unwrap().data, [9, 8, 7]);
    }

    /// A 16-bit sample keeps its high byte, not a rounded one: 0x12FF
    /// is 0x12, where `(v * 255 + 32767) / 65535` would give 0x13.
    #[test]
    fn a_sixteen_bit_sample_keeps_its_high_byte() {
        let img = png_file(0, 16, &[], &[0, 0x12, 0xFF]);
        assert_eq!(decode_image(&img).unwrap().data, [0x12; 3]);
    }

    /// Found by `fuzz/`: `png` panicked on a palette with a cut colour.
    #[test]
    fn a_palette_with_a_cut_colour_is_refused() {
        let whole = png_file(3, 8, &[(b"PLTE", &[9, 8, 7])], &[0, 0]);
        assert_eq!(decode_image(&whole).unwrap().data, [9, 8, 7]);
        for cut in [&[9u8, 8, 7, 6][..], &[9, 8, 7, 6, 5]] {
            let err = decode_image(&png_file(3, 8, &[(b"PLTE", cut)], &[0, 0])).unwrap_err();
            assert!(
                matches!(&err, ImageError::Invalid(m) if m.contains("palette")),
                "{err}"
            );
        }
    }

    /// A header declaring more image data than deflate can produce from
    /// the file is refused before the rows are allocated.
    #[test]
    fn a_png_declaring_more_rows_than_its_file_can_hold_is_refused() {
        let mut img = png_file(2, 8, &[], &[0, 1, 2, 3]);
        // 8000 x 8000 RGB: 192 MB of rows from a ~70-byte file.
        img[16..24].copy_from_slice(&[0, 0, 0x1F, 0x40, 0, 0, 0x1F, 0x40]);
        let err = decode_image(&img).unwrap_err();
        assert!(
            matches!(&err, ImageError::Invalid(m) if m.contains("more than deflate")),
            "{err}"
        );
        // Past the pixel line, the refusal names it.
        img[16..24].copy_from_slice(&[0, 0, 0x40, 0x01, 0, 0, 0x40, 0x00]);
        assert!(
            matches!(decode_image(&img), Err(ImageError::Refused(m)) if m.contains("8192x8192"))
        );
    }

    fn jpeg(segments: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for (marker, body) in segments {
            out.extend([0xFF, *marker]);
            out.extend(((body.len() + 2) as u16).to_be_bytes());
            out.extend(*body);
        }
        out.extend([0xFF, 0xD9]);
        out
    }

    const SOF_420: &[u8] = &[8, 0, 16, 0, 16, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1];

    /// What Wuffs refuses in a JPEG header and `zune-jpeg` decodes is
    /// refused here by Wuffs' reason. The 16-bit table is what a
    /// `cjpeg -quality 5` file carries: Wuffs refused all fourteen such
    /// files tried while `zune-jpeg` decoded them.
    #[test]
    fn the_jpeg_headers_wuffs_refuses_are_refused() {
        let mut dqt16 = vec![0x10];
        dqt16.extend([0; 128]);
        let reason = |segments: &[(u8, &[u8])]| match jpeg_frame(&jpeg(segments)) {
            Err(ImageError::Invalid(m)) => m,
            other => panic!("{other:?}"),
        };
        assert!(reason(&[(0xDB, &dqt16), (0xC0, SOF_420)]).contains("16-bit quantization"));
        assert!(reason(&[(0xC3, SOF_420)]).contains("lossless"));
        assert!(reason(&[(0xC9, SOF_420)]).contains("arithmetic"));
        assert!(reason(&[(0xC5, SOF_420)]).contains("hierarchical"));
        let mut p12 = SOF_420.to_vec();
        p12[0] = 12;
        assert!(reason(&[(0xC0, &p12)]).contains("12 bits"));
        let mut dnl = SOF_420.to_vec();
        dnl[1..3].copy_from_slice(&[0, 0]);
        assert!(reason(&[(0xC0, &dnl)]).contains("implicit height"));
        let mut h3 = SOF_420.to_vec();
        h3[10] = 0x31;
        assert!(reason(&[(0xC2, &h3)]).contains("fractional"));
        // Four components: decoded upstream, refused here by name.
        let cmyk = [
            8, 0, 8, 0, 8, 4, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 4, 0x11, 0,
        ];
        assert!(matches!(
            jpeg_frame(&jpeg(&[(0xC0, &cmyk)])),
            Err(ImageError::Refused(m)) if m.contains("CMYK")
        ));
        // An 8-bit table and an ordinary frame pass, with their size.
        let mut dqt8 = vec![0x00];
        dqt8.extend([1; 64]);
        assert_eq!(
            jpeg_frame(&jpeg(&[(0xDB, &dqt8), (0xC2, SOF_420)])).unwrap(),
            JpegFrame {
                width: 16,
                height: 16
            }
        );
    }

    /// Every format libmtmd decodes and frink does not is refused by
    /// name, and bytes that are no image at all are invalid.
    #[test]
    fn other_formats_are_refused_by_name() {
        let named = |b: &[u8], name: &str| {
            let err = decode_image(b).unwrap_err();
            assert!(
                matches!(&err, ImageError::Refused(m) if m.contains(name)),
                "{name}: {err}"
            );
        };
        named(b"GIF89a\x01\x00\x01\x00", "GIF");
        named(b"BM\x00\x00\x00\x00", "BMP");
        named(b"P6\n1 1\n255\n\x00\x00\x00", "Netpbm");
        named(b"RIFF\x00\x00\x00\x00WEBPVP8 ", "WebP");
        named(b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio");
        named(b"\x00\x00\x00\x18ftypmp42", "video");
        assert!(matches!(
            decode_image(b"hello"),
            Err(ImageError::Invalid(_))
        ));
    }
}
