//! frink's image decoder held to libmtmd's (docs/plans/multimodal.md,
//! step 5).
//!
//! Each file under `fixtures/images/` (written by
//! `scripts/make_image_fixtures.py`) has a golden beside it,
//! `wuffs/<file>.ppm`: what `tools/oracle/image_rgb.c` prints, which is
//! `wuffs_image_load_rgb_from_memory` at the pin, the call
//! `mtmd_helper_bitmap_init_from_buf` makes (`tools/oracle/goldens.tsv`,
//! kind `rgb`). `frink_models::mmproj::image::decode_image` must give the
//! same size and the same bytes, every one: there is no tolerance, since
//! a JPEG decoder that rounds its IDCT or upsamples its chroma another
//! way is off by one or two in hundreds of bytes (the `jpeg-decoder`
//! crate was: 227 of 3219 bytes on `baseline_420.jpg`, by up to 2).
//!
//! The set covers baseline JPEG at 4:2:0, 4:2:2 and 4:4:4, progressive
//! at 4:2:0 and 4:2:2, greyscale, restart markers; PNG in every colour
//! type, 1 to 16 bits, Adam7, palettes of 4 and 8 bits with tRNS, and
//! tRNS colour keys. `small.png`, `large.png` and `wide.png` are
//! `mmproj_images/*.ppm` stored losslessly, the images the CLI test
//! decodes through (`frink-cli`'s `tests/image_cli.rs`).

use std::path::{Path, PathBuf};

use frink_models::mmproj::image::decode_image;

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images")
}

/// A binary PPM's size and bytes.
fn read_ppm(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8(bytes[start..i].to_vec()).unwrap());
    }
    assert_eq!((fields[0].as_str(), fields[3].as_str()), ("P6", "255"));
    (
        fields[1].parse().unwrap(),
        fields[2].parse().unwrap(),
        bytes[i + 1..].to_vec(),
    )
}

#[test]
fn every_fixture_decodes_to_wuffss_bytes() {
    let mut names: Vec<String> = std::fs::read_dir(dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".png") || n.ends_with(".jpg"))
        .collect();
    names.sort();
    assert!(names.len() >= 21, "fixtures missing: {names:?}");
    let mut bad = Vec::new();
    for name in &names {
        let file = std::fs::read(dir().join(name)).unwrap();
        let (w, h, want) = read_ppm(&dir().join("wuffs").join(format!("{name}.ppm")));
        let got = decode_image(&file).unwrap_or_else(|e| panic!("{name}: {e}"));
        if (got.width, got.height) != (w, h) {
            bad.push(format!("{name}: {}x{} for {w}x{h}", got.width, got.height));
            continue;
        }
        let differ = got.data.iter().zip(&want).filter(|(a, b)| a != b).count();
        if differ > 0 {
            let worst = got
                .data
                .iter()
                .zip(&want)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            bad.push(format!(
                "{name}: {differ} of {} bytes differ, by up to {worst}",
                want.len()
            ));
        }
    }
    assert!(bad.is_empty(), "not libmtmd's bytes:\n{}", bad.join("\n"));
}

/// The CLI fixtures are the step 4 images, byte for byte, so a CLI
/// decode through them is held to the step 4 goldens.
#[test]
fn the_png_fixtures_are_the_step_4_images() {
    for name in ["small", "large", "wide", "grid", "tall", "strip"] {
        let png = std::fs::read(dir().join(format!("{name}.png"))).unwrap();
        let png = decode_image(&png).unwrap();
        let ppm = read_ppm(&dir().join(format!("../mmproj_images/{name}.ppm")));
        assert_eq!((png.width, png.height, png.data), ppm, "{name}");
    }
}
