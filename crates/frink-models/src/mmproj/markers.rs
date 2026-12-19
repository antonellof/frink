//! The text libmtmd puts around an image and between its tiles
//! (`init_vision` in `tools/mtmd/mtmd.cpp` at the pin), and the order
//! `add_media` lays a tiled image out in (`mtmd.cpp:2095-2190`).
//!
//! Two kinds, as upstream keeps them apart. A text marker (`img_beg`,
//! `img_end`, `sli_img_start_tmpl`) is tokenized like any text, with
//! special tokens parsed. A token marker (`tok_ov_img_start` and the
//! like) is one vocabulary entry per string, found by its text
//! (`lookup_token`): `"\n\n"` is the entry that spells two newlines,
//! not two of the one that spells one.
//!
//! Upstream has more slots than [`TileMarkers`] (a token after each
//! tile, one between tiles of a row, one around the whole grid, a row
//! end after the last row too: MiniCPM-V's and LLaMA 4's). They are
//! added with the projector that fills them.

use super::config::VisionTower;
use super::preprocess::Resize;

/// What goes around a projector's image.
#[derive(Debug, Clone, Copy)]
pub struct ImageMarkers {
    /// `img_beg`, empty for none.
    pub begin: &'static str,
    /// `img_end`, empty for none.
    pub end: &'static str,
    /// What goes between the parts of a tiled image. `None` for a
    /// projector that takes an image whole.
    pub tiles: Option<TileMarkers>,
}

/// What goes around and between a tiled image's parts.
#[derive(Debug, Clone, Copy)]
pub struct TileMarkers {
    /// `ov_img_first`: the overview before the tiles, or after them.
    pub overview_first: bool,
    /// `tok_ov_img_start`, one vocabulary entry each.
    pub overview_begin: &'static [&'static str],
    /// `tok_ov_img_end`.
    pub overview_end: &'static [&'static str],
    /// `sli_img_start_tmpl`: the text before the tile at a row and a
    /// column, both counted from 1.
    pub tile_begin: fn(row: usize, col: usize) -> String,
    /// `tok_row_end`, after every row of tiles but the last.
    pub row_end: &'static [&'static str],
}

impl ImageMarkers {
    const fn around(begin: &'static str, end: &'static str) -> Self {
        Self {
            begin,
            end,
            tiles: None,
        }
    }
}

/// `MTMD_SLICE_TMPL_IDEFICS3` (`mtmd.cpp:1200-1209`).
const IDEFICS3: TileMarkers = TileMarkers {
    overview_first: false,
    overview_begin: &["\n\n", "<fake_token_around_image>", "<global-img>"],
    overview_end: &["<fake_token_around_image>"],
    tile_begin: |row, col| format!("<fake_token_around_image><row_{row}_col_{col}>"),
    row_end: &["\n"],
};

/// Nothing between the parts, the tiles and then the overview. InternVL
/// (`mtmd.cpp:1251-1258` sets only the outer markers and `ov_img_first =
/// false`) and LLaVA 1.6, whose arm (`:1053-1067`) sets nothing at all:
/// `ov_img_first` stays at its default, false (`:878`), so the overview
/// comes last, where the Hugging Face model has it first.
const BARE_TILES: TileMarkers = TileMarkers {
    overview_first: false,
    overview_begin: &[],
    overview_end: &[],
    tile_begin: |_, _| String::new(),
    row_end: &[],
};

impl VisionTower {
    /// The text around an image and its tiles: `<|vision_start|>` and
    /// `<|vision_end|>` for all three Qwen-VL mergers
    /// (`mtmd.cpp:1120-1136`), `<start_of_image>` and `<end_of_image>`
    /// for Gemma 3 (`:1192-1199`), nothing and `[IMG_END]` for Pixtral
    /// (`:1210-1219`; an empty marker adds no text), nothing at all for
    /// LLaVA (`:1053-1067` sets neither), LLaVA 1.6's tiles included, for Idefics3 no outer marker
    /// but its tiles' own, and for InternVL `<img>` and `</img>` around
    /// all of an image's parts.
    pub fn image_markers(&self) -> ImageMarkers {
        match self {
            Self::Qwen2Vl(_) | Self::Qwen3Vl(_) => {
                ImageMarkers::around("<|vision_start|>", "<|vision_end|>")
            }
            Self::Gemma3(_) => ImageMarkers::around("<start_of_image>", "<end_of_image>"),
            Self::Pixtral(_) => ImageMarkers::around("", "[IMG_END]"),
            Self::Llava(v) => ImageMarkers {
                tiles: matches!(v.hparams.resize, Resize::Tiles(_)).then_some(BARE_TILES),
                ..ImageMarkers::around("", "")
            },
            Self::Idefics3(_) => ImageMarkers {
                tiles: Some(IDEFICS3),
                ..ImageMarkers::around("", "")
            },
            Self::InternVl(_) => ImageMarkers {
                tiles: Some(BARE_TILES),
                ..ImageMarkers::around("<img>", "</img>")
            },
        }
    }
}
