//! A prompt that holds an image, decoded through the text model: the
//! library half of `mtmd_tokenize` and `mtmd_helper_eval_chunks`
//! (`tools/mtmd/mtmd.cpp`, `mtmd-helper.cpp` and `mtmd-helper-common.h`
//! at `752103e9`), docs/plans/multimodal.md step 4. The CLI's
//! `--image` and the server's media parts reach it (step 5); the host and
//! Metal bodies decode it (steps 4b and 6a). Any number of images, as
//! upstream (step 8), through the Qwen-VL text towers, Gemma 3's,
//! Pixtral's (`mistral3`, `llama`), LLaVA's and Idefics3's (`llama`)
//! InternVL's (`qwen2`), MiniCPM-V's (`llama`, `qwen2`, `qwen3`) and
//! Muse Glimmer's (`muse-glimmer`; step 7).
//!
//! What upstream does, and what this mirrors:
//!
//! - **Chunks.** The prompt is split at the media marker
//!   (`split_text`, empty pieces dropped). Each text piece is tokenized
//!   on its own (`add_special = false`); an image becomes the
//!   projector's begin marker (tokenized with special tokens parsed),
//!   the image chunk, and its end marker (Pixtral has no begin marker
//!   and `[IMG_END]` after, LLaVA neither), the markers joining the
//!   neighbouring text chunks. BOS goes in front of the first chunk
//!   (`add_special` and the vocabulary's `add_bos`), EOS at the end.
//! - **Tiles.** A projector whose preprocessor cuts an image
//!   ([`super::tiles`]) makes several image chunks of it, an overview
//!   and a grid, with the text of [`super::markers`] between them; each
//!   is encoded and decoded as a whole image is, at the running
//!   position, and nothing else tells the decode they are one image.
//! - **Size.** [`VisionTower::plan`] works out what each image becomes
//!   from its size alone, and [`tokenize`] takes its result, so a front
//!   end knows a prompt's rows ([`prompt_rows`]) and refuses one that
//!   does not fit its context before any pixel is resized or encoded.
//! - **Positions.** A text token takes the next position. How an image
//!   sits is the TEXT model's choice (`mtmd.cpp:917-933`,
//!   [`RowLayout`]): under M-RoPE an image of an `nx` by `ny` grid at
//!   `p0` has row `i` at `t = p0`, `y = p0 + i / nx`, `x = p0 + i % nx`,
//!   `z = 0` (`mtmd_image_tokens_get_decoder_pos`,
//!   `MTMD_POS_TYPE_MROPE`), streams written `[t, y, x, z]`
//!   (`set_position_mrope_2d`), and the position after it is `p0 +
//!   max(nx, ny)` (`mtmd_image_tokens_get_n_pos`), not `p0 + nx * ny`.
//!   Under any other rope (`MTMD_POS_TYPE_NORMAL`) row `i` is at `p0 +
//!   i` and the text resumes `nx * ny` on, as after as many tokens.
//! - **Batches.** Text in batches of at most `n_batch` tokens, image
//!   rows in batches of at most `n_batch` rows
//!   (`mtmd_helper_decode_image_chunk`), causal unless the projector is
//!   in `mtmd_decode_use_non_causal` (Gemma 3, `mtmd.cpp:4955-4975`),
//!   whose image batches are decoded with causal attention off
//!   (`mtmd-helper.cpp:88-104,171-172`, [`RowAttention::NonCausal`]).
//!   Only the last text chunk's last token has logits.

use super::backend::{Host, Tap, VisionOps};
use super::config::{MmprojError, VisionHparams, VisionTower};
use super::cursor::{Batch, CacheRows, ChunkRun, Cursor, RopePos};
pub use super::markers::{ImageMarkers, TileBegin, TileMarkers};
pub use super::placement::EncoderDevice;
use super::preprocess::{normalize, NormalizedImage, RgbImage};
use super::target::{CachedDecoder, EvalError, ImageTarget};
pub use super::tiles::ImageParts;
use crate::decoder::{RowAttention, RowLayout};
use crate::prefix_cache::{ImageId, ImageKey, PromptKey};
use crate::tokenizer::SpecialTokens;
use crate::Decoder;
use frink_core::cache::KvCache;

/// `mtmd_default_marker()`.
pub const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// One image's rows (or one tile's), as `mtmd_encode_chunk` leaves them:
/// `nx * ny` rows of `width`, in raster order of the output grid.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageRows {
    pub data: Vec<f32>,
    pub width: usize,
    /// Tokens across (`n_output_tokens_x`: Qwen-VL's patches across / 2,
    /// Gemma 3's pooled side).
    pub nx: usize,
    /// Tokens down.
    pub ny: usize,
    /// How the projector's rows are decoded
    /// ([`VisionTower::decode_attention`]).
    pub attention: RowAttention,
}

/// [`ImageRows::n_pos`] of an `nx` by `ny` image, encoded or not.
pub fn grid_positions(nx: usize, ny: usize, layout: RowLayout) -> usize {
    match layout {
        RowLayout::Mrope => nx.max(ny),
        RowLayout::Text => nx * ny,
    }
}

impl ImageRows {
    /// The positions the image advances the text by
    /// (`mtmd_image_tokens_get_n_pos`): its longer side under M-RoPE,
    /// its rows otherwise.
    pub fn n_pos(&self, layout: RowLayout) -> usize {
        grid_positions(self.nx, self.ny, layout)
    }

    /// Each row's `[t, y, x, z]` for an image at `p0`
    /// (`mtmd_image_tokens_get_decoder_pos`, `MTMD_POS_TYPE_MROPE`).
    pub fn positions(&self, p0: usize) -> Vec<[usize; 4]> {
        (0..self.n_tokens())
            .map(|i| [p0, p0 + i / self.nx, p0 + i % self.nx, 0])
            .collect()
    }
}

impl VisionTower {
    pub fn hparams(&self) -> &VisionHparams {
        match self {
            Self::Qwen2Vl(v) => &v.hparams,
            Self::Qwen3Vl(v) => &v.hparams,
            Self::Gemma3(v) => &v.hparams,
            Self::Pixtral(v) => &v.hparams,
            Self::Llava(v) => &v.hparams,
            Self::Idefics3(v) => &v.hparams,
            Self::InternVl(v) => &v.hparams,
            Self::MiniCpm(v) => &v.hparams,
            Self::MuseGlimmer(v) => &v.hparams,
        }
    }

    /// `mtmd_decode_use_non_causal` (`mtmd.cpp:4955-4975`): whether
    /// `mtmd_helper_eval_chunks` turns causal attention off around this
    /// projector's image batches. Gemma 3's; no Qwen-VL merger's, nor
    /// Pixtral's, nor LLaVA's, nor Idefics3's, nor InternVL's, nor
    /// MiniCPM-V's, nor Muse Glimmer's.
    pub fn decode_attention(&self) -> RowAttention {
        match self {
            Self::Qwen2Vl(_)
            | Self::Qwen3Vl(_)
            | Self::Pixtral(_)
            | Self::Llava(_)
            | Self::Idefics3(_)
            | Self::InternVl(_)
            | Self::MiniCpm(_)
            | Self::MuseGlimmer(_) => RowAttention::Causal,
            Self::Gemma3(_) => RowAttention::NonCausal,
        }
    }

    /// The width of one row (`n_mmproj_embd`): the text model's
    /// `n_embd_inp`.
    pub fn n_embd_out(&self) -> usize {
        match self {
            Self::Qwen2Vl(v) => v.n_embd_out(),
            Self::Qwen3Vl(v) => v.n_embd_out(),
            Self::Gemma3(v) => v.n_embd_out(),
            Self::Pixtral(v) => v.n_embd_out(),
            Self::Llava(v) => v.n_embd_out(),
            Self::Idefics3(v) => v.n_embd_out(),
            Self::InternVl(v) => v.n_embd_out(),
            Self::MiniCpm(v) => v.n_embd_out(),
            Self::MuseGlimmer(v) => v.n_embd_out(),
        }
    }

    /// The output grid of one preprocessed image or tile of `size`
    /// pixels: Qwen-VL's merged 2x2 blocks, Gemma 3's pool, LLaVA's
    /// patches. Pixtral's rows are not a grid (an `[IMG_BREAK]` after
    /// each row of merged tokens): `n_output_tokens_x` is every row and
    /// `_y` 1 (`mtmd-model.cpp:5026-5068`, the default arms), as
    /// `add_media` counts every tile's.
    fn token_grid(&self, size: (usize, usize)) -> Result<(usize, usize), MmprojError> {
        Ok(match self {
            Self::Qwen2Vl(v) => v.grid(size).map(|g| (g.nx / 2, g.ny / 2))?,
            Self::Qwen3Vl(v) => v.grid(size).map(|g| (g.nx / 2, g.ny / 2))?,
            Self::Gemma3(v) => (v.pooled_side(), v.pooled_side()),
            Self::Pixtral(v) => (v.n_tokens(size)?, 1),
            Self::Llava(v) => (v.side(), v.side()),
            Self::Idefics3(v) => (v.n_tokens(), 1),
            Self::InternVl(v) => (v.n_tokens(), 1),
            Self::MiniCpm(v) => (v.n_tokens(), 1),
            Self::MuseGlimmer(v) => v.merged_grid(size)?,
        })
    }

    /// What each image will become, from its size alone: no pixel is
    /// resized and nothing is encoded, so a prompt's rows
    /// ([`prompt_rows`]) are known before its images cost anything.
    pub fn plan(&self, images: &[RgbImage]) -> Result<Vec<ImageParts<PlannedPart>>, MmprojError> {
        images
            .iter()
            .enumerate()
            .map(|(image, img)| {
                let mut part = 0..;
                let sizes = self.hparams().resize.plan(img.width, img.height)?;
                sizes.try_map(|size| {
                    let (nx, ny) = self.token_grid(size)?;
                    Ok(PlannedPart {
                        image,
                        part: part.next().expect("unbounded"),
                        nx,
                        ny,
                    })
                })
            })
            .collect()
    }

    /// Every part of one image, encoded on `device`
    /// ([`EncoderDevice::resolve`] is llama.cpp's choice of it).
    pub fn encode_image_on(
        &self,
        img: &RgbImage,
        device: EncoderDevice,
    ) -> Result<ImageParts<ImageRows>, MmprojError> {
        let parts = self.hparams().resize.apply(img)?;
        self.on_device(device, |encode| parts.try_map(|part| encode(&part)))
    }

    /// A planned prompt's image chunks encoded on `device`, one at a time
    /// and in order, as `mtmd_helper_eval_chunks` encodes them.
    /// `llama-mtmd-cli` and llama-server put several tiles in one graph
    /// where it takes a batch (InternVL's `support_batch`): the same
    /// rows, each tile attending to itself. `images` are the ones
    /// [`Self::plan`] was given. Each is resized when its first part is
    /// reached and dropped after its last, so the prompt holds one
    /// image's pixels at a time.
    ///
    /// `stopped` is asked before each part, so a request nobody waits for
    /// any more costs one part at most ([`MmprojError::Stopped`]).
    pub fn encode_chunks(
        &self,
        chunks: Vec<Chunk<PlannedPart>>,
        images: &[RgbImage],
        device: EncoderDevice,
        stopped: &dyn Fn() -> bool,
    ) -> Result<Vec<Chunk>, MmprojError> {
        self.on_device(device, |encode| {
            let mut current: Option<(usize, Vec<RgbImage>)> = None;
            let mut out = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                out.push(match chunk {
                    Chunk::Text(ids) => Chunk::Text(ids),
                    Chunk::Image(planned) => {
                        if stopped() {
                            return Err(MmprojError::Stopped);
                        }
                        if current.as_ref().is_none_or(|(i, _)| *i != planned.image) {
                            let parts = self.hparams().resize.apply(&images[planned.image])?;
                            current = Some((planned.image, parts.into_vec()));
                        }
                        let (_, parts) = current.as_ref().expect("set above");
                        let rows = encode(&parts[planned.part])?;
                        if (rows.nx, rows.ny) != (planned.nx, planned.ny) {
                            return Err(MmprojError::Device(format!(
                                "an image planned as {}x{} rows became {}x{}",
                                planned.nx, planned.ny, rows.nx, rows.ny
                            )));
                        }
                        Chunk::Image(rows)
                    }
                });
            }
            Ok(out)
        })
    }

    /// Where this tower runs when `asked` for, and why when that is
    /// elsewhere: ggml-metal takes no BF16 operand on a GPU without bfloat
    /// (`ggml_metal_device_supports_op`), so such a tower's products are the
    /// CPU's.
    pub fn place(&self, asked: EncoderDevice) -> (EncoderDevice, Option<&'static str>) {
        #[cfg(feature = "metal")]
        if asked == EncoderDevice::Metal && self.hparams().bf16 && !frink_metal::has_bfloat() {
            return (
                EncoderDevice::Cpu,
                Some("the projector has BF16 weights and this GPU has no bfloat"),
            );
        }
        (asked, None)
    }

    /// `f` given the encoder of one preprocessed image on `device`
    /// ([`Self::place`]), the same device session for every image it encodes.
    fn on_device<R>(
        &self,
        device: EncoderDevice,
        f: impl FnOnce(
            &mut dyn FnMut(&RgbImage) -> Result<ImageRows, MmprojError>,
        ) -> Result<R, MmprojError>,
    ) -> Result<R, MmprojError> {
        match self.place(device).0 {
            EncoderDevice::Cpu => f(&mut |img| self.encode_pixels(&mut Host, img)),
            #[cfg(feature = "metal")]
            EncoderDevice::Metal => {
                let mut ops = super::metal::MetalOps::new()?;
                f(&mut |img| self.encode_pixels(&mut ops, img))
            }
            #[cfg(not(feature = "metal"))]
            EncoderDevice::Metal => Err(MmprojError::Refused(
                "the vision encoder on Metal in a build without --features metal".into(),
            )),
        }
    }

    fn encode_pixels<B: VisionOps>(
        &self,
        b: &mut B,
        pixels: &RgbImage,
    ) -> Result<ImageRows, MmprojError> {
        let hp = self.hparams();
        let (nx, ny) = self.token_grid((pixels.width, pixels.height))?;
        let pixels = normalize(pixels, hp.image_mean, hp.image_std);
        Ok(ImageRows {
            data: self.encode_with(b, &pixels, &mut Tap::none())?,
            width: self.n_embd_out(),
            nx,
            ny,
            attention: self.decode_attention(),
        })
    }

    /// The tower on backend `b` over one preprocessed image or tile.
    pub fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        img: &NormalizedImage,
        tap: &mut Tap,
    ) -> Result<Vec<f32>, MmprojError> {
        match self {
            Self::Qwen2Vl(v) => v.encode_with(b, img, tap),
            Self::Qwen3Vl(v) => v.encode_with(b, img, tap),
            Self::Gemma3(v) => v.encode_with(b, img, tap),
            Self::Pixtral(v) => v.encode_with(b, img, tap),
            Self::Llava(v) => v.encode_with(b, img, tap),
            Self::Idefics3(v) => v.encode_with(b, img, tap),
            Self::InternVl(v) => v.encode_with(b, img, tap),
            Self::MiniCpm(v) => v.encode_with(b, img, tap),
            Self::MuseGlimmer(v) => v.encode_with(b, img, tap),
        }
    }
}

/// One image or tile of a prompt before it is encoded: which, and the
/// grid of rows it will become ([`ImageRows::nx`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedPart {
    /// The image's place in the prompt.
    image: usize,
    /// The part's place in [`ImageParts::into_vec`].
    part: usize,
    pub nx: usize,
    pub ny: usize,
}

/// What an image chunk holds, before or after the encoder: either way
/// its row count is known.
pub trait ChunkRows {
    fn n_tokens(&self) -> usize;
}

impl ChunkRows for PlannedPart {
    fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

impl ChunkRows for ImageRows {
    fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

/// One chunk of a prompt (`mtmd_input_chunk`).
#[derive(Debug, Clone, PartialEq)]
pub enum Chunk<T = ImageRows> {
    Text(Vec<usize>),
    /// A whole image, or one tile or overview of one.
    Image(T),
}

/// The cache rows a prompt writes: every text token and every image
/// row. Its positions may be fewer ([`ImageRows::n_pos`]).
pub fn prompt_rows<T: ChunkRows>(chunks: &[Chunk<T>]) -> usize {
    chunks
        .iter()
        .map(|c| match c {
            Chunk::Text(ids) => ids.len(),
            Chunk::Image(img) => img.n_tokens(),
        })
        .sum()
}

/// What a stored prefix of this prompt is found by: its tokens, and each
/// image part by its file (`files`, one id per image, in order).
pub fn prompt_key(chunks: &[Chunk<PlannedPart>], files: &[ImageId]) -> PromptKey {
    let mut key = PromptKey::default();
    for chunk in chunks {
        match chunk {
            Chunk::Text(ids) => key.push_tokens(ids.clone()),
            Chunk::Image(p) => key.push_image(ImageKey {
                id: files[p.image],
                part: p.part,
                nx: p.nx,
                ny: p.ny,
            }),
        }
    }
    key
}

/// `chunks` cut after their first `rows` rows, which must not end inside
/// an image.
#[allow(clippy::type_complexity)]
pub fn split_rows<T: ChunkRows>(
    chunks: Vec<Chunk<T>>,
    rows: CacheRows,
) -> (Vec<Chunk<T>>, Vec<Chunk<T>>) {
    let mut left = rows.0;
    let (mut before, mut after) = (Vec::new(), Vec::with_capacity(chunks.len()));
    for chunk in chunks {
        match chunk {
            chunk if left == 0 => after.push(chunk),
            Chunk::Text(mut ids) if left < ids.len() => {
                after.push(Chunk::Text(ids.split_off(left)));
                before.push(Chunk::Text(ids));
                left = 0;
            }
            chunk => {
                left = left
                    .checked_sub(match &chunk {
                        Chunk::Text(ids) => ids.len(),
                        Chunk::Image(image) => image.n_tokens(),
                    })
                    .expect("a prefix that ends inside an image");
                before.push(chunk);
            }
        }
    }
    (before, after)
}

/// A prompt's text tokens, in order: what the repetition penalties read.
pub fn text_tokens<T>(chunks: &[Chunk<T>]) -> Vec<usize> {
    chunks
        .iter()
        .filter_map(|c| match c {
            Chunk::Text(ids) => Some(ids.as_slice()),
            Chunk::Image(_) => None,
        })
        .flatten()
        .copied()
        .collect()
}

/// How a prompt's text is tokenized, as `mtmd_input_text` says.
pub struct PromptText<'a> {
    pub text: &'a str,
    /// What stands for an image in `text` (`mtmd_context_params::
    /// media_marker`): [`DEFAULT_MEDIA_MARKER`] for `llama-mtmd-cli`,
    /// a marker drawn per request on the server, so no text a client
    /// sends can spell it.
    pub marker: &'a str,
    /// `parse_special`, for the prompt's own text. The image markers are
    /// always parsed.
    pub specials: SpecialTokens,
    /// The token `add_special` puts first (BOS where the vocabulary adds
    /// one), and the one it puts last (EOS where it adds one).
    pub first: Option<usize>,
    pub last: Option<usize>,
}

/// The text model's tokenizer, as [`tokenize`] asks it.
pub struct TextVocab<'a> {
    /// Text to tokens with `add_special = false`.
    pub encode: &'a dyn Fn(&str, SpecialTokens) -> Vec<usize>,
    /// `lookup_token`: the first entry whose own text is exactly this
    /// (each tokenizer's `find_piece`).
    pub find: &'a dyn Fn(&str) -> Option<usize>,
}

/// The chunks of a prompt as they are built: neighbouring text joins.
struct Chunks<'a, T> {
    vocab: &'a TextVocab<'a>,
    out: Vec<Chunk<T>>,
}

impl<T> Chunks<'_, T> {
    fn ids(&mut self, ids: Vec<usize>) {
        if ids.is_empty() {
            return;
        }
        match self.out.last_mut() {
            Some(Chunk::Text(t)) => t.extend(ids),
            _ => self.out.push(Chunk::Text(ids)),
        }
    }

    fn text(&mut self, text: &str, specials: SpecialTokens) {
        if !text.is_empty() {
            self.ids((self.vocab.encode)(text, specials));
        }
    }

    /// Token markers. Upstream looks each up when the projector loads
    /// and goes on without one it does not find, putting token -1 in
    /// the prompt; a vocabulary lacking one is refused here by name.
    fn tokens(&mut self, texts: &[&str]) -> Result<(), String> {
        let ids = texts
            .iter()
            .map(|text| {
                (self.vocab.find)(text).ok_or_else(|| {
                    format!(
                        "the text model's vocabulary has no token {text:?}, which this \
                         projector puts around an image: the mmproj is not this model's"
                    )
                })
            })
            .collect::<Result<_, _>>()?;
        self.ids(ids);
        Ok(())
    }

    /// One image, as `add_media` lays it out (`mtmd.cpp:2014-2245`).
    fn image(&mut self, image: ImageParts<T>, markers: &ImageMarkers) -> Result<(), String> {
        self.text(markers.begin, SpecialTokens::Parse);
        match image {
            // `has_tiling_grid` holds for an overview alone too, so it has
            // its markers though nothing follows it.
            ImageParts::One(image) => {
                let (begin, end) = markers
                    .tiles
                    .map_or((&[][..], &[][..]), |t| (t.overview_begin, t.overview_end));
                self.tokens(begin)?;
                self.out.push(Chunk::Image(image));
                self.tokens(end)?;
            }
            ImageParts::Tiled {
                overview,
                tiles,
                cols,
                rows,
            } => {
                let between = markers
                    .tiles
                    .ok_or("a tiled image from a projector with no tile markers")?;
                if tiles.len() != cols * rows {
                    return Err(format!("{} tiles for a {cols}x{rows} grid", tiles.len()));
                }
                let mut overview = Some(overview);
                let mut place_overview = |chunks: &mut Self| {
                    chunks.tokens(between.overview_begin)?;
                    chunks.out.extend(overview.take().map(Chunk::Image));
                    chunks.tokens(between.overview_end)
                };
                if between.overview_first {
                    place_overview(self)?;
                }
                self.tokens(between.grid_begin)?;
                for (i, tile) in tiles.into_iter().enumerate() {
                    let (row, col) = (i / cols, i % cols);
                    if col == 0 && row > 0 {
                        self.tokens(between.row_end)?;
                    }
                    match between.tile_begin {
                        TileBegin::Tokens(texts) => self.tokens(texts)?,
                        TileBegin::Text(at) => {
                            self.text(&at(row + 1, col + 1), SpecialTokens::Parse)
                        }
                    }
                    self.out.push(Chunk::Image(tile));
                    self.tokens(between.tile_end)?;
                }
                self.tokens(between.grid_end)?;
                if !between.overview_first {
                    place_overview(self)?;
                }
            }
        }
        self.text(markers.end, SpecialTokens::Parse);
        Ok(())
    }
}

/// `mtmd_tokenize`: the prompt split at `prompt.marker` into text and
/// image chunks, one image per marker, in order, each image one chunk
/// or, tiled, one per part. `images` are planned or encoded: the
/// chunks are the same.
pub fn tokenize<T>(
    prompt: &PromptText<'_>,
    images: Vec<ImageParts<T>>,
    markers: &ImageMarkers,
    vocab: &TextVocab<'_>,
) -> Result<Vec<Chunk<T>>, String> {
    if prompt.marker.is_empty() {
        return Err("the media marker is empty".into());
    }
    let n_markers = prompt.text.matches(prompt.marker).count();
    if n_markers != images.len() {
        return Err(format!(
            "number of media markers in text ({n_markers}) does not match number of bitmaps ({})",
            images.len()
        ));
    }
    let mut chunks = Chunks {
        vocab,
        out: Vec::new(),
    };
    let mut images = images.into_iter();
    for (i, piece) in prompt.text.split(prompt.marker).enumerate() {
        if i > 0 {
            chunks.image(images.next().expect("counted above"), markers)?;
        }
        chunks.text(piece, prompt.specials);
    }
    if let Some(last) = prompt.last {
        chunks.ids(vec![last]);
    }
    let mut chunks = chunks.out;
    if let Some(first) = prompt.first {
        match chunks.first_mut() {
            Some(Chunk::Text(t)) => t.insert(0, first),
            _ => chunks.insert(0, Chunk::Text(vec![first])),
        }
    }
    Ok(chunks)
}

/// Why this build does not decode an image, or `None` when it does.
///
/// Per backend. The host bodies and the Metal bodies rotate a row at the
/// positions it is given and land it after the cache's rows
/// (docs/plans/multimodal.md, steps 4b and 6a), so a CPU-only build and
/// a Metal build decode an image, the Metal one with any layer it does
/// not serve on the host. The CUDA, ROCm and Vulkan bodies still rotate
/// row `b` at `start_pos + b` and in places read the position off the
/// cache's row count, which an image's rows run ahead of; a build with
/// one compiled in refuses, naming it, until its own part of step 6.
/// The one predicate [`eval_chunks`] and every front end ask, so they
/// cannot disagree.
pub fn image_backend_refusal() -> Option<&'static str> {
    macro_rules! refused_on {
        ($backend:literal) => {
            concat!(
                "decoding an image is held to libmtmd on the CPU and on Metal only; this build \
                 has the ",
                $backend,
                " backend compiled in, whose bodies do not take an image's positions yet \
                 (docs/plans/multimodal.md, step 6)"
            )
        };
    }
    if cfg!(feature = "cuda") {
        Some(refused_on!("CUDA"))
    } else if cfg!(feature = "rocm") {
        Some(refused_on!("ROCm"))
    } else if cfg!(feature = "vulkan") {
        Some(refused_on!("Vulkan"))
    } else {
        None
    }
}

/// What [`eval_chunks`] leaves: the last token's logits and the position
/// the next token goes at.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluated {
    pub logits: Vec<f32>,
    pub n_past: usize,
}

/// `mtmd_helper_eval_chunks(..., n_past, seq_id 0, n_batch, logits_last
/// = true, ...)`: every chunk decoded into `kv_caches` in order, from
/// position `n_past`, through the generic decoder, on whichever of the
/// host and Metal bodies serve each layer. One running position across
/// every chunk: each image starts at it and advances it by its longer
/// side (`mtmd-helper.cpp:146-149`, `:201-202`). After each image the caches
/// are told where the text resumes ([`ChunkRun::decode_image`]), which
/// sets the lag to every slot past that position, so after several
/// images it is the sum of what each image's rows ran ahead (as
/// llama-server's `server_tokens::pos_next` sums it): a device mirror
/// checks a token's position against its rows with that lag.
///
/// Refused on a build with the CUDA, ROCm or Vulkan backend compiled in
/// ([`image_backend_refusal`]).
pub fn eval_chunks(
    decoder: &Decoder,
    chunks: &[Chunk],
    n_past: usize,
    n_batch: usize,
    kv_caches: &mut [KvCache],
) -> Result<Evaluated, EvalError> {
    let run = ChunkRun::from_start(Cursor {
        rows: CacheRows(kv_caches.first().map_or(0, KvCache::positions)),
        next: RopePos(n_past),
    });
    let mut target = CachedDecoder {
        decoder,
        caches: kv_caches,
        host_kv: false,
    };
    eval_run(&mut target, chunks, run, n_batch)
}

/// [`eval_chunks`] of what `run` has left, through any text model that
/// takes images.
pub fn eval_run(
    target: &mut dyn ImageTarget,
    chunks: &[Chunk],
    mut run: ChunkRun,
    n_batch: usize,
) -> Result<Evaluated, EvalError> {
    if n_batch == 0 {
        return Err("n_batch must be positive".into());
    }
    let mut logits = None;
    while let Some(batch) = run.next(chunks, n_batch, n_batch) {
        logits = match batch {
            Batch::Text(ids) => {
                let out = target.text(ids, run.at().next.0)?;
                run.text_decoded(chunks, ids.len());
                Some(out)
            }
            Batch::Image(slice) => {
                run.decode_image(target, chunks, slice)?;
                None
            }
        };
    }
    Ok(Evaluated {
        logits: logits.ok_or(ENDS_WITH_AN_IMAGE)?,
        n_past: run.at().next.0,
    })
}

/// Why a prompt whose last chunk is an image has no answer: only a token
/// has logits.
pub const ENDS_WITH_AN_IMAGE: &str = "the prompt ends with an image: no token to take logits from";

#[cfg(test)]
mod tests {
    use super::*;

    const BE: ImageMarkers = ImageMarkers {
        begin: "<b>",
        end: "<e>",
        tiles: None,
    };
    const NONE: ImageMarkers = ImageMarkers {
        begin: "",
        end: "",
        tiles: None,
    };

    fn image(nx: usize, ny: usize) -> ImageRows {
        ImageRows {
            data: vec![0.0; nx * ny],
            width: 1,
            nx,
            ny,
            attention: RowAttention::Causal,
        }
    }

    /// `mtmd_image_tokens_get_decoder_pos` for a 4 by 3 grid at 7: `t`
    /// stays, `y` steps once per row of `nx`, `x` cycles, `z` is 0, and
    /// the text resumes `max(nx, ny)` later. A transposed grid or a
    /// position count of `nx * ny` would move every later token.
    #[test]
    fn image_rows_sit_on_the_grid_and_advance_the_text_by_its_longer_side() {
        let img = image(4, 3);
        let pos = img.positions(7);
        assert_eq!(pos.len(), 12);
        assert_eq!(pos[0], [7, 7, 7, 0]);
        assert_eq!(pos[3], [7, 7, 10, 0]);
        assert_eq!(pos[4], [7, 8, 7, 0]);
        assert_eq!(pos[11], [7, 9, 10, 0]);
        assert_eq!(img.n_pos(RowLayout::Mrope), 4);
        assert_eq!(image(2, 5).n_pos(RowLayout::Mrope), 5);
        // At text positions (`MTMD_POS_TYPE_NORMAL`) the text resumes
        // after every row.
        assert_eq!(img.n_pos(RowLayout::Text), 12);
    }

    /// mtmd's chunking: markers joined to their neighbours, empty pieces
    /// dropped, BOS in front, and an image at the very start still gets
    /// its begin marker in a text chunk of its own.
    #[test]
    fn the_prompt_is_chunked_as_mtmd_tokenize_chunks_it() {
        let encode = |t: &str, s: SpecialTokens| -> Vec<usize> {
            match (t, s) {
                ("<b>", SpecialTokens::Parse) => vec![100],
                ("<e>", SpecialTokens::Parse) => vec![101],
                (t, _) => t.bytes().map(usize::from).collect(),
            }
        };
        let vocab = TextVocab {
            encode: &encode,
            find: &|_| None,
        };
        let text = |text| PromptText {
            text,
            marker: DEFAULT_MEDIA_MARKER,
            specials: SpecialTokens::Parse,
            first: Some(1),
            last: None,
        };
        let got = tokenize(
            &text("ab<__media__>c"),
            vec![ImageParts::One(image(2, 1))],
            &BE,
            &vocab,
        )
        .unwrap();
        assert_eq!(
            got,
            [
                Chunk::Text(vec![1, 97, 98, 100]),
                Chunk::Image(image(2, 1)),
                Chunk::Text(vec![101, 99]),
            ]
        );
        let got = tokenize(
            &text("<__media__>"),
            vec![ImageParts::One(image(1, 1))],
            &BE,
            &vocab,
        )
        .unwrap();
        assert_eq!(
            got,
            [
                Chunk::Text(vec![1, 100]),
                Chunk::Image(image(1, 1)),
                Chunk::Text(vec![101]),
            ]
        );
        let err = tokenize(
            &text("no marker"),
            vec![ImageParts::One(image(1, 1))],
            &BE,
            &vocab,
        );
        assert!(err.is_err_and(|e| e.contains("(0) does not match")));
    }

    /// The marker is the caller's (`mtmd_context_params::media_marker`):
    /// the server draws one per request, and the default marker in such a
    /// prompt is text like any other.
    ///
    /// Sabotage: split at `DEFAULT_MEDIA_MARKER` again; the image moves
    /// to the front.
    #[test]
    fn the_prompt_is_split_at_the_callers_marker_only() {
        let encode =
            |t: &str, _: SpecialTokens| -> Vec<usize> { t.bytes().map(usize::from).collect() };
        let vocab = TextVocab {
            encode: &encode,
            find: &|_| None,
        };
        let prompt = PromptText {
            text: "<__media__>x<M>",
            marker: "<M>",
            specials: SpecialTokens::Parse,
            first: None,
            last: None,
        };
        let got = tokenize(&prompt, vec![ImageParts::One(image(1, 1))], &NONE, &vocab).unwrap();
        let text = "<__media__>x".bytes().map(usize::from).collect();
        assert_eq!(got, [Chunk::Text(text), Chunk::Image(image(1, 1))]);
        let empty = PromptText {
            marker: "",
            ..prompt
        };
        assert!(tokenize::<ImageRows>(&empty, vec![], &NONE, &vocab).is_err());
    }

    /// A 3 by 2 grid of one-row tiles numbered by `ny`, spelled out: the
    /// tiles row by row with their row and column from 1, the row end
    /// between the rows and not after the last, the overview after them
    /// or before them as the projector says, and the neighbouring text
    /// joined to all of it.
    ///
    /// Sabotage: `(col + 1, row + 1)` in `Chunks::image`, or the row end
    /// after the last row too.
    #[test]
    fn a_tiled_image_is_laid_out_as_add_media_lays_it_out() {
        let tiled = || ImageParts::Tiled {
            overview: image(1, 9),
            tiles: (1..=6).map(|n| image(1, n)).collect(),
            cols: 3,
            rows: 2,
        };
        let encode = |t: &str, _: SpecialTokens| -> Vec<usize> {
            match t.strip_prefix("tile") {
                Some(at) => vec![at.parse().unwrap()],
                None => t.bytes().map(usize::from).collect(),
            }
        };
        let vocab = TextVocab {
            encode: &encode,
            find: &|t| {
                ["OV", "/OV", "\n", "(", ")", "<", ">"]
                    .iter()
                    .position(|s| *s == t)
                    .map(|i| 900 + i)
            },
        };
        let prompt = PromptText {
            text: "a<M>b",
            marker: "<M>",
            specials: SpecialTokens::Parse,
            first: Some(1),
            last: None,
        };
        let numbered = |image: ImageParts<ImageRows>, tiles| {
            let markers = ImageMarkers {
                tiles: Some(tiles),
                ..NONE
            };
            let chunks = tokenize(&prompt, vec![image], &markers, &vocab)?;
            Ok::<_, String>(
                chunks
                    .into_iter()
                    .map(|c| match c {
                        Chunk::Text(ids) => ids,
                        // An image chunk as its number, negated.
                        Chunk::Image(img) => vec![usize::MAX - img.ny],
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let around_overview = |overview_first, row_end| TileMarkers {
            overview_first,
            overview_begin: &["OV"],
            overview_end: &["/OV"],
            grid_begin: &[],
            grid_end: &[],
            tile_begin: TileBegin::Text(|row, col| format!("tile{row}{col}")),
            tile_end: &[],
            row_end,
        };
        let lay = |first, row_end| numbered(tiled(), around_overview(first, row_end));
        let img = |n: usize| vec![usize::MAX - n];
        let t = |ids: &[usize]| ids.to_vec();
        assert_eq!(
            lay(false, &["\n"]).unwrap(),
            [
                t(&[1, 97, 11]),
                img(1),
                t(&[12]),
                img(2),
                t(&[13]),
                img(3),
                t(&[902, 21]),
                img(4),
                t(&[22]),
                img(5),
                t(&[23]),
                img(6),
                t(&[900]),
                img(9),
                t(&[901, 98]),
            ]
        );
        let first = lay(true, &["\n"]).unwrap();
        assert_eq!(first[..3], [t(&[1, 97, 900]), img(9), t(&[901, 11])]);
        assert_eq!(first[first.len() - 2..], [img(6), t(&[98])]);
        // The slots a projector fills with tokens: around the grid, and
        // before and after each tile, the row end outside the tile's own.
        let all = TileMarkers {
            grid_begin: &["("],
            grid_end: &[")"],
            tile_begin: TileBegin::Tokens(&["<"]),
            tile_end: &[">"],
            ..around_overview(true, &["\n"])
        };
        let got = numbered(tiled(), all).unwrap();
        assert_eq!(got[..3], [t(&[1, 97, 900]), img(9), t(&[901, 903, 905])]);
        assert_eq!(got[4], [906, 905]);
        assert_eq!(got[8], [906, 902, 905]);
        assert_eq!(got[got.len() - 2..], [img(6), t(&[906, 904, 98])]);
        // An image that is its overview alone keeps the overview's markers
        // and has none of the grid's.
        assert_eq!(
            numbered(ImageParts::One(image(1, 9)), all).unwrap(),
            [t(&[1, 97, 900]), img(9), t(&[901, 98])]
        );
        // A marker the vocabulary does not hold is refused by its text.
        let err = lay(false, &["<row>"]).unwrap_err();
        assert!(err.contains("no token \"<row>\""), "{err}");
    }
}
