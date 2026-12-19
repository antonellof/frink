//! A prompt that holds an image, decoded through the text model: the
//! library half of `mtmd_tokenize` and `mtmd_helper_eval_chunks`
//! (`tools/mtmd/mtmd.cpp`, `mtmd-helper.cpp` and `mtmd-helper-common.h`
//! at `752103e9`), docs/plans/multimodal.md step 4. The CLI's
//! `--image` and the server's media parts reach it (step 5); the host and
//! Metal bodies decode it (steps 4b and 6a). Any number of images, as
//! upstream (step 8), through the Qwen-VL text towers, Gemma 3's,
//! Pixtral's (`mistral3`, `llama`) and LLaVA's (`llama`; step 7).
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
pub use super::placement::EncoderDevice;
use super::preprocess::{preprocess, NormalizedImage, RgbImage};
use crate::decoder::{EmbdPositions, RowAttention, RowLayout};
use crate::tokenizer::SpecialTokens;
use crate::Decoder;
use frink_core::cache::KvCache;

/// `mtmd_default_marker()`.
pub const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// One image's rows, as `mtmd_encode_chunk` leaves them: `nx * ny`
/// rows of `width`, in raster order of the output grid.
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

impl ImageRows {
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }

    /// The positions the image advances the text by
    /// (`mtmd_image_tokens_get_n_pos`): its longer side under M-RoPE,
    /// its rows otherwise.
    pub fn n_pos(&self, layout: RowLayout) -> usize {
        match layout {
            RowLayout::Mrope => self.nx.max(self.ny),
            RowLayout::Text => self.n_tokens(),
        }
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
        }
    }

    /// The text around an image (`img_beg`, `img_end`,
    /// `mtmd.cpp:1120-1136`, `:1192-1199`): `<|vision_start|>` and
    /// `<|vision_end|>` for all three Qwen-VL mergers,
    /// `<start_of_image>` and `<end_of_image>` for Gemma 3, nothing and
    /// `[IMG_END]` for Pixtral (`mtmd.cpp:1210-1219`; an empty marker
    /// adds no text), nothing at all for LLaVA (`:1053-1067` sets
    /// neither).
    pub fn image_markers(&self) -> (&'static str, &'static str) {
        match self {
            Self::Qwen2Vl(_) | Self::Qwen3Vl(_) => ("<|vision_start|>", "<|vision_end|>"),
            Self::Gemma3(_) => ("<start_of_image>", "<end_of_image>"),
            Self::Pixtral(_) => ("", "[IMG_END]"),
            Self::Llava(_) => ("", ""),
        }
    }

    /// `mtmd_decode_use_non_causal` (`mtmd.cpp:4955-4975`): whether
    /// `mtmd_helper_eval_chunks` turns causal attention off around this
    /// projector's image batches. Gemma 3's; no Qwen-VL merger's, nor
    /// Pixtral's, nor LLaVA's.
    pub fn decode_attention(&self) -> RowAttention {
        match self {
            Self::Qwen2Vl(_) | Self::Qwen3Vl(_) | Self::Pixtral(_) | Self::Llava(_) => {
                RowAttention::Causal
            }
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
        }
    }

    /// One decoded RGB image to its rows: the projector's preprocessing
    /// ([`super::preprocess::Resize`], mean and std), then the tower on
    /// the host CPU.
    pub fn encode_image(&self, img: &RgbImage) -> Result<ImageRows, MmprojError> {
        self.encode_image_on(img, EncoderDevice::Cpu)
    }

    /// [`Self::encode_image`] with the tower on `device`
    /// ([`EncoderDevice::resolve`] is llama.cpp's choice of it).
    pub fn encode_image_on(
        &self,
        img: &RgbImage,
        device: EncoderDevice,
    ) -> Result<ImageRows, MmprojError> {
        let hp = self.hparams();
        let img = preprocess(img, hp.resize, hp.image_mean, hp.image_std);
        // The output grid: Qwen-VL's merged 2x2 blocks, Gemma 3's pool,
        // LLaVA's patches.
        // Pixtral's rows are not a grid (an `[IMG_BREAK]` after each row
        // of merged tokens): `n_output_tokens_x` is every row and `_y` 1
        // (`mtmd-model.cpp:5026-5068`, the default arms).
        let (nx, ny) = match self {
            Self::Qwen2Vl(v) => v.grid(&img).map(|g| (g.nx / 2, g.ny / 2))?,
            Self::Qwen3Vl(v) => v.grid(&img).map(|g| (g.nx / 2, g.ny / 2))?,
            Self::Gemma3(v) => (v.pooled_side(), v.pooled_side()),
            Self::Pixtral(v) => (v.n_tokens(&img)?, 1),
            Self::Llava(v) => (v.side(), v.side()),
        };
        let data = match device {
            EncoderDevice::Cpu => self.encode_with(&mut Host, &img)?,
            #[cfg(feature = "metal")]
            EncoderDevice::Metal => self.encode_with(&mut super::metal::MetalOps::new()?, &img)?,
            #[cfg(not(feature = "metal"))]
            EncoderDevice::Metal => {
                return Err(MmprojError::Refused(
                    "the vision encoder on Metal in a build without --features metal".into(),
                ))
            }
        };
        Ok(ImageRows {
            data,
            width: self.n_embd_out(),
            nx,
            ny,
            attention: self.decode_attention(),
        })
    }
}

impl VisionTower {
    fn encode_with<B: VisionOps>(
        &self,
        b: &mut B,
        img: &NormalizedImage,
    ) -> Result<Vec<f32>, MmprojError> {
        match self {
            Self::Qwen2Vl(v) => v.encode_with(b, img, &mut Tap::none()),
            Self::Qwen3Vl(v) => v.encode_with(b, img, &mut Tap::none()),
            Self::Gemma3(v) => v.encode_with(b, img, &mut Tap::none()),
            Self::Pixtral(v) => v.encode_with(b, img, &mut Tap::none()),
            Self::Llava(v) => v.encode_with(b, img, &mut Tap::none()),
        }
    }
}

/// One chunk of a prompt (`mtmd_input_chunk`).
#[derive(Debug, Clone, PartialEq)]
pub enum Chunk {
    Text(Vec<usize>),
    Image(ImageRows),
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

/// `mtmd_tokenize`: the prompt split at `prompt.marker` into text and
/// image chunks, one image per marker, in order. `encode` is the
/// text model's tokenizer with `add_special = false`.
pub fn tokenize(
    prompt: &PromptText<'_>,
    images: Vec<ImageRows>,
    markers: (&str, &str),
    encode: &dyn Fn(&str, SpecialTokens) -> Vec<usize>,
) -> Result<Vec<Chunk>, String> {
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
    let mut chunks: Vec<Chunk> = Vec::new();
    let add_text = |chunks: &mut Vec<Chunk>, ids: Vec<usize>| {
        if ids.is_empty() {
            return;
        }
        match chunks.last_mut() {
            Some(Chunk::Text(t)) => t.extend(ids),
            _ => chunks.push(Chunk::Text(ids)),
        }
    };
    let mut images = images.into_iter();
    for (i, piece) in prompt.text.split(prompt.marker).enumerate() {
        if i > 0 {
            let image = images.next().expect("counted above");
            add_text(&mut chunks, encode(markers.0, SpecialTokens::Parse));
            chunks.push(Chunk::Image(image));
            add_text(&mut chunks, encode(markers.1, SpecialTokens::Parse));
        }
        if !piece.is_empty() {
            add_text(&mut chunks, encode(piece, prompt.specials));
        }
    }
    if let Some(first) = prompt.first {
        match chunks.first_mut() {
            Some(Chunk::Text(t)) => t.insert(0, first),
            _ => chunks.insert(0, Chunk::Text(vec![first])),
        }
    }
    if let Some(last) = prompt.last {
        add_text(&mut chunks, vec![last]);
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
/// position `n_past`, on whichever of the host and Metal bodies serve
/// each layer. One running position across every chunk: each image
/// starts at it and advances it by its longer side
/// (`mtmd-helper.cpp:146-149`, `:201-202`). After each image the caches
/// are told where the text resumes ([`KvCache::resume_at`]), which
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
    mut n_past: usize,
    n_batch: usize,
    kv_caches: &mut [KvCache],
) -> Result<Evaluated, String> {
    if let Some(why) = image_backend_refusal() {
        return Err(why.into());
    }
    if n_batch == 0 {
        return Err("n_batch must be positive".into());
    }
    let mut logits = None;
    for chunk in chunks {
        match chunk {
            Chunk::Text(ids) => {
                for batch in ids.chunks(n_batch) {
                    logits = Some(decoder.forward_batch_last(batch, n_past, kv_caches));
                    n_past += batch.len();
                }
            }
            Chunk::Image(image) => {
                let spec = decoder.embedding_rows()?;
                let width = spec.width;
                if image.width != width || image.data.len() != image.n_tokens() * width {
                    return Err(format!(
                        "image rows of {} floats each ({} in all) for a text model whose \
                         embedding rows are {width} wide: the mmproj is not this model's",
                        image.width,
                        image.data.len()
                    ));
                }
                let batches = image.data.chunks(n_batch * width);
                match spec.layout {
                    RowLayout::Mrope => {
                        let pos = image.positions(n_past);
                        for (rows, pos) in batches.zip(pos.chunks(n_batch)) {
                            let pos = EmbdPositions::Streams(pos);
                            decoder.forward_embd_batch(rows, pos, image.attention, kv_caches)?;
                        }
                    }
                    RowLayout::Text => {
                        for (i, rows) in batches.enumerate() {
                            let pos = EmbdPositions::Run(n_past + i * n_batch);
                            decoder.forward_embd_batch(rows, pos, image.attention, kv_caches)?;
                        }
                    }
                }
                n_past += image.n_pos(spec.layout);
                for cache in kv_caches.iter_mut() {
                    cache.resume_at(n_past);
                }
                logits = None;
            }
        }
    }
    let logits = logits.ok_or("the prompt ends with an image: no token to take logits from")?;
    Ok(Evaluated { logits, n_past })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let text = |text| PromptText {
            text,
            marker: DEFAULT_MEDIA_MARKER,
            specials: SpecialTokens::Parse,
            first: Some(1),
            last: None,
        };
        let got = tokenize(
            &text("ab<__media__>c"),
            vec![image(2, 1)],
            ("<b>", "<e>"),
            &encode,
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
            vec![image(1, 1)],
            ("<b>", "<e>"),
            &encode,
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
            vec![image(1, 1)],
            ("<b>", "<e>"),
            &encode,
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
        let prompt = PromptText {
            text: "<__media__>x<M>",
            marker: "<M>",
            specials: SpecialTokens::Parse,
            first: None,
            last: None,
        };
        let got = tokenize(&prompt, vec![image(1, 1)], ("", ""), &encode).unwrap();
        let text = "<__media__>x".bytes().map(usize::from).collect();
        assert_eq!(got, [Chunk::Text(text), Chunk::Image(image(1, 1))]);
        let empty = PromptText {
            marker: "",
            ..prompt
        };
        assert!(tokenize(&empty, vec![], ("", ""), &encode).is_err());
    }
}
