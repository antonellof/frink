//! `--mmproj` and `--image` on `frink run` (docs/plans/multimodal.md,
//! step 5): the projector loaded, the images decoded, and a prompt
//! holding them tokenized and evaluated through
//! `frink_models::mmproj::decode`.
//!
//! Upstream at `752103e9`:
//!
//! - `-mm, --mmproj FILE` sets the projector (`common/arg.cpp:2599`).
//! - `--image FILE` (one option with `--audio` and `--video`) appends
//!   every comma-separated value of each occurrence, `parse_csv_row`'s
//!   quoting included (`common/arg.cpp:1341`, `:2650`).
//! - `llama-mtmd-cli` refuses to start without `--mmproj`
//!   (`tools/mtmd/mtmd-cli.cpp:576`), and a single-turn prompt with no
//!   `<__media__>` gets one in front per image (`:644-649`); the user
//!   message is that string, rendered by the chat template, split at the
//!   markers and tokenized with special tokens parsed and BOS added
//!   (`eval_message`, `mtmd_tokenize_from_parts`), then evaluated with
//!   `mtmd_helper_eval_chunk_single` at the context's `n_batch`.
//! - Several images: every one is loaded in the order given, a marker
//!   prepended per image when the prompt holds none, and a marker count
//!   that is not the image count refused (`mtmd-cli.cpp:393`; frink's
//!   message is `mtmd_tokenize`'s, which says the same). There is no
//!   limit on the count. A projector that tiles (Idefics3, InternVL) makes several
//!   chunks of one image. Each image or tile is encoded on its own
//!   (`mtmd_batch_add_chunk` batches only for a graph that
//!   `support_batch`es, and no Qwen graph does) and decoded at the
//!   running position, which each advances by its longer side.
//!
//! What frink does not serve is refused by name: an image on a build
//! with a GPU backend other than Metal (step 6), an image without
//! `--mmproj`, a projector whose rows are not the text model's width,
//! audio and video.

use std::path::Path;

use frink_gguf::TensorSource;
use frink_models::mmproj::config::VisionTower;
use frink_models::mmproj::decode::{
    eval_chunks, image_backend_refusal, prompt_rows, text_tokens, tokenize, Chunk, EncoderDevice,
    Evaluated, PromptText, TextVocab, DEFAULT_MEDIA_MARKER,
};
use frink_models::mmproj::image::decode_image;
use frink_models::mmproj::preprocess::RgbImage;
use frink_models::tokenizer::SpecialTokens;

use super::*;

/// llama.cpp's default `-b` (`common_params::n_batch`), which
/// `llama-mtmd-cli` evaluates its chunks in. `frink run` has no `-b`.
pub(super) const N_BATCH: usize = 2048;

/// `parse_csv_row`: commas split fields, a field that starts with `"`
/// is quoted (commas inside it kept, `""` an escaped quote), and a `"`
/// inside an unquoted field is a literal.
pub(super) fn parse_csv_row(input: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if !in_quotes => {
                if field.is_empty() {
                    in_quotes = true;
                } else {
                    field.push('"');
                }
            }
            '"' => {
                if chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            }
            ',' if !in_quotes => fields.push(std::mem::take(&mut field)),
            c => field.push(c),
        }
    }
    fields.push(field);
    fields
}

/// Every `--image` value, in order, split as upstream splits them.
pub(super) fn image_paths(args: &InferArgs) -> Vec<String> {
    args.image.iter().flat_map(|v| parse_csv_row(v)).collect()
}

/// The prompt with `llama-mtmd-cli`'s single-turn rule applied: one
/// `<__media__>` in front per image when the prompt holds none.
pub(super) fn with_markers(prompt: String, n_images: usize) -> String {
    if n_images == 0 || prompt.contains(DEFAULT_MEDIA_MARKER) {
        return prompt;
    }
    DEFAULT_MEDIA_MARKER.repeat(n_images) + &prompt
}

/// The projector and the decoded images of one run.
pub(super) struct Media {
    pub tower: VisionTower,
    pub images: Vec<RgbImage>,
    /// Where the projector's encoder runs: `--mmproj-offload` and `-dev`
    /// as `mtmd_select_device` reads them ([`EncoderDevice::resolve`]).
    pub encoder: EncoderDevice,
}

/// `--mmproj-offload` / `--no-mmproj-offload` (on unless turned off)
/// and `-dev`, as given: `-ngl` is not read.
pub(super) fn encoder_device(args: &InferArgs) -> EncoderDevice {
    let offload = frink_core::argv::flag_pair(args.mmproj_offload, args.no_mmproj_offload);
    EncoderDevice::resolve(offload.unwrap_or(true), args.device)
}

/// `--mmproj` and `--image` read and checked, before the text model is
/// loaded. `None` when neither was given.
pub(super) fn load(args: &InferArgs) -> anyhow::Result<Option<Media>> {
    let paths = image_paths(args);
    let Some(mmproj) = args.mmproj.as_deref() else {
        if paths.is_empty() {
            return Ok(None);
        }
        anyhow::bail!(
            "--image needs --mmproj: the image is encoded by a multimodal projector file \
             (llama-mtmd-cli: \"Missing --mmproj argument\")"
        );
    };
    if !paths.is_empty() {
        if let Some(why) = image_backend_refusal() {
            anyhow::bail!("--image: {why}");
        }
    }
    let tower = VisionTower::open(mmproj)
        .map_err(|e| anyhow::anyhow!("--mmproj {}: {e}", Path::new(mmproj).display()))?;
    let images = paths
        .iter()
        .map(|p| read_image(Path::new(p)))
        .collect::<anyhow::Result<_>>()?;
    Ok(Some(Media {
        tower,
        images,
        encoder: encoder_device(args),
    }))
}

fn read_image(path: &Path) -> anyhow::Result<RgbImage> {
    let bytes = std::fs::read(path).map_err(|e| {
        anyhow::anyhow!(
            "--image {}: file does not exist or cannot be opened: {e}",
            path.display()
        )
    })?;
    decode_image(&bytes).map_err(|e| anyhow::anyhow!("--image {}: {e}", path.display()))
}

/// A prompt holding images, after `eval_chunks`.
pub(super) struct Prefilled {
    pub logits: Vec<f32>,
    /// The position the next token goes at (`n_past`): an image
    /// advances it by its longer side, not by its rows.
    pub n_past: usize,
    /// Cache rows written: every text token and every image row.
    pub rows: usize,
    /// The prompt's text tokens, for the repetition penalty's window.
    pub text_tokens: Vec<usize>,
}

/// A prompt's chunks, the rows it will write and its text tokens.
pub(super) struct Tokenized {
    pub chunks: Vec<Chunk>,
    pub rows: usize,
    pub text_tokens: Vec<usize>,
}

/// The prompt split at its markers and tokenized as `mtmd_tokenize`
/// does, each image then cut as the projector cuts it and encoded. A
/// prompt whose rows do not fit `ctx_size` is refused in between: one
/// image may be dozens of tiles, each a pass through the encoder.
pub(super) fn tokenize_prompt(
    media: &Media,
    prompt: &str,
    tokenizer: &CliTokenizer,
    file: &ShardedGguf,
    ctx_size: usize,
) -> anyhow::Result<Tokenized> {
    let images = media
        .tower
        .plan(&media.images)
        .map_err(|e| anyhow::anyhow!("--mmproj: {e}"))?;
    let token = |key: &str| file.metadata_u64(key).map(|v| v as usize);
    let text = PromptText {
        text: prompt,
        marker: DEFAULT_MEDIA_MARKER,
        specials: SpecialTokens::Parse,
        // `mtmd_tokenize`'s `add_special`: BOS where the vocabulary adds
        // one, EOS where it adds one (`mtmd.cpp:1939`, `:1961`).
        first: token("tokenizer.ggml.bos_token_id")
            .filter(|_| frink_models::tokenizer::should_add_bos_token(file)),
        last: token("tokenizer.ggml.eos_token_id")
            .filter(|_| file.metadata_bool("tokenizer.ggml.add_eos_token") == Some(true)),
    };
    let vocab = TextVocab {
        encode: &|t, s| tokenizer.encode(t, s),
        find: &|t| tokenizer.find_piece(t),
    };
    let chunks = tokenize(&text, images, &media.tower.image_markers(), &vocab)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let rows = prompt_rows(&chunks);
    super::prompt::check_fits(rows, ctx_size)?;
    let chunks = media
        .tower
        .encode_chunks(chunks, &media.images, media.encoder)
        .map_err(|e| anyhow::anyhow!("--mmproj: {e}"))?;
    Ok(Tokenized {
        rows,
        text_tokens: text_tokens(&chunks),
        chunks,
    })
}

/// `mtmd_helper_eval_chunks` from position 0 into `caches`.
pub(super) fn prefill(
    decoder: &Decoder,
    prompt: Tokenized,
    caches: &mut [KvCache],
) -> anyhow::Result<Prefilled> {
    let Evaluated { logits, n_past } = eval_chunks(decoder, &prompt.chunks, 0, N_BATCH, caches)
        .map_err(|e| anyhow::anyhow!("--image: {e}"))?;
    Ok(Prefilled {
        logits,
        n_past,
        rows: prompt.rows,
        text_tokens: prompt.text_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `parse_csv_row` as `common/arg.cpp` writes it: a quoted field
    /// keeps its commas and unescapes `""`; a quote inside an unquoted
    /// field is a literal; an empty field stays.
    #[test]
    fn image_values_split_as_llama_cpp_splits_them() {
        assert_eq!(parse_csv_row("a.png,b.jpg"), ["a.png", "b.jpg"]);
        assert_eq!(parse_csv_row(r#""x,y.png",z.png"#), ["x,y.png", "z.png"]);
        assert_eq!(parse_csv_row(r#""say ""hi"".png""#), [r#"say "hi".png"#]);
        assert_eq!(parse_csv_row(r#"a"b.png"#), [r#"a"b.png"#]);
        assert_eq!(parse_csv_row("a.png,"), ["a.png", ""]);
    }

    /// `llama-mtmd-cli`: a marker per image in front of a prompt without
    /// one; a prompt that places its own marker is left as it is.
    #[test]
    fn a_marker_goes_in_front_only_when_the_prompt_has_none() {
        assert_eq!(with_markers("hi".into(), 1), "<__media__>hi");
        assert_eq!(with_markers("hi".into(), 2), "<__media__><__media__>hi");
        assert_eq!(with_markers("a<__media__>b".into(), 1), "a<__media__>b");
        assert_eq!(with_markers("hi".into(), 0), "hi");
    }

    /// `--mmproj-offload` is on unless `--no-mmproj-offload` comes last,
    /// `-dev cpu` keeps the encoder on the host, and `-ngl 0` does not
    /// move it: upstream's `mmproj_use_gpu` reads neither `-ngl` nor
    /// the order of the text model's layers.
    #[test]
    fn the_encoder_goes_where_mmproj_offload_and_dev_put_it() {
        let run = |extra: &[&str]| {
            let mut v = vec!["frink", "run", "-m", "x.gguf", "--mmproj", "p.gguf"];
            v.extend(extra);
            let cli = crate::argv::parse(v.iter().map(|s| s.to_string()).collect()).unwrap();
            let crate::Commands::Run(run) = cli.command else {
                panic!("not run")
            };
            encoder_device(&run)
        };
        let gpu = EncoderDevice::resolve(true, None);
        assert_eq!(run(&[]), gpu);
        assert_eq!(
            run(&["--n-gpu-layers", "0"]),
            gpu,
            "-ngl does not place the encoder"
        );
        assert_eq!(run(&["--mmproj-offload"]), gpu);
        assert_eq!(run(&["--no-mmproj-offload"]), EncoderDevice::Cpu);
        assert_eq!(run(&["--no-mmproj-offload", "--mmproj-offload"]), gpu);
        assert_eq!(
            run(&["--mmproj-offload", "--no-mmproj-offload"]),
            EncoderDevice::Cpu
        );
        assert_eq!(run(&["--device", "cpu"]), EncoderDevice::Cpu);
        assert_eq!(run(&["--device", "none"]), EncoderDevice::Cpu);
    }
}
