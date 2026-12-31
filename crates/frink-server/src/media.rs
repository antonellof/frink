//! Images on the chat routes and `/completion` (docs/plans/multimodal.md,
//! step 5b): the projector `--mmproj` loads, how a content part's URL or
//! a `multimodal_data` entry becomes an image, and how a prompt holding
//! one becomes the chunks the decode prefills.
//!
//! Upstream at `752103e9`, and what this mirrors:
//!
//! - **Parts.** `oaicompat_content_load_media`
//!   (`tools/server/server-common.cpp:1462`) loads every `image_url`
//!   part through `handle_media` and puts a media marker in its place.
//!   `input_audio`, `input_video` and `video_url` are the other media
//!   parts; any other type but `text` is "unsupported content[].type".
//!   Responses' `input_image` and Messages' `image` blocks are turned
//!   into `image_url` parts first (`server-chat.cpp:105`, `:461`).
//! - **Text.** A message holding media is one string: its parts joined
//!   with `"\n"`, with no newline before or after a marker
//!   (`common/chat.cpp:170`, `concat_content_parts` at `:584`).
//! - **Marker.** Drawn per request (`get_media_marker(false)`,
//!   `server-common.cpp:199`), so no text a client sends can be read as
//!   an image.
//! - **`/completion`.** `{"prompt_string", "multimodal_data"}`
//!   (`tokenize_input_subprompt`, `server-common.cpp:1245`): the client
//!   writes the markers itself, so they are the process's one marker
//!   ([`server_marker`], on `/props`), and each entry is raw base64,
//!   never a URL ([`raw_prompt`]).
//! - **Counts.** As many markers as images, else a 400
//!   ([`check_markers`]).
//! - **URLs.** `handle_media` (`server-common.cpp:1387`): `http...`
//!   is fetched, `file://` is read under `--media-path` only and after
//!   `fs_validate_filename`, `data:` must be `data:image/`, `video/` or
//!   `audio/` and end in `base64`, and anything else is raw base64.
//! - **Tokens.** The render is split at the marker and tokenized with
//!   special tokens parsed, BOS added where the vocabulary adds one
//!   (`tokenize_chat_prompt`, `chat_input_special` on by default), and
//!   evaluated at the context's `n_batch`.
//!
//! Where frink differs, it refuses by name:
//!
//! - **Remote URLs are not fetched.** llama-server downloads an
//!   `http(s)` image itself (10 MB, 10 s, public addresses only unless
//!   `--media-allow-private-urls`). A server that fetches what a request
//!   names can be made to reach hosts its client cannot: the resolve
//!   check upstream added for that is a DNS answer checked before a
//!   second lookup connects, which a short-TTL record can change in
//!   between. frink has no fetch, so there is nothing to configure; the
//!   client sends the bytes as a `data:` URI. `docs/API.md` says so.
//! - **Several images** in one request, in one message or across
//!   several, each part loaded in order with the request's one marker in
//!   its place; upstream has no limit on the count and neither does this.
//! - **No audio or video** (#855).
//! - **CPU and Metal builds only** until the rest of step 6, on the
//!   private decode loop, the batch scheduler and Qwen4's engine: `--mmproj` is refused
//!   at startup beside a draft model. On Metal the encoder runs on the
//!   device unless
//!   `--no-mmproj-offload` or `-dev cpu` keeps it on the host
//!   ([`encoder_device`]).

mod encode;

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use frink_core::cache::KvCache;
use frink_models::decoder::{EmbeddingRowSpec, RowLayout};
use frink_models::mmproj::config::{MmprojError, VisionTower};
use frink_models::mmproj::cursor::{CacheRows, ChunkRun, Cursor};
use frink_models::mmproj::decode::{
    eval_chunks, eval_run, image_backend_refusal, prompt_key, prompt_rows, split_rows, text_tokens,
    tokenize, Chunk, EncoderDevice, Evaluated, PlannedPart, PromptText, TextVocab,
};
use frink_models::mmproj::image::{decode_image, ImageError};
use frink_models::mmproj::preprocess::RgbImage;
use frink_models::mmproj::target::{CachedDecoder, ImageTarget};
use frink_models::tokenizer::SpecialTokens;
use frink_models::{Decoder, HeldPrefix, ImageId, PromptKey};

pub(crate) use encode::ImageEncoder;

use crate::cancel::CancelToken;
use crate::generate::{DecodeError, PagedLease};
use crate::prompt_input::{Prompt, RenderedPrompt, RequestMedia};
use crate::{invalid_request, unsupported_feature, ApiError, ChatMessage, MessageContent};

/// `--mmproj` (and `LLAMA_ARG_MMPROJ`) lower to this.
pub(crate) const MMPROJ_ENV: &str = "FRINK_MMPROJ_PATH";

/// `--media-path` lowers to this: the directory `file://` URLs are read
/// from. Unset, a `file://` URL is refused.
pub(crate) const MEDIA_PATH_ENV: &str = "FRINK_MEDIA_PATH";

const PLAN: &str = "docs/plans/multimodal.md";

/// The projector `--mmproj` loaded, and the checkpoint it was checked
/// against at startup. Set once, before the port is bound.
struct Projector {
    encoder: Arc<ImageEncoder>,
    model_path: PathBuf,
}

static PROJECTOR: OnceLock<Projector> = OnceLock::new();

/// What else the server was started with that an image prompt cannot
/// run beside.
pub(crate) struct Conflicts {
    pub(crate) draft: bool,
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Loads `--mmproj` and checks it against the startup model, before
/// the port is bound: a projector that cannot serve is a refusal, not a
/// warning. Nothing to do when `--mmproj` was not given.
pub(crate) fn install(
    loaded: &crate::model::LoadedModel,
    conflicts: Conflicts,
) -> anyhow::Result<()> {
    if let Some(dir) = media_path() {
        check_media_path(&dir)?;
    }
    let Ok(path) = std::env::var(MMPROJ_ENV) else {
        return Ok(());
    };
    let model_path = std::env::var("FRINK_MODEL_PATH").ok();
    let tower = check(loaded, model_path.as_deref(), &path, conflicts)?;
    let model_path = canonical(Path::new(&model_path.unwrap_or_default()));
    let (encoder, why) = tower.place(encoder_device());
    tracing::info!(
        "multimodal projector {path}: image input for {}, encoder on {}{}",
        model_path.display(),
        encoder.as_str(),
        why.map_or(String::new(), |why| format!(": {why}"))
    );
    PROJECTOR
        .set(Projector {
            encoder: Arc::new(ImageEncoder::new(tower, canonical(Path::new(&path)))),
            model_path,
        })
        .map_err(|_| anyhow::anyhow!("--mmproj was installed twice"))
}

/// Every startup refusal of `--mmproj`, then the projector itself.
fn check(
    loaded: &crate::model::LoadedModel,
    model_path: Option<&str>,
    path: &str,
    conflicts: Conflicts,
) -> anyhow::Result<VisionTower> {
    if let Some(why) = image_backend_refusal() {
        anyhow::bail!("--mmproj: {why}");
    }
    let rows = match loaded {
        crate::model::LoadedModel::Gguf(g) if !g.is_synthetic && model_path.is_some() => {
            g.decoder.embedding_rows()
        }
        crate::model::LoadedModel::Qwen4exp(m) => Ok(m.engine.embedding_rows()),
        crate::model::LoadedModel::Gguf(_) => anyhow::bail!(
            "--mmproj needs a model (-m / FRINK_MODEL_PATH): the projector feeds a text \
             model's embedding rows, and the synthetic demo has none"
        ),
        crate::model::LoadedModel::Encoder(_) => anyhow::bail!(
            "--mmproj: the loaded model is an encoder, which generates nothing to answer an \
             image with"
        ),
        other => anyhow::bail!(
            "--mmproj: the {} engine has no multimodal projector (an image is decoded \
             through the generic decoder and Qwen4's engine; see {PLAN})",
            crate::dedicated_engine_name(other).unwrap_or("dedicated")
        ),
    };
    if conflicts.draft {
        anyhow::bail!(
            "--mmproj cannot run beside a draft model (--model-draft): a rejected draft is \
             rolled back to a position, and after an image the positions run behind the cache \
             rows ({PLAN}). Drop one of the two"
        );
    }
    let tower = VisionTower::open(path).map_err(|e| anyhow::anyhow!("--mmproj {path}: {e}"))?;
    let width = rows
        .map_err(|e| anyhow::anyhow!("--mmproj {path}: {e}"))?
        .width;
    if tower.n_embd_out() != width {
        anyhow::bail!(
            "--mmproj {path}: the projector writes rows of {} floats and the text model's \
             embedding rows are {width} wide: the mmproj is not this model's",
            tower.n_embd_out()
        );
    }
    Ok(tower)
}

/// The projector `--mmproj` loaded, when `path` is the model it was
/// checked against at startup.
pub(crate) fn projector_for(path: Option<&str>) -> Option<Arc<ImageEncoder>> {
    let projector = PROJECTOR.get()?;
    let path = canonical(Path::new(path?));
    (path == projector.model_path).then(|| Arc::clone(&projector.encoder))
}

/// The projector for a model `/admin/models/load` brings in: the file at
/// `mmproj`, held to every check `--mmproj` is held to at startup, else
/// the startup model's own when `path` is that model again. A model
/// loaded with neither has none.
pub(crate) fn projector_for_load(
    loaded: &crate::model::LoadedModel,
    path: &str,
    mmproj: Option<&str>,
    conflicts: Conflicts,
) -> anyhow::Result<Option<Arc<ImageEncoder>>> {
    let startup = projector_for(Some(path));
    let Some(mmproj) = mmproj else {
        return Ok(startup);
    };
    let file = canonical(Path::new(mmproj));
    if let Some(same) = startup.filter(|encoder| encoder.path == file) {
        return Ok(Some(same));
    }
    let tower = check(loaded, Some(path), mmproj, conflicts)?;
    Ok(Some(Arc::new(ImageEncoder::new(tower, file))))
}

/// Where a projector's encoder runs: `--mmproj-offload` and `-dev` as
/// this process was started with them, read as `mtmd_select_device`
/// reads them ([`EncoderDevice::resolve`]), once.
pub(crate) fn encoder_device() -> EncoderDevice {
    static ENCODER: OnceLock<EncoderDevice> = OnceLock::new();
    *ENCODER.get_or_init(|| {
        let ask = crate::cli::offload_ask();
        EncoderDevice::resolve(ask.mmproj_offload.unwrap_or(true), ask.device)
    })
}

/// `--media-path`, as the server reads it on every request.
pub(crate) fn media_path() -> Option<PathBuf> {
    std::env::var_os(MEDIA_PATH_ENV).map(PathBuf::from)
}

/// `--media-path`'s check (`common/arg.cpp:3753`): a directory, else the
/// server does not start.
pub(crate) fn check_media_path(path: &Path) -> anyhow::Result<()> {
    if !path.is_dir() {
        anyhow::bail!("--media-path: not a directory: {}", path.display());
    }
    Ok(())
}

/// llama-server's variable that fixes [`server_marker`].
const MARKER_ENV: &str = "LLAMA_MEDIA_MARKER";

/// The marker a `/completion` client writes into its `prompt_string`
/// where each image goes (`get_media_marker()`, `server-common.cpp:199`):
/// `LLAMA_MEDIA_MARKER` when it is set to something, else one drawn when
/// first asked for. The same for the life of the process, and reported
/// as `/props`' `media_marker`. The chat routes draw their own per
/// request ([`new_marker`]).
pub(crate) fn server_marker() -> &'static str {
    static MARKER: OnceLock<String> = OnceLock::new();
    MARKER.get_or_init(|| marker_or_new(std::env::var(MARKER_ENV).ok()))
}

fn marker_or_new(given: Option<String>) -> String {
    given.filter(|m| !m.is_empty()).unwrap_or_else(new_marker)
}

/// A marker no client text can spell: drawn per request, as
/// `get_media_marker(false)` draws one.
pub(crate) fn new_marker() -> String {
    use std::hash::{BuildHasher, Hasher};
    let draw = || {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or_default(),
        );
        h.finish()
    };
    format!("<__media_{:016x}{:016x}__>", draw(), draw())
}

// ---------------------------------------------------------------------
// Request side: content parts to text and images
// ---------------------------------------------------------------------

/// The content-part types upstream reads as media.
fn is_media_part(kind: &str) -> bool {
    matches!(
        kind,
        "image_url" | "input_audio" | "input_video" | "video_url"
    )
}

/// Refuses a part no prompt would show: every part of every message,
/// with or without an image beside it (#954).
///
/// `oaicompat_content_load_media` (`server-common.cpp:1513`) throws on a
/// type it does not know. `tool_reference` it lets through, and the part
/// reaches a template that takes typed parts, which writes the named
/// tool's definition there (LFM3's); frink hands a template text only, so
/// the reference would vanish.
fn refuse_unknown_parts(history: &[ChatMessage]) -> Result<(), ApiError> {
    for part in history.iter().filter_map(parts_of).flatten() {
        match part.kind.as_str() {
            "text" if part.text.is_none() => {
                return Err(invalid_request(
                    "a text part needs text",
                    "messages.content.text",
                ))
            }
            "text" => {}
            kind if is_media_part(kind) => {}
            "tool_reference" => {
                return Err(unsupported_feature(
                    "tool_reference content parts are not implemented: frink gives the chat \
                     template text, not typed parts. Put the tool's definition in `tools`",
                ))
            }
            other => {
                return Err(invalid_request(
                    &format!("unsupported content[].type: {other}"),
                    "messages.content",
                ))
            }
        }
    }
    Ok(())
}

fn parts_of(m: &ChatMessage) -> Option<&Vec<crate::ContentPart>> {
    match &m.content {
        Some(MessageContent::Parts(parts)) => Some(parts),
        _ => None,
    }
}

/// The history with every media part replaced by the request's marker,
/// and the images those parts held, decoded, in order; `None` when no
/// message holds a media part, so a text-only request is rendered
/// exactly as before.
pub(crate) fn take_images(
    history: &[ChatMessage],
    media_path: Option<&Path>,
) -> Result<Option<(Vec<ChatMessage>, RequestMedia)>, ApiError> {
    refuse_unknown_parts(history)?;
    let has_media = history
        .iter()
        .filter_map(parts_of)
        .flatten()
        .any(|p| is_media_part(&p.kind));
    if !has_media {
        return Ok(None);
    }
    // One marker for the whole request, every image in the order its part
    // comes, across messages: `oaicompat_chat_params_parse` draws one
    // marker and appends every message's files to one list
    // (`server-common.cpp:1616-1640`). Upstream sets no limit on the count.
    let marker = new_marker();
    let mut images = Vec::new();
    let mut out = history.to_vec();
    for message in &mut out {
        let Some(parts) = parts_of(message) else {
            continue;
        };
        if !parts.iter().any(|p| is_media_part(&p.kind)) {
            continue;
        }
        let mut pieces: Vec<crate::ContentPart> = Vec::with_capacity(parts.len());
        for part in parts {
            match part.kind.as_str() {
                "text" => pieces.push(part.clone()),
                "image_url" => {
                    let url = part
                        .image_url
                        .as_ref()
                        .and_then(|v| v.get("url"))
                        .and_then(serde_json::Value::as_str)
                        .ok_or_else(|| {
                            invalid_request(
                                "an image_url part needs image_url.url",
                                "messages.content.image_url",
                            )
                        })?;
                    let bytes = load_url(url, media_path)?;
                    images.push(
                        LoadedImage::decode(&bytes).map_err(|e| {
                            image_error(e, "image_url", "messages.content.image_url")
                        })?,
                    );
                    pieces.push(crate::ContentPart::media_marker(marker.clone()));
                }
                "input_audio" => {
                    return Err(unsupported_feature(
                        "input_audio content parts are not implemented (audio input is issue \
                         #855)",
                    ))
                }
                kind @ ("input_video" | "video_url") => {
                    return Err(unsupported_feature(&format!(
                        "{kind} content parts are not implemented: frink decodes images only \
                         ({PLAN})"
                    )))
                }
                other => unreachable!("refuse_unknown_parts let {other} through"),
            }
        }
        message.content = Some(MessageContent::Parts(pieces));
    }
    Ok(Some((out, RequestMedia::new(marker, images))))
}

/// An image frink will not decode is the client's bytes, refused by
/// what they are: a format named (GIF, WebP, audio, ...) is a 501, a
/// file that is not an image at all a 400. `what` held it, at `param`.
fn image_error(e: ImageError, what: &str, param: &str) -> ApiError {
    match e {
        ImageError::Refused(_) => unsupported_feature(&format!("{what}: {e}")),
        ImageError::Invalid(_) => invalid_request(&format!("{what}: {e}"), param),
    }
}

/// `tokenize_chat_prompt`'s check, in its words: a marker for every
/// image. A chat template that drops or repeats a message's content
/// fails it as a `/completion` client that miscounts does.
pub(crate) fn check_markers(
    text: &str,
    marker: &str,
    images: usize,
    param: &str,
) -> Result<(), ApiError> {
    let markers = text.matches(marker).count();
    if markers != images {
        return Err(invalid_request(
            &format!(
                "number of media markers in the prompt ({markers}) does not match number of \
                 media files ({images})"
            ),
            param,
        ));
    }
    Ok(())
}

/// A chat render with the images its markers stand for.
pub(crate) fn attach(
    rendered: RenderedPrompt,
    media: RequestMedia,
) -> Result<RenderedPrompt, ApiError> {
    check_markers(
        rendered.text(),
        &media.marker,
        media.images().len(),
        "messages",
    )?;
    Ok(rendered.with_media(Some(media)))
}

/// `/completion`'s `{"prompt_string": text, "multimodal_data": data}`:
/// `text` holding [`server_marker`] where each entry of `data` goes. An
/// entry is the image's bytes in raw base64; upstream reads no URL here,
/// and neither does this. A lone string is one entry, as upstream's
/// loop over the JSON value reads it.
///
/// Refused before the data is read when `model` has no projector, as
/// upstream refuses the key itself.
pub(crate) fn raw_prompt(
    model: &crate::Model,
    text: &str,
    data: &serde_json::Value,
) -> Result<RenderedPrompt, ApiError> {
    const PARAM: &str = "prompt.multimodal_data";
    projector(model).map_err(crate::decode_error_response)?;
    let entries = match data {
        serde_json::Value::Array(entries) => entries.as_slice(),
        serde_json::Value::Null => &[],
        one => std::slice::from_ref(one),
    };
    let images = entries
        .iter()
        .map(|entry| {
            let entry = entry.as_str().ok_or_else(|| {
                invalid_request(
                    "`prompt.multimodal_data` must be a list of base64 strings",
                    PARAM,
                )
            })?;
            LoadedImage::decode(&base64_decode(entry)).map_err(|e| image_error(e, PARAM, PARAM))
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_markers(text, server_marker(), images.len(), PARAM)?;
    let media = RequestMedia::new(server_marker().to_string(), images);
    Ok(RenderedPrompt::new(text.to_string(), 0).with_media(Some(media)))
}

/// `handle_media`, without the remote fetch.
pub(crate) fn load_url(url: &str, media_path: Option<&Path>) -> Result<Vec<u8>, ApiError> {
    let bad = |message: String| invalid_request(&message, "messages.content.image_url.url");
    // `string_starts_with(url, "http")`, as upstream tests it.
    if url.starts_with("http") {
        return Err(unsupported_feature(
            "remote image URLs are not fetched: a server that downloads what a request names \
             can be sent to hosts its client cannot reach (see docs/API.md, image input). Send \
             the image as a data: URI (data:image/png;base64,...), or as file:// under \
             --media-path",
        ));
    }
    if let Some(file) = url.strip_prefix("file://") {
        let Some(dir) = media_path else {
            return Err(bad(
                "file:// URLs are not allowed unless --media-path is specified".into(),
            ));
        };
        if !validate_filename(file) {
            return Err(bad(format!("file path is not allowed: {file}")));
        }
        // `media_path + file_path`: the directory ends in a separator
        // upstream, and a leading `/` in the name stays inside it.
        let mut joined = dir.as_os_str().to_owned();
        if !joined
            .to_string_lossy()
            .ends_with(std::path::MAIN_SEPARATOR)
        {
            joined.push(std::path::MAIN_SEPARATOR_STR);
        }
        joined.push(file);
        return std::fs::read(&joined)
            .map_err(|_| bad(format!("file does not exist or cannot be opened: {file}")));
    }
    if url.starts_with("data:") {
        let parts: Vec<&str> = url.split(',').collect();
        let [head, data] = parts[..] else {
            return Err(bad("Invalid uri-encoded base64 value".into()));
        };
        if !["data:image/", "data:video/", "data:audio/"]
            .iter()
            .any(|p| head.starts_with(p))
        {
            return Err(bad(format!("Invalid uri format: {head}")));
        }
        if !head.ends_with("base64") {
            return Err(bad("uri must be base64 encoded".into()));
        }
        return Ok(base64_decode(data));
    }
    let bytes = base64_decode(url);
    if bytes.is_empty() {
        return Err(bad("Invalid base64 value".into()));
    }
    Ok(bytes)
}

/// llama-server's `base64_decode` (`server-common.cpp:377`): standard
/// alphabet, read up to the first `=` or character outside it, and a
/// final group of `k` characters gives `k - 1` bytes. Lenient as
/// upstream is, so the same body decodes to the same bytes.
fn base64_decode(text: &str) -> Vec<u8> {
    fn value(c: u8) -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut group = [0u8; 4];
    let mut n = 0;
    for v in text.bytes().map_while(value) {
        group[n] = v;
        n += 1;
        if n == 4 {
            out.extend_from_slice(&[
                (group[0] << 2) | (group[1] >> 4),
                (group[1] << 4) | (group[2] >> 2),
                (group[2] << 6) | group[3],
            ]);
            n = 0;
        }
    }
    if n > 1 {
        group[n..].fill(0);
        let bytes = [
            (group[0] << 2) | (group[1] >> 4),
            (group[1] << 4) | (group[2] >> 2),
        ];
        out.extend_from_slice(&bytes[..n - 1]);
    }
    out
}

/// `fs_validate_filename(name, allow_subdirs = true)`
/// (`common/common.cpp:824`): what a `file://` name may hold.
fn validate_filename(name: &str) -> bool {
    if name.is_empty() || name.len() > 255 {
        return false;
    }
    // A `&str` is valid UTF-8 already, which is the codepoint walk's
    // first check; the overlong forms it also refuses cannot be one.
    let forbidden = |c: char| {
        let u = c as u32;
        u <= 0x1F
            || u == 0x7F
            || (0x80..=0x9F).contains(&u)
            || matches!(
                c,
                '\u{FF0E}'
                    | '\u{2215}'
                    | '\u{2216}'
                    | '\u{FFFD}'
                    | '\u{FEFF}'
                    | ':'
                    | '*'
                    | '?'
                    | '"'
                    | '<'
                    | '>'
                    | '|'
            )
    };
    if name.chars().any(forbidden) {
        return false;
    }
    !(name.starts_with(' ') || name.ends_with(' ') || name.ends_with('.'))
        && !name.contains("..")
        && name != "."
}

// ---------------------------------------------------------------------
// Decode side: the rendered prompt to chunks, and the prefill
// ---------------------------------------------------------------------

/// What the text model says about an image prompt.
pub(crate) struct TextSide<'a> {
    pub(crate) tokenizer: &'a crate::ServerTokenizer,
    pub(crate) bos_id: Option<usize>,
    layout: RowLayout,
}

impl<'a> TextSide<'a> {
    /// `rows` is what the model says of an image's, refused where it
    /// decodes none.
    pub(crate) fn of(
        rows: Result<EmbeddingRowSpec, String>,
        tokenizer: &'a crate::ServerTokenizer,
        bos_id: Option<usize>,
    ) -> Result<Self, DecodeError> {
        let spec = rows.map_err(DecodeError::Unsupported)?;
        Ok(TextSide {
            tokenizer,
            bos_id,
            layout: spec.layout,
        })
    }
}

/// A request's image, decoded, and the file it came from.
pub(crate) struct LoadedImage {
    pixels: RgbImage,
    file: ImageId,
}

impl LoadedImage {
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ImageError> {
        use sha2::Digest;
        Ok(LoadedImage {
            pixels: decode_image(bytes)?,
            // SHA-256 as upstream, "to prevent cache poisoning": a client
            // that could make two files collide would be answered about
            // the other one.
            file: ImageId(sha2::Sha256::digest(bytes).into()),
        })
    }

    pub(crate) fn into_parts(self) -> (RgbImage, ImageId) {
        (self.pixels, self.file)
    }
}

/// An image prompt ready to decode.
#[derive(Debug)]
pub(crate) struct MediaPrompt {
    /// Its text's ids, BOS included.
    pub(crate) ids: Vec<usize>,
    /// What its KV is stored under, and how many rows it has in all.
    pub(crate) key: PromptKey,
    /// Where `chunks` starts: past what was stored when it was looked up.
    pub(crate) start: Cursor,
    held: Option<HeldPrefix>,
    /// From `start` on.
    pub(crate) chunks: Arc<[Chunk]>,
    /// Up to `start`, and not encoded.
    before: Vec<Chunk<PlannedPart>>,
}

/// What a lookup before the encode found a prompt to start with.
#[derive(Default)]
pub(crate) struct Stored {
    rows: CacheRows,
    held: Option<HeldPrefix>,
}

impl From<Option<HeldPrefix>> for Stored {
    /// An entry of the prefix cache, held until it is copied.
    fn from(held: Option<HeldPrefix>) -> Self {
        Stored {
            rows: held.as_ref().map_or(CacheRows(0), HeldPrefix::resume),
            held,
        }
    }
}

impl From<CacheRows> for Stored {
    /// Pages of the paged store, which may be gone by the time the prompt
    /// is admitted: a request waiting for the encoder keeps none.
    fn from(rows: CacheRows) -> Self {
        Stored { rows, held: None }
    }
}

/// What [`prompt_chunks`] made of a prompt admitted as `T`.
pub(crate) enum ImagePrompt<T> {
    /// It holds no image.
    None,
    Ready(MediaPrompt, T),
    /// Cancelled before its images were encoded, its admission given back; `rows` is what the
    /// prompt would have held.
    Cancelled {
        rows: usize,
    },
}

/// The chunks of a prompt that holds an image. Refused by name: a model
/// with no projector and an engine that takes none. `admit` is [`chunks`]'s.
pub(crate) fn prompt_chunks<T>(
    model: &crate::Model,
    prompt: Prompt<'_>,
    cancel: Option<&CancelToken>,
    admit: impl FnOnce(&PromptKey) -> Result<(T, Stored), DecodeError>,
) -> Result<ImagePrompt<T>, DecodeError> {
    let Prompt::Chat(rendered) = prompt else {
        return Ok(ImagePrompt::None);
    };
    let Some(media) = rendered.media() else {
        return Ok(ImagePrompt::None);
    };
    let (text, encoder) = projector(model)?;
    chunks(encoder, &text, rendered, media, cancel, admit)
}

/// `model`'s text side and the projector that reads images for it, or the
/// refusal naming why it has none.
fn projector(model: &crate::Model) -> Result<(TextSide<'_>, &ImageEncoder), DecodeError> {
    let (rows, tokenizer, bos_id) = match model {
        crate::Model::Gguf(m) => (m.decoder.embedding_rows(), &*m.tokenizer, m.bos_id),
        crate::Model::Qwen4exp(m) => {
            let rows = Ok(m.loaded.engine.embedding_rows());
            (rows, &m.loaded.tokenizer, m.loaded.bos_id)
        }
        _ => {
            return Err(DecodeError::Unsupported(
                "image input: the loaded model runs on a dedicated engine, which has no \
                 multimodal projector"
                    .into(),
            ))
        }
    };
    let Some(encoder) = model.mmproj() else {
        return Err(DecodeError::Unsupported(match image_backend_refusal() {
            Some(why) => format!("image input is not supported: {why}"),
            None => "image input is not supported: no multimodal projector is loaded for \
                     this model. Start frink-server with --mmproj FILE beside -m, or name \
                     the projector as `mmproj` in the /admin/models/load that loads the model"
                .into(),
        }));
    };
    Ok((TextSide::of(rows, tokenizer, bos_id)?, encoder))
}

/// A prompt as a decode of it will count it.
pub(crate) struct PromptSize {
    /// Its text's ids, BOS included.
    pub(crate) text_ids: Vec<usize>,
    /// Its cache rows, every image's included: `usage.prompt_tokens`.
    pub(crate) rows: usize,
}

/// [`PromptSize`] of `prompt`. An image is sized, never resized or
/// encoded, as upstream counts a placeholder bitmap
/// (`handle_count_tokens`, `server-context.cpp:7554`).
pub(crate) fn prompt_size(
    model: &crate::Model,
    prompt: Prompt<'_>,
) -> Result<PromptSize, DecodeError> {
    if let Prompt::Chat(rendered) = prompt {
        if let Some(media) = rendered.media() {
            let (text, encoder) = projector(model)?;
            let chunks = planned(&encoder.tower, &text, rendered, media)?;
            return Ok(PromptSize {
                text_ids: text_tokens(&chunks),
                rows: prompt_rows(&chunks),
            });
        }
    }
    let text_ids = prompt.tokens(model, model.bos_id());
    Ok(PromptSize {
        rows: text_ids.len(),
        text_ids,
    })
}

/// `tokenize_chat_prompt` with a projector: the render split at its
/// marker, text tokenized with special tokens parsed and BOS in front
/// where the vocabulary adds one, each image cut as `tower` cuts it and
/// its parts encoded. `admit` is given the prompt before any image is
/// resized or encoded, and may refuse it: a small image may be dozens of
/// tiles, and upstream sets no limit on how many images one request
/// holds. It returns what the request holds through the encode, which
/// waits its turn ([`encode`]), and the stored prefix it starts from: an
/// image inside that prefix is not encoded at all.
///
/// No EOS at the end: the server's text prompts get none either
/// (`prompt_input::Prompt::tokens`), and neither the Qwen-VL nor the
/// Gemma 3 vocabularies add one.
pub(crate) fn chunks<T>(
    encoder: &ImageEncoder,
    text: &TextSide<'_>,
    rendered: &RenderedPrompt,
    media: &RequestMedia,
    cancel: Option<&CancelToken>,
    admit: impl FnOnce(&PromptKey) -> Result<(T, Stored), DecodeError>,
) -> Result<ImagePrompt<T>, DecodeError> {
    let tower = &encoder.tower;
    let chunks = planned(tower, text, rendered, media)?;
    let key = prompt_key(&chunks, media.files());
    let ids = text_tokens(&chunks);
    let (seat, Stored { rows, held }) = admit(&key)?;
    let start = key.cursor_at(rows, text.layout);
    let (before, chunks) = split_rows(chunks, start.rows);
    Ok(
        match encode::encoded(encoder, chunks, media, seat, cancel)? {
            Some((chunks, seat)) => ImagePrompt::Ready(
                MediaPrompt {
                    ids,
                    key,
                    start,
                    held,
                    chunks: chunks.into(),
                    before,
                },
                seat,
            ),
            None => ImagePrompt::Cancelled { rows: key.rows().0 },
        },
    )
}

impl MediaPrompt {
    /// This prompt with nothing left to look up: what it started past is
    /// encoded too, for a prefix that was evicted while it waited. What is
    /// stored when it is admitted no longer matters, so there is no third
    /// time. `None` when the request was cancelled first.
    pub(crate) fn encoded_whole<T>(
        &self,
        encoder: &ImageEncoder,
        media: &RequestMedia,
        seat: T,
        cancel: Option<&CancelToken>,
    ) -> Result<Option<(MediaPrompt, T)>, DecodeError> {
        let before = self.before.clone();
        let Some((mut chunks, seat)) = encode::encoded(encoder, before, media, seat, cancel)?
        else {
            return Ok(None);
        };
        chunks.extend(self.chunks.iter().cloned());
        let whole = MediaPrompt {
            ids: self.ids.clone(),
            key: self.key.clone(),
            start: Cursor::default(),
            held: None,
            chunks: chunks.into(),
            before: Vec::new(),
        };
        Ok(Some((whole, seat)))
    }
}

fn projector_error(e: MmprojError) -> DecodeError {
    DecodeError::Unsupported(format!("the projector: {e}"))
}

/// [`chunks`] before anything is encoded: the one tokenization of an
/// image prompt, which the decode and [`prompt_size`] share.
fn planned(
    tower: &VisionTower,
    side: &TextSide<'_>,
    rendered: &RenderedPrompt,
    media: &RequestMedia,
) -> Result<Vec<Chunk<PlannedPart>>, DecodeError> {
    let images = tower.plan(media.images()).map_err(projector_error)?;
    let text = PromptText {
        text: rendered.text(),
        marker: &media.marker,
        specials: SpecialTokens::Parse,
        first: side.bos_id,
        last: None,
    };
    let vocab = TextVocab {
        encode: &|t, s| side.tokenizer.encode(t, s),
        find: &|t| side.tokenizer.find_piece(t),
    };
    tokenize(&text, images, &tower.image_markers(), &vocab).map_err(DecodeError::Unsupported)
}

/// `mtmd_helper_eval_chunks` from where `prompt` starts, into a copy of
/// the prefix it holds or `fresh` caches, at the server's `n_batch` (`-b`).
/// Returns the caches, the last token's logits and the position the next
/// token goes at.
pub(crate) fn prefill(
    decoder: &Decoder,
    prompt: &MediaPrompt,
    fresh: impl FnOnce() -> Result<Vec<KvCache>, DecodeError>,
) -> Result<(Vec<KvCache>, Vec<f32>, usize), DecodeError> {
    let mut caches = match &prompt.held {
        Some(held) => held.restore(),
        None => fresh()?,
    };
    let start = prompt.start.next.0;
    if let Some(logits) = prompt.held.as_ref().and_then(HeldPrefix::pending_logits) {
        return Ok((caches, logits.clone(), start));
    }
    let Evaluated { logits, n_past } = eval_chunks(
        decoder,
        &prompt.chunks,
        start,
        crate::prefill_batch::logical_batch(),
        &mut caches,
    )?;
    Ok((caches, logits, n_past))
}

/// [`prefill`] into an engine that keeps its own state: all of the
/// prompt, since nothing is stored for one.
pub(crate) fn prefill_target(
    target: &mut dyn ImageTarget,
    prompt: &MediaPrompt,
) -> Result<(Vec<f32>, usize), DecodeError> {
    let run = ChunkRun::from_start(prompt.start);
    let n_batch = crate::prefill_batch::logical_batch();
    let done = eval_run(target, &prompt.chunks, run, n_batch)?;
    Ok((done.logits, done.n_past))
}

/// [`prefill`] into the pages of `lease`, past the rows it adopted: the
/// rest of the prompt on one contiguous copy, as a text prompt's is.
pub(crate) fn prefill_paged(
    decoder: &Decoder,
    prompt: &MediaPrompt,
    lease: &mut PagedLease,
) -> Result<(Vec<f32>, usize), DecodeError> {
    let at = lease.at();
    if at.rows < prompt.start.rows {
        return Err(DecodeError::PrefixEvicted);
    }
    let chunks = &prompt.chunks;
    let run = ChunkRun::past(chunks, prompt.start, at);
    let rows = prompt.key.rows().0 - at.rows.0;
    let n_batch = crate::prefill_batch::logical_batch();
    let store = Arc::clone(lease.store());
    let done = decoder.on_contiguous_copy(rows, lease.caches_mut(), &store, |copy| {
        let mut target = CachedDecoder {
            decoder,
            caches: copy,
            host_kv: true,
        };
        eval_run(&mut target, chunks, run, n_batch).map_err(DecodeError::from)
    })?;
    Ok((done.logits, done.n_past))
}

#[cfg(test)]
pub(crate) mod tests;
