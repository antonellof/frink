//! `crate::media`: the URL rules held to `handle_media`, the part
//! joining held to `concat_content_parts`, the startup refusals, and (on
//! CPU builds) an image sent as a `data:` URI through the HTTP layer of
//! every route that takes one, against libmtmd + libllama's tokens.

use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use serde_json::json;

use super::*;

mod unknown_parts;

mod loading;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../frink-models/tests/fixtures")
}

fn fixture(name: &str) -> String {
    fixtures().join(name).to_str().unwrap().to_string()
}

fn status_and_message(err: ApiError) -> (StatusCode, String) {
    let (status, body) = err;
    let message = body.0["error"]["message"].as_str().unwrap_or_default();
    (status, message.to_string())
}

/// `base64_decode` as llama-server writes it: padding optional, a
/// final group of `k` characters gives `k - 1` bytes, and the first `=`
/// or character outside the alphabet ends the input.
///
/// Sabotage: make a final group of 2 give 2 bytes; `aG` stops being `h`.
#[test]
fn base64_decodes_as_llama_server_decodes_it() {
    assert_eq!(base64_decode("aGk="), b"hi");
    assert_eq!(base64_decode("aGk"), b"hi");
    assert_eq!(base64_decode("aG"), b"h");
    assert_eq!(base64_decode("a"), b"");
    assert_eq!(base64_decode("aGk*Zm9v"), b"hi");
    assert_eq!(base64_decode("aG k="), b"h");
    assert_eq!(base64_decode("Zm9vYmFy"), b"foobar");
    assert_eq!(base64_decode("+/+/"), [0xfb, 0xff, 0xbf]);
}

/// `fs_validate_filename(name, true)`: subdirectories are allowed,
/// `..`, the characters Windows forbids, control characters, and a
/// leading or trailing space or trailing dot are not.
#[test]
fn a_file_url_name_is_validated_as_llama_server_validates_it() {
    for ok in ["a.png", "dir/a.png", "/a.png", "a b.png", "ü.png"] {
        assert!(validate_filename(ok), "{ok}");
    }
    for bad in [
        "",
        "../a.png",
        "a..png",
        "a:b.png",
        "a?.png",
        "a<.png",
        " a.png",
        "a.png ",
        "a.",
        ".",
        "a\u{7}.png",
        "a\u{FEFF}.png",
        &"x".repeat(256),
    ] {
        assert!(!validate_filename(bad), "{bad:?}");
    }
}

/// `handle_media`'s branches, in its order, with frink's one refusal:
/// a remote URL is a 501 that says why and what to send instead.
///
/// Sabotage: test `https` instead of `http`; `http://` falls through to
/// raw base64 and is a 400.
#[test]
fn urls_resolve_as_handle_media_resolves_them() {
    let err = |url: &str, dir: Option<&Path>| status_and_message(load_url(url, dir).unwrap_err());

    let (status, msg) = err("http://example.com/a.png", None);
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        msg.contains("not fetched") && msg.contains("data:"),
        "{msg}"
    );
    assert_eq!(err("https://x/a.png", None).0, StatusCode::NOT_IMPLEMENTED);

    let (status, msg) = err("file://a.png", None);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(msg.contains("--media-path"), "{msg}");

    let dir = std::env::temp_dir().join(format!("frink-media-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("sub/a.bin"), b"bytes").unwrap();
    assert_eq!(load_url("file://sub/a.bin", Some(&dir)).unwrap(), b"bytes");
    assert_eq!(load_url("file:///sub/a.bin", Some(&dir)).unwrap(), b"bytes");
    let (status, msg) = err("file://../a.bin", Some(&dir));
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(msg.contains("not allowed"), "{msg}");
    let (_, msg) = err("file://missing.png", Some(&dir));
    assert!(msg.contains("does not exist"), "{msg}");
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(load_url("data:image/png;base64,aGk=", None).unwrap(), b"hi");
    // The declared type is not checked against the bytes, as upstream:
    // the decoder reads what they are.
    assert_eq!(load_url("data:audio/wav;base64,aGk=", None).unwrap(), b"hi");
    for (url, needle) in [
        ("data:image/png;base64,aGk=,x", "Invalid uri-encoded base64"),
        ("data:image/png;base64", "Invalid uri-encoded base64"),
        ("data:text/plain;base64,aGk=", "Invalid uri format"),
        ("data:image/png;utf8,aGk=", "must be base64"),
        ("*", "Invalid base64 value"),
    ] {
        let (status, msg) = err(url, None);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{url}");
        assert!(msg.contains(needle), "{url}: {msg}");
    }
    assert_eq!(load_url("aGk=", None).unwrap(), b"hi");
}

fn message(content: serde_json::Value) -> ChatMessage {
    serde_json::from_value(json!({"role": "user", "content": content})).unwrap()
}

pub(crate) fn png_data_uri(name: &str) -> String {
    use base64::Engine;
    let bytes = std::fs::read(fixtures().join(format!("images/{name}.png"))).unwrap();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// A message holding an image becomes its text with the request's
/// marker in the image's place, and the image decoded beside it; a
/// text-only history is left alone.
///
/// Sabotage: push the marker without the image; the count is 0.
#[test]
fn an_image_part_becomes_a_marker_and_a_decoded_image() {
    let text_only = [message(json!([{"type": "text", "text": "hi"}]))];
    assert!(take_images(&text_only, None).unwrap().is_none());

    let history = [
        message(json!("first")),
        message(json!([
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": png_data_uri("small")}},
            {"type": "text", "text": "b"},
            {"type": "text", "text": "c"},
        ])),
    ];
    let (out, media) = take_images(&history, None).unwrap().unwrap();
    assert_eq!(media.images().len(), 1);
    assert!(media.marker.starts_with("<__media_") && media.marker.ends_with("__>"));
    assert_ne!(media.marker, new_marker(), "a marker per request");
    let text = |m: &ChatMessage| m.content.as_ref().unwrap().as_text();
    assert_eq!(text(&out[0]), "first");
    assert_eq!(text(&out[1]), format!("a{}b\nc", media.marker));
}

/// Several image parts, in one message and across messages, become
/// the request's one marker each, the images in the order their parts
/// come (`oaicompat_chat_params_parse`: one marker per request, every
/// message's files appended to one list). Two markers side by side get
/// no newline between them (`concat_content_parts`).
///
/// Sabotage: draw a marker per part (`new_marker()` in the loop); the
/// render no longer splits into the images at one marker.
#[test]
fn several_image_parts_share_the_requests_marker_in_order() {
    let image = |name: &str| json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}});
    let history = [
        message(json!([image("tall"), {"type": "text", "text": "a"}])),
        message(json!("between")),
        message(json!([image("small"), image("large"), {"type": "text", "text": "b"}])),
    ];
    let (out, media) = take_images(&history, None).unwrap().unwrap();
    let sizes: Vec<(usize, usize)> = media.images().iter().map(|i| (i.width, i.height)).collect();
    assert_eq!(
        sizes,
        [(40, 95), (31, 19), (105, 68)],
        "the images in part order"
    );
    let m = &media.marker;
    let text = |m: &ChatMessage| m.content.as_ref().unwrap().as_text();
    assert_eq!(text(&out[0]), format!("{m}a"));
    assert_eq!(text(&out[1]), "between");
    assert_eq!(text(&out[2]), format!("{m}{m}b"));
}

/// What a request cannot have with an image is refused by name: audio,
/// video, a part type upstream refuses, an image_url without a URL, and
/// bytes that are not an image frink decodes. A second image is not
/// among them: upstream sets no limit on the count.
#[test]
fn what_an_image_request_cannot_hold_is_refused_by_name() {
    let refused = |content: serde_json::Value| {
        status_and_message(take_images(&[message(content)], None).unwrap_err())
    };
    let image = json!({"type": "image_url", "image_url": {"url": png_data_uri("small")}});

    let two = take_images(&[message(json!([image.clone(), image.clone()]))], None);
    assert_eq!(two.unwrap().unwrap().1.images().len(), 2);

    let (status, msg) = refused(json!([{"type": "input_audio", "input_audio": {"data": "aGk="}}]));
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(msg.contains("#855"), "{msg}");
    let (status, _) = refused(json!([{"type": "video_url", "video_url": {"url": "x"}}]));
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);

    let (status, msg) = refused(json!([image.clone(), {"type": "file", "file": {}}]));
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(msg.contains("unsupported content[].type: file"), "{msg}");

    let (status, msg) = refused(json!([{"type": "image_url", "image_url": {}}]));
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(msg.contains("image_url.url"), "{msg}");

    // GIF is a format upstream decodes and frink refuses by name (501);
    // bytes that are no image at all are the client's (400).
    let gif = "data:image/gif;base64,R0lGODlhAQABAAAAACw=";
    let (status, msg) = refused(json!([{"type": "image_url", "image_url": {"url": gif}}]));
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(msg.contains("GIF"), "{msg}");
    let (status, _) = refused(json!([{"type": "image_url", "image_url": {"url": "aGk="}}]));
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// `--mmproj` is checked at startup, and every refusal names what it
/// cannot run beside.
#[test]
fn a_projector_that_cannot_serve_is_refused_at_startup() {
    let text = fixture("qwen3vl_text_tiny.gguf");
    let mmproj = fixture("qwen3vl_mmproj_tiny.gguf");
    let loaded = crate::model::load_from_path(&text).unwrap().model;
    let none = || Conflicts { draft: false };
    let refusal = |model_path: Option<&str>, path: &str, conflicts: Conflicts| {
        check(&loaded, model_path, path, conflicts)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    if image_backend_refusal().is_some() {
        let msg = refusal(Some(&text), &mmproj, none());
        assert!(msg.contains("CPU and on Metal only"), "{msg}");
        return;
    }
    assert!(check(&loaded, Some(&text), &mmproj, none()).is_ok());
    assert!(refusal(None, &mmproj, none()).contains("needs a model"));
    let msg = refusal(Some(&text), &mmproj, Conflicts { draft: true });
    assert!(msg.contains("draft model"), "{msg}");
    // The Qwen2-VL projector's 24-wide rows into the Qwen3-VL text
    // model, which takes 72 (two deepstack layers).
    let msg = refusal(Some(&text), &fixture("qwen2vl_mmproj_tiny.gguf"), none());
    assert!(msg.contains("not this model's"), "{msg}");
    let msg = refusal(Some(&text), &text, none());
    assert!(msg.starts_with("--mmproj"), "{msg}");
}

/// A server with no projector answers an image with a 501 that says
/// how to give it one, on every chat route.
#[tokio::test]
async fn an_image_without_a_projector_is_a_501_naming_mmproj() {
    let app = crate::tests::test_app();
    let image = png_data_uri("small");
    for (uri, body) in [
        (
            "/v1/chat/completions",
            json!({"model": "m", "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image}},
            ]}]}),
        ),
        (
            "/v1/messages",
            json!({"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                    "data": image.trim_start_matches("data:image/png;base64,")}},
            ]}]}),
        ),
        (
            "/v1/responses",
            json!({"model": "m", "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": image},
            ]}]}),
        ),
    ] {
        let (status, body) = crate::tests::post_json_uri(&app, uri, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{uri}: {body}");
        let msg = body["error"]["message"].as_str().unwrap_or_default();
        let named = if image_backend_refusal().is_some() {
            "CPU and on Metal only"
        } else {
            "--mmproj"
        };
        assert!(msg.contains(named), "{uri}: {body}");
    }
}

/// On the host, and in a Metal build on a Mac on the Metal decode
/// (`FRINK_METAL` unset picks the device; docs/plans/multimodal.md, step
/// 6a): the same tokens either way.
#[cfg(not(any(feature = "cuda", feature = "rocm", feature = "vulkan")))]
mod served {
    use std::sync::Arc;
    use std::time::Duration;

    use super::*;
    use crate::response_cache::ResponseCache;
    use crate::tests::{get_json_uri, post_json_uri, test_app_with_state, test_state};
    use crate::{chat_template, GgufModel, Model};

    mod batched;
    mod other_routes;
    mod paged;
    mod pooled;
    mod prefix;
    mod qwen4exp;

    /// A libmtmd golden (`frink-models/tests/fixtures/mtmd_decode/`,
    /// `tools/oracle/mtmd_decode.cpp`): its text model and projector
    /// fixtures, and the PNG of each of its images in prompt order. Its
    /// 32 greedy tokens hold no end of generation, so the server returns
    /// all of them.
    #[derive(Clone, Copy)]
    struct Case {
        golden: &'static str,
        text: &'static str,
        mmproj: &'static str,
        images: &'static [&'static str],
    }

    /// One large image through the Qwen3-VL merger (step 5b): two text
    /// tokens, 35 image rows, three text tokens.
    const ONE: Case = Case {
        golden: "qwen3vl_large",
        text: "qwen3vl_text",
        mmproj: "qwen3vl_mmproj",
        images: &["large"],
    };

    /// Two images with text between them, the tall one first, through
    /// the Qwen2-VL merger (step 8). The goldens of three images through
    /// Qwen3-VL decode an end of generation within their 32 tokens.
    const TWO: Case = Case {
        golden: "qwen2vl_two",
        text: "qwen2vl_sections",
        mmproj: "qwen2vl_mmproj",
        images: &["tall", "small"],
    };

    /// One tall image through the Gemma 3 tower (step 7): its 16 rows
    /// between `<start_of_image>` and `<end_of_image>`, one position
    /// each, decoded with causal attention off. The tall golden, because
    /// the small one's tokens survive the markers swapped.
    const GEMMA3: Case = Case {
        golden: "gemma3_tall",
        text: "gemma3_text",
        mmproj: "gemma3_mmproj",
        images: &["tall"],
    };

    /// One tall image through the Pixtral tower (step 7) and Mistral
    /// Small 3.1's `mistral3` text tower: 49 rows (4 by 10 merged tokens,
    /// an `[IMG_BREAK]` after each row of them but the last), nothing
    /// before them and `[IMG_END]` after, one position each, causal.
    const PIXTRAL: Case = Case {
        golden: "pixtral_tall",
        text: "pixtral_text",
        mmproj: "pixtral_mmproj",
        images: &["tall"],
    };

    /// One small image through the LLaVA tower (step 7) and a `llama`
    /// text tower: 64 rows, one per patch of the padded square, with no
    /// marker on either side, one position each, causal.
    const LLAVA: Case = Case {
        golden: "llava_small",
        text: "pixtral12b_text",
        mmproj: "llava_mmproj",
        images: &["small"],
    };

    /// One image through the LLaVA 1.6 tower (step 7) and a `llama` text
    /// tower: 3 by 2 tiles and their overview, no marker anywhere.
    const LLAVA16: Case = Case {
        golden: "llava16_large",
        text: "pixtral12b_text",
        mmproj: "llava16_mmproj",
        images: &["large"],
    };

    /// Two images through the Idefics3 tower (step 7) and a `llama` text
    /// tower: 2 by 3 tiles, then 3 by 2, each image's overview after its
    /// tiles, fourteen image chunks of nine rows in one prompt.
    const IDEFICS3: Case = Case {
        golden: "idefics3_two_b5",
        text: "idefics3_text",
        mmproj: "idefics3_mmproj",
        images: &["tall", "small"],
    };

    /// Two images through the InternVL tower (step 7) and a `qwen2` text
    /// tower: 2 by 3 tiles and their overview, then one within a tile.
    const INTERNVL: Case = Case {
        golden: "internvl_two_b5",
        text: "internvl_text",
        mmproj: "internvl_mmproj",
        images: &["tall", "small"],
    };

    /// Two images through the MiniCPM-V tower (step 7) and a `llama` text
    /// tower: an overview and 1 by 2 slices in their markers, then an
    /// overview alone in its own.
    const MINICPMV: Case = Case {
        golden: "minicpmv26_two_b5",
        text: "minicpmv_text",
        mmproj: "minicpmv26_mmproj",
        images: &["tall", "small"],
    };

    /// Three images through the Qwen3-VL merger and the routed
    /// `qwen3vlmoe` text tower, the last two with nothing between them.
    const QWEN3VLMOE: Case = Case {
        golden: "qwen3vlmoe_three_b5",
        text: "qwen3vlmoe_sections",
        mmproj: "qwen3vl_mmproj",
        images: &["tall", "large", "small"],
    };

    /// The golden's prompt, its 32 greedy tokens (none of them an end of
    /// generation) and its cache rows: a row per text token and per
    /// image token, from its chunk lines.
    fn golden(case: Case) -> (String, Vec<usize>, usize) {
        let text =
            std::fs::read_to_string(fixtures().join(format!("mtmd_decode/{}.txt", case.golden)))
                .unwrap();
        let field = |key: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(key))
                .unwrap()
                .to_string()
        };
        let tokens = field("tokens ")
            .split(' ')
            .map(|t| t.parse().unwrap())
            .collect();
        let rows = text
            .lines()
            .filter_map(|l| l.strip_prefix("chunk "))
            .map(|c| match c.strip_prefix("image ") {
                Some(img) => img.split(' ').nth(2).unwrap().parse::<usize>().unwrap(),
                None => c.split(' ').count() - 1,
            })
            .sum();
        (field("prompt "), tokens, rows)
    }

    const CONTENT: &str = "{% for m in messages %}{{ m['content'] }}{% endfor %}";

    /// The case's text model served as `main` serves it, with its
    /// projector and a template that renders each message's
    /// content and nothing else, so the prompt the decode sees is the
    /// golden's.
    fn app(case: Case) -> (axum::Router, String) {
        app_with(case, CONTENT, None)
    }

    /// [`app`] with another template, and a context of `limit` tokens.
    fn app_with(case: Case, template: &str, limit: Option<usize>) -> (axum::Router, String) {
        let (state, want) = state_with(case, template, limit);
        (test_app_with_state(Arc::new(state)), want)
    }

    /// What [`app_with`] serves from.
    fn state_with(case: Case, template: &str, limit: Option<usize>) -> (crate::AppState, String) {
        let path = fixture(&format!("{}_tiny.gguf", case.text));
        let loaded = crate::model::load_from_path(&path).expect(case.text).model;
        let tower = VisionTower::open(fixture(&format!("{}_tiny.gguf", case.mmproj))).unwrap();
        let mut encoder = crate::media::ImageEncoder::new(tower, PathBuf::new());
        if matches!(loaded, crate::model::LoadedModel::Qwen4exp(_)) {
            encoder.device = frink_models::mmproj::decode::EncoderDevice::Cpu;
        }
        let mmproj = Some(Arc::new(encoder));
        let chat_template = chat_template::PromptTemplate::from_source(Some(template), None, None);
        let (_, tokens, _) = golden(case);
        let (model, want, shape) = match loaded {
            crate::model::LoadedModel::Gguf(g) => {
                let want = g.tokenizer.decode(&tokens);
                let shape = frink_models::KvShape::host(&g.decoder.config);
                let model = Model::Gguf(GgufModel {
                    decoder: Arc::new(g.decoder),
                    tokenizer: Arc::new(g.tokenizer),
                    stop_tokens: g.stop_tokens,
                    bos_id: g.bos_id,
                    facts: g.facts,
                    is_synthetic: false,
                    chat_template,
                    draft: None,
                    mmproj,
                });
                (model, want, Some(shape))
            }
            crate::model::LoadedModel::Qwen4exp(mut loaded) => {
                let want = loaded.tokenizer.decode(&tokens);
                loaded.chat_template = chat_template;
                // The goldens' own cache, and what keeps this engine on the
                // host in a Metal build (`served::qwen4exp`).
                loaded.engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
                let draft = None;
                let model = crate::Qwen4expModel {
                    loaded,
                    draft,
                    mmproj,
                };
                (Model::Qwen4exp(model), want, None)
            }
            _ => panic!("{}: an engine that takes no image", case.text),
        };
        let mut state = test_state(model, ResponseCache::new(4, Duration::from_secs(60)));
        let active = state.active.get_mut().unwrap().as_mut().unwrap();
        Arc::get_mut(active).unwrap().ceiling = limit.map(|limit| {
            let shape = shape.expect("a ceiling is the generic decoder's");
            Arc::new(crate::budget::ContextCeiling::new(Some(limit), shape))
        });
        (state, want)
    }

    /// One content part of a golden's prompt.
    enum Part {
        Text(String),
        Image(&'static str),
    }

    /// The golden's prompt as content parts: its text between markers
    /// (empty pieces dropped), each marker the next image.
    fn parts(case: Case) -> Vec<Part> {
        let (prompt, _, _) = golden(case);
        let mut images = case.images.iter();
        let mut out = Vec::new();
        for (i, piece) in prompt.split("<__media__>").enumerate() {
            if i > 0 {
                out.push(Part::Image(images.next().unwrap()));
            }
            if !piece.is_empty() {
                out.push(Part::Text(piece.to_string()));
            }
        }
        assert!(
            images.next().is_none(),
            "{}: an image per marker",
            case.golden
        );
        out
    }

    /// An image sent as a `data:` URI through `/v1/chat/completions`, as
    /// an `input_image` through `/v1/responses` and as a base64 `image`
    /// block through `/v1/messages`, answers with libmtmd's 32 tokens.
    /// So the HTTP body, the URL rules, the PNG decode, the part joining,
    /// the per-request marker, the projector, the image's positions and
    /// the decode after it are held to libmtmd + libllama, on each route.
    ///
    /// Sabotage: resume decoding at the cache's row count instead of the
    /// image prompt's position (`pos = n_past.max(prompt_tokens)` in
    /// `generate::generate`); the tokens go wrong.
    #[tokio::test]
    async fn an_image_reaches_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(ONE).await;
    }

    /// Two images in one request, through the three routes: libmtmd's
    /// 32 tokens, and the prompt's cache rows (every image's) as its
    /// usage.
    ///
    /// Sabotage: take the images in reverse order in `take_images`; the
    /// tokens go wrong.
    #[tokio::test]
    async fn several_images_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(TWO).await;
    }

    /// A Gemma 3 image through the three routes: the server's prompt
    /// carries the tower's own markers and the text resumes one position
    /// per image row.
    ///
    /// Sabotage: Gemma 3's two markers swapped (`image_markers`); the
    /// tokens go wrong.
    #[tokio::test]
    async fn a_gemma3_image_reaches_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(GEMMA3).await;
    }

    /// A Pixtral image through the three routes: the tower's one marker
    /// after the image, and the text resuming one position per row.
    ///
    /// Sabotage: Pixtral's end marker dropped (`image_markers`); the
    /// tokens go wrong.
    #[tokio::test]
    async fn a_pixtral_image_reaches_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(PIXTRAL).await;
    }

    /// A LLaVA image through the three routes: no marker around it, and
    /// the text resuming one position per row.
    ///
    /// Sabotage: Pixtral's end marker given to LLaVA (`image_markers`);
    /// the tokens go wrong.
    #[tokio::test]
    async fn a_llava_image_reaches_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(LLAVA).await;
    }

    /// LLaVA 1.6's tiles through the three routes.
    ///
    /// Sabotage: the overview before the tiles (`mmproj::markers`); red.
    #[tokio::test]
    async fn llava16_tiles_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(LLAVA16).await;
    }

    /// Two tiled images in one request through the three routes: each
    /// image's tiles keep their own grid and markers, and the usage counts
    /// every tile's rows.
    ///
    /// Sabotage: the overview before the tiles (`mmproj::markers`); the
    /// tokens go wrong.
    #[tokio::test]
    async fn idefics3_images_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(IDEFICS3).await;
    }

    /// A tiled image and a whole one through the three routes.
    ///
    /// Sabotage: `</img>` dropped (`mmproj::markers`); red.
    #[tokio::test]
    async fn internvl_images_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(INTERNVL).await;
    }

    /// A sliced image and a whole one through the three routes.
    ///
    /// Sabotage: no markers around an overview alone (`Chunks::image`);
    /// red.
    #[tokio::test]
    async fn minicpmv_images_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(MINICPMV).await;
    }

    /// Three images through a routed text tower and the three routes.
    ///
    /// Sabotage: the deepstack rule dropped from `qwen3vlmoe`'s row
    /// (`mrope::MROPE_READERS`); red.
    #[tokio::test]
    async fn qwen3vlmoe_images_reach_libmtmds_tokens_through_every_chat_route() {
        every_route_answers_libmtmds_tokens(QWEN3VLMOE).await;
    }

    /// An image's rows are counted before the encoder runs: a deployment
    /// whose context they fill refuses the request in `media::chunks`,
    /// with the refusal any prompt too long gets, rather than encoding
    /// fourteen tiles first.
    ///
    /// Sabotage: ignore what `admit` answers in `media::chunks`; the
    /// tiles are encoded and the chunks come back.
    #[test]
    fn a_prompt_past_the_context_is_refused_before_its_tiles_are_encoded() {
        let crate::model::Checkpoint {
            model: crate::model::LoadedModel::Gguf(g),
            ..
        } = crate::model::load_from_path(&fixture("idefics3_text_tiny.gguf")).unwrap()
        else {
            panic!("the text fixture loads on the generic decoder");
        };
        let tower = VisionTower::open(fixture("idefics3_mmproj_tiny.gguf")).unwrap();
        let encoder = crate::media::ImageEncoder::new(tower, PathBuf::new());
        let (prompt, _, rows) = golden(IDEFICS3);
        let images = IDEFICS3.images.iter().map(|name| {
            let png = std::fs::read(fixture(&format!("images/{name}.png"))).unwrap();
            LoadedImage::decode(&png).unwrap()
        });
        let media = RequestMedia::new("<__media__>".into(), images.collect());
        let rendered = RenderedPrompt::new(prompt, 0);
        let shape = frink_models::KvShape::host(&g.decoder.config);
        let ask = |limit: usize| {
            let ceiling = crate::budget::ContextCeiling::new(Some(limit), shape);
            let admit = |key: &PromptKey| Ok((ceiling.fit(key.rows().0, 8)?, Stored::default()));
            let text = TextSide::of(g.decoder.embedding_rows(), &g.tokenizer, g.bos_id).unwrap();
            crate::media::chunks(&encoder, &text, &rendered, &media, None, admit).map(|prompt| {
                match prompt {
                    crate::media::ImagePrompt::Ready(prompt, _) => prompt.chunks,
                    _ => panic!("an image prompt gives chunks"),
                }
            })
        };
        match ask(rows) {
            Err(DecodeError::KvBudgetExceeded {
                positions_limit, ..
            }) => {
                assert_eq!(positions_limit, rows)
            }
            other => panic!("not refused: {:?}", other.map(|c| c.len())),
        }
        let chunks = ask(rows + 1).unwrap();
        assert_eq!(frink_models::mmproj::decode::prompt_rows(&chunks), rows);
    }

    /// The same three routes with the Metal decode switched on as `-ngl`
    /// switches it on (`FRINK_METAL`, `FRINK_METAL_ATTN`), which a plain
    /// test process leaves off, the encoder on Metal as
    /// `--mmproj-offload`'s default puts it (step 6b), and a check that
    /// the GPU did the work: the image's rows through the device arms
    /// and the text after them at the positions the image left.
    ///
    /// Sabotage: drop the cache's position lag from the device row
    /// (`Decoder::device_row`); the tokens go wrong.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_an_image_reaches_libmtmds_tokens_through_every_chat_route() {
        on_metal(ONE).await;
    }

    /// [`several_images_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal, as the test above switches it on: every image's rows
    /// through the device arms, the text after each at the positions it
    /// left.
    ///
    /// Sabotage: drop the lag from the device row
    /// (`Decoder::device_row`); the tokens go wrong. (`resume_at` called
    /// after the first image only does not: every device check then
    /// declines and the host serves the right tokens; the library's
    /// placeholder checks catch that one.)
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_several_images_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(TWO).await;
    }

    /// [`a_gemma3_image_reaches_libmtmds_tokens_through_every_chat_route`]
    /// on Metal: the image's non-causal batches through the device's
    /// per-layer arm.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_a_gemma3_image_reaches_libmtmds_tokens_through_every_chat_route() {
        on_metal(GEMMA3).await;
    }

    /// [`a_pixtral_image_reaches_libmtmds_tokens_through_every_chat_route`]
    /// on Metal: the image's causal batches through the device arms.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_a_pixtral_image_reaches_libmtmds_tokens_through_every_chat_route() {
        on_metal(PIXTRAL).await;
    }

    /// [`a_llava_image_reaches_libmtmds_tokens_through_every_chat_route`]
    /// on Metal: the image's causal batches through the device arms.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_a_llava_image_reaches_libmtmds_tokens_through_every_chat_route() {
        on_metal(LLAVA).await;
    }

    /// [`llava16_tiles_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_llava16_tiles_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(LLAVA16).await;
    }

    /// [`idefics3_images_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal: every tile's causal batch through the device arms.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_idefics3_images_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(IDEFICS3).await;
    }

    /// [`internvl_images_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_internvl_images_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(INTERNVL).await;
    }

    /// [`minicpmv_images_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_minicpmv_images_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(MINICPMV).await;
    }

    /// [`qwen3vlmoe_images_reach_libmtmds_tokens_through_every_chat_route`]
    /// on Metal, whose layers route there.
    #[cfg(feature = "metal")]
    #[tokio::test]
    #[ignore = "needs an Apple Metal GPU"]
    async fn on_metal_qwen3vlmoe_images_reach_libmtmds_tokens_through_every_chat_route() {
        on_metal(QWEN3VLMOE).await;
    }

    /// Switches the Metal decode on, or says there is no GPU to.
    #[cfg(feature = "metal")]
    fn metal_on() -> bool {
        if frink_metal::gpu::probe().is_none() {
            eprintln!("skip: no Metal GPU detected");
            return false;
        }
        for (k, v) in [("FRINK_METAL", "1"), ("FRINK_METAL_ATTN", "1")] {
            if std::env::var(k).is_err() {
                std::env::set_var(k, v);
            }
        }
        assert!(
            frink_core::metal_dense_enabled(),
            "Metal is off in this process; this run would test the CPU"
        );
        true
    }

    #[cfg(feature = "metal")]
    async fn on_metal(case: Case) {
        if !metal_on() {
            return;
        }
        assert_eq!(
            crate::media::encoder_device(),
            frink_models::mmproj::decode::EncoderDevice::Metal,
            "a process started without --no-mmproj-offload encodes on Metal"
        );
        let before = frink_metal::metal_encode_stats().dispatches;
        every_route_answers_libmtmds_tokens(case).await;
        assert!(
            frink_metal::metal_encode_stats().dispatches > before,
            "no Metal dispatch was encoded, so this run proves nothing about Metal"
        );
    }

    async fn every_route_answers_libmtmds_tokens(case: Case) {
        every_route_of(app(case), case).await;
    }

    /// The prompt's rows as `/v1/messages` bills them: what it read from
    /// a cache is counted apart.
    fn messages_rows(body: &serde_json::Value) -> u64 {
        let usage = &body["usage"];
        let read = usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
        usage["input_tokens"].as_u64().unwrap() + read
    }

    async fn every_route_of((app, want): (axum::Router, String), case: Case) {
        let (_, _, rows) = golden(case);
        let parts = parts(case);
        let chat: Vec<serde_json::Value> = parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => json!({"type": "text", "text": t}),
                Part::Image(name) => {
                    json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}})
                }
            })
            .collect();
        let messages: Vec<serde_json::Value> = parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => json!({"type": "text", "text": t}),
                Part::Image(name) => json!({"type": "image", "source": {"type": "base64",
                    "media_type": "image/png",
                    "data": png_data_uri(name).trim_start_matches("data:image/png;base64,")}}),
            })
            .collect();
        let responses: Vec<serde_json::Value> = parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => json!({"type": "input_text", "text": t}),
                Part::Image(name) => {
                    json!({"type": "input_image", "image_url": png_data_uri(name)})
                }
            })
            .collect();

        let (status, props) = get_json_uri(&app, "/props").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(props["modalities"]["vision"], true, "{props}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/chat/completions",
            json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
            "messages": [{"role": "user", "content": chat}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"][0]["message"]["content"], want, "{body}");
        assert_eq!(body["usage"]["prompt_tokens"], rows, "{body}");
        assert_eq!(body["usage"]["completion_tokens"], 32, "{body}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/messages",
            json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
            "messages": [{"role": "user", "content": messages}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["content"][0]["text"], want, "{body}");
        assert_eq!(messages_rows(&body), rows as u64, "{body}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/responses",
            json!({"model": "m", "max_output_tokens": 32, "temperature": 0.0,
            "input": [{"role": "user", "content": responses}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["output"][0]["content"][0]["text"], want, "{body}");
        assert_eq!(body["usage"]["input_tokens"], rows, "{body}");

        other_routes::answer_libmtmds_tokens(&app, case, &want, rows).await;
    }
}
