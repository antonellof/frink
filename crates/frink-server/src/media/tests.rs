//! `crate::media`: the URL rules held to `handle_media`, the part
//! joining held to `concat_content_parts`, the startup refusals, and (on
//! CPU builds) an image sent as a `data:` URI through the HTTP layer of
//! all three chat routes, against libmtmd + libllama's tokens.

use std::path::{Path, PathBuf};

use axum::http::StatusCode;
use serde_json::json;

use super::*;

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

/// `concat_content_parts`: a newline between parts, none on either
/// side of a marker.
///
/// Sabotage: drop the `!last_was_marker` test; `M` then `b` gets a
/// newline between them.
#[test]
fn parts_join_with_newlines_but_not_around_a_marker() {
    let p = |m: bool, t: &str| (m, t.to_string());
    assert_eq!(join_parts(&[p(false, "a"), p(false, "b")]), "a\nb");
    assert_eq!(
        join_parts(&[p(false, "a"), p(true, "M"), p(false, "b")]),
        "aMb"
    );
    assert_eq!(
        join_parts(&[p(true, "M"), p(false, "b"), p(false, "c")]),
        "Mb\nc"
    );
    assert_eq!(join_parts(&[p(false, ""), p(false, "b")]), "b");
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

fn png_data_uri(name: &str) -> String {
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
    assert_eq!(media.images.len(), 1);
    assert!(media.marker.starts_with("<__media_") && media.marker.ends_with("__>"));
    assert_ne!(media.marker, new_marker(), "a marker per request");
    let text = |m: &ChatMessage| m.content.as_ref().unwrap().as_text();
    assert_eq!(text(&out[0]), "first");
    assert_eq!(text(&out[1]), format!("a{}b\nc", media.marker));
}

/// What a request cannot have with an image is refused by name: a
/// second media part, audio, video, a part type upstream refuses, an
/// image_url without a URL, and bytes that are not an image frink
/// decodes.
#[test]
fn what_an_image_request_cannot_hold_is_refused_by_name() {
    let refused = |content: serde_json::Value| {
        status_and_message(take_images(&[message(content)], None).unwrap_err())
    };
    let image = json!({"type": "image_url", "image_url": {"url": png_data_uri("small")}});

    let (status, msg) = refused(json!([image.clone(), image.clone()]));
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(msg.contains("2 media parts"), "{msg}");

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
    let none = || Conflicts {
        continuous_batching: false,
        kv_pool: false,
        paged_kv: false,
        draft: false,
    };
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
    for (conflicts, needle) in [
        (
            Conflicts {
                continuous_batching: true,
                ..none()
            },
            "continuous batching",
        ),
        (
            Conflicts {
                kv_pool: true,
                ..none()
            },
            "FRINK_KV_POOL_BLOCKS",
        ),
        (
            Conflicts {
                paged_kv: true,
                ..none()
            },
            "FRINK_PAGED_KV_BLOCKS",
        ),
        (
            Conflicts {
                draft: true,
                ..none()
            },
            "draft model",
        ),
    ] {
        let msg = refusal(Some(&text), &mmproj, conflicts);
        assert!(msg.contains(needle), "{needle}: {msg}");
    }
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

    /// The step 4 golden of a large image through the Qwen3-VL merger
    /// (`frink-models/tests/fixtures/mtmd_decode/qwen3vl_large.txt`,
    /// `tools/oracle/mtmd_decode.cpp`): its prompt, its cache rows (two
    /// text tokens, 35 image rows, three text tokens) and its 32 greedy
    /// tokens, none of them an end of generation.
    fn golden() -> (String, Vec<usize>) {
        let text =
            std::fs::read_to_string(fixtures().join("mtmd_decode/qwen3vl_large.txt")).unwrap();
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
        (field("prompt "), tokens)
    }

    const ROWS: usize = 2 + 35 + 3;

    /// The fixture text model served as `main` serves it, with the
    /// Qwen3-VL projector and a template that renders each message's
    /// content and nothing else, so the prompt the decode sees is the
    /// golden's.
    fn app() -> (axum::Router, String) {
        let Ok(crate::model::Checkpoint {
            model: crate::model::LoadedModel::Gguf(g),
            ..
        }) = crate::model::load_from_path(&fixture("qwen3vl_text_tiny.gguf"))
        else {
            panic!("the Qwen3-VL text fixture loads on the generic decoder");
        };
        let tower = VisionTower::open(fixture("qwen3vl_mmproj_tiny.gguf")).unwrap();
        let (_, tokens) = golden();
        let want = g.tokenizer.decode(&tokens);
        let model = Model::Gguf(GgufModel {
            decoder: Arc::new(g.decoder),
            tokenizer: Arc::new(g.tokenizer),
            stop_tokens: g.stop_tokens,
            bos_id: g.bos_id,
            facts: g.facts,
            is_synthetic: false,
            chat_template: chat_template::PromptTemplate::from_source(
                Some("{% for m in messages %}{{ m['content'] }}{% endfor %}"),
                None,
                None,
            ),
            draft: None,
            mmproj: Some(Arc::new(tower)),
        });
        let state = test_state(model, ResponseCache::new(4, Duration::from_secs(60)));
        (test_app_with_state(Arc::new(state)), want)
    }

    /// The golden's prompt as content parts: the text before the marker,
    /// the image, the text after it.
    fn split_prompt() -> (String, String) {
        let (prompt, _) = golden();
        let (before, after) = prompt.split_once("<__media__>").unwrap();
        (before.to_string(), after.to_string())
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
        every_chat_route_answers_libmtmds_tokens().await;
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
        if frink_metal::gpu::probe().is_none() {
            eprintln!("skip: no Metal GPU detected");
            return;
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
        assert_eq!(
            crate::media::encoder_device(),
            frink_models::mmproj::decode::EncoderDevice::Metal,
            "a process started without --no-mmproj-offload encodes on Metal"
        );
        let before = frink_metal::metal_encode_stats().dispatches;
        every_chat_route_answers_libmtmds_tokens().await;
        assert!(
            frink_metal::metal_encode_stats().dispatches > before,
            "no Metal dispatch was encoded, so this run proves nothing about Metal"
        );
    }

    async fn every_chat_route_answers_libmtmds_tokens() {
        let (app, want) = app();
        let (before, after) = split_prompt();
        let image = png_data_uri("large");
        let data = image
            .trim_start_matches("data:image/png;base64,")
            .to_string();

        let (status, props) = get_json_uri(&app, "/props").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(props["modalities"]["vision"], true, "{props}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/chat/completions",
            json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": before},
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": after},
            ]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"][0]["message"]["content"], want, "{body}");
        assert_eq!(body["usage"]["prompt_tokens"], ROWS, "{body}");
        assert_eq!(body["usage"]["completion_tokens"], 32, "{body}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/messages",
            json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": before},
                {"type": "image", "source": {"type": "base64",
                    "media_type": "image/png", "data": data}},
                {"type": "text", "text": after},
            ]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["content"][0]["text"], want, "{body}");
        assert_eq!(body["usage"]["input_tokens"], ROWS, "{body}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/responses",
            json!({"model": "m", "max_output_tokens": 32, "temperature": 0.0,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": before},
                {"type": "input_image", "image_url": image},
                {"type": "input_text", "text": after},
            ]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["output"][0]["content"][0]["text"], want, "{body}");
        assert_eq!(body["usage"]["input_tokens"], ROWS, "{body}");
    }

    /// `count_tokens` cannot count an image's rows without encoding
    /// it, so it refuses one by name rather than counting its marker.
    #[tokio::test]
    async fn count_tokens_refuses_an_image_by_name() {
        let (app, _) = app();
        let data = png_data_uri("large");
        let (status, body) = post_json_uri(
            &app,
            "/v1/messages/count_tokens",
            json!({"model": "m", "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                    "data": data.trim_start_matches("data:image/png;base64,")}},
            ]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{body}");
        assert!(
            body.to_string().contains("count_tokens with an image"),
            "{body}"
        );
    }
}
