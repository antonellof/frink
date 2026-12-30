//! Images in the private loop's prefix cache
//! (`FRINK_PREFIX_CACHE_ENTRIES`): a later turn answers as if every row
//! had been computed for it, and encodes only the images it has not seen.

use super::*;
use crate::media::ImageEncoder;
use frink_models::PrefixCache;
use std::sync::Mutex;

struct Cached {
    app: axum::Router,
    cache: Arc<Mutex<PrefixCache>>,
    encoder: Arc<ImageEncoder>,
    /// The host store drops rows behind a sliding window (Gemma 3; not
    /// under Metal attention). One that has moved on cannot be cut back,
    /// so its entry is refused, as a text prompt's is.
    windowed: bool,
}

fn cached(case: Case) -> Cached {
    let (mut state, _) = state_with(case, CONTENT, None);
    let cache = Arc::new(Mutex::new(PrefixCache::new(4)));
    state.prefix_cache = Some(Arc::clone(&cache));
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let Model::Gguf(m) = active.generative().unwrap().as_ref() else {
        unreachable!("state_with builds a GGUF model");
    };
    let encoder = Arc::clone(m.mmproj.as_ref().unwrap());
    let d = &m.decoder;
    let windowed = (0..d.config.n_layers).any(|l| d.kv_window.layer_window(&d.config, l).is_some());
    Cached {
        app: test_app_with_state(Arc::new(state)),
        cache,
        encoder,
        windowed,
    }
}

pub(super) fn text(t: &str) -> Part {
    Part::Text(t.into())
}

pub(super) struct Answer {
    pub(super) content: String,
    pub(super) rows: u64,
    pub(super) cached: Option<u64>,
}

/// One chat request whose rendered prompt is `parts`, then each of
/// `later`'s messages.
pub(super) async fn ask(app: &axum::Router, parts: &[Part], later: &[(&str, &str)]) -> Answer {
    let content: Vec<_> = parts
        .iter()
        .map(|p| match p {
            Part::Text(t) => json!({"type": "text", "text": t}),
            Part::Image(name) => {
                json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}})
            }
        })
        .collect();
    let mut messages = vec![json!({"role": "user", "content": content})];
    messages.extend(
        later
            .iter()
            .map(|(role, content)| json!({"role": role, "content": content})),
    );
    let (status, body) = post_json_uri(
        app,
        "/v1/chat/completions",
        json!({"model": "m", "max_tokens": 32, "temperature": 0.0, "messages": messages}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let usage = &body["usage"];
    Answer {
        content: body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .into(),
        rows: usage["prompt_tokens"].as_u64().unwrap(),
        cached: usage["cached_tokens"].as_u64(),
    }
}

/// [`ask`], which fails if it needs the encoder.
async fn ask_without_encoding(
    c: &Cached,
    case: Case,
    parts: &[Part],
    later: &[(&str, &str)],
) -> Answer {
    let turn = c.encoder.turns.wait(None).unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(20), ask(&c.app, parts, later)).await;
    // Before the panic: a request stuck behind it would hang the runtime.
    drop(turn);
    let stats = c.cache.lock().unwrap().stats();
    answer.unwrap_or_else(|_| panic!("{}: encoded again: {stats:?}", case.golden))
}

/// [`ask`] of a server with nothing stored.
pub(super) async fn fresh(case: Case, parts: &[Part], later: &[(&str, &str)]) -> Answer {
    ask(&app(case).0, parts, later).await
}

pub(super) const EVERY: [Case; 10] = [
    ONE, TWO, GEMMA3, PIXTRAL, LLAVA, LLAVA16, IDEFICS3, INTERNVL, MINICPMV, QWEN3VLMOE,
];

async fn follow_ups() {
    for case in EVERY {
        let name = case.golden;
        let c = cached(case);
        let first = ask(&c.app, &parts(case), &[]).await;
        let (_, tokens, rows) = golden(case);
        let want = app(case).1;
        assert_eq!(tokens.len(), 32);
        assert_eq!((&first.content, first.rows), (&want, rows as u64), "{name}");
        assert_eq!(first.cached, Some(0), "{name}: consulted, missed");

        let later = [("assistant", first.content.as_str()), ("user", "go on")];
        let alone = fresh(case, &parts(case), &later).await;
        if c.windowed {
            let next = ask(&c.app, &parts(case), &later).await;
            assert_eq!((&next.content, next.cached), (&alone.content, Some(0)));
            assert!(c.cache.lock().unwrap().stats().refused_windowed > 0);
            continue;
        }
        let next = ask_without_encoding(&c, case, &parts(case), &later).await;
        assert_eq!(next.content, alone.content, "{name}");
        assert_eq!(next.rows, alone.rows, "{name}: billed alike");
        assert!(
            next.cached >= Some(rows as u64 - 1),
            "{name}: {:?} of {rows} rows reused",
            next.cached
        );

        // The first prompt again: all of it is stored, but not what
        // follows it, so its last token runs.
        let again = ask_without_encoding(&c, case, &parts(case), &[]).await;
        assert_eq!(again.content, want, "{name} again");
        assert_eq!(again.cached, Some(rows as u64 - 1), "{name}");
    }
}

/// Text, image A, text, image B, then the same up to B and other text in
/// its place: the stored entry is cut back to before B, so the position
/// B left it at has to go too.
async fn cut_back_before_a_later_image() {
    let c = cached(TWO);
    let (a, b) = (Part::Image("tall"), Part::Image("small"));
    let ab = [text("ab"), a, text("cd"), b, text("ef")];
    let first = ask(&c.app, &ab, &[]).await;
    let before_b = fresh(TWO, &ab[..3], &[]).await.rows;

    let other = [text("ab"), Part::Image("tall"), text("cdgh ij")];
    let next = ask_without_encoding(&c, TWO, &other, &[]).await;
    assert_eq!(next.content, fresh(TWO, &other, &[]).await.content);
    // The vision marker that opens B may be the only token past them.
    assert!(next.cached >= Some(before_b - 1) && next.cached < Some(first.rows));

    // And cut back to before A, where nothing lags.
    let text_only = [text("ab then text")];
    let next = ask(&c.app, &text_only, &[]).await;
    assert_eq!(next.content, fresh(TWO, &text_only, &[]).await.content);
}

/// Sabotage: resume at the row count (`start.rows.0` for the position in
/// `media::prefill`); the M-RoPE cases go wrong.
#[tokio::test]
async fn a_follow_up_turn_answers_as_a_fresh_one_without_encoding_again() {
    follow_ups().await;
}

/// Sabotage: keep the lag in `KvCache::truncate`. On the host the tokens
/// stand, since only a device mirror reads the lag, so the Metal twin and
/// `cache/position_lag.rs` hold it.
#[tokio::test]
async fn a_prefix_cut_back_before_a_later_image_answers_as_a_fresh_one() {
    cut_back_before_a_later_image().await;
}

#[cfg(feature = "metal")]
#[tokio::test]
#[ignore = "needs an Apple Metal GPU"]
async fn on_metal_stored_images_answer_as_fresh_ones() {
    if !metal_on() {
        return;
    }
    let before = frink_metal::metal_encode_stats().dispatches;
    follow_ups().await;
    cut_back_before_a_later_image().await;
    assert!(
        frink_metal::metal_encode_stats().dispatches > before,
        "no Metal dispatch was encoded, so this run proves nothing about Metal"
    );
}

/// Another picture of the same size is another image, wherever it is in
/// the prompt; what came before it is still shared.
///
/// Sabotage: give every file one id in `LoadedImage::decode`; the second
/// picture is answered about the first.
#[tokio::test]
async fn another_image_of_the_same_size_is_not_the_stored_one() {
    let c = cached(TWO);
    let with = |name| [text("ab"), Part::Image(name), text("cd")];
    let rgb = ask(&c.app, &with("rgb"), &[]).await;
    let grey = ask(&c.app, &with("grey"), &[]).await;
    assert_eq!(rgb.rows, grey.rows, "the two pictures are the same size");
    assert_ne!(rgb.content, grey.content, "and tell the model apart");
    assert_eq!(grey.content, fresh(TWO, &with("grey"), &[]).await.content);
    assert!(grey.cached < Some(8), "{:?}", grey.cached);

    let then = |name| {
        [
            text("ab"),
            Part::Image("tall"),
            text("cd"),
            Part::Image(name),
            text("ef"),
        ]
    };
    let first = ask(&c.app, &then("rgb"), &[]).await;
    let upto = fresh(TWO, &then("rgb")[..3], &[]).await.rows;
    let second = ask(&c.app, &then("grey"), &[]).await;
    assert_eq!(second.content, fresh(TWO, &then("grey"), &[]).await.content);
    assert!(second.cached >= Some(upto - 1) && second.cached < Some(first.rows - 2));
}

/// A request waiting for the encoder does not hold the cache: others read
/// and write it meanwhile.
///
/// Sabotage: in `run_generation_emit`'s `admit`, have a thread keep the
/// cache locked for a second after the lookup; red.
#[tokio::test]
async fn the_cache_is_free_while_an_image_waits_to_be_encoded() {
    let c = cached(ONE);
    let turn = c.encoder.turns.wait(None).unwrap();
    let app = c.app.clone();
    let request = tokio::spawn(async move { ask(&app, &parts(ONE), &[]).await });
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while c.encoder.turns.waiting() == 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let waiting = c.encoder.turns.waiting();
    let free = c.cache.try_lock().is_ok();
    drop(turn);
    request.await.unwrap();
    assert_eq!(waiting, 1, "it never waited");
    assert!(free, "the cache was locked through the encode");
}
