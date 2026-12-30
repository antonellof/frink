//! The same goldens through the batch scheduler (`--parallel`, `-cb`):
//! every route that takes an image, its prompt prefilled in slices of
//! several sizes.

use super::*;
use crate::serving::batch::{BatcherConfig, ContinuousBatcher};

/// [`app`] with its decode on a batcher that prefills at most `chunk`
/// rows a tick.
fn batched_app(case: Case, chunk: usize) -> (axum::Router, String) {
    let config = BatcherConfig {
        prefill_chunk: chunk,
        ..BatcherConfig::default()
    };
    let served = served_by(case, config);
    (served.app, served.want)
}

/// An app on a batcher, with what a test looks at behind its back.
struct Served {
    app: axum::Router,
    want: String,
    batcher: ContinuousBatcher,
    encoder: Arc<crate::media::ImageEncoder>,
}

fn served_by(case: Case, config: BatcherConfig) -> Served {
    let (mut state, want) = state_with(case, CONTENT, None);
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let Model::Gguf(m) = active.generative().unwrap().as_ref() else {
        unreachable!("state_with builds a GGUF model");
    };
    let tokenizer = Arc::clone(&m.tokenizer);
    let batcher = ContinuousBatcher::spawn_with_config(
        Arc::clone(&m.decoder),
        Arc::new(move |ids: &[usize]| tokenizer.decode_bytes(ids)),
        config,
    );
    let encoder = Arc::clone(m.mmproj.as_ref().unwrap());
    Arc::get_mut(active).unwrap().batcher = Some(batcher.clone());
    Served {
        app: test_app_with_state(Arc::new(state)),
        want,
        batcher,
        encoder,
    }
}

/// [`ONE`]'s chat request.
fn one_body() -> serde_json::Value {
    let content: Vec<_> = parts(ONE)
        .iter()
        .map(|p| match p {
            Part::Text(t) => json!({"type": "text", "text": t}),
            Part::Image(name) => {
                json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}})
            }
        })
        .collect();
    json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
        "messages": [{"role": "user", "content": content}]})
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "never: {what}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// A request the server will not take is refused before its image is
/// encoded: with the queue full, and with a whole KV budget it could
/// never fit. The encoder's one turn is taken throughout, so a request
/// that reached for it would still be waiting.
///
/// Sabotage: call `admit` after `encode::in_turn` in `media::chunks`, or
/// drop the `try_reserve` from `QueueGate::slot`; red.
#[tokio::test]
async fn a_request_the_batcher_refuses_encodes_nothing() {
    let full = BatcherConfig {
        max_queue: 0,
        ..BatcherConfig::default()
    };
    let small = BatcherConfig {
        kv_blocks: Some(1),
        kv_block_size: 1,
        ..BatcherConfig::default()
    };
    for (config, want) in [
        (full, StatusCode::SERVICE_UNAVAILABLE),
        (small, StatusCode::BAD_REQUEST),
    ] {
        let s = served_by(ONE, config);
        let turn = s.encoder.turns.wait(None).unwrap();
        let post = post_json_uri(&s.app, "/v1/chat/completions", one_body());
        let answer = tokio::time::timeout(Duration::from_secs(30), post).await;
        // Before any assertion: a request stuck behind it would keep the
        // runtime from shutting down.
        drop(turn);
        let (status, body) = answer.expect("the request went to the encoder");
        assert_eq!(status, want, "{body}");
        assert_eq!(s.batcher.stats().queue_depth, 0);
    }
}

/// Waiting to encode, a request holds one queue slot, counted once; its
/// turn come, it answers as ever and the queue is empty.
///
/// Sabotage: do not release in `QueueSlot::drop` (the next test), or
/// keep the gate in `QueueSlot::sent`: the depth underflows here.
#[tokio::test]
async fn a_request_waiting_to_encode_holds_one_queue_slot() {
    let s = served_by(ONE, BatcherConfig::default());
    let turn = s.encoder.turns.wait(None).unwrap();
    let app = s.app.clone();
    let request =
        tokio::spawn(async move { post_json_uri(&app, "/v1/chat/completions", one_body()).await });
    until("it waits to encode", || s.encoder.turns.waiting() == 1).await;
    assert_eq!(s.batcher.stats().queue_depth, 1);
    drop(turn);
    let (status, body) = request.await.unwrap();
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], s.want, "{body}");
    assert_eq!(s.batcher.stats().queue_depth, 0);
}

/// A client that leaves while its image waits for the encoder gives its
/// place in both lines back, with the encoder still busy.
///
/// Sabotage: drop the `on_cancel` hook from `EncodeTurns::wait`; it waits
/// on.
#[tokio::test]
async fn a_client_that_leaves_while_waiting_to_encode_frees_its_slot() {
    let s = served_by(ONE, BatcherConfig::default());
    let turn = s.encoder.turns.wait(None).unwrap();
    let app = s.app.clone();
    let request =
        tokio::spawn(async move { post_json_uri(&app, "/v1/chat/completions", one_body()).await });
    until("it waits to encode", || s.encoder.turns.waiting() == 1).await;
    request.abort();
    let left = tokio::time::timeout(
        Duration::from_secs(30),
        until("its slot is free", || {
            s.encoder.turns.waiting() == 0 && s.batcher.stats().queue_depth == 0
        }),
    )
    .await;
    drop(turn);
    left.expect("it still waits");
}

/// Whatever ends an encode gives the queue slot back: a cancel between
/// two tiles, an encoder's error and a panic in it.
///
/// Sabotage: do not release in `QueueSlot::drop`; red.
#[test]
fn an_encode_that_ends_early_gives_the_queue_slot_back() {
    use crate::media::encode::in_turn;
    use frink_models::mmproj::cursor::CacheRows;

    let s = served_by(ONE, BatcherConfig::default());
    let depth = || s.batcher.stats().queue_depth;
    let seat = || s.batcher.reserve(CacheRows(5), true, 4, 1).unwrap();
    let turns = &s.encoder.turns;

    let token = crate::cancel::CancelToken::new();
    let ended = in_turn(turns, seat(), Some(&token), |stopped| {
        assert_eq!(depth(), 1, "held through the encode");
        assert!(!stopped());
        token.cancel();
        assert!(stopped());
        Err(MmprojError::Stopped)
    });
    assert!(matches!(ended, Ok(None)));
    assert_eq!(depth(), 0, "after a cancel");

    let ended = in_turn(turns, seat(), None, |_| {
        Err(MmprojError::Device("gone".into()))
    });
    assert!(matches!(ended, Err(DecodeError::Unsupported(_))));
    assert_eq!(depth(), 0, "after an error");

    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        in_turn(turns, seat(), None, |_| panic!("the encoder"))
    }));
    assert!(ended.is_err());
    assert_eq!(depth(), 0, "after a panic");
    assert!(turns.wait(None).is_some(), "and the encoder's turn");
}

/// libmtmd's 32 tokens for every golden, whatever the slice: one that
/// cuts every image, one that cuts some, and one that cuts none.
///
/// Sabotage: take the rows for the position in `PrefillState::step_chunk`
/// (`self.run.at().rows.0`); the M-RoPE cases go wrong. Give a non-causal
/// image the tick's budget (`ChunkRun::next`); Gemma 3's goes wrong.
#[tokio::test]
async fn every_golden_is_answered_by_the_batch_scheduler() {
    for case in [
        ONE, TWO, GEMMA3, PIXTRAL, LLAVA, LLAVA16, IDEFICS3, INTERNVL, MINICPMV, QWEN3VLMOE,
    ] {
        for chunk in [3, 7, 512] {
            every_route_of(batched_app(case, chunk), case).await;
        }
    }
}

/// The same on Metal: the image's rows are computed on the device and
/// the batched decode attends to them on the host.
///
/// Sabotage: `host_kv` false in `PrefillState::step_chunk`; red.
#[cfg(feature = "metal")]
#[tokio::test]
#[ignore = "needs an Apple Metal GPU"]
async fn on_metal_every_golden_is_answered_by_the_batch_scheduler() {
    if !metal_on() {
        return;
    }
    let before = frink_metal::metal_encode_stats().dispatches;
    for case in [
        ONE, TWO, GEMMA3, PIXTRAL, LLAVA, LLAVA16, IDEFICS3, INTERNVL, MINICPMV, QWEN3VLMOE,
    ] {
        for chunk in [3, 7, 512] {
            every_route_of(batched_app(case, chunk), case).await;
        }
    }
    assert!(
        frink_metal::metal_encode_stats().dispatches > before,
        "no Metal dispatch was encoded, so this run proves nothing about Metal"
    );
}

/// A request cancelled before its image is encoded answers `cancelled`
/// without encoding it, and never reaches the batcher.
///
/// Sabotage: drop the `stopped()` question from `encode_chunks`; the
/// chunks come back.
#[test]
fn a_cancelled_requests_image_is_not_encoded() {
    let (mut state, _) = state_with(ONE, CONTENT, None);
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let model = Arc::clone(active.generative().unwrap());
    let (prompt, _, rows) = golden(ONE);
    let png = std::fs::read(fixture("images/large.png")).unwrap();
    let media = RequestMedia::new(
        "<__media__>".into(),
        vec![LoadedImage::decode(&png).unwrap()],
    );
    let rendered = RenderedPrompt::new(prompt, 0).with_media(Some(media));
    let token = crate::cancel::CancelToken::new();
    let ask = || {
        let prompt = Prompt::Chat(&rendered);
        crate::media::prompt_chunks(&model, prompt, Some(&token), |_| {
            Ok(((), Default::default()))
        })
        .unwrap()
    };
    assert!(matches!(ask(), crate::media::ImagePrompt::Ready(..)));
    token.cancel();
    match ask() {
        crate::media::ImagePrompt::Cancelled { rows: told } => assert_eq!(told, rows),
        _ => panic!("the image was encoded for a request already cancelled"),
    }
}
