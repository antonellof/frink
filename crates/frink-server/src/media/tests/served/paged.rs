//! Images on the paged KV store (`FRINK_PAGED_KV_BLOCKS`), on the private
//! loop and the batch scheduler: the goldens, a later turn that starts
//! from the stored image rows, and a prefix evicted between its lookup
//! and its admission.

use super::prefix::{ask, fresh, text, Answer, EVERY};
use super::*;
use crate::generate::{acquire_paged_caches, PagedKvConfig};
use crate::media::ImageEncoder;
use crate::serving::batch::{BatcherConfig, ContinuousBatcher};

struct Paged {
    app: axum::Router,
    want: String,
    config: PagedKvConfig,
    encoder: Arc<ImageEncoder>,
    decoder: Arc<frink_models::Decoder>,
    batcher: Option<ContinuousBatcher>,
}

/// The case's server on a store of `blocks` pages of `page` rows.
fn paged(case: Case, batched: bool, page: usize, blocks: usize) -> Paged {
    let (mut state, want) = state_with(case, CONTENT, None);
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let Model::Gguf(m) = active.generative().unwrap().as_ref() else {
        unreachable!("state_with builds a GGUF model");
    };
    let (decoder, tokenizer) = (Arc::clone(&m.decoder), Arc::clone(&m.tokenizer));
    let encoder = Arc::clone(m.mmproj.as_ref().unwrap());
    let config = PagedKvConfig {
        store: Arc::new(decoder.config.new_paged_kv(page, blocks)),
        queue_wait: Duration::ZERO,
        radix: Some(Arc::new(std::sync::Mutex::new(
            crate::policy::radix::SaltedRadix::new(page),
        ))),
        anchor_token: None,
        slide_interval: 1,
    };
    let batcher = batched.then(|| {
        ContinuousBatcher::spawn_with_config_paged(
            Arc::clone(&decoder),
            Arc::new(move |ids: &[usize]| tokenizer.decode_bytes(ids)),
            BatcherConfig {
                prefill_chunk: 7,
                ..BatcherConfig::default()
            },
            Some(config.clone()),
        )
    });
    Arc::get_mut(active).unwrap().batcher = batcher.clone();
    state.paged_kv = Some(config.clone());
    Paged {
        app: test_app_with_state(Arc::new(state)),
        want,
        config,
        encoder,
        decoder,
        batcher,
    }
}

impl Paged {
    /// A request for every page there is, gone again: the tree gives up
    /// all it holds, and every page must come back.
    ///
    /// Waits for a batched row's pages: its reply is sent before its lease
    /// is dropped.
    async fn evict_all(&self) {
        let total = self.config.store.total_groups();
        let rows = total * self.config.store.read(0).block_size();
        let every_page = || {
            let (d, c) = (&self.decoder, &self.config);
            acquire_paged_caches(d, c, vec![1usize], rows, Default::default()).is_ok()
        };
        until("every page is back", every_page).await;
        assert_eq!(self.config.store.free_groups(), total);
    }

    fn queued(&self) -> usize {
        self.batcher.as_ref().map_or(0, |b| b.stats().queue_depth)
    }
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(std::time::Instant::now() < deadline, "never: {what}");
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

async fn every_golden_on_pages() {
    for batched in [false, true] {
        for case in EVERY {
            let p = paged(case, batched, 4, 512);
            every_route_of((p.app.clone(), p.want.clone()), case).await;
            p.evict_all().await;
            assert_eq!(p.queued(), 0);
        }
    }
}

/// Every route in turn, so the later ones start from the first one's
/// pages.
///
/// Sabotage: give `seed_caches` a cursor of the text layout; the M-RoPE
/// cases go wrong.
#[tokio::test]
async fn every_golden_is_answered_on_the_paged_store() {
    every_golden_on_pages().await;
}

#[cfg(feature = "metal")]
#[tokio::test]
#[ignore = "needs an Apple Metal GPU"]
async fn on_metal_images_are_answered_on_the_paged_store() {
    if !metal_on() {
        return;
    }
    let before = frink_metal::metal_encode_stats().dispatches;
    every_golden_on_pages().await;
    follow_ups().await;
    assert!(
        frink_metal::metal_encode_stats().dispatches > before,
        "no Metal dispatch was encoded, so this run proves nothing about Metal"
    );
}

/// [`ask`] while another holds the encoder: it must need none.
async fn ask_without_encoding(p: &Paged, parts: &[Part], later: &[(&str, &str)]) -> Answer {
    let turn = p.encoder.turns.wait(None).unwrap();
    let answer = tokio::time::timeout(Duration::from_secs(20), ask(&p.app, parts, later)).await;
    // Before the panic: a request stuck behind it would hang the runtime.
    drop(turn);
    answer.expect("an image that is stored was encoded again")
}

async fn follow_ups() {
    for batched in [false, true] {
        for case in EVERY {
            let name = case.golden;
            // Pages of one row end anywhere; pages of four cut images.
            for page in [1, 4] {
                let p = paged(case, batched, page, 2048 / page);
                let first = ask(&p.app, &parts(case), &[]).await;
                assert_eq!((&first.content, first.cached), (&p.want, Some(0)), "{name}");
                let later = [("assistant", first.content.as_str()), ("user", "go on")];
                let alone = fresh(case, &parts(case), &later).await;
                let next = match page {
                    1 => ask_without_encoding(&p, &parts(case), &later).await,
                    _ => ask(&p.app, &parts(case), &later).await,
                };
                assert_eq!(next.content, alone.content, "{name}, pages of {page}");
                assert_eq!(next.rows, alone.rows, "{name}: billed alike");
                let cached = next.cached.unwrap();
                assert_eq!(cached % page as u64, 0);
                if page == 1 {
                    assert!(cached >= first.rows - 1, "{name}: {cached} reused");
                }
                let again = ask(&p.app, &parts(case), &[]).await;
                assert_eq!(again.content, p.want, "{name} again, pages of {page}");
            }
        }
    }
}

/// Sabotage: publish a media prompt under its text ids
/// (`BatchPrompt::stored_as`, `RequestTail::finish`); red.
#[tokio::test]
async fn a_later_turn_starts_from_the_stored_image_rows() {
    follow_ups().await;
}

/// Another picture of the same size finds only the rows before it.
///
/// Sabotage: take the image out of `match_len`'s comparison; the second
/// picture is answered about the first.
#[tokio::test]
async fn another_image_of_the_same_size_shares_only_what_is_before_it() {
    for batched in [false, true] {
        let p = paged(TWO, batched, 1, 2048);
        let with = |name| [text("ab"), Part::Image(name), text("cd")];
        let rgb = ask(&p.app, &with("rgb"), &[]).await;
        let grey = ask(&p.app, &with("grey"), &[]).await;
        assert_eq!(rgb.rows, grey.rows, "the two pictures are the same size");
        assert_ne!(rgb.content, grey.content, "and tell the model apart");
        assert_eq!(grey.content, fresh(TWO, &with("grey"), &[]).await.content);
        assert!(grey.cached > Some(0) && grey.cached < Some(8));
    }
}

/// A prompt that starts from a stored image waits for the encoder with
/// its second one. It pins nothing meanwhile, so the pages can go, and
/// then the first image is encoded too: the same answer, once.
///
/// Sabotage: answer `PrefixEvicted` without the second pass in
/// `run_generation_emit`, or keep only the second pass's chunks in
/// `MediaPrompt::encoded_whole`; red.
#[tokio::test]
async fn a_prefix_evicted_while_its_prompt_waits_is_encoded_after_all() {
    let one = || [text("ab"), Part::Image("tall"), text("cd")];
    let both = || {
        [
            text("ab"),
            Part::Image("tall"),
            text("cd"),
            Part::Image("small"),
            text("ef"),
        ]
    };
    let want = fresh(TWO, &both(), &[]).await.content;
    for batched in [false, true] {
        for evicted in [false, true] {
            let p = paged(TWO, batched, 1, 2048);
            let first = ask(&p.app, &one(), &[]).await;
            let turn = p.encoder.turns.wait(None).unwrap();
            let app = p.app.clone();
            let request = tokio::spawn(async move { ask(&app, &both(), &[]).await });
            until("it waits to encode", || p.encoder.turns.waiting() == 1).await;
            if evicted {
                p.evict_all().await;
            }
            drop(turn);
            let answer = request.await.unwrap();
            assert_eq!(answer.content, want, "batched {batched}, evicted {evicted}");
            if evicted {
                assert_eq!(answer.cached, Some(0));
            } else {
                assert!(answer.cached >= Some(first.rows - 1), "{:?}", answer.cached);
            }
            p.evict_all().await;
            assert_eq!(p.queued(), 0);
        }
    }
}

/// A prompt the whole store could not hold is a 400, of text too, and an
/// image's before it is encoded. It used to be a 503 to retry.
///
/// Sabotage: drop `PagedRoom`'s refusal from `fitted_max_tokens` (the
/// private loop) or `ContinuousBatcher::price`; red.
#[tokio::test]
async fn a_prompt_the_store_could_never_hold_is_refused_for_good() {
    let words = "ab cd ef ".repeat(40);
    for batched in [false, true] {
        let p = paged(TWO, batched, 4, 10);
        let turn = p.encoder.turns.wait(None).unwrap();
        for parts in [parts(TWO), vec![text(&words)]] {
            let content: Vec<_> = parts
                .iter()
                .map(|part| match part {
                    Part::Text(t) => json!({"type": "text", "text": t}),
                    Part::Image(name) => {
                        json!({"type": "image_url", "image_url": {"url": png_data_uri(name)}})
                    }
                })
                .collect();
            let body = json!({"model": "m", "max_tokens": 32, "temperature": 0.0,
                "messages": [{"role": "user", "content": content}]});
            let (status, body) = tokio::time::timeout(
                Duration::from_secs(20),
                post_json_uri(&p.app, "/v1/chat/completions", body),
            )
            .await
            .expect("the refusal waited for the encoder");
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert!(body.to_string().contains("FRINK_PAGED_KV_BLOCKS"), "{body}");
        }
        drop(turn);
        p.evict_all().await;
        assert_eq!(p.queued(), 0);
    }
}
