use super::*;
use crate::engine_serve_tests::undrafted;
use crate::tests::{post_json_uri, test_app_with_state, test_model_full_byte_vocab, test_state};
use crate::{Loaded, Model, ResponseCache};
use frink_api::routes::{ADMIN_EXPERTS, SLEEP, V1_COMPLETIONS};
use futures_util::StreamExt;
use tower::ServiceExt;

type Body = axum::body::BodyDataStream;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../frink-models/tests/fixtures/{name}_tiny.gguf"))
}

fn active(model: Arc<Model>) -> Arc<ActiveModel> {
    Arc::new(ActiveModel {
        load: LoadId::next(),
        id: None,
        loaded: Loaded::Generative(model),
        batcher: None,
        ceiling: None,
        checkpoint_path: Some(fixture("qwen4exp_q8")),
        sampling: Default::default(),
    })
}

/// A model that routes, its experts resident or streamed.
fn model(budget: Option<u64>) -> Arc<Model> {
    let path = fixture("qwen4exp_q8");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let path = path.to_str().unwrap();
    let mut loaded = crate::model::load_qwen4exp_checkpoint(path, &file, budget).unwrap();
    // An answer runs its length.
    loaded.stop_tokens = frink_models::tokenizer::StopTokens::from_eos(None);
    Arc::new(undrafted(loaded))
}

fn routed(budget: Option<u64>) -> Arc<AppState> {
    let none_cached = ResponseCache::new(4, Duration::ZERO);
    let state = test_state(test_model_full_byte_vocab(), none_cached);
    state.swap_active(Some(active(model(budget))));
    Arc::new(state)
}

async fn get(state: &Arc<AppState>, query: &str) -> Response {
    let request = axum::http::Request::builder()
        .uri(format!("{ADMIN_EXPERTS}{query}"))
        .body(axum::body::Body::empty())
        .unwrap();
    let app = test_app_with_state(Arc::clone(state));
    app.oneshot(request).await.unwrap()
}

async fn json(response: Response) -> (u16, serde_json::Value) {
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20);
    let bytes = tokio::time::timeout(Duration::from_secs(10), bytes).await;
    let bytes = bytes.expect("an answer that ends").unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn open(state: &Arc<AppState>) -> Body {
    let response = get(state, "?stream=true").await;
    assert_eq!(response.status(), 200);
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    response.into_body().into_data_stream()
}

/// The next event, or `None` at the end of the answer.
async fn next(body: &mut Body) -> Option<ExpertsEvent> {
    let wait = tokio::time::timeout(Duration::from_secs(10), body.next());
    let bytes = wait.await.expect("an event in time")?.unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    let data = text.strip_prefix("data: ").expect("a data frame");
    Some(serde_json::from_str(data.trim()).unwrap())
}

async fn first(body: &mut Body) -> ExpertsView {
    match next(body).await {
        Some(ExpertsEvent::View(view)) => view,
        other => panic!("{other:?}"),
    }
}

async fn answer(state: &Arc<AppState>, prompt: &str, n: usize) -> serde_json::Value {
    let ask = serde_json::json!({"prompt": prompt, "max_tokens": n, "temperature": 0.0});
    let app = test_app_with_state(Arc::clone(state));
    let (status, body) = post_json_uri(&app, V1_COMPLETIONS, ask).await;
    assert_eq!(status, 200, "{body}");
    body["choices"][0]["text"].clone()
}

/// Applies `change` to what the view said.
fn apply(view: &mut ExpertsView, change: ExpertsChange) {
    for (l, pairs) in change.uses {
        for pair in pairs.chunks(2) {
            view.layers[l].uses[pair[0] as usize] += pair[1];
        }
    }
    let Some(store) = &mut view.store else { return };
    store.counters = change.counters.unwrap_or(store.counters);
    if let Some(held) = change.held {
        let told = store.held.get_or_insert_with(Default::default);
        for (l, map) in held.layers {
            told.layers.retain(|(at, _)| *at != l);
            told.layers.push((l, map));
        }
        told.layers.sort_unstable();
        told.bytes = held.bytes;
        told.reading = held.reading;
    }
}

/// A client that adds the changes up has what a client that asks afterwards
/// is given: every use, the store's counters and the experts it holds. The
/// text is the one nobody watched.
#[tokio::test]
async fn the_changes_add_up_to_the_view() {
    for budget in [None, Some(1 << 14)] {
        let unseen = answer(&routed(budget), "hi", 12).await;
        let state = routed(budget);
        let mut body = open(&state).await;
        let mut seen = first(&mut body).await;
        assert!(seen.layers.iter().all(|l| l.uses.iter().sum::<u64>() == 0));
        assert_eq!(seen.store.is_some(), budget.is_some());
        let mut now = seen.clone();
        // More than one, so that experts take the place of others.
        for prompt in ["hi", "what now?", "x", "and then some more"] {
            let text = answer(&state, prompt, 12).await;
            assert!(
                prompt != "hi" || text == unseen,
                "watching changed the text"
            );
            now = serde_json::from_value(json(get(&state, "").await).await.1).unwrap();
            assert!(now.layers.iter().any(|l| l.uses.iter().any(|&n| n > 0)));
            while seen != now {
                match next(&mut body).await {
                    Some(ExpertsEvent::Change(change)) => apply(&mut seen, change),
                    other => panic!("{other:?} before {seen:?} was {now:?}"),
                }
            }
        }
        for l in &now.layers {
            assert_eq!(l.uses.iter().sum::<u64>() % l.used as u64, 0);
            assert!(!l.partial);
        }
        let file = std::fs::metadata(fixture("qwen4exp_q8")).unwrap().len();
        assert_eq!(now.file_bytes, Some(file));
        if let Some(store) = now.store {
            let held = store.held.expect("nobody else has the store");
            assert!(store.counters.bytes_read > 0 && held.bytes > 0);
            assert!(held.bytes <= store.budget_bytes && store.budget_bytes < store.experts_bytes);
            let maps = held.layers.iter().flat_map(|(_, map)| map.chars());
            let on: u32 = maps.map(|c| c.to_digit(16).unwrap().count_ones()).sum();
            let experts: usize = now.layers.iter().map(|l| l.experts).sum();
            assert_eq!(
                held.bytes * experts as u64,
                store.experts_bytes * u64::from(on),
                "the bitmaps show as many experts as the bytes hold"
            );
        }
    }
}

/// Each way a stream can lose its model names itself, is the last event,
/// and leaves neither a watcher nor anything of the model behind.
#[tokio::test]
async fn a_stream_ends_with_its_model_and_says_why() {
    for (budget, why) in [
        (None, ExpertsEnd::Unloaded),
        (Some(1 << 14), ExpertsEnd::Unloaded),
        (None, ExpertsEnd::Swapped),
        (None, ExpertsEnd::Asleep),
        (None, ExpertsEnd::Shutdown),
    ] {
        let state = routed(budget);
        let map = state
            .active()
            .unwrap()
            .generative_opt()
            .unwrap()
            .expert_map();
        let counts = map.layers[0].counts.clone();
        let store = map.store.as_ref().map(Arc::downgrade);
        drop(map);
        let gone = Arc::downgrade(state.active().unwrap().generative_opt().unwrap());
        let mut body = open(&state).await;
        first(&mut body).await;
        match why {
            ExpertsEnd::Unloaded => drop(state.swap_active(None)),
            ExpertsEnd::Swapped => drop(state.swap_active(Some(active(model(None))))),
            ExpertsEnd::Asleep => {
                let app = test_app_with_state(Arc::clone(&state));
                let (status, body) = post_json_uri(&app, SLEEP, serde_json::json!({})).await;
                assert_eq!(status, 200, "{body}");
            }
            ExpertsEnd::Shutdown => state.expert_watchers.close(),
        }
        if why != ExpertsEnd::Shutdown {
            assert!(
                gone.upgrade().is_none(),
                "{why:?}: the stream holds the model"
            );
            assert!(store.is_none_or(|s| s.upgrade().is_none()), "and the store");
        }
        assert_eq!(
            next(&mut body).await,
            Some(ExpertsEvent::End { reason: why })
        );
        assert_eq!(next(&mut body).await, None);
        assert_eq!(state.expert_watchers.open.load(Ordering::Relaxed), 0);
        assert!(!counts.is_watched(), "{why:?}");
    }
}

/// A client that goes away gives its place back at once, and so the next
/// one gets in; nine at a time do not.
#[tokio::test]
async fn a_client_that_leaves_makes_room() {
    let state = routed(None);
    let mut open_ones = Vec::new();
    for _ in 0..MAX_WATCHERS {
        open_ones.push(open(&state).await);
    }
    let (status, body) = json(get(&state, "?stream=true").await).await;
    assert_eq!(
        (status, &body["error"]["type"]),
        (429, &"too_many_watchers".into())
    );
    assert_eq!(
        json(get(&state, "").await).await.0,
        200,
        "asking once is free"
    );
    open_ones.pop();
    drop(open(&state).await);
    drop(open_ones);
    let map = state
        .active()
        .unwrap()
        .generative_opt()
        .unwrap()
        .expert_map();
    assert!(!map.layers[0].counts.is_watched());
    assert_eq!(state.expert_watchers.open.load(Ordering::Relaxed), 0);
}

/// A stream nobody reads for a while is not a request the server is busy
/// with, and says so to neither `/health` nor the counters.
#[tokio::test]
async fn looking_on_is_no_activity() {
    let state = routed(None);
    let mut body = open(&state).await;
    first(&mut body).await;
    drop(body);
    assert_eq!(state.requests_total(), 0);
    assert_eq!(state.last_request_age_seconds(), None);
}

/// A model without routed experts is described, and refused by name where
/// there is nothing to follow; so is a server without a model.
#[tokio::test]
async fn a_dense_model_gets_a_plain_answer() {
    let cache = || ResponseCache::new(4, Duration::from_secs(60));
    let state = Arc::new(test_state(test_model_full_byte_vocab(), cache()));
    let (status, body) = json(get(&state, "").await).await;
    assert_eq!((status, &body["layers"]), (200, &serde_json::json!([])));
    assert_eq!(body["store"], serde_json::Value::Null);
    assert!(body["placement"]["device"].is_string(), "{body}");
    let (status, body) = json(get(&state, "?stream=true").await).await;
    assert_eq!(
        (status, &body["error"]["type"]),
        (409, &"no_routed_experts".into())
    );
    state.swap_active(None);
    let (status, body) = json(get(&state, "?stream=true").await).await;
    assert_eq!(
        (status, &body["error"]["type"]),
        (503, &"model_not_loaded".into())
    );
}

#[tokio::test]
async fn it_asks_for_the_key() {
    let ring = crate::api_keys::KeyRing::parse(Some("sk-one"), None);
    let ring = Arc::new(ring.unwrap().unwrap());
    let layer = axum::middleware::from_fn_with_state(ring, crate::limits::require_api_key);
    let app = test_app_with_state(routed(None)).layer(layer);
    for query in ["", "?stream=true"] {
        for (key, want) in [(None, 401), (Some("Bearer sk-one"), 200)] {
            let mut request = axum::http::Request::builder().uri(format!("{ADMIN_EXPERTS}{query}"));
            if let Some(key) = key {
                request = request.header("authorization", key);
            }
            let request = request.body(axum::body::Body::empty()).unwrap();
            let got = app.clone().oneshot(request).await.unwrap().status();
            assert_eq!(got, want, "{query} {key:?}");
        }
    }
}

#[test]
fn a_bitmap_starts_at_expert_zero() {
    let held = BTreeSet::from([0, 9, 11]);
    assert_eq!(bitmap(&held, 12), "010a");
    assert_eq!(bitmap(&held, 9), "0100", "nothing past the layer's experts");
}
