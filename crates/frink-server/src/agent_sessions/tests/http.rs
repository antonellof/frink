//! The routes as a page meets them.

use axum::{body::Body, http::Request, Router};
use frink_api::agents::AGENT_SECRET_HEADER;
use http_body_util::BodyExt;
use tower::ServiceExt;

use super::*;
use crate::response_cache::ResponseCache;
use crate::tests::{test_app_with_state, test_model_full_byte_vocab, test_state};

const ORIGIN: &str = "http://127.0.0.1:5173";

struct Page {
    app: Router,
    secret: String,
    root: PathBuf,
    sessions: Arc<AgentSessions>,
}

fn page(name: &str, change: impl FnOnce(&mut Settings)) -> Page {
    let (sessions, root) = manager(name, change);
    let sessions = Arc::new(sessions);
    let cache = ResponseCache::new(10, Duration::from_secs(60));
    let mut state = test_state(test_model_full_byte_vocab(), cache);
    state.agents = Some(Arc::clone(&sessions));
    Page {
        app: test_app_with_state(Arc::new(state)),
        secret: sessions.secret.reveal().to_string(),
        root,
        sessions,
    }
}

impl Page {
    fn request(&self, path: &str, body: Option<serde_json::Value>) -> Request<Body> {
        let request = Request::builder()
            .uri(path)
            .header("host", "127.0.0.1:8383")
            .header("origin", ORIGIN)
            .header(AGENT_SECRET_HEADER, &self.secret);
        match body {
            None => request.body(Body::empty()),
            Some(body) => request
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string())),
        }
        .unwrap()
    }

    async fn send(&self, request: Request<Body>) -> (u16, serde_json::Value) {
        let answer = self.app.clone().oneshot(request).await.unwrap();
        let status = answer.status().as_u16();
        let body = answer.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&body).unwrap_or_default())
    }

    async fn post(&self, path: &str, body: serde_json::Value) -> (u16, serde_json::Value) {
        self.send(self.request(path, Some(body))).await
    }

    async fn start(&self, text: &str) -> String {
        let folder = self.root.join("app");
        let ask = serde_json::json!({"agent": "pi", "folder": folder, "text": text});
        let (status, said) = self
            .post(frink_api::routes::ADMIN_AGENT_SESSIONS, ask)
            .await;
        assert_eq!(status, 200, "{said}");
        said["id"].as_str().unwrap().to_string()
    }

    /// The numbers and kinds of the next `n` events, over HTTP.
    async fn follow(
        &self,
        id: &str,
        after: u64,
        last: Option<u64>,
        n: usize,
    ) -> Vec<(u64, String)> {
        let path = format!(
            "{}?after={after}",
            at(frink_api::routes::ADMIN_AGENT_EVENTS, id)
        );
        let mut request = self.request(&path, None);
        if let Some(last) = last {
            let last = last.to_string().parse().unwrap();
            request.headers_mut().insert("last-event-id", last);
        }
        let mut body = self.app.clone().oneshot(request).await.unwrap().into_body();
        let mut text = String::new();
        while text.matches("\n\n").count() < n {
            let frame = tokio::time::timeout(Duration::from_secs(20), body.frame());
            let frame = frame.await.expect("an event").unwrap().unwrap();
            text += std::str::from_utf8(&frame.into_data().unwrap()).unwrap();
        }
        let data = text.lines().filter_map(|l| l.strip_prefix("data: "));
        data.map(|data| {
            let event: serde_json::Value = serde_json::from_str(data).unwrap();
            let kind = event["type"].as_str().unwrap().to_string();
            (event["n"].as_u64().unwrap(), kind)
        })
        .collect()
    }
}

fn at(template: &str, id: &str) -> String {
    template.replace("{session_id}", id)
}

const BELOW: &[&str] = &[
    frink_api::routes::ADMIN_AGENT_MESSAGE,
    frink_api::routes::ADMIN_AGENT_ANSWER,
    frink_api::routes::ADMIN_AGENT_STOP,
    frink_api::routes::ADMIN_AGENT_DELETE,
];

/// Every route, so that one added without the guard is seen here.
#[tokio::test]
async fn no_route_opens_without_the_secret_or_to_another_site() {
    let page = page("closed", |_| {});
    let id = "0".repeat(32);
    let empty = || Some(serde_json::json!({}));
    let mut all = vec![
        (frink_api::routes::ADMIN_AGENT_SESSIONS.to_string(), None),
        (frink_api::routes::ADMIN_AGENT_SESSIONS.to_string(), empty()),
        (at(frink_api::routes::ADMIN_AGENT_EVENTS, &id), None),
    ];
    all.extend(BELOW.iter().map(|route| (at(route, &id), empty())));
    for (path, body) in all {
        for (header, value, kind) in [
            (AGENT_SECRET_HEADER, "", "agents_secret"),
            ("origin", "http://evil.example", "agents_origin"),
            ("host", "evil.example:8383", "agents_host"),
        ] {
            let mut request = page.request(&path, body.clone());
            request.headers_mut().insert(header, value.parse().unwrap());
            let (status, said) = page.send(request).await;
            assert_eq!(
                (status, &said["error"]["type"]),
                (403, &kind.into()),
                "{path}"
            );
        }
        let (status, said) = page.send(page.request(&path, body)).await;
        assert_ne!(status, 403, "{path}: {said}");
    }
}

#[tokio::test]
async fn a_server_without_the_option_says_how_to_turn_it_on() {
    let cache = ResponseCache::new(10, Duration::from_secs(60));
    let state = test_state(test_model_full_byte_vocab(), cache);
    let request = Request::builder()
        .uri(frink_api::routes::ADMIN_AGENT_SESSIONS)
        .body(Body::empty())
        .unwrap();
    let app = test_app_with_state(Arc::new(state));
    let answer = app.oneshot(request).await.unwrap();
    assert_eq!(answer.status(), 404);
    let body = answer.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&body).contains("--agent-dir"));
}

#[tokio::test]
async fn a_page_follows_answers_stops_and_deletes() {
    let page = page("routes", |_| {});
    let id = page.start("RUN").await;
    let kinds = page.follow(&id, 0, None, 4).await;
    let wanted = ["user", "started", "tool_started", "asked"];
    let wanted: Vec<_> = (1..).zip(wanted.map(str::to_string)).collect();
    assert_eq!(kinds, wanted);
    assert_eq!(page.follow(&id, 2, None, 2).await, wanted[2..]);
    // A browser that connects again asks for the same address.
    assert_eq!(page.follow(&id, 0, Some(3), 1).await, wanted[3..]);

    let (_, list) = page
        .send(page.request(frink_api::routes::ADMIN_AGENT_SESSIONS, None))
        .await;
    assert_eq!(list["sessions"][0]["state"], "waiting");
    assert_eq!(list["agents"][0]["installed"], true);
    // What the page says of how long a question waits.
    let bounds = &page.sessions.bounds;
    for (said, is) in [
        ("answer_within_ms", bounds.answer_within),
        ("page_within_ms", bounds.page_within),
    ] {
        assert_eq!(list[said], is.as_millis() as u64, "{said}");
    }

    let answer = at(frink_api::routes::ADMIN_AGENT_ANSWER, &id);
    // There is no "always".
    for bad in [
        serde_json::json!({"ask": "x"}),
        serde_json::json!({"ask": "x", "yes": "true"}),
        serde_json::json!({"ask": "x", "yes": true, "always": true}),
    ] {
        assert_eq!(page.post(&answer, bad).await.0, 422);
    }
    let history = page.sessions.session(&id).unwrap().history().unwrap();
    let lines = history.read(0, history.end()).unwrap().concat();
    let ask = lines.split("\"asked\",\"ask\":{\"id\":\"").nth(1).unwrap();
    let ask = serde_json::json!({"ask": &ask[..32], "yes": false});
    assert_eq!(page.post(&answer, ask.clone()).await.0, 200);
    assert_eq!(page.post(&answer, ask).await.0, 409);
    assert_eq!(page.follow(&id, 5, None, 1).await[0].1, "turn_ended");

    let empty = serde_json::json!({});
    let delete = at(frink_api::routes::ADMIN_AGENT_DELETE, &id);
    assert_eq!(page.post(&delete, empty.clone()).await.0, 409, "it runs");
    let stop = at(frink_api::routes::ADMIN_AGENT_STOP, &id);
    assert_eq!(page.post(&stop, empty.clone()).await.0, 200);
    assert_eq!(page.follow(&id, 6, None, 1).await[0].1, "ended");
    assert_eq!(page.post(&delete, empty.clone()).await.0, 200);
    assert_eq!(page.post(&delete, empty).await.0, 404);
}

/// As `run` puts it around the routes: the key and the secret are both
/// wanted, and an agent's own word opens its model and nothing else.
#[tokio::test]
async fn with_a_key_both_are_needed_and_a_guest_gets_the_model_alone() {
    let keys = Arc::new(KeyRing::parse(Some("k"), None).unwrap().unwrap());
    let mut page = page("keys", |s| s.keys = Some(Arc::clone(&keys)));
    let guard =
        axum::middleware::from_fn_with_state(Arc::clone(&keys), crate::limits::require_api_key);
    page.app = page.app.route_layer(guard);
    let guest = keys.admit_guest("word".into());
    let sessions = frink_api::routes::ADMIN_AGENT_SESSIONS;
    let get = |path: &str, key: Option<&str>, secret: bool| {
        let mut request = page.request(path, None);
        if let Some(key) = key {
            let key = format!("Bearer {key}").parse().unwrap();
            request.headers_mut().insert("authorization", key);
        }
        if !secret {
            request.headers_mut().remove(AGENT_SECRET_HEADER);
        }
        page.send(request)
    };
    assert_eq!(get(sessions, None, true).await.0, 401);
    assert_eq!(get(sessions, Some("k"), false).await.0, 403);
    assert_eq!(get(sessions, Some("k"), true).await.0, 200);
    assert_eq!(get(sessions, Some("word"), true).await.0, 401);
    let models = frink_api::routes::V1_MODELS;
    assert_eq!(get(models, Some("word"), false).await.0, 200);
    for (path, wanted) in [
        ("/v1/messages/count_tokens", 400),
        ("/v1/messages", 400),
        // It gets as far as that route's own check.
        ("/admin/agents/sessions/x/ask", 403),
        ("/admin/agents/sessions/x/answer", 401),
        ("/admin/models/load", 401),
    ] {
        let mut request = page.request(path, Some(serde_json::json!({})));
        let key = "Bearer word".parse().unwrap();
        request.headers_mut().insert("authorization", key);
        assert_eq!(page.send(request).await.0, wanted, "{path}");
    }
    for closed in ["/admin/models", "/metrics", "/v1/stats", "/v1/requests"] {
        assert_eq!(get(closed, Some("word"), true).await.0, 401, "{closed}");
    }
    drop(guest);
    assert_eq!(get(models, Some("word"), false).await.0, 401);
}

#[tokio::test]
async fn an_agent_does_not_get_ahead_of_the_servers_keys() {
    let keys = Arc::new(KeyRing::parse(Some("k,l"), Some("5,")).unwrap().unwrap());
    let cache = ResponseCache::new(10, Duration::from_secs(60));
    let mut state = test_state(test_model_full_byte_vocab(), cache);
    state.api_keys = Some(Arc::clone(&keys));
    let app = test_app_with_state(Arc::new(state));
    let _guest = keys.admit_guest("word".into());
    let ask = async |key: &str, priority: i32| {
        let body = serde_json::json!({"model": "test-model", "max_tokens": 1,
            "messages": [{"role": "user", "content": "a"}], "priority": priority});
        let request = Request::post(frink_api::routes::V1_CHAT_COMPLETIONS)
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {key}"))
            .body(Body::from(body.to_string()))
            .unwrap();
        let answer = app.clone().oneshot(request).await.unwrap();
        let status = answer.status().as_u16();
        let body = answer.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&body).into_owned())
    };
    let (status, said) = ask("word", 999_999).await;
    assert!(status == 400 && said.contains("at most 5"), "{said}");
    for (key, priority) in [("word", 5), ("l", 999_999)] {
        let (status, said) = ask(key, priority).await;
        assert_eq!(status, 200, "{said}");
    }
}

#[tokio::test]
async fn only_so_many_pages_follow_one_session() {
    let page = page("followers", |s| s.bounds.followers = 2);
    let id = page.start("Hello").await;
    let path = at(frink_api::routes::ADMIN_AGENT_EVENTS, &id);
    let open = || page.app.clone().oneshot(page.request(&path, None));
    let (one, _two) = (open().await.unwrap(), open().await.unwrap());
    assert_eq!(open().await.unwrap().status(), 429);
    drop(one);
    assert_eq!(open().await.unwrap().status(), 200);
}
