use super::*;
use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "frink_conversations_{tag}_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::remove_file(&dir).ok();
        TempDir(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).ok();
        std::fs::remove_file(&self.0).ok();
    }
}

fn store(dir: &TempDir) -> Arc<ConversationStore> {
    Arc::new(ConversationStore::open(dir.0.clone()))
}

/// The concrete paths, spelled the way a client would build them.
///
/// Here rather than beside the constants because nothing in the
/// server itself ever needs a concrete conversation path -- it
/// mounts templates. `frink_api::routes` grows the published
/// `v1_conversation()` when a Rust client needs one; until then a
/// helper no caller uses is a promise with nobody to keep it.
fn conversation_path(id: &str) -> String {
    CONVERSATION.replace("{conversation_id}", id)
}

fn conversation_delete_path(id: &str) -> String {
    CONVERSATION_DELETE.replace("{conversation_id}", id)
}

fn msg(id: &str, parent: Option<&str>, role: &str, content: &str) -> NewMessage {
    NewMessage {
        id: id.to_string(),
        parent_id: parent.map(str::to_string),
        role: role.to_string(),
        content: content.to_string(),
        reasoning_content: None,
        reasoning_ms: None,
        metadata: None,
    }
}

fn created(messages: Vec<NewMessage>) -> CreateRequest {
    CreateRequest {
        messages,
        ..Default::default()
    }
}

// -----------------------------------------------------------------
// The store
// -----------------------------------------------------------------

#[test]
fn a_created_conversation_is_readable_and_has_a_server_minted_id() {
    let dir = TempDir::new("create");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "hello")]))
        .unwrap();
    assert!(is_conversation_id(&conversation.id), "{}", conversation.id);
    assert_eq!(store.get(&conversation.id).unwrap(), conversation);
    assert_eq!(conversation.messages[0].role, "user");
}

#[test]
fn the_store_survives_a_restart() {
    let dir = TempDir::new("restart");
    let id = {
        let store = store(&dir);
        store
            .create(created(vec![msg("m1", None, "user", "remember me")]))
            .unwrap()
            .id
    };
    // A fresh store over the same directory: this is what a server
    // restart looks like, and it is the entire point of storing the
    // transcript here rather than in a browser.
    let reopened = store(&dir);
    let conversation = reopened.get(&id).unwrap();
    assert_eq!(conversation.messages[0].content, "remember me");
    assert_eq!(reopened.list("").len(), 1);
}

#[test]
fn a_branch_keeps_both_answers() {
    let dir = TempDir::new("branch");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![
            msg("u1", None, "user", "hi"),
            msg("a1", Some("u1"), "assistant", "first answer"),
        ]))
        .unwrap();
    // Regenerate: a second assistant node under the same parent.
    let updated = store
        .update(
            &conversation.id,
            UpdateRequest {
                append: vec![msg("a2", Some("u1"), "assistant", "second answer")],
                head_id: Some("a2".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(updated.messages.len(), 3);
    assert_eq!(updated.head_id.as_deref(), Some("a2"));
    assert!(
        updated.messages.iter().any(|m| m.content == "first answer"),
        "regenerating must branch, not overwrite"
    );
}

#[test]
fn a_dangling_parent_is_refused_rather_than_stored() {
    let dir = TempDir::new("dangling");
    let store = store(&dir);
    let err = store
        .create(created(vec![msg("a1", Some("nobody"), "assistant", "x")]))
        .unwrap_err();
    assert!(matches!(
        err,
        StoreError::Invalid {
            code: "unknown_parent",
            ..
        }
    ));
}

#[test]
fn a_batch_can_carry_a_parent_and_its_child() {
    let dir = TempDir::new("batch");
    let store = store(&dir);
    // One turn is two nodes, and the client sends them together.
    let conversation = store
        .create(created(vec![
            msg("u1", None, "user", "hi"),
            msg("a1", Some("u1"), "assistant", "hello"),
        ]))
        .unwrap();
    assert_eq!(conversation.messages.len(), 2);
}

#[test]
fn a_bad_message_leaves_the_whole_batch_unstored() {
    let dir = TempDir::new("atomic");
    let store = store(&dir);
    let conversation = store.create(CreateRequest::default()).unwrap();
    let err = store
        .update(
            &conversation.id,
            UpdateRequest {
                append: vec![
                    msg("u1", None, "user", "kept?"),
                    msg("a1", Some("ghost"), "assistant", "no"),
                ],
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(err, StoreError::Invalid { .. }));
    assert!(
        store.get(&conversation.id).unwrap().messages.is_empty(),
        "half a batch would make the client diff to find out what landed"
    );
}

#[test]
fn a_duplicate_message_id_is_refused_because_appending_is_not_updating() {
    let dir = TempDir::new("dupe");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "one")]))
        .unwrap();
    let err = store
        .update(
            &conversation.id,
            UpdateRequest {
                append: vec![msg("m1", None, "user", "two")],
                ..Default::default()
            },
        )
        .unwrap_err();
    assert!(matches!(
        err,
        StoreError::Invalid {
            code: "duplicate_message_id",
            ..
        }
    ));
    assert_eq!(
        store.get(&conversation.id).unwrap().messages[0].content,
        "one"
    );
}

#[test]
fn an_unknown_head_is_refused() {
    let dir = TempDir::new("head");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "one")]))
        .unwrap();
    assert!(store
        .update(
            &conversation.id,
            UpdateRequest {
                head_id: Some("elsewhere".into()),
                ..Default::default()
            },
        )
        .is_err());
}

#[test]
fn a_role_this_server_cannot_replay_is_refused() {
    let dir = TempDir::new("role");
    let store = store(&dir);
    let err = store
        .create(created(vec![msg("m1", None, "tool", "{}")]))
        .unwrap_err();
    assert!(matches!(
        err,
        StoreError::Invalid {
            code: "unsupported_role",
            ..
        }
    ));
}

#[test]
fn the_server_stamps_the_time_and_the_client_cannot() {
    let dir = TempDir::new("time");
    let store = store(&dir);
    // `NewMessage` has no `created_at` field at all, so a client
    // cannot state one; this asserts the value that comes back is a
    // real clock reading rather than a zero default.
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "hi")]))
        .unwrap();
    assert!(conversation.messages[0].created_at > 1_700_000_000);
}

#[test]
fn an_untitled_conversation_takes_its_first_user_line() {
    let dir = TempDir::new("title");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg(
            "m1",
            None,
            "user",
            "  what   is a  \n gguf file? ",
        )]))
        .unwrap();
    assert_eq!(conversation.title.as_deref(), Some("what is a gguf file?"));
}

#[test]
fn a_long_title_is_cut_on_a_character_boundary() {
    // Byte slicing here would panic rather than truncate, and a
    // title is where a multi-byte character is most likely.
    let long = "é".repeat(DERIVED_TITLE_CHARS + 10);
    let cut = messages::truncate_chars(&long, DERIVED_TITLE_CHARS);
    assert_eq!(cut.chars().count(), DERIVED_TITLE_CHARS + 1);
    assert!(cut.ends_with('…'));
}

#[test]
fn an_explicit_title_wins_over_the_derived_one() {
    let dir = TempDir::new("explicit");
    let store = store(&dir);
    let conversation = store
        .create(CreateRequest {
            title: Some("Kernels".into()),
            messages: vec![msg("m1", None, "user", "unrelated question")],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(conversation.title.as_deref(), Some("Kernels"));
}

#[test]
fn an_empty_update_does_not_rewrite_the_conversation() {
    let dir = TempDir::new("noop");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "hi")]))
        .unwrap();
    let again = store
        .update(&conversation.id, UpdateRequest::default())
        .unwrap();
    // A polling client must not reorder the list on every tick.
    assert_eq!(again.updated_at, conversation.updated_at);
}

#[test]
fn delete_removes_the_file_as_well_as_the_entry() {
    let dir = TempDir::new("delete");
    let store = store(&dir);
    let conversation = store
        .create(created(vec![msg("m1", None, "user", "hi")]))
        .unwrap();
    let path = dir.0.join(format!("{}.json", conversation.id));
    assert!(path.exists());
    store.delete(&conversation.id).unwrap();
    assert!(!path.exists());
    assert!(matches!(
        store.get(&conversation.id),
        Err(StoreError::NotFound)
    ));
    assert!(store.list("").is_empty());
}

#[test]
fn nothing_is_evicted_when_the_store_is_full() {
    let dir = TempDir::new("full");
    let store = store(&dir);
    for _ in 0..MAX_CONVERSATIONS {
        store.create(CreateRequest::default()).unwrap();
    }
    let err = store.create(CreateRequest::default()).unwrap_err();
    assert!(matches!(err, StoreError::Full(_)));
    // The refusal is the point: a store that made room by dropping
    // the oldest conversation is the bug this module exists to
    // avoid, and it would be invisible from here.
    assert_eq!(store.list("").len(), MAX_CONVERSATIONS);
}

#[test]
fn an_oversized_message_is_refused() {
    let dir = TempDir::new("big");
    let store = store(&dir);
    let err = store
        .create(created(vec![msg(
            "m1",
            None,
            "user",
            &"x".repeat(MAX_CONTENT_BYTES + 1),
        )]))
        .unwrap_err();
    assert!(matches!(
        err,
        StoreError::TooLarge {
            code: "message_too_large",
            ..
        }
    ));
}

#[test]
fn a_failed_write_is_not_reported_as_a_stored_conversation() {
    let dir = TempDir::new("unwritable");
    // A plain file where the store wants a directory: `create_dir_all`
    // fails, so `persist` fails, so nothing may be committed.
    std::fs::write(&dir.0, b"not a directory").unwrap();
    let store = store(&dir);
    let err = store
        .create(created(vec![msg("m1", None, "user", "hi")]))
        .unwrap_err();
    assert!(matches!(err, StoreError::Io(_)), "{err:?}");
    assert!(
        store.list("").is_empty(),
        "memory must not hold a conversation that never reached disk"
    );
}

/// The defect: an R1 answer cut off inside its thought is ALL
/// `reasoning_content`, and a store with no such field kept an
/// empty assistant turn. The thought now survives a restart, and
/// an empty one is stored as nothing rather than as `""`.
#[test]
fn a_chain_of_thought_survives_a_restart_beside_its_answer() {
    let dir = TempDir::new("reasoning");
    let id = {
        let store = store(&dir);
        let mut thought = msg("a1", Some("u1"), "assistant", "");
        thought.reasoning_content = Some("Let me think about".to_string());
        let mut blank = msg("a2", Some("a1"), "assistant", "answer");
        blank.reasoning_content = Some(String::new());
        store
            .create(created(vec![
                msg("u1", None, "user", "why"),
                thought,
                blank,
            ]))
            .unwrap()
            .id
    };
    let conversation = store(&dir).get(&id).unwrap();
    assert_eq!(
        conversation.messages[1].reasoning_content.as_deref(),
        Some("Let me think about")
    );
    assert_eq!(conversation.messages[1].content, "");
    assert_eq!(
        conversation.messages[2].reasoning_content, None,
        "an empty thought is no thought"
    );
    let on_disk = std::fs::read_to_string(dir.0.join(format!("{id}.json"))).unwrap();
    assert_eq!(
        on_disk.matches("reasoning_content").count(),
        1,
        "the key is written only where there is a thought: {on_disk}"
    );
}

/// The thought's clock is stored beside the thought and only there:
/// a `reasoning_ms` on a turn with no `reasoning_content` is dropped
/// on append rather than stored, and the key is written only where
/// there is a duration.
#[test]
fn a_thoughts_duration_survives_a_restart_and_never_without_a_thought() {
    let dir = TempDir::new("reasoning-ms");
    let id = {
        let store = store(&dir);
        let mut timed = msg("a1", Some("u1"), "assistant", "answer");
        timed.reasoning_content = Some("Let me think".to_string());
        timed.reasoning_ms = Some(15_250);
        let mut untimed = msg("a2", Some("a1"), "assistant", "again");
        untimed.reasoning_content = Some("Hmm".to_string());
        let mut thoughtless = msg("a3", Some("a2"), "assistant", "plain");
        thoughtless.reasoning_ms = Some(3_000);
        let mut blank = msg("a4", Some("a3"), "assistant", "blank");
        blank.reasoning_content = Some(String::new());
        blank.reasoning_ms = Some(4_000);
        store
            .create(created(vec![
                msg("u1", None, "user", "why"),
                timed,
                untimed,
                thoughtless,
                blank,
            ]))
            .unwrap()
            .id
    };
    let conversation = store(&dir).get(&id).unwrap();
    assert_eq!(conversation.messages[1].reasoning_ms, Some(15_250));
    assert_eq!(conversation.messages[2].reasoning_ms, None);
    assert_eq!(
        conversation.messages[3].reasoning_ms, None,
        "a duration with no thought beside it is a number about nothing"
    );
    assert_eq!(
        conversation.messages[4].reasoning_ms, None,
        "an empty thought is no thought, so it has no duration either"
    );
    let on_disk = std::fs::read_to_string(dir.0.join(format!("{id}.json"))).unwrap();
    assert_eq!(
        on_disk.matches("reasoning_ms").count(),
        1,
        "the key is written only where there is a duration: {on_disk}"
    );
}

/// A file written before the field existed carries no
/// `reasoning_content` at all, and must load as it did then.
#[test]
fn a_record_from_before_reasoning_was_stored_loads_unchanged() {
    let dir = TempDir::new("pre-reasoning");
    std::fs::create_dir_all(&dir.0).unwrap();
    std::fs::write(
            dir.0.join("conv_0000000000000000.json"),
            br#"{"id":"conv_0000000000000000","created_at":1,"updated_at":1,"head_id":"a1",
                "messages":[{"id":"u1","parent_id":null,"role":"user","content":"hi","created_at":1},
                {"id":"a1","parent_id":"u1","role":"assistant","content":"hello","created_at":1}]}"#,
        )
        .unwrap();
    let conversation = store(&dir).get("conv_0000000000000000").unwrap();
    assert_eq!(conversation.messages.len(), 2);
    assert_eq!(conversation.messages[1].content, "hello");
    assert_eq!(conversation.messages[1].reasoning_content, None);
    assert_eq!(conversation.messages[1].reasoning_ms, None);
}

#[test]
fn an_oversized_thought_is_refused_like_an_oversized_answer() {
    let dir = TempDir::new("big-thought");
    let store = store(&dir);
    let mut thought = msg("m1", None, "assistant", "short");
    thought.reasoning_content = Some("x".repeat(MAX_CONTENT_BYTES + 1));
    let err = store.create(created(vec![thought])).unwrap_err();
    assert!(matches!(
        err,
        StoreError::TooLarge {
            code: "message_too_large",
            ..
        }
    ));
}

#[test]
fn an_unreadable_file_is_skipped_and_left_alone() {
    let dir = TempDir::new("corrupt");
    std::fs::create_dir_all(&dir.0).unwrap();
    let path = dir.0.join("conv_deadbeef.json");
    std::fs::write(&path, b"{ not json").unwrap();
    let store = store(&dir);
    assert!(store.list("").is_empty());
    assert!(
        path.exists(),
        "the bytes stay on disk for a human; nothing here deletes a transcript it could \
             not parse"
    );
}

#[test]
fn a_file_whose_inner_id_disagrees_with_its_name_is_skipped() {
    let dir = TempDir::new("mismatch");
    std::fs::create_dir_all(&dir.0).unwrap();
    std::fs::write(
        dir.0.join("conv_00000000.json"),
        serde_json::to_vec(&Conversation {
            id: "conv_11111111".into(),
            title: None,
            model: None,
            created_at: 1,
            updated_at: 1,
            head_id: None,
            filing: Filing::default(),
            messages: vec![],
        })
        .unwrap(),
    )
    .unwrap();
    assert!(store(&dir).list("").is_empty());
}

#[test]
fn only_server_minted_ids_are_recognised() {
    assert!(is_conversation_id(&next_conversation_id()));
    assert!(!is_conversation_id("conv_../../etc/passwd"));
    assert!(!is_conversation_id("../conv_dead"));
    assert!(!is_conversation_id("conv_"));
    assert!(!is_conversation_id("chatcmpl-1"));
}

#[test]
fn the_list_is_newest_first() {
    let dir = TempDir::new("order");
    let store = store(&dir);
    let a = store.create(CreateRequest::default()).unwrap();
    let b = store.create(CreateRequest::default()).unwrap();
    let ids: Vec<String> = store.list("").into_iter().map(|s| s.id).collect();
    // Same second in a fast test, so the tie-break on id decides --
    // and it must be deterministic rather than map order.
    assert_eq!(ids, vec![b.id, a.id]);
}

#[test]
fn a_summary_is_not_mistakable_for_a_conversation() {
    let dir = TempDir::new("summary");
    let store = store(&dir);
    store
        .create(created(vec![msg("m1", None, "user", "hi")]))
        .unwrap();
    let summary = &store.list("")[0];
    assert_eq!(summary.object, "conversation.summary");
    assert_eq!(summary.message_count, 1);
    let json = serde_json::to_value(summary).unwrap();
    assert!(
        json.get("messages").is_none(),
        "a summary carries no transcript, so it must not be tagged as one"
    );
}

#[test]
fn client_metadata_comes_back_byte_identical() {
    let dir = TempDir::new("metadata");
    let store = store(&dir);
    let custom = json!({ "custom": { "stats": { "line": "TTFT 40 ms" } } });
    let conversation = store
        .create(created(vec![NewMessage {
            metadata: Some(custom.clone()),
            ..msg("m1", None, "assistant", "hi")
        }]))
        .unwrap();
    assert_eq!(conversation.messages[0].metadata, Some(custom.clone()));
    // And across a restart, which is the case that matters: the
    // usage line under an answer is in here.
    let reopened = ConversationStore::open(dir.0.clone());
    assert_eq!(
        reopened.get(&conversation.id).unwrap().messages[0].metadata,
        Some(custom)
    );
}

// -----------------------------------------------------------------
// Routing
// -----------------------------------------------------------------

/// The published templates and the router's patterns must describe
/// the same paths. `lib.rs` has the same walk over its own
/// templates; this is the conversation surface's copy of it, kept
/// beside the constants it checks.
#[test]
fn no_template_reaches_the_router_with_its_braces() {
    for template in [CONVERSATION, CONVERSATION_DELETE] {
        assert!(template.contains('{'), "{template} has no placeholder");
        let mounted = crate::axum_path(template);
        assert!(
            !mounted.contains('{') && !mounted.contains('}'),
            "{template} would be mounted as {mounted}, whose braces axum reads as a \
                 literal segment"
        );
        assert!(mounted.contains(':'), "{template} lost its placeholder");
    }
    assert_eq!(
        crate::axum_path(CONVERSATION),
        "/v1/conversations/:conversation_id"
    );
    assert_eq!(
        conversation_path("conv_1"),
        crate::axum_path(CONVERSATION).replace(":conversation_id", "conv_1")
    );
    assert_eq!(
        conversation_delete_path("conv_1"),
        "/v1/conversations/conv_1/delete"
    );
}

/// The collection route must not swallow the item routes.
#[test]
fn the_item_routes_sit_under_the_collection() {
    assert!(CONVERSATION.starts_with(CONVERSATIONS));
    assert!(CONVERSATION_DELETE.starts_with(CONVERSATION));
    assert!(CONVERSATIONS.starts_with("/v1/"));
}

async fn call(app: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, body)
}

async fn get_path(app: &Router, path: &str) -> (StatusCode, Value) {
    call(
        app,
        Request::builder().uri(path).body(Body::empty()).unwrap(),
    )
    .await
}

async fn post_path(app: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    call(
        app,
        Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap(),
    )
    .await
}

fn test_app(dir: &TempDir) -> Router {
    router_with::<()>(store(dir)).with_state(())
}

#[tokio::test]
async fn the_http_surface_round_trips_a_conversation() {
    let dir = TempDir::new("http");
    let app = test_app(&dir);

    let (status, created) = post_path(
        &app,
        CONVERSATIONS,
        json!({ "messages": [{ "id": "u1", "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["object"], "conversation");
    let id = created["id"].as_str().unwrap().to_string();

    let (status, listed) = get_path(&app, CONVERSATIONS).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["object"], "list");
    assert_eq!(listed["data"][0]["id"], id.as_str());

    let (status, fetched) = get_path(&app, &conversation_path(&id)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["messages"][0]["content"], "hi");

    let (status, updated) = post_path(
        &app,
        &conversation_path(&id),
        json!({
            "append": [
                { "id": "a1", "parent_id": "u1", "role": "assistant", "content": "hello" }
            ],
            "head_id": "a1",
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["head_id"], "a1");
    assert_eq!(updated["messages"].as_array().unwrap().len(), 2);

    let (status, deleted) = post_path(&app, &conversation_delete_path(&id), json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted["deleted"], true);

    let (status, _) = get_path(&app, &conversation_path(&id)).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

/// A real id must reach the handler rather than axum's catch-all.
///
/// The distinction is the whole reason [`crate::axum_path`] exists:
/// a route mounted with its braces intact answers every real id
/// with an empty-bodied 404, which a client cannot tell apart from
/// a server that does not have the endpoint at all.
#[tokio::test]
async fn an_unknown_id_gets_the_handler_not_a_bare_404() {
    let dir = TempDir::new("bare404");
    let app = test_app(&dir);
    let (status, body) = get_path(&app, &conversation_path("conv_nothing")).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "conversation_not_found");

    let (status, body) =
        post_path(&app, &conversation_delete_path("conv_nothing"), json!({})).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "conversation_not_found");
}

/// An id that would escape the store directory reaches the same
/// "no such conversation" answer as any other unknown id, and
/// leaves no file behind. Traversal is structurally impossible here
/// -- paths are built from stored ids only -- and this pins that.
#[tokio::test]
async fn a_traversal_shaped_id_is_just_an_unknown_id() {
    let dir = TempDir::new("traversal");
    let app = test_app(&dir);
    let (status, body) = get_path(&app, "/v1/conversations/..%2F..%2Fetc%2Fpasswd").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "conversation_not_found");
}

#[tokio::test]
async fn a_refused_append_says_which_rule_it_broke() {
    let dir = TempDir::new("refusal");
    let app = test_app(&dir);
    let (_, created) = post_path(&app, CONVERSATIONS, json!({})).await;
    let id = created["id"].as_str().unwrap().to_string();
    let (status, body) = post_path(
        &app,
        &conversation_path(&id),
        json!({ "append": [{ "id": "a1", "parent_id": "ghost", "role": "assistant" }] }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "unknown_parent");
    assert!(body["error"]["message"].as_str().unwrap().contains("ghost"));
}

// ---------------------------------------------------------------------
// Filing, search, and deleting a message
// ---------------------------------------------------------------------

fn update_with(json: Value) -> UpdateRequest {
    serde_json::from_value(json).unwrap()
}

#[test]
fn filing_a_chat_survives_a_reopen_and_is_no_use_of_it() {
    let dir = TempDir::new("filing");
    let id = {
        let store = store(&dir);
        let mut chat = store
            .create(created(vec![msg("u", None, "user", "hi")]))
            .unwrap();
        // As if it had been written yesterday.
        chat.updated_at = 5;
        store.lock().insert(chat.id.clone(), chat.clone());
        let filed = store
            .update(
                &chat.id,
                update_with(json!({"pinned": true, "group": " Work "})),
            )
            .unwrap();
        assert_eq!(filed.updated_at, 5);
        chat.id
    };
    let store = store(&dir);
    let summary = serde_json::to_value(&store.list("")[0]).unwrap();
    assert_eq!(summary["pinned"], true);
    assert_eq!(summary["group"], "Work");
    assert_eq!(summary.get("archived"), None);

    let out = store
        .update(
            &id,
            update_with(json!({"pinned": false, "archived": true, "group": ""})),
        )
        .unwrap();
    assert_eq!(
        out.filing,
        Filing {
            pinned: false,
            archived: true,
            group: None
        }
    );
    let long = update_with(json!({"group": "x".repeat(61)}));
    assert!(matches!(
        store.update(&id, long),
        Err(StoreError::TooLarge { .. })
    ));
}

#[test]
fn a_search_reads_titles_and_messages() {
    let dir = TempDir::new("search");
    let store = store(&dir);
    let text = format!(
        "{} İstanbul is a\ncity {}",
        "before ".repeat(10),
        "after ".repeat(30)
    );
    let mut request = created(vec![
        msg("u", None, "user", "x"),
        msg("a", Some("u"), "assistant", &text),
    ]);
    request.title = Some("Rome in May".into());
    store.create(request).unwrap();
    let find = |words: &str| {
        let found = store.list(words);
        found.first().map(|s| s.snippet.clone())
    };
    assert_eq!(find("may ROME"), Some(None));
    let snippet = find("a CITY").unwrap().unwrap();
    assert!(snippet.contains("İstanbul is a city after"), "{snippet}");
    assert!(snippet.starts_with('…') && snippet.ends_with('…'));
    assert_eq!(snippet.chars().count(), 122);
    // Half in the title and half in a message is not a match.
    assert_eq!(find("rome city"), None);
}

#[test]
fn deleting_a_message_takes_what_is_below_it() {
    let dir = TempDir::new("delete_message");
    let store = store(&dir);
    let mut request = created(vec![
        msg("u1", None, "user", "1"),
        msg("a1", Some("u1"), "assistant", "2"),
        msg("a2", Some("u1"), "assistant", "3"),
        msg("u2", Some("a1"), "user", "4"),
        msg("u3", Some("a2"), "user", "5"),
    ]);
    request.head_id = Some("u3".into());
    let id = store.create(request).unwrap().id;
    let ids = |c: &Conversation| c.messages.iter().map(|m| m.id.clone()).collect::<Vec<_>>();

    // The other answer's branch is shown instead, to its end.
    let left = store.delete_message(&id, "a2").unwrap();
    assert_eq!(ids(&left), ["u1", "a1", "u2"]);
    assert_eq!(left.head_id.as_deref(), Some("u2"));
    // No branch beside it: the parent.
    let left = store.delete_message(&id, "u2").unwrap();
    assert_eq!(left.head_id.as_deref(), Some("a1"));
    assert_eq!(store.delete_message(&id, "u2"), Err(StoreError::NoMessage));
    let left = ConversationStore::open(dir.0.clone())
        .delete_message(&id, "u1")
        .unwrap();
    assert_eq!((ids(&left).len(), left.head_id), (0, None));

    // A newer branch higher up is not what was being read.
    let mut request = created(vec![
        msg("u1", None, "user", "1"),
        msg("a1", Some("u1"), "assistant", "2"),
        msg("u2", Some("a1"), "user", "3"),
        msg("a2", Some("u1"), "assistant", "4"),
    ]);
    request.head_id = Some("u2".into());
    let id = store.create(request).unwrap().id;
    let left = store.delete_message(&id, "u2").unwrap();
    assert_eq!(left.head_id.as_deref(), Some("a1"));
}
