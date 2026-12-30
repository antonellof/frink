use super::super::test_files::{build_gguf, Kv, TempDir};
use super::*;
use crate::tests::{post_json_uri, test_app_with_state, test_model_full_byte_vocab, test_state};
use crate::{ActiveModel, Loaded, ResponseCache};
use frink_api::routes::ADMIN_MODELS_DELETE;

fn model(path: &Path) -> u64 {
    let bytes = build_gguf(
        &[("general.architecture", Kv::Str("llama"))],
        &[("blk.0.attn_q.weight", 32)],
    );
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, &bytes).unwrap();
    bytes.len() as u64
}

fn server(dir: &TempDir, loaded: Option<PathBuf>) -> Arc<AppState> {
    let mut state = test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(4, std::time::Duration::from_secs(60)),
    );
    state.model_dir = Some(dir.0.clone());
    state.swap_active(loaded.map(|path| {
        Arc::new(ActiveModel {
            load: crate::loaded::LoadId::next(),
            id: None,
            loaded: Loaded::Generative(Arc::new(test_model_full_byte_vocab())),
            batcher: None,
            ceiling: None,
            checkpoint_path: Some(path),
            sampling: Default::default(),
        })
    }));
    Arc::new(state)
}

async fn ask(state: &Arc<AppState>, id: &str, path: &Path) -> (u16, serde_json::Value) {
    let (status, body) = post_json_uri(
        &test_app_with_state(Arc::clone(state)),
        ADMIN_MODELS_DELETE,
        serde_json::json!({"id": id, "path": path.display().to_string()}),
    )
    .await;
    (status.as_u16(), body)
}

#[tokio::test]
async fn a_split_model_goes_whole_and_nothing_else_does() {
    let dir = TempDir::new("del-split");
    let part = |no| dir.0.join(format!("big-{no:05}-of-00002.gguf"));
    let bytes = model(&part(1)) + model(&part(2));
    let others = ["big.gguf", "big-00001-of-00003.gguf", "bigger.gguf"].map(|n| dir.0.join(n));
    for other in &others {
        model(other);
    }
    let state = server(&dir, None);
    let entry = discover(std::slice::from_ref(&dir.0))
        .into_iter()
        .find(|d| d.path == part(1))
        .unwrap();
    let (status, body) = ask(&state, &entry.id, &entry.path).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["freed_bytes"], bytes);
    assert!(!part(1).exists() && !part(2).exists());
    for other in &others {
        assert!(other.exists(), "{}", other.display());
    }
}

/// A download's folder goes with it, unless something else is in it.
#[tokio::test]
async fn a_downloaded_folder_goes_with_its_model() {
    let dir = TempDir::new("del-folder");
    let state = server(&dir, None);
    for note in [false, true] {
        let folder = dir.0.join("m-12345678");
        model(&folder.join("m.gguf"));
        let origin = r#"{"repo":"a/b","file":"Q4/m.gguf","bytes":[1]}"#;
        std::fs::write(folder.join(Origin::FILE), origin).unwrap();
        if note {
            std::fs::write(folder.join("note.txt"), b"mine").unwrap();
        }
        let (status, body) = ask(&state, "m", &folder.join("m.gguf")).await;
        assert_eq!(status, 200, "{body}");
        assert!(!folder.join("m.gguf").exists());
        assert_eq!(folder.exists(), note);
        assert_eq!(folder.join("note.txt").exists(), note);
    }
}

/// An id alone can pass to another file between a listing and a request.
#[tokio::test]
async fn the_path_has_to_be_that_of_the_id() {
    let dir = TempDir::new("del-path");
    let (a, b) = (dir.0.join("a.gguf"), dir.0.join("b.gguf"));
    model(&a);
    model(&b);
    let state = server(&dir, None);
    assert_eq!(ask(&state, "a", &b).await.0, 404);
    assert_eq!(ask(&state, "../a", &a).await.0, 404);
    assert!(a.exists() && b.exists());
}

#[tokio::test]
async fn what_the_server_needs_is_kept() {
    let dir = TempDir::new("del-used");
    let part = |no| dir.0.join(format!("big-{no:05}-of-00002.gguf"));
    model(&part(1));
    model(&part(2));
    // Loaded by the name of any of its parts.
    let state = server(&dir, Some(part(2)));
    let (status, body) = ask(&state, "big", &part(1)).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "model_in_use");

    // Asleep, it is still what the server wakes up with.
    let app = test_app_with_state(Arc::clone(&state));
    let (status, _) = post_json_uri(&app, "/sleep", serde_json::json!({})).await;
    assert_eq!(status, 200);
    assert_eq!(ask(&state, "big", &part(1)).await.0, 409);
    assert!(part(1).exists() && part(2).exists());

    *state.slept.lock().unwrap() = None;
    state.load_in_progress.store(true, Ordering::SeqCst);
    let (status, body) = ask(&state, "big", &part(1)).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["type"], "load_in_progress");
    state.load_in_progress.store(false, Ordering::SeqCst);

    assert_eq!(ask(&state, "big", &part(1)).await.0, 200);
    assert!(!state.load_in_progress.load(Ordering::SeqCst));
}

#[test]
fn only_the_model_directorys_own_files_can_go() {
    let dir = TempDir::new("del-where");
    let out = TempDir::new("del-out");
    model(&out.0.join("m.gguf"));
    let checkpoint = dir.0.join("checkpoint");
    std::fs::create_dir_all(&checkpoint).unwrap();
    model(&dir.0.join("plain/m.gguf"));
    for path in [
        out.0.join("m.gguf"),
        checkpoint,
        // A folder that no download made.
        dir.0.join("plain/m.gguf"),
    ] {
        let (status, _, why) = files_of(&path, &dir.0).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(why.contains("by hand"), "{why}");
    }
}

/// A download stopped half way: one file, and pieces of the others. It is
/// listed with the reason, not loaded, and deleted with its pieces.
#[tokio::test]
async fn an_incomplete_split_model_is_refused_a_load_and_leaves_nothing_behind() {
    let dir = TempDir::new("del-incomplete");
    let first = dir.0.join("big-00001-of-00003.gguf");
    let mut bytes = model(&first);
    for no in 2..=3 {
        let piece = dir.0.join(format!("big-{no:05}-of-00003.gguf.part"));
        std::fs::write(piece, b"half").unwrap();
        bytes += 4;
    }
    let other = dir.0.join("big-00002-of-00004.gguf.part");
    std::fs::write(&other, b"another model's").unwrap();

    let state = server(&dir, None);
    let entry = discover(std::slice::from_ref(&dir.0)).remove(0);
    let refusal = super::super::incomplete_refusal(&entry).unwrap();
    assert_eq!(refusal.status(), StatusCode::CONFLICT);

    let (status, body) = ask(&state, &entry.id, &first).await;
    assert_eq!(
        (status, &body["freed_bytes"]),
        (200, &bytes.into()),
        "{body}"
    );
    let left: Vec<_> = std::fs::read_dir(&dir.0)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(left, [other]);
}
