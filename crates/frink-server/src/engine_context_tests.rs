//! `-c` on the dedicated engines (#1129), through the activation `main`
//! runs: the limit is in `/props`, a prompt past it is refused before it
//! is read, and a request that fits is answered with the room left.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;

use crate::loaded::{ActiveModel, LoadId};
use crate::response_cache::ResponseCache;
use crate::tests::{
    get_json_uri, post_json_uri, test_app_with_state, test_model_full_byte_vocab, test_state,
};

#[tokio::test]
async fn every_dedicated_engine_holds_a_request_to_its_context() {
    for name in ["qwen4exp_q8", "deepseek4_q8", "glm5_next_q8", "inkling2"] {
        let path = format!(
            "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let loaded = crate::model::load_from_path(&path).expect("the fixture loads");
        let file = frink_gguf::ShardedGguf::open(&path).unwrap();
        let arch = file.metadata_str("general.architecture").unwrap();
        let trained = file.metadata_u64(&format!("{arch}.context_length"));
        let trained = trained.expect("the file says its context") as usize;
        let (loaded, batcher, ceiling) =
            crate::activate_loaded_model(loaded.model, true, Some(&path), None, None, None);
        assert_eq!(
            ceiling.as_ref().and_then(|c| c.limit()),
            Some(trained),
            "{name}"
        );

        let state = test_state(
            test_model_full_byte_vocab(),
            ResponseCache::new(4, Duration::from_secs(60)),
        );
        state.swap_active(Some(Arc::new(ActiveModel {
            load: LoadId::next(),
            id: None,
            loaded,
            batcher,
            ceiling,
            checkpoint_path: Some(PathBuf::from(&path)),
            sampling: Default::default(),
        })));
        let app = test_app_with_state(Arc::new(state));

        let (_, props) = get_json_uri(&app, "/props").await;
        assert_eq!(
            props["default_generation_settings"]["n_ctx"], trained,
            "{name}"
        );

        let ask = |prompt: String, max_tokens: usize| {
            serde_json::json!({"model": "m", "prompt": prompt, "max_tokens": max_tokens,
                               "temperature": 0.0, "ignore_eos": true})
        };
        let (status, body) =
            post_json_uri(&app, "/v1/completions", ask("a b ".repeat(trained), 1)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {body}");
        assert_eq!(
            body["error"]["code"], "context_length_exceeded",
            "{name}: {body}"
        );

        let (status, body) =
            post_json_uri(&app, "/v1/completions", ask("hi".into(), 10 * trained)).await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(body["usage"]["total_tokens"], trained, "{name}: {body}");
    }
}

fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// `-c` picks LongRoPE's factor set, as llama.cpp's `n_ctx` does (#1131),
/// on the `Decoder` and on the MLA engine. Both files take the short set at
/// their own `context_length` and the long one past it; MiniCPM3's tokens
/// are libllama's at each.
///
/// The variable `-c` sets is the process's, so the body runs in a child.
#[test]
fn the_long_rope_set_is_the_served_contexts() {
    const CHILD: &str = "engine_context_tests::long_rope_at_the_asked_context";
    for (ctx, golden) in [(None, "minicpm3"), (Some("8192"), "minicpm3_long")] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args([CHILD, "--exact", "--ignored", "--nocapture"]);
        child
            .env_remove("FRINK_CB_MAX_CONTEXT")
            .env("GOLDEN", golden);
        if let Some(ctx) = ctx {
            child.env("FRINK_CB_MAX_CONTEXT", ctx);
        }
        let out = child.output().unwrap();
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && said.contains("1 passed"),
            "{golden}: {said}{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
#[ignore = "the child of the_long_rope_set_is_the_served_contexts"]
fn long_rope_at_the_asked_context() {
    use crate::{loaded::Loaded, Model};
    use frink_models::Engine;
    let golden = std::env::var("GOLDEN").expect("run by its parent");
    let serve = |name: &str| {
        let path = fixture(name);
        let loaded = crate::model::load_from_path(&path).expect("the fixture loads");
        match crate::activate_loaded_model(loaded.model, false, Some(&path), None, None, None).0 {
            Loaded::Generative(model) => model,
            Loaded::Encoder(_) => panic!("{name} is no encoder"),
        }
    };

    let model = serve("llama_longrope_no_orig_tiny.gguf");
    let config = &model.gguf_decoder().expect("a decoder").config;
    let (long, short) = (&config.rope_freqs_long, &config.rope_freqs_short);
    let set = if golden == "minicpm3" { short } else { long };
    let picked = config.rope_freqs.as_ref().map(|f| f.full.to_vec());
    assert_eq!(&picked, set);
    assert_ne!(long, short);

    let model = serve("minicpm3_tiny.gguf");
    let Model::Mla(m) = &*model else {
        panic!("minicpm3 is served by the MLA engine")
    };
    let steps = std::fs::read_to_string(fixture(&format!("decode_steps/{golden}.txt"))).unwrap();
    let ids = |key: &str| -> Vec<usize> {
        let line = steps.lines().find_map(|l| l.strip_prefix(key)).unwrap();
        line.split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect()
    };
    let (prompt, want) = (ids("prompt "), ids("tokens "));
    let mut state = m.engine.new_state();
    let mut logits = m.engine.prefill(&prompt, 0, &mut state);
    let mut got = Vec::new();
    for pos in prompt.len().. {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        got.push(best.unwrap());
        if got.len() == want.len() {
            break;
        }
        logits = m.engine.forward_token(got[got.len() - 1], pos, &mut state);
    }
    assert_eq!(got, want);
}
