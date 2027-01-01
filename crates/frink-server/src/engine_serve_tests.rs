//! The dedicated engines served end to end: a real GGUF through
//! `model::load_from_path`, the same activation `main` runs, and the
//! routes a client calls. Inkling 2 (#693) is the engine these were
//! written for; its two tiny fixtures (`inkling2`, `inkling2_loop`) are
//! golden-tested against libllama in `frink-models/tests/inkling2_graphs.rs`,
//! so what is pinned here is that the server serves the engine's own
//! tokens, not that the tokens are right.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use frink_models::tokenizer::SpecialTokens;
use frink_models::Engine;

use crate::response_cache::ResponseCache;
use crate::server_draft::{configure, for_swap, Asked, Deployment, DraftTarget};
use crate::tests::{
    get_json_uri, post_json_uri, post_sse_raw_uri, test_app_with_state, test_state,
};
use crate::{model, Model, Qwen4expModel};

fn fixture(name: &str) -> String {
    format!(
        "{}/../frink-models/tests/fixtures/{name}_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn load_inkling(name: &str) -> model::EngineLoaded<frink_models::Inkling2Engine> {
    match model::load_from_path(&fixture(name))
        .expect("the fixture loads for serving")
        .model
    {
        model::LoadedModel::Inkling2(m) => m,
        _ => panic!("{name} must be served by the Inkling 2 engine"),
    }
}

/// The engine's own greedy continuation of `prompt`, `n` tokens, the
/// way `generate_engine` feeds it: the prompt through `prefill`, then one
/// token at a time.
fn engine_greedy<E: Engine>(m: &model::EngineLoaded<E>, prompt: &str, n: usize) -> Vec<usize> {
    let mut tokens = m.tokenizer.encode(prompt, SpecialTokens::Parse);
    frink_models::tokenizer::prepend_bos(&mut tokens, m.bos_id);
    let mut state = m.engine.new_state();
    let mut logits = m.engine.prefill(&tokens, 0, &mut state);
    let mut out = Vec::with_capacity(n);
    for pos in tokens.len().. {
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .expect("non-empty logits");
        out.push(next);
        if out.len() == n || m.stop_tokens.contains(next) {
            break;
        }
        logits = m.engine.forward_token(next, pos, &mut state);
    }
    out
}

/// An `inkling2` and an `inkling2_loop` GGUF reach the Inkling 2 engine
/// (they used to be refused as "cannot use the generic Decoder"), and a
/// greedy `/v1/completions` answers with the engine's own tokens.
///
/// Sabotage: drop the `SelectedEngineKind::Inkling2` branch in
/// `model::load_gguf_file`, and the load is refused by the generic path.
#[tokio::test]
async fn an_inkling_gguf_is_served_with_the_engines_own_tokens() {
    const N: usize = 6;
    for name in ["inkling2", "inkling2_loop"] {
        let loaded = load_inkling(name);
        let want = engine_greedy(&loaded, "hi", N);
        let want_text = loaded.tokenizer.decode(
            &want
                .iter()
                .copied()
                .filter(|&t| !loaded.stop_tokens.contains(t))
                .collect::<Vec<_>>(),
        );
        let model_name = loaded.name.clone();

        let state = Arc::new(test_state(
            Model::Inkling2(loaded),
            ResponseCache::new(4, Duration::from_secs(60)),
        ));
        let app = test_app_with_state(state);

        let (status, models) = get_json_uri(&app, "/v1/models").await;
        assert_eq!(status, StatusCode::OK, "{name}: {models}");
        assert_eq!(models["data"][0]["id"], model_name, "{name}: {models}");

        let (status, body) = post_json_uri(
            &app,
            "/v1/completions",
            serde_json::json!({
                "model": model_name,
                "prompt": "hi",
                "max_tokens": N,
                "temperature": 0.0,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{name}: {body}");
        assert_eq!(
            body["usage"]["completion_tokens"],
            serde_json::json!(want.len()),
            "{name}: {body}"
        );
        assert_eq!(
            body["choices"][0]["text"].as_str(),
            Some(want_text.as_str()),
            "{name}: the server must answer with the engine's greedy tokens: {body}"
        );
    }
}

/// A `deepseek4` GGUF is served by its own engine (it used to be refused
/// at load), its greedy `/v1/completions` the engine's own tokens, and
/// with an expert budget the store it streams through is the one the
/// server reports.
///
/// Sabotage: drop the `SelectedEngineKind::Deepseek4` branch in
/// `model::load_gguf_file`, and the load is refused by the generic path.
#[tokio::test]
async fn a_deepseek4_gguf_is_served_with_the_engines_own_tokens() {
    deepseek4_serves_its_own_tokens("deepseek4_q8").await;
}

/// DeepSeek-V4.1 on the same engine, its Engram table on disk.
#[tokio::test]
async fn a_deepseek41_gguf_is_served_with_the_engines_own_tokens() {
    deepseek4_serves_its_own_tokens("deepseek41_q8").await;
}

async fn deepseek4_serves_its_own_tokens(name: &str) {
    streams_and_serves_its_own_tokens(
        name,
        |path, file, budget| model::load_deepseek4_checkpoint(path, file, budget, 2048),
        Model::Deepseek4,
    )
    .await;
}

/// A `nemochonk` GGUF likewise.
///
/// Sabotage: drop the `SelectedEngineKind::Nemochonk` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_nemochonk_gguf_is_served_with_the_engines_own_tokens() {
    streams_and_serves_its_own_tokens(
        "nemochonk_mxfp4",
        model::load_nemochonk_checkpoint,
        Model::Nemochonk,
    )
    .await;
}

/// A `zaya1` GGUF likewise, its fused gate and up read as two.
///
/// Sabotage: drop the `SelectedEngineKind::Zaya1` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_zaya1_gguf_is_served_with_the_engines_own_tokens() {
    streams_and_serves_its_own_tokens("zaya1_q8", model::load_zaya1_checkpoint, Model::Zaya1).await;
}
/// A `metis16` GGUF likewise.
///
/// Sabotage: drop the `SelectedEngineKind::Metis16` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_metis16_gguf_is_served_with_the_engines_own_tokens() {
    streams_and_serves_its_own_tokens("metis16_q8", model::load_metis16_checkpoint, Model::Metis16)
        .await;
}

/// A GGUF of each RWKV architecture likewise.
///
/// Sabotage: drop the `SelectedEngineKind::Rwkv` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn an_rwkv_gguf_is_served_with_the_engines_own_tokens() {
    for name in ["rwkv7", "arwkv7", "rwkv6", "rwkv6qwen2"] {
        let load = |path: &str, file: &_, _| model::load_rwkv_checkpoint(path, file);
        streams_and_serves_its_own_tokens(name, load, Model::Rwkv).await;
    }
}

pub(crate) fn rwkv7() -> Model {
    let path = fixture("rwkv7");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    Model::Rwkv(model::load_rwkv_checkpoint(&path, &file).unwrap())
}

pub(crate) fn zaya1() -> Model {
    let path = fixture("zaya1");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    Model::Zaya1(model::load_zaya1_checkpoint(&path, &file, None).unwrap())
}

pub(crate) fn metis16() -> Model {
    let path = fixture("metis16");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    Model::Metis16(model::load_metis16_checkpoint(&path, &file, None).unwrap())
}

/// ZAYA1 keeps the last two tokens' raw queries and keys and the last one's
/// second value beside its K and V rows. Nothing that hands a sequence's rows
/// to another, or takes some back, knows of them, so each refuses by name:
/// forks for `n` > 1, the prefix cache, the KV pool, the batcher's seats and
/// drafts. (Slots: `slots::tests::an_engine_with_a_carried_state_has_no_slots_and_is_told_why`.
/// `FRINK_PAGED_KV_BLOCKS` stops the start for any engine but the generic
/// decoder, and a context shift is refused for every model.)
///
/// Sabotage: answer `None` for `LoadedModel::Zaya1` in
/// `dedicated_engine_name`; `DraftTarget::Decoder` for it in `of`.
#[tokio::test]
async fn zaya1s_carried_state_is_shared_by_nothing() {
    let Model::Zaya1(alone) = zaya1() else {
        unreachable!("loaded as one")
    };
    nothing_shares_the_state_of("zaya1", "ZAYA1", zaya1(), alone).await;
}

/// Metis 1.6 has K and V rows or Mamba-2's two states for every layer of every
/// pass: the same ways are closed to it, by name.
///
/// Sabotage: as above, for `LoadedModel::Metis16`.
#[tokio::test]
async fn metis16s_carried_state_is_shared_by_nothing() {
    let Model::Metis16(alone) = metis16() else {
        unreachable!("loaded as one")
    };
    nothing_shares_the_state_of("metis16", "Metis 1.6", metis16(), alone).await;
}

/// RWKV has no rows at all: a sequence is two rows and a matrix a head in every
/// layer, and the same ways are closed to it, by name.
///
/// Sabotage: as above, for `LoadedModel::Rwkv`.
#[tokio::test]
async fn rwkvs_carried_state_is_shared_by_nothing() {
    let Model::Rwkv(alone) = rwkv7() else {
        unreachable!("loaded as one")
    };
    nothing_shares_the_state_of("rwkv7", "RWKV", rwkv7(), alone).await;
}

/// `served` and `alone` are the fixture loaded twice, and `name` what the
/// refusals call its engine.
async fn nothing_shares_the_state_of<E: Engine>(
    of: &str,
    name: &str,
    served: Model,
    alone: model::EngineLoaded<E>,
) {
    let loaded = model::load_gguf_file(&fixture(of)).unwrap().model;
    for (pool, prefix, setting) in [
        (true, false, "FRINK_KV_POOL_BLOCKS"),
        (false, true, "FRINK_PREFIX_CACHE_ENTRIES"),
    ] {
        let why = crate::dedicated_engine_kv_refusal(&loaded, pool, prefix).expect(setting);
        assert!(why.contains(setting) && why.contains(name), "{why}");
    }
    let decoder = matches!(loaded, model::LoadedModel::Gguf(_));
    let why = crate::continuous_batching_refusal(true, decoder, false, false, false);
    assert!(why.expect("no batcher").contains("dedicated engine"));
    for types in ["ngram-simple", "draft-mtp"] {
        let asked = Asked {
            types: Some(types.into()),
            ..Asked::default()
        };
        let target = DraftTarget::of(&loaded);
        let why = configure(asked, None, target, Deployment::default());
        let why = format!("{:#}", why.err().expect(types));
        assert!(why.contains("dedicated engine"), "{types}: {why}");
    }

    let state = test_state(served, ResponseCache::new(4, Duration::from_secs(60)));
    let app = test_app_with_state(Arc::new(state));
    let ask = |prompt: &str, more: serde_json::Value| {
        let mut ask = serde_json::json!({
            "prompt": prompt, "max_tokens": 6, "temperature": 0.0, "skip_special_tokens": false,
        });
        ask.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        ask
    };
    // The last two are the llama.cpp route's.
    for (route, field) in [
        ("/v1/completions", "n"),
        ("/completion", "n_keep"),
        ("/completion", "n_discard"),
    ] {
        let more = serde_json::json!({ field: 2 });
        let (status, body) = post_json_uri(&app, route, ask("hi", more)).await;
        assert!(!status.is_success(), "{field}: {body}");
        assert!(body.to_string().contains(field), "{field}: {body}");
    }

    // One request after another, the later prompts going on from the
    // earlier, each starts from nothing. A `seed` keeps the response cache
    // out of it.
    for (seed, prompt) in ["hi", "hi there", "hi", "hi there"].into_iter().enumerate() {
        let want = alone.tokenizer.decode(&engine_greedy(&alone, prompt, 6));
        let more = serde_json::json!({ "seed": seed });
        let (status, body) = post_json_uri(&app, "/v1/completions", ask(prompt, more)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["choices"][0]["text"], want.as_str(), "{prompt}");
    }
}

/// A `qwen4exp` GGUF likewise.
///
/// Sabotage: drop the `SelectedEngineKind::Qwen4exp` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_qwen4exp_gguf_is_served_with_the_engines_own_tokens() {
    streams_and_serves_its_own_tokens("qwen4exp_q8", model::load_qwen4exp_checkpoint, undrafted)
        .await;
}

/// A `glm5-next` GGUF likewise.
///
/// Sabotage: drop the `SelectedEngineKind::Glm5Next` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_glm5_next_gguf_is_served_with_the_engines_own_tokens() {
    streams_and_serves_its_own_tokens(
        "glm5_next_q8",
        model::load_glm5_next_checkpoint,
        Model::Glm5Next,
    )
    .await;
}

async fn streams_and_serves_its_own_tokens<E: frink_models::Engine>(
    name: &str,
    load: impl Fn(&str, &frink_gguf::ShardedGguf, Option<u64>) -> anyhow::Result<model::EngineLoaded<E>>,
    serve: impl Fn(model::EngineLoaded<E>) -> Model,
) {
    const N: usize = 6;
    let path = fixture(name);
    // The path a served file takes, not only the loader it ends in.
    model::load_gguf_file(&path).expect("the server loads the file");
    let load = |budget| {
        let file = frink_gguf::ShardedGguf::open(&path).unwrap();
        load(&path, &file, budget).expect("the fixture loads")
    };
    let resident = load(None);
    let want = engine_greedy(&resident, "hi", N);
    // Only routed experts are streamed.
    let streams = !resident.engine.expert_map().layers.is_empty();
    for budget in std::iter::once(None).chain(streams.then_some(Some(8 * 1024))) {
        let loaded = load(budget);
        let (want_text, model_name) = (loaded.tokenizer.decode(&want), loaded.name.clone());
        let served = serve(loaded);
        assert_eq!(served.name(), model_name);
        // What `/metrics` reads.
        assert_eq!(served.expert_map().store.is_some(), budget.is_some());
        let state = Arc::new(test_state(
            served,
            ResponseCache::new(4, Duration::from_secs(60)),
        ));
        let app = test_app_with_state(state.clone());
        let (status, body) = post_json_uri(
            &app,
            "/v1/completions",
            serde_json::json!({
                "model": model_name,
                "prompt": "hi",
                "max_tokens": N,
                "temperature": 0.0,
                // ZAYA1's answer has an `<unk>`, hidden by default.
                "skip_special_tokens": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{budget:?}: {body}");
        assert_eq!(
            body["choices"][0]["text"].as_str(),
            Some(want_text.as_str()),
            "{budget:?}: {body}"
        );
    }
}

/// A batch the device does not finish fails its own request, by name, at
/// the prompt or in the middle of the answer, streamed or not, and the
/// next request is answered in full.
///
/// Sabotage: return the row from `Engine::try_forward_token` without asking
/// `Engine::failure`, and the request ends in a panic.
#[tokio::test]
async fn a_failed_device_batch_fails_its_request_and_the_server_answers_the_next() {
    let load = model::load_qwen4exp_checkpoint;
    a_failed_batch_fails_its_request("qwen4exp_q8", load, undrafted, |m| match m {
        Model::Qwen4exp(m) => &m.loaded.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
    let load = model::load_glm5_next_checkpoint;
    a_failed_batch_fails_its_request("glm5_next_q8", load, Model::Glm5Next, |m| match m {
        Model::Glm5Next(m) => &m.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
    let load = model::load_zaya1_checkpoint;
    a_failed_batch_fails_its_request("zaya1_q8", load, Model::Zaya1, |m| match m {
        Model::Zaya1(m) => &m.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
    let load = model::load_metis16_checkpoint;
    a_failed_batch_fails_its_request("metis16_q8", load, Model::Metis16, |m| match m {
        Model::Metis16(m) => &m.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
    let load = |path: &str, file: &_, _| model::load_rwkv_checkpoint(path, file);
    a_failed_batch_fails_its_request("rwkv7_q8", load, Model::Rwkv, |m| match m {
        Model::Rwkv(m) => &m.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
    let load =
        |path: &str, file: &_, budget| model::load_deepseek4_checkpoint(path, file, budget, 2048);
    a_failed_batch_fails_its_request("deepseek4_q8", load, Model::Deepseek4, |m| match m {
        Model::Deepseek4(m) => &m.engine.fail_batch,
        _ => panic!("another engine"),
    })
    .await;
}

/// A GGUF of `frink_models::mla_dsa::SERVED` is served with its engine's own
/// tokens, and a batch that fails ends its own request.
///
/// Sabotage: drop the `SelectedEngineKind::MlaDsa` branch in
/// `model::load_gguf_file`.
#[tokio::test]
async fn a_gguf_of_latent_attention_is_served_with_the_engines_own_tokens() {
    for (name, family) in [
        ("glm_dsa_topk", "GLM-5.2"),
        ("deepseek32", "DeepSeek-V3.2"),
        ("dots3note", "dots3-note"),
        ("mistral_large4", "Mistral Large 4"),
        ("glm_loop", "GLM-5.4"),
        ("kimi_linear", "Kimi Linear"),
        ("kimi_k3", "Kimi K3"),
        ("kimi_k31", "Kimi K3.1"),
        ("bailingmoe3", "Ling 3.0"),
        ("raon1", "Raon-1 mini"),
        ("xing4_0", "Xing 4.0"),
        ("hy_v4", "Hy4"),
        ("hy_v4_flash", "Hy4 Flash"),
        ("hy_v4_flash_engram", "Hy4 Flash"),
        ("minimax_m3", "MiniMax-M3"),
    ] {
        let load = |path: &str, file: &_, _| model::load_mla_dsa_checkpoint(path, file);
        serves_the_engines_tokens(name, family, load, Model::MlaDsa).await;
        a_failed_batch_fails_its_request(name, load, Model::MlaDsa, |m| match m {
            Model::MlaDsa(m) => &m.engine.fail_batch,
            _ => panic!("another engine"),
        })
        .await;
    }
}

/// Sabotage: leave `gemma3n` out of `GEMMA4_ARCHES`.
#[tokio::test]
async fn a_gemma3n_is_served_with_the_engines_own_tokens() {
    let load = |path: &str, file: &_, _| model::load_gemma4_checkpoint(path, file);
    serves_the_engines_tokens("gemma3n", "Gemma 3n", load, Model::Gemma4).await;
}

async fn serves_the_engines_tokens<E: Engine>(
    name: &str,
    family: &str,
    load: impl Fn(&str, &frink_gguf::ShardedGguf, Option<u64>) -> anyhow::Result<model::EngineLoaded<E>>,
    serve: impl Fn(model::EngineLoaded<E>) -> Model,
) {
    const N: usize = 6;
    let path = fixture(name);
    let loaded = model::load_gguf_file(&path).expect("the server loads the file");
    assert_eq!(
        crate::activate::dedicated_engine_name(&loaded.model),
        Some(family)
    );
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let loaded = load(&path, &file, None).expect("the fixture loads");
    // With the token that ends the answer: `skip_special_tokens: false`
    // keeps it.
    let want = engine_greedy(&loaded, "hi", N);
    let (want, model_name) = (loaded.tokenizer.decode(&want), loaded.name.clone());
    let state = test_state(
        serve(loaded),
        ResponseCache::new(4, Duration::from_secs(60)),
    );
    let app = test_app_with_state(Arc::new(state));
    let ask = serde_json::json!({
        "model": model_name, "prompt": "hi", "max_tokens": N, "temperature": 0.0,
        // One of the tokens is `<unk>`, which is hidden by default.
        "skip_special_tokens": false,
    });
    let (status, body) = post_json_uri(&app, "/v1/completions", ask).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(
        body["choices"][0]["text"].as_str(),
        Some(want.as_str()),
        "{body}"
    );
}

async fn a_failed_batch_fails_its_request<E: frink_models::Engine>(
    name: &str,
    load: impl Fn(&str, &frink_gguf::ShardedGguf, Option<u64>) -> anyhow::Result<model::EngineLoaded<E>>,
    serve: impl Fn(model::EngineLoaded<E>) -> Model,
    fail_batch: impl Fn(&Model) -> &std::sync::atomic::AtomicUsize,
) {
    const N: usize = 6;
    let path = fixture(name);
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let mut loaded = load(&path, &file, None).unwrap();
    // An answer that runs its length, so that the third batch is in it.
    loaded.stop_tokens = frink_models::tokenizer::StopTokens::from_eos(None);
    let want = engine_greedy(&loaded, "hi", N);
    let want = loaded.tokenizer.decode(&want);
    let model_name = loaded.name.clone();
    let state = Arc::new(test_state(
        serve(loaded),
        // Every request is decoded.
        ResponseCache::new(4, Duration::ZERO),
    ));
    let app = test_app_with_state(state.clone());
    let served = state.active().expect("a model");
    let fail = |batch: usize| {
        let Ok(m) = served.generative() else {
            panic!("not generative")
        };
        let left = fail_batch(m).swap(batch, Relaxed);
        assert_eq!(left, 0, "the failing batch ran");
    };
    let request = serde_json::json!({
        "model": model_name, "prompt": "hi", "max_tokens": N, "temperature": 0.0,
        "skip_special_tokens": false,
    });
    let streamed = serde_json::json!({
        "prompt": "hi", "n_predict": N, "temperature": 0.0, "stream": true,
        "skip_special_tokens": false,
    });
    let named = "the batch's decode step failed on the device: a test said so";
    for batch in [1, 3] {
        fail(batch);
        let (status, body) = post_json_uri(&app, "/v1/completions", request.clone()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{batch}: {body}");
        assert_eq!(body["error"]["message"], named, "{batch}: {body}");

        fail(batch);
        let events = post_sse_raw_uri(&app, "/completion", streamed.clone()).await;
        assert!(events.contains(named), "{batch}: {events}");
        // The first batch is the prompt's, and each one after it feeds a
        // token already sent.
        let sent = events.matches("\"content\"").count();
        assert_eq!(sent, batch - 1, "{batch}: {events}");

        fail(0);
        let (status, body) = post_json_uri(&app, "/v1/completions", request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{batch}: {body}");
        assert_eq!(body["choices"][0]["text"], want, "{batch}: {body}");
    }
}

pub(crate) fn undrafted(loaded: model::EngineLoaded<frink_models::Qwen4expEngine>) -> Model {
    let draft = None;
    Model::Qwen4exp(Qwen4expModel {
        loaded,
        draft,
        mmproj: None,
    })
}

/// Qwen4 with its own MTP head, with the head's own file and with n-grams
/// before it: the answers of the same server without a drafter, greedy and
/// sampled, some of them out of accepted drafts. An answer may end inside a
/// block, by a stop token or by its length.
#[tokio::test]
async fn a_drafted_qwen4exp_serves_the_undrafted_answers() {
    let path = fixture("qwen4exp_mtp");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let serve = |asked: Option<Asked>| {
        let loaded = model::load_qwen4exp_checkpoint(&path, &file, None).unwrap();
        let target = DraftTarget::Qwen4exp(&loaded.engine);
        let draft = asked.and_then(|asked| {
            configure(asked, Some(&path), target, Deployment::default()).expect("loads")
        });
        let model = Model::Qwen4exp(Qwen4expModel {
            loaded,
            draft,
            mmproj: None,
        });
        let cache = ResponseCache::new(4, Duration::ZERO);
        test_app_with_state(Arc::new(test_state(model, cache)))
    };
    let own = Asked {
        types: Some("draft-mtp".into()),
        ..Asked::default()
    };
    let alone = Asked {
        path: Some(fixture("qwen4exp_mtp_alone")),
        ..Asked::default()
    };
    let both = Asked {
        types: Some("ngram-simple,draft-mtp".into()),
        sizes: Some("simple-size-n=1,simple-size-m=3".into()),
        ..Asked::default()
    };
    let plain = serve(None);
    for (what, asked) in [("own", own), ("alone", alone), ("both", both)] {
        let drafted = serve(Some(asked));
        for temperature in [0.0, 0.8] {
            let mut accepted = 0;
            for prompt in [
                "hi",
                "a b c",
                "hello there",
                "zz zz zz",
                "one",
                "q w e r t y",
            ] {
                let request = serde_json::json!({
                    "model": "m", "prompt": prompt, "max_tokens": 40,
                    "temperature": temperature, "seed": 11,
                });
                let ask = |app| post_json_uri(app, "/v1/completions", request.clone());
                let (status, want) = ask(&plain).await;
                assert_eq!(status, StatusCode::OK, "{want}");
                assert!(want["usage"].get("drafted_tokens").is_none(), "{want}");
                let (status, got) = ask(&drafted).await;
                assert_eq!(status, StatusCode::OK, "{got}");
                assert_eq!(got["choices"], want["choices"], "{what} {prompt:?}");
                accepted += got["usage"]["accepted_draft_tokens"].as_u64().unwrap_or(0);
            }
            assert!(accepted > 0, "{what} {temperature}: no draft was accepted");
        }
    }
}

/// A round the device fails ends its request, by name: a block, which
/// follows the prompt at once, and the batch after it, a step or the replay
/// of a block taken back.
#[tokio::test]
async fn a_failed_drafted_batch_fails_its_request() {
    let path = fixture("qwen4exp_mtp");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    for failing in [2, 3] {
        let mut loaded = model::load_qwen4exp_checkpoint(&path, &file, None).unwrap();
        loaded.stop_tokens = frink_models::tokenizer::StopTokens::from_eos(None);
        let asked = Asked {
            types: Some("draft-mtp".into()),
            ..Asked::default()
        };
        let target = DraftTarget::Qwen4exp(&loaded.engine);
        let draft = configure(asked, Some(&path), target, Deployment::default()).unwrap();
        loaded.engine.fail_batch.store(failing, Relaxed);
        let model = Model::Qwen4exp(Qwen4expModel {
            loaded,
            draft,
            mmproj: None,
        });
        let cache = ResponseCache::new(4, Duration::ZERO);
        let app = test_app_with_state(Arc::new(test_state(model, cache)));
        let request = serde_json::json!({
            "model": "m", "prompt": "hi", "max_tokens": 9, "temperature": 0.0,
        });
        let (status, body) = post_json_uri(&app, "/v1/completions", request).await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{failing}: {body}"
        );
        assert_eq!(
            body["error"]["message"],
            "the batch's decode step failed on the device: a test said so",
            "{failing}"
        );
    }
}

/// What does not draft for a Qwen4 is refused by name, at startup and on a
/// swap, and its own head follows a swap to another Qwen4.
#[test]
fn a_qwen4exp_is_paired_with_its_own_kind_of_drafter() {
    let load = |name: &str| {
        let path = fixture(name);
        let file = frink_gguf::ShardedGguf::open(&path).unwrap();
        model::load_qwen4exp_checkpoint(&path, &file, None).unwrap()
    };
    let loaded = load("qwen4exp_mtp");
    let target = DraftTarget::Qwen4exp(&loaded.engine);
    let asked = |types: Option<&str>, file: Option<&str>| Asked {
        types: types.map(str::to_string),
        path: file.map(fixture),
        ..Asked::default()
    };
    let refusal = |asked, name: &str| {
        let refused = configure(asked, Some(&fixture(name)), target, Deployment::default());
        format!("{:#}", refused.err().expect("refused"))
    };
    for (types, file, why) in [
        (None, Some("qwen4exp"), "draft-simple is not implemented"),
        (
            None,
            Some("dflash2_draft"),
            "draft-dflash is not implemented",
        ),
        (
            Some("draft-eagle3"),
            Some("eagle3_draft"),
            "draft-eagle3 is not implemented",
        ),
        (None, Some("qwen35_mtp"), "frink runs those of qwen4exp"),
    ] {
        let refused = refusal(asked(types, file), "qwen4exp_mtp");
        assert!(refused.contains(why), "{refused}");
    }
    let refused = refusal(asked(Some("draft-mtp"), None), "qwen4exp");
    assert!(refused.contains("no MTP block"), "{refused}");

    let path = fixture("qwen4exp_mtp");
    let mtp = asked(Some("draft-mtp"), None);
    let draft = configure(mtp, Some(&path), target, Deployment::default()).unwrap();
    let swap = |target, name: &str| for_swap(draft.as_ref(), target, "m", &fixture(name));
    let next = load("qwen4exp_merged_mtp");
    let next = DraftTarget::Qwen4exp(&next.engine);
    let swapped = swap(next, "qwen4exp_merged_mtp").unwrap().unwrap();
    swapped.model.unwrap().check(next).expect("the new file's");
    for (target, name, why) in [
        (target, "qwen4exp", "no MTP block"),
        (DraftTarget::Dedicated, "inkling2", "dedicated engine"),
    ] {
        let refused = format!("{:#}", swap(target, name).err().expect("refused"));
        assert!(
            refused.contains("'m'") && refused.contains(why),
            "{refused}"
        );
    }
}

/// The server's logical batch reaches the engine: V4.1's answer depends
/// on it.
#[test]
fn a_deepseek41_engine_takes_the_servers_logical_batch() {
    let path = fixture("deepseek41_q8");
    let file = frink_gguf::ShardedGguf::open(&path).unwrap();
    let loaded = model::load_deepseek4_checkpoint(&path, &file, None, 227).unwrap();
    assert_eq!(loaded.engine.n_batch, 227);
}

/// `n` > 1 on Inkling is refused by name: its state is not forkable
/// into a second choice, as for every dedicated engine.
#[tokio::test]
async fn inkling_refuses_more_than_one_choice() {
    let loaded = load_inkling("inkling2");
    let model_name = loaded.name.clone();
    let state = Arc::new(test_state(
        Model::Inkling2(loaded),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);
    let (status, body) = post_json_uri(
        &app,
        "/v1/completions",
        serde_json::json!({
            "model": model_name,
            "prompt": "hi",
            "max_tokens": 2,
            "n": 2,
        }),
    )
    .await;
    assert!(
        status.is_client_error() || status.is_server_error(),
        "{body}"
    );
    assert!(
        body.to_string().contains("`n` > 1"),
        "the refusal must say what is not supported: {body}"
    );
}

/// The KV pool and the prefix cache shape the generic decoder's KV, and
/// a dedicated engine consults neither: asking for one on Inkling is a
/// refusal naming the setting and the engine, not a warning.
///
/// Sabotage: return `None` from `dedicated_engine_kv_refusal` and the
/// first assert goes red.
#[test]
fn kv_pool_and_prefix_cache_are_refused_on_a_dedicated_engine() {
    let loaded = model::LoadedModel::Inkling2(load_inkling("inkling2"));
    let reason = crate::dedicated_engine_kv_refusal(&loaded, true, false)
        .expect("a KV pool on Inkling is refused");
    assert!(reason.contains("FRINK_KV_POOL_BLOCKS"), "{reason}");
    assert!(reason.contains("Inkling 2"), "{reason}");
    let reason = crate::dedicated_engine_kv_refusal(&loaded, false, true)
        .expect("a prefix cache on Inkling is refused");
    assert!(reason.contains("FRINK_PREFIX_CACHE_ENTRIES"), "{reason}");
    assert!(crate::dedicated_engine_kv_refusal(&loaded, false, false).is_none());
}

/// #745: a request's thinking fields reach the prompt a dedicated engine
/// decodes. Served with Inkling 2's own template (the checked-in oracle
/// copy), each `reasoning_effort` is answered from exactly the prompt
/// libllama renders for it at the pin (`tests/llama_renders`): the
/// prompt the engine prefilled is that render's length in this
/// vocabulary. (The fixture's random weights write no Inkling block, so
/// the parser leaves no text to compare.) `none` is the
/// template's lowest effort (`Thinking effort level: 0`), not a switch,
/// which `/v1/models` says with `thinking_off_switch: false` and a
/// `none` gear that carries no `enable_thinking`.
///
/// Sabotage: drop the top-level `reasoning_effort` handling from
/// `resolve_template_kwargs` and `none`'s prompt is the default
/// effort's, a different length.
#[tokio::test]
async fn a_dedicated_engine_decodes_the_prompt_the_request_effort_renders() {
    const N: usize = 3;
    let renders = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/llama_renders/thinkingmachines-Inkling-2-Small"
    );
    let mut loaded = load_inkling("inkling2");
    loaded.chat_template = crate::chat_template::PromptTemplate::from_source(
        Some(include_str!(
            "../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja"
        )),
        None,
        None,
    );
    let efforts = ["none", "minimal", "medium", "max"];
    // Per effort, libllama's prompt length in this vocabulary.
    let want: Vec<usize> = efforts
        .iter()
        .map(|effort| {
            let path = format!("{renders}/reasoning_effort_{effort}.prompt");
            let oracle = std::fs::read_to_string(&path).expect("a checked-in oracle render");
            let mut tokens = loaded.tokenizer.encode(&oracle, SpecialTokens::Parse);
            frink_models::tokenizer::prepend_bos(&mut tokens, loaded.bos_id);
            tokens.len()
        })
        .collect();
    assert_ne!(
        want[0], want[3],
        "the fixture must tell `none` from `max` by prompt length"
    );
    let model_name = loaded.name.clone();
    let state = Arc::new(test_state(
        Model::Inkling2(loaded),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);

    let (status, models) = get_json_uri(&app, "/v1/models").await;
    assert_eq!(status, StatusCode::OK, "{models}");
    let entry = &models["data"][0];
    assert_eq!(
        entry["thinking_off_switch"],
        serde_json::json!(false),
        "{entry}"
    );
    assert_eq!(
        entry["reasoning_effort_kwargs"]["none"],
        serde_json::json!({"reasoning_effort": "none"}),
        "{entry}"
    );

    for (effort, prompt_tokens) in efforts.iter().zip(&want) {
        let (status, body) = post_json_uri(
            &app,
            "/v1/chat/completions",
            serde_json::json!({
                "model": model_name,
                "messages": [{"role": "user", "content": "What is 2+2?"}],
                "reasoning_effort": effort,
                "reasoning_format": "none",
                "max_tokens": N,
                "temperature": 0.0,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{effort}: {body}");
        assert_eq!(
            body["usage"]["prompt_tokens"],
            serde_json::json!(prompt_tokens),
            "{effort}: the engine must decode libllama's render for this effort: {body}"
        );
    }
}

/// #753: `reasoning_tokens` counts the thinking block and not the
/// answer. `inkling2_chat` is `inkling2` with Inkling's block markers in
/// its vocabulary; a grammar of token ids makes the random weights write
/// a thinking block and then a text block, served with Inkling 2's own
/// template so the Inkling parser splits the reply. The thinking block
/// is five tokens (header, kind, `tok10`, `tok11`, `<|end_message|>`),
/// the text block four, and only the first five are reasoning. Before
/// the fix the answer was located by length, which Inkling's trailing
/// `<|end_message|>` throws off, and every token but the last was
/// charged to reasoning.
///
/// Sabotage: restore the length rule in `reasoning_tokens::count` and
/// the route reports 9 of 9, as Inkling-2-Mini did.
#[tokio::test]
async fn inkling_reasoning_tokens_count_the_thinking_block_only() {
    let mut loaded = load_inkling("inkling2_chat");
    loaded.chat_template = crate::chat_template::PromptTemplate::from_source(
        Some(include_str!(
            "../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja"
        )),
        None,
        None,
    );
    let id = |marker: &str| {
        let ids = loaded.tokenizer.encode(marker, SpecialTokens::Parse);
        assert_eq!(
            ids.len(),
            1,
            "{marker} is one token of the fixture: {ids:?}"
        );
        ids[0]
    };
    let (header, think, text, end) = (
        id("<|message_model|>"),
        id("<|content_thinking|>"),
        id("<|content_text|>"),
        id("<|end_message|>"),
    );
    let grammar = format!(
        "root ::= <[{header}]> <[{think}]> \"tok10tok11\" <[{end}]> \
         <[{header}]> <[{text}]> \"tok12\" <[{end}]>"
    );
    let model_name = loaded.name.clone();
    let state = Arc::new(test_state(
        Model::Inkling2(loaded),
        ResponseCache::new(4, Duration::from_secs(60)),
    ));
    let app = test_app_with_state(state);

    let (status, body) = post_json_uri(
        &app,
        "/v1/chat/completions",
        serde_json::json!({
            "model": model_name,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "grammar": grammar,
            "max_tokens": 32,
            "temperature": 0.0,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "tok10tok11", "{body}");
    assert_eq!(message["content"], "tok12", "{body}");
    assert_eq!(body["usage"]["completion_tokens"], 9, "{body}");
    assert_eq!(
        body["usage"]["completion_tokens_details"]["reasoning_tokens"], 5,
        "{body}"
    );
}
