use super::*;
use frink_models::config::test_dense_fixture;

mod cache_and_sessions;
mod chat_fields;
mod decode_paths;
mod embedding_routes;
mod encoder_routes;
mod live_stream;
mod model_lifecycle;
mod native_wire;
mod request_log;
mod special_text;
mod streams;
mod thinking;
mod token_fields;
mod tool_calls;
mod unusable_rows;

fn test_model() -> Model {
    // Tiny vocab (32): raw byte ids ≥32 (e.g. ASCII "hello") are OOV.
    // HTTP/chat-template tests that need full ASCII use
    // `test_model_full_byte_vocab` instead.
    let cfg = test_dense_fixture();
    Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 32)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: true,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    })
}

pub(crate) fn greedy_params(max_tokens: usize) -> GenerationParams {
    GenerationParams {
        priority: None,
        cache_salt: None,
        prompt_logprobs: None,
        reports: crate::token_probs::Reports::Nothing,
        n: 1,
        interleave_choices: false,
        logit_bias: crate::logit_bias::LogitBias::default(),
        keep_special_tokens: false,
        control_text: Default::default(),
        truncate_prompt_tokens: None,
        token_mask: crate::token_mask::TokenMask::default(),
        reasoning: None,
        max_tokens,
        sampling: SamplingParams::default(),
        seed: 1,
        stop: Vec::new(),
        stop_token_ids: Vec::new(),
        grammar: None,
        grammar_type: crate::grammar_request::GrammarType::User,
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: false,
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: None,
    }
}

/// Declares a full 0..255 byte-compatible vocab so HTTP-level tests
/// that render chat templates (ASCII role names) do not spuriously
/// reject their own prompt prefixes.
pub(crate) fn test_model_full_byte_vocab() -> Model {
    test_model_full_byte_vocab_with_eos(None)
}

/// [`test_model_full_byte_vocab`] with an end-of-generation id, so a
/// test can tell a turn the MODEL ended from one that merely ran out
/// of budget -- which is the only way `ignore_eos` is observable.
///
/// Parameterised rather than copied: a second `Model` literal here
/// is one more place a field has to be remembered.
fn test_model_full_byte_vocab_with_eos(eos: Option<usize>) -> Model {
    test_byte_model(eos, /* synthetic = */ true)
}

/// The byte-vocabulary fixture, with the two things that vary.
///
/// `synthetic` replaces the returned TEXT with a banner, which is
/// right for tests about plumbing and wrong for any test that
/// reads the answer. `eos` is what lets a turn the MODEL ended be
/// told from one that ran out of budget.
pub(crate) fn test_byte_model(eos: Option<usize>, synthetic: bool) -> Model {
    let mut cfg = test_dense_fixture();
    cfg.vocab_size = 256;
    Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 256)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::from_eos(eos),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: synthetic,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    })
}

/// The synthetic byte-vocabulary fixture with these header facts,
/// for the routes that read them (`/infill`'s FIM tokens, `/props`'
/// file type). One builder, so those tests share this fixture
/// rather than each writing a `GgufModel` literal.
pub(crate) fn test_byte_model_with_facts(facts: model::GgufFacts) -> Model {
    let mut model = test_byte_model(None, true);
    if let Model::Gguf(m) = &mut model {
        m.facts = facts;
    }
    model
}

/// The synthetic fixture with a real vocabulary in place of the
/// byte one, for the tests that read what a real tokenizer does to
/// a prompt (`/completion`'s echo, #731). The decoder is sized to
/// `vocab_size` so every id the tokenizer emits is in range.
pub(crate) fn test_model_with_vocab(
    tokenizer: ServerTokenizer,
    bos_id: Option<usize>,
    vocab_size: usize,
) -> Model {
    let mut cfg = test_dense_fixture();
    cfg.vocab_size = vocab_size;
    let mut model = test_byte_model(None, true);
    if let Model::Gguf(m) = &mut model {
        m.decoder = Arc::new(Decoder::new_random_small(cfg, 2, vocab_size));
        m.tokenizer = Arc::new(tokenizer);
        m.bos_id = bos_id;
    }
    model
}

/// One `AppState` for the HTTP-level tests, so a new field on the
/// struct is added in one place rather than in every test that
/// builds one.
pub(crate) fn test_state(model: Model, response_cache: ResponseCache) -> AppState {
    test_state_at(model, response_cache, None)
}

/// [`test_state`] with a checkpoint path on record, which is what
/// makes a model SLEEPABLE: `/sleep` refuses one it could not
/// bring back, and the plain fixture is deliberately that case.
pub(crate) fn test_state_at(
    model: Model,
    response_cache: ResponseCache,
    checkpoint_path: Option<std::path::PathBuf>,
) -> AppState {
    AppState {
        slept: Mutex::new(None),
        embedding: None,
        paged_kv: None,
        active: std::sync::RwLock::new(Some(Arc::new(ActiveModel {
            load: crate::loaded::LoadId::next(),
            id: None,
            loaded: Loaded::Generative(Arc::new(model)),
            batcher: None,
            ceiling: None,
            checkpoint_path,
            sampling: Default::default(),
        }))),
        load_in_progress: std::sync::atomic::AtomicBool::new(false),
        tasks: Arc::new(tasks::TaskRegistry::new()),
        cancels: Arc::new(cancel::CancelRegistry::new()),
        stats: stats::Stats::new(),
        streams: resume::StreamRegistry::new(),
        model_dir: None,
        response_cache: Mutex::new(response_cache),
        kv_pool: None,
        prefix_cache: None,
        sessions: session::SessionStore::new(),
        requests_total: std::sync::atomic::AtomicU64::new(0),
        request_errors_total: std::sync::atomic::AtomicU64::new(0),
        started_at: std::time::Instant::now(),
        last_request_ms: std::sync::atomic::AtomicU64::new(0),
        detection: Arc::new(health::Detection::ready(health::probe_backends())),
        mcp: None,
        continuous_batching_enabled: false,
        draft: None,
        metal_private_decode_gate: None,
        loading_model: Mutex::new(None),
        last_load_error: Mutex::new(None),
        serving: crate::stats::ServingFeed::default(),
        maintenance: Mutex::new(crate::policy::maintenance::MaintenanceGate::serving()),
        footprint: Mutex::new(crate::policy::footprint::ProbeCache::new(FOOTPRINT_TTL_MS)),
        started_unix: unix_now(),
        slot_records: slots::SlotRecords::default(),
        expert_watchers: Default::default(),
        api_keys: None,
        agents: None,
    }
}

/// A real axum `Router` wired exactly like `main()`'s (minus auth/
/// rate-limiting, which are orthogonal and already covered by
/// `limits`'s own tests), backed by a fresh
/// `test_model_full_byte_vocab()` -- so tool-calling/session tests
/// exercise the real HTTP request/response path (JSON
/// (de)serialization, routing, handler wiring, chat-template
/// rendering) via `tower::ServiceExt::oneshot`, not just the inner
/// functions directly.
pub(crate) fn test_app() -> Router {
    test_app_with_state(Arc::new(test_state(
        test_model_full_byte_vocab(),
        ResponseCache::new(1000, Duration::from_secs(3600)),
    )))
}

/// [`test_app`] over a caller-owned state, so a test can reach in
/// and swap or unload the model behind a live router.
pub(crate) fn test_app_with_state(state: Arc<AppState>) -> Router {
    // The SAME route list the server builds, not a hand-written
    // copy of it. The copy that used to live here had drifted from
    // the real one, which is the failure mode that makes an HTTP
    // test worthless: it can only ever confirm that the tests agree
    // with the tests. See `protected_routes`.
    //
    // No auth, rate-limit or CORS layer: those are configured from
    // the environment in `run`, and a test that set the environment
    // would race every other test in the process.
    Router::new()
        .route(frink_api::routes::HEALTH, get(health))
        .merge(protected_routes(&state))
        .with_state(state)
}

fn named_test_model(name: &'static str, vocab_size: usize) -> Model {
    let mut cfg = test_dense_fixture();
    cfg.name = name.into();
    cfg.vocab_size = vocab_size;
    Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 256)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: true,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    })
}

/// The same model, served through a real checkpoint's template
/// rather than the role-labeled builtin -- so a test can ask what
/// gets advertised for a checkpoint that actually has gears.
fn model_with_template(name: &'static str, source: &str) -> Model {
    let mut cfg = test_dense_fixture();
    cfg.name = name.into();
    cfg.vocab_size = 256;
    Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 256)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::default(),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: true,
        chat_template: chat_template::PromptTemplate::from_gguf_metadata(
            Some(source),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        ),
        draft: None,
        mmproj: None,
    })
}

fn active_model(state: &AppState, name: &'static str) -> Arc<ActiveModel> {
    Arc::new(ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: Some(name.to_string()),
        loaded: Loaded::Generative(Arc::new(named_test_model(name, 256))),
        batcher: None,
        ceiling: None,
        checkpoint_path: None,
        sampling: Default::default(),
    })
    .tap_into(state)
}

/// Small helper so the swap tests read as "publish this model".
trait TapInto {
    fn tap_into(self, state: &AppState) -> Self;
}
impl TapInto for Arc<ActiveModel> {
    fn tap_into(self, state: &AppState) -> Self {
        state.swap_active(Some(Arc::clone(&self)));
        self
    }
}

/// POSTs with caller-supplied headers, so the attribution tests
/// exercise the same header parsing a real client's request goes
/// through rather than calling `Attribution::from_headers` twice.
pub(crate) async fn post_json_with_headers(
    app: &Router,
    uri: &str,
    body: serde_json::Value,
    headers: &[(&str, &str)],
) -> (StatusCode, serde_json::Value) {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let mut builder = axum::http::Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(
            builder
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::json!({}));
    (status, json)
}

/// A router over a model that is NOT flagged synthetic, so the
/// decode loop actually emits chunks: `run_generation_emit`
/// suppresses `emit` for a synthetic model, and a streaming test
/// against one would see only the terminal frame.
pub(crate) fn streaming_test_app() -> Router {
    streaming_test_app_with(Default::default(), StopTokens::default())
}

/// [`streaming_test_app`] serving `sampling` as its defaults (what
/// the flags and a GGUF's keys would have set), with `stop_tokens`
/// as the model's end-of-generation set.
pub(crate) fn streaming_test_app_with(
    sampling: sampling_defaults::ServedDefaults,
    stop_tokens: StopTokens,
) -> Router {
    let mut cfg = test_dense_fixture();
    cfg.vocab_size = 256;
    let model = Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 256)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens,
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: false,
        chat_template: chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    });
    let state = test_state(model, ResponseCache::new(1000, Duration::from_secs(3600)));
    if let Some(active) = state.active.write().expect("unpoisoned").as_mut() {
        Arc::get_mut(active).expect("the only handle").sampling = sampling;
    }
    test_app_with_state(Arc::new(state))
}

/// The raw SSE body, so the tests below can assert on the `id:` and
/// `retry:` fields themselves rather than only on the JSON inside
/// `data:`. Those two fields are the whole of the replay contract
/// on the wire.
async fn post_sse_raw(app: &Router, body: serde_json::Value) -> String {
    post_sse_raw_uri(app, frink_api::routes::V1_CHAT_COMPLETIONS, body).await
}

/// The same, on any route: `/completion` streams a different
/// protocol over the same transport, and a second copy of this
/// helper would be a second thing to keep in step.
pub(crate) async fn post_sse_raw_uri(app: &Router, uri: &str, body: serde_json::Value) -> String {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

async fn get_json_with_headers(
    app: &Router,
    uri: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, serde_json::Value) {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let mut builder = axum::http::Request::builder().method("GET").uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(builder.body(axum::body::Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::json!({})),
    )
}

fn sse_field<'a>(body: &'a str, field: &str) -> Vec<&'a str> {
    body.lines()
        .filter_map(|line| line.strip_prefix(field))
        .map(str::trim)
        .collect()
}

fn resumable_request() -> serde_json::Value {
    serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "\u{1}\u{2}\u{3}"}],
        "max_tokens": 4,
        "temperature": 0,
        "stream": true,
        "stream_resumable": true,
    })
}

pub(crate) async fn post_json_uri(
    app: &Router,
    uri: &str,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::json!({}));
    (status, json)
}

/// The GET twin of [`post_json_uri`], for the routes that report
/// state rather than change it.
pub(crate) async fn get_json_uri(app: &Router, uri: &str) -> (StatusCode, serde_json::Value) {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("GET")
                .uri(uri)
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json = serde_json::from_slice(&bytes).unwrap_or(serde_json::json!({}));
    (status, json)
}

async fn post_json(app: &Router, body: serde_json::Value) -> serde_json::Value {
    post_json_uri(app, "/v1/chat/completions", body).await.1
}

fn weather_tool() -> serde_json::Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            }
        }
    })
}

fn weather_tool_def() -> ToolDef {
    ToolDef {
        kind: "function".to_string(),
        function: ToolFunctionDef {
            name: "get_weather".to_string(),
            description: Some("Get the current weather for a location.".to_string()),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"]
            })),
        },
    }
}

pub(crate) async fn get_json(app: &Router, uri: &str) -> (StatusCode, serde_json::Value) {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("GET")
                .uri(uri)
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// Every `data:` payload of an SSE response body, `[DONE]` excluded.
async fn post_sse_chunks(app: &Router, body: serde_json::Value) -> Vec<serde_json::Value> {
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let response = app
        .clone()
        .oneshot(
            axum::http::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect()
}

/// A template that grades only the OpenAI triple. `raise_exception`
/// is how a real one rejects a value it does not know, which is what
/// makes the load-time probe able to learn the vocabulary at all.
const GRADED: &str = "{% if reasoning_effort %}\
         {% if reasoning_effort not in ['low','medium','high'] %}\
           {{ raise_exception('unsupported effort') }}\
         {% endif %}E:{{ reasoning_effort }}|{% endif %}\
         {% if enable_thinking %}THINK|{% endif %}{{ messages[0].content }}";

fn graded_template() -> chat_template::PromptTemplate {
    chat_template::PromptTemplate::from_gguf_metadata(
        Some(GRADED),
        Some("qwen3"),
        false,
        true,
        None,
        None,
    )
}

fn chat_request(value: serde_json::Value) -> ChatCompletionRequest {
    serde_json::from_value(value).expect("request")
}

fn tool_request(tool_choice: serde_json::Value) -> ChatCompletionRequest {
    chat_request(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "weather in Rome?"}],
        "tools": [weather_tool()],
        "tool_choice": tool_choice,
    }))
}

/// A template with `--chat-template-kwargs`-style defaults.
fn defaulted(defaults: serde_json::Value) -> chat_template::PromptTemplate {
    let serde_json::Value::Object(defaults) = defaults else {
        panic!("defaults must be an object");
    };
    chat_template::PromptTemplate::with_default_kwargs(GRADED, defaults)
}

fn kwargs_for(
    template: &chat_template::PromptTemplate,
    extra: serde_json::Value,
) -> serde_json::Map<String, serde_json::Value> {
    let mut body = serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    chat_request(body)
        .resolve_template_kwargs(template)
        .unwrap()
}
