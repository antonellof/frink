//! Every request field, on every wire, on both loops, streamed and not.
//!
//! The server's configuration decides which loop answers, so a field may
//! not mean one thing on one and nothing on the other. Each [`Case`]
//! gives a field a value that must change the answer, and each cell of
//! the table must either change it, the same way on both loops, or refuse
//! it by name. A field accepted and dropped leaves the answer as it was,
//! which is what a check for a 200 cannot see (#911).

use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::Router;
use frink_models::tokenizer::StopTokens;
use frink_models::Decoder;
use serde_json::{json, Value};

use crate::model::{GgufFacts, ServerTokenizer};
use crate::response_cache::ResponseCache;
use crate::serving::batch::{BatcherConfig, ContinuousBatcher};
use crate::tests::{post_json_uri, test_app_with_state, test_state};
use crate::{AppState, GgufModel, Model};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wire {
    Chat,
    ChatStream,
    Completions,
    Native,
    NativeStream,
}

const WIRES: [Wire; 5] = [
    Wire::Chat,
    Wire::ChatStream,
    Wire::Completions,
    Wire::Native,
    Wire::NativeStream,
];

impl Wire {
    fn is_chat(self) -> bool {
        matches!(self, Wire::Chat | Wire::ChatStream)
    }
    fn is_native(self) -> bool {
        matches!(self, Wire::Native | Wire::NativeStream)
    }
    fn streams(self) -> bool {
        matches!(self, Wire::ChatStream | Wire::NativeStream)
    }
    fn uri(self) -> &'static str {
        match self {
            Wire::Chat | Wire::ChatStream => frink_api::routes::V1_CHAT_COMPLETIONS,
            Wire::Completions => frink_api::routes::V1_COMPLETIONS,
            Wire::Native | Wire::NativeStream => frink_api::routes::COMPLETION,
        }
    }
    /// A sampled, seeded request of eight tokens.
    fn body(self) -> Value {
        let mut body = json!({"model": "m", "temperature": 1.0, "seed": 3});
        if self.is_chat() {
            body["messages"] = json!([{"role": "user", "content": "abcdefghij"}]);
        } else {
            body["prompt"] = json!("abcdefghij");
        }
        body[if self.is_native() {
            "n_predict"
        } else {
            "max_tokens"
        }] = json!(8);
        if self.streams() {
            body["stream"] = json!(true);
        }
        body
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loop {
    Private,
    Batch,
}

/// The id the model ends a turn on.
const EOS: usize = 3;

fn model() -> Model {
    // No weight of a multiple of 4 rows, so a row in a batch and the same
    // row alone have the same bits on every host
    // (`serving::batch::tests::one_kernel_config`).
    let mut cfg = crate::serving::batch::tests::one_kernel_config();
    cfg.vocab_size = 255;
    Model::Gguf(GgufModel {
        decoder: Arc::new(Decoder::new_random_small(cfg, 2, 255)),
        tokenizer: Arc::new(ServerTokenizer::Byte),
        stop_tokens: StopTokens::from_eos(Some(EOS)),
        bos_id: None,
        facts: GgufFacts::default(),
        is_synthetic: false,
        chat_template: crate::chat_template::PromptTemplate::plain(),
        draft: None,
        mmproj: None,
    })
}

fn state() -> AppState {
    test_state(model(), ResponseCache::new(64, Duration::from_secs(60)))
}

/// Puts the state's model behind a batch, over its paged store if it has
/// one.
fn batched(state: AppState) -> AppState {
    batched_by(state, BatcherConfig::default())
}

fn batched_by(state: AppState, config: BatcherConfig) -> AppState {
    let batcher = {
        let active = state.active().expect("a model");
        let decoder = active.generative().unwrap().gguf_decoder().unwrap();
        ContinuousBatcher::spawn_with_config_paged(
            Arc::clone(decoder),
            Arc::new(|ids: &[usize]| ids.iter().map(|&id| id as u8).collect()),
            config,
            state.paged_kv.clone(),
        )
    };
    let mut active = state.active.write().unwrap();
    let only = Arc::get_mut(active.as_mut().unwrap()).expect("the only handle");
    only.batcher = Some(batcher);
    drop(active);
    state
}

fn app(on: Loop) -> Router {
    let state = match on {
        Loop::Private => state(),
        Loop::Batch => batched(state()),
    };
    test_app_with_state(Arc::new(state))
}

/// What a client can see of an answer, without its ids and clocks.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    /// Text and finish reason per choice.
    choices: Vec<(String, Value)>,
    prompt_tokens: Value,
    completion_tokens: Value,
    /// Every token report, with the numbers rounded: logprobs per choice,
    /// then the prompt's.
    reports: Vec<Value>,
    /// The native wire's echo of its prompt.
    prompt: Value,
}

impl Seen {
    /// Leaves out the echoed prompt: the route writes it, so it can change
    /// while the model still runs the prompt it was sent.
    fn same_answer_as(&self, other: &Seen) -> bool {
        let without_echo = |seen: &Seen| Seen {
            prompt: Value::Null,
            ..seen.clone()
        };
        without_echo(self) == without_echo(other)
    }
}

/// A served answer, or the status and message of a refusal.
type Outcome = Result<Seen, (StatusCode, String)>;

/// Numbers to five places: both loops run the same kernels here, and what
/// this compares is which tokens they report.
fn rounded(v: &Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => json!((n.as_f64().unwrap() * 1e5).round() as i64),
        Value::Array(items) => items.iter().map(rounded).collect(),
        Value::Object(map) => map.iter().map(|(k, v)| (k.clone(), rounded(v))).collect(),
        other => other.clone(),
    }
}

async fn ask(app: &Router, wire: Wire, body: &Value) -> Outcome {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let request = axum::http::Request::builder()
        .method("POST")
        .uri(wire.uri())
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let raw = String::from_utf8(bytes.to_vec()).unwrap();
    if status != StatusCode::OK {
        let error: Value = serde_json::from_str(&raw).unwrap();
        let message = error["error"]["message"].as_str().unwrap().to_string();
        return Err((status, message));
    }
    if !wire.streams() {
        return Ok(seen(wire, &serde_json::from_str(&raw).unwrap()));
    }
    let frames: Vec<Value> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .map(|payload| serde_json::from_str(payload).unwrap())
        .collect();
    assert!(
        frames.iter().all(|f| f["error"].is_null()),
        "{wire:?} failed after its 200: {body} gave {raw}"
    );
    Ok(match wire {
        Wire::NativeStream => seen(wire, frames.last().expect("a final frame")),
        _ => assembled(&frames),
    })
}

fn seen(wire: Wire, body: &Value) -> Seen {
    if wire.is_native() {
        return Seen {
            choices: vec![(
                body["content"].as_str().unwrap().to_string(),
                json!([body["stop_type"], body["stopping_word"]]),
            )],
            prompt_tokens: body["tokens_evaluated"].clone(),
            completion_tokens: body["tokens_predicted"].clone(),
            reports: Vec::new(),
            prompt: body["prompt"].clone(),
        };
    }
    let choices = body["choices"].as_array().unwrap();
    let mut reports: Vec<Value> = choices.iter().map(|c| rounded(&c["logprobs"])).collect();
    reports.push(rounded(&body["prompt_logprobs"]));
    Seen {
        choices: choices
            .iter()
            .map(|c| {
                let text = if wire.is_chat() {
                    &c["message"]["content"]
                } else {
                    &c["text"]
                };
                let text = text.as_str().unwrap_or_default().to_string();
                (text, c["finish_reason"].clone())
            })
            .collect(),
        prompt_tokens: body["usage"]["prompt_tokens"].clone(),
        completion_tokens: body["usage"]["completion_tokens"].clone(),
        reports,
        prompt: Value::Null,
    }
}

/// A chat stream's chunks as the answer they spell.
fn assembled(frames: &[Value]) -> Seen {
    let mut choices: Vec<(String, Value)> = Vec::new();
    let mut usage = Value::Null;
    for frame in frames {
        if !frame["usage"].is_null() {
            usage = frame["usage"].clone();
        }
        for c in frame["choices"].as_array().unwrap() {
            let index = c["index"].as_u64().unwrap() as usize;
            if choices.len() <= index {
                choices.resize(index + 1, (String::new(), Value::Null));
            }
            choices[index].0 += c["delta"]["content"].as_str().unwrap_or_default();
            if !c["finish_reason"].is_null() {
                choices[index].1 = c["finish_reason"].clone();
            }
        }
    }
    Seen {
        choices,
        prompt_tokens: usage["prompt_tokens"].clone(),
        completion_tokens: usage["completion_tokens"].clone(),
        reports: Vec::new(),
        prompt: Value::Null,
    }
}

/// One field and a value that must change the answer.
struct Case {
    field: &'static str,
    value: Value,
    /// What the request says besides, with the field and without it: a
    /// stop string needs a text to stop, and a penalty a repetition.
    with: Value,
    on: fn(Wire) -> bool,
    /// Where it must be refused. Everywhere else it must be served.
    refused: fn(Wire, Loop) -> bool,
    /// Where serving it leaves the answer alone, so nothing here can tell
    /// it from a dropped one.
    silent: fn(Wire) -> bool,
}

fn case(field: &'static str, value: Value) -> Case {
    Case {
        field,
        value,
        with: json!({}),
        on: |_| true,
        refused: |_, _| false,
        silent: |_| false,
    }
}

impl Case {
    fn with(self, with: Value) -> Self {
        Case { with, ..self }
    }
    fn on(self, on: fn(Wire) -> bool) -> Self {
        Case { on, ..self }
    }
    fn refused(self, refused: fn(Wire, Loop) -> bool) -> Self {
        Case { refused, ..self }
    }
    fn silent(self, silent: fn(Wire) -> bool) -> Self {
        Case { silent, ..self }
    }
}

fn cases() -> Vec<Case> {
    let only_a = json!({"logit_bias": {"65": 100}});
    let only_eos = json!({"logit_bias": {"3": 100}});
    // Greedy, and `A` ahead by a little: it repeats until penalised.
    let mostly_a = json!({"logit_bias": {"65": 1.0}, "temperature": 0.0});
    vec![
        // Shared by the three wires (`UnimplementedFields`).
        case("n", json!(3)).refused(|w, _| w.is_native()),
        case("n", json!(3))
            .with(json!({"logprobs": true, "top_logprobs": 2}))
            .on(|w| w == Wire::Chat),
        case("n", json!(3))
            .with(json!({"logprobs": 2}))
            .on(|w| w == Wire::Completions),
        case("best_of", json!(3)).refused(|w, _| w.is_native() || w == Wire::ChatStream),
        case("best_of", json!(4))
            .with(json!({"n": 2, "logprobs": 1}))
            .on(|w| w == Wire::Completions),
        case("prompt_logprobs", json!(1))
            .refused(|w, l| w != Wire::Completions || l == Loop::Batch),
        // On chat it is llama.cpp's field for a continued message: only a
        // stream of one changes.
        case("echo", json!(true))
            .refused(|w, _| w.is_native())
            .silent(Wire::is_chat),
        case("echo", json!(true))
            .with(json!({"messages": [
                {"role": "user", "content": "abcdefghij"},
                {"role": "assistant", "content": "klm"},
            ]}))
            .on(Wire::is_chat)
            .silent(|w| w == Wire::Chat),
        case("echo", json!(true))
            .with(json!({"logprobs": 1}))
            .on(|w| w == Wire::Completions)
            .refused(|_, l| l == Loop::Batch),
        case("echo", json!(true))
            .with(json!({"truncate_prompt_tokens": 4}))
            .on(|w| w == Wire::Completions),
        case("use_beam_search", json!(true)).refused(|_, _| true),
        case("prompt_embeds", json!("AA==")).refused(|_, _| true),
        case("truncate_prompt_tokens", json!(4)),
        case("allowed_token_ids", json!([65, 66])),
        case("bad_words", json!(["A"])).with(only_a.clone()),
        case("skip_special_tokens", json!(false)).with(only_eos.clone()),
        case("return_tokens_as_token_ids", json!(true))
            .with(json!({"logprobs": true}))
            .on(|w| w == Wire::Chat),
        case("return_tokens_as_token_ids", json!(true))
            .with(json!({"logprobs": 1}))
            .on(|w| w == Wire::Completions),
        // No other wire reports a token on its own.
        case("return_tokens_as_token_ids", json!(true))
            .on(|w| w == Wire::ChatStream || w.is_native())
            .silent(|_| true),
        // `a_salt_is_its_own_namespace_on_every_wire_and_loop`, and
        // `serving::batch::tests::priority`.
        case("cache_salt", json!("tenant")).silent(|_| true),
        case("priority", json!(5)).silent(|_| true),
        // What is reported of a token.
        case("logprobs", json!(true))
            .on(Wire::is_chat)
            .refused(|w, _| w == Wire::ChatStream),
        case("top_logprobs", json!(2))
            .with(json!({"logprobs": true}))
            .on(|w| w == Wire::Chat),
        case("logprobs", json!(2))
            .on(|w| !w.is_chat())
            .refused(|w, _| w.is_native()),
        // The temperature is in the numbers only with the switch.
        case("post_sampling_probs", json!(true))
            .with(json!({"logprobs": true, "top_logprobs": 2, "temperature": 0.5}))
            .on(|w| w == Wire::Chat),
        case("post_sampling_probs", json!(true))
            .with(json!({"logprobs": 2, "temperature": 0.5}))
            .on(|w| w == Wire::Completions),
        case("post_sampling_probs", json!(true))
            .on(|w| w == Wire::ChatStream || w.is_native())
            .refused(|w, _| w.is_native())
            .silent(|_| true),
        case("n_probs", json!(2))
            .on(Wire::is_native)
            .refused(|_, _| true),
        // How a token is drawn.
        case("seed", json!(4)),
        case("temperature", json!(0.0)),
        case("top_k", json!(1)),
        case("top_p", json!(0.001)),
        case("min_p", json!(0.999)),
        // A lead byte with nothing after it, so the answer also ends
        // inside a character.
        case("logit_bias", json!({"226": 100})),
        case("frequency_penalty", json!(2.0)).with(mostly_a.clone()),
        case("presence_penalty", json!(2.0)).with(mostly_a.clone()),
        // A bias keeps "A" ahead until the penalty divides what the bias
        // gave it, so this is red with the penalties before the bias (#953).
        case("repetition_penalty", json!(1e6)).with(mostly_a.clone()),
        case("repeat_penalty", json!(1e6))
            .with(mostly_a)
            .on(Wire::is_native),
        // Below 1 it raises the prompt's own tokens, whatever the model says.
        case("repetition_penalty", json!(0.01)).with(json!({"temperature": 0.0})),
        case("repeat_penalty", json!(0.01))
            .with(json!({"temperature": 0.0}))
            .on(Wire::is_native),
        case("grammar", json!("root ::= [YZ]+")),
        case("json_schema", json!({"const": "q"})).on(Wire::is_native),
        case(
            "response_format",
            json!({"type": "json_schema", "json_schema": {"name": "s", "schema": {"const": "q"}}}),
        )
        .on(Wire::is_chat),
        // What ends the answer.
        case("stop", json!(["AA"])).with(only_a.clone()),
        case("stop", json!(["A"])).with(only_a),
        case("ignore_eos", json!(true)).with(only_eos),
        case("max_tokens", json!(3)).on(|w| !w.is_native()),
        // Other names of the native `n_predict`.
        case("max_tokens", json!(3))
            .with(json!({"n_predict": null, "max_tokens": 8}))
            .on(Wire::is_native),
        case("max_completion_tokens", json!(3))
            .with(json!({"n_predict": null, "max_completion_tokens": 8}))
            .on(Wire::is_native),
        case("n_predict", json!(3)).on(Wire::is_native),
    ]
}

fn merged(wire: Wire, with: &Value) -> Value {
    let mut body = wire.body();
    for (k, v) in with.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

/// Sabotage, one field per wire: after the `SharedParams` destructure, set
/// `let token_mask = Default::default();` in `chat_params.rs`,
/// `let keep_special_tokens = false;` in `openai_extra.rs` and
/// `let truncate_prompt_tokens = None;` in `completion/serve.rs`; and on
/// the batch, send `probs: Vec::new()` in `Answer::reply`. Each goes red.
#[tokio::test]
async fn every_field_changes_the_answer_on_both_loops_or_is_refused_by_name() {
    let (private, batch) = (app(Loop::Private), app(Loop::Batch));
    let mut wrong: Vec<String> = Vec::new();
    for case in cases() {
        for wire in WIRES.into_iter().filter(|w| (case.on)(*w)) {
            let without = merged(wire, &case.with);
            let mut body = without.clone();
            body[case.field] = case.value.clone();
            let mut served: Vec<Seen> = Vec::new();
            for (on, app) in [(Loop::Private, &private), (Loop::Batch, &batch)] {
                let at = format!("{} = {} on {wire:?}, {on:?}", case.field, case.value);
                match (ask(app, wire, &body).await, (case.refused)(wire, on)) {
                    (Err((status, message)), true) => {
                        if status != StatusCode::NOT_IMPLEMENTED || !message.contains(case.field) {
                            wrong.push(format!("{at}: refused with {status}: {message}"));
                        }
                    }
                    (Err(refusal), false) => wrong.push(format!("{at}: refused: {refusal:?}")),
                    (Ok(answer), true) => wrong.push(format!("{at}: not refused: {answer:?}")),
                    (Ok(answer), false) => {
                        let plain = ask(app, wire, &without).await.expect("the plain request");
                        if answer.same_answer_as(&plain) != (case.silent)(wire) {
                            wrong.push(format!("{at}: {plain:?} without it, {answer:?} with it"));
                        }
                        served.push(answer);
                    }
                }
            }
            if let [a, b] = &served[..] {
                if a != b {
                    let (field, value) = (case.field, &case.value);
                    wrong.push(format!(
                        "{field} = {value} on {wire:?}: private {a:?}, batch {b:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A field added to the table every wire shares is in [`cases`] too.
#[test]
fn every_shared_field_has_a_case() {
    let shared = serde_json::to_value(crate::unimplemented_fields::UnimplementedFields::default());
    let cases = cases();
    for field in shared.unwrap().as_object().unwrap().keys() {
        for wire in WIRES {
            assert!(
                cases.iter().any(|c| c.field == field && (c.on)(wire)),
                "`{field}` has no case on {wire:?}"
            );
        }
    }
}

/// `cache_salt` changes no answer, so its probe is what it is for: a
/// prompt stored under one salt is reused under that salt only.
///
/// Sabotage: `cache_salt: None` in `completion/serve.rs`; red.
#[tokio::test]
async fn a_salt_is_its_own_namespace_on_every_wire_and_loop() {
    let with_prefix_cache = || {
        let mut state = state();
        let cache = frink_models::PrefixCache::new(8);
        state.prefix_cache = Some(Arc::new(std::sync::Mutex::new(cache)));
        state
    };
    let with_radix_tree = || {
        let mut state = state();
        let store = {
            let active = state.active().unwrap();
            let decoder = active.generative().unwrap().gguf_decoder().unwrap();
            decoder.config.new_paged_kv(4, 512)
        };
        state.paged_kv = Some(crate::generate::PagedKvConfig {
            store: Arc::new(store),
            queue_wait: Duration::ZERO,
            radix: Some(Arc::new(std::sync::Mutex::new(
                crate::policy::radix::SaltedRadix::new(4),
            ))),
            slide_interval: 1,
            anchor_token: None,
        });
        batched(state)
    };
    for wire in [Wire::Chat, Wire::Completions, Wire::Native] {
        for (on, state) in [
            (Loop::Private, with_prefix_cache()),
            (Loop::Batch, with_radix_tree()),
        ] {
            let app = test_app_with_state(Arc::new(state));
            // The second request extends the first, and sampling keeps
            // both out of the response cache.
            let reused = |salt: &'static str, text: &'static str| {
                let app = app.clone();
                async move {
                    let mut body = wire.body();
                    body.as_object_mut().unwrap().remove("seed");
                    if wire.is_chat() {
                        body["messages"][0]["content"] = json!(text);
                    } else {
                        body["prompt"] = json!(text);
                    }
                    body["cache_salt"] = json!(salt);
                    let (status, answer) = post_json_uri(&app, wire.uri(), body).await;
                    assert_eq!(status, StatusCode::OK, "{answer}");
                    let usage = if wire.is_native() {
                        &answer["timings"]["cache_n"]
                    } else {
                        &answer["usage"]["cached_tokens"]
                    };
                    usage.as_i64().expect("a store is configured")
                }
            };
            let (first, then) = ("abcdefghijklmnop", "abcdefghijklmnopqrstuvwxyz");
            assert_eq!(reused("one", first).await, 0, "{wire:?}, {on:?}");
            assert_eq!(reused("two", then).await, 0, "{wire:?}, {on:?}: shared");
            assert!(
                reused("one", then).await > 0,
                "{wire:?}, {on:?}: not stored"
            );
        }
    }
}

/// More answers than the batch has seats are a 400 that names `-np`, as
/// llama-server's `n` runs from 1 to it, and a stream's too: it is asked
/// before the 200.
///
/// Sabotage: do not ask `refuse_choices` in `refuse_unserved`; the stream
/// answers 200.
#[tokio::test]
async fn more_answers_than_seats_are_refused_on_every_wire() {
    let two_seats = BatcherConfig {
        max_seqs: 2,
        ..BatcherConfig::default()
    };
    let app = test_app_with_state(Arc::new(batched_by(state(), two_seats)));
    for wire in [Wire::Chat, Wire::ChatStream, Wire::Completions] {
        for field in ["n", "best_of"] {
            if field == "best_of" && wire == Wire::ChatStream {
                continue;
            }
            let mut body = wire.body();
            body[field] = json!(2);
            assert!(ask(&app, wire, &body).await.is_ok(), "{field} on {wire:?}");
            body[field] = json!(3);
            let (status, message) = ask(&app, wire, &body).await.expect_err("three");
            assert_eq!(status, StatusCode::BAD_REQUEST, "{message}");
            assert!(
                message.contains(field) && message.contains("-np"),
                "{message}"
            );
        }
    }
}

/// Two cuts of one prompt are two prompts, so the response cache may not
/// answer one with the other's.
///
/// Sabotage: key `truncate_prompt_tokens: None` in
/// `response_cache::generation_key`; red.
#[tokio::test]
async fn the_response_cache_tells_two_cuts_of_a_prompt_apart() {
    let app = app(Loop::Private);
    for k in [4, 6] {
        let mut body = Wire::Chat.body();
        body["temperature"] = json!(0.0);
        body["truncate_prompt_tokens"] = json!(k);
        let answer = ask(&app, Wire::Chat, &body).await.expect("served");
        assert_eq!(answer.prompt_tokens, json!(k));
    }
}

/// `/completion` echoes the prompt it answered, which after a cut is the
/// part that was kept.
///
/// Sabotage: make `CompletionPrompt::will_keep` do nothing; red.
#[tokio::test]
async fn native_echoes_the_prompt_that_was_kept() {
    let app = app(Loop::Batch);
    for wire in [Wire::Native, Wire::NativeStream] {
        let mut body = wire.body();
        body["truncate_prompt_tokens"] = json!(4);
        let answer = ask(&app, wire, &body).await.expect("served");
        assert_eq!(answer.prompt, json!("ghij"), "{wire:?}");
        assert_eq!(answer.prompt_tokens, json!(4), "{wire:?}");
    }
}

/// `logprobs: null` and `false` ask `/completion` for nothing.
#[tokio::test]
async fn native_logprobs_switched_off_is_served() {
    let app = app(Loop::Private);
    for off in [json!(null), json!(false), json!(0)] {
        let mut body = Wire::Native.body();
        body["logprobs"] = off.clone();
        let answer = ask(&app, Wire::Native, &body).await;
        assert!(answer.is_ok(), "{off}: {answer:?}");
    }
}

/// A dedicated engine cuts the prompt, reports logprobs, and refuses what
/// needs a fork or the prompt's rows.
///
/// Sabotage: return `Vec::new()` for `probs` from `generate_engine`; red.
#[tokio::test]
async fn a_dedicated_engine_serves_or_refuses_the_same_fields() {
    let path = format!(
        "{}/../frink-models/tests/fixtures/inkling2_tiny.gguf",
        env!("CARGO_MANIFEST_DIR")
    );
    let loaded = match crate::model::load_from_path(&path).expect("it loads").model {
        crate::model::LoadedModel::Inkling2(m) => m,
        _ => panic!("the Inkling 2 engine serves it"),
    };
    let state = test_state(
        Model::Inkling2(loaded),
        ResponseCache::new(4, Duration::from_secs(60)),
    );
    let app = test_app_with_state(Arc::new(state));
    let body = |field: &str, value: Value| {
        let mut body = Wire::Completions.body();
        body[field] = value;
        body
    };
    let cut = ask(
        &app,
        Wire::Completions,
        &body("truncate_prompt_tokens", json!(2)),
    )
    .await;
    assert_eq!(cut.expect("served").prompt_tokens, json!(2));

    let scored = ask(&app, Wire::Completions, &body("logprobs", json!(1))).await;
    let reports = scored.expect("served").reports;
    assert!(
        !reports[0]["tokens"].as_array().unwrap().is_empty(),
        "{reports:?}"
    );

    for (field, value) in [
        ("n", json!(2)),
        ("best_of", json!(2)),
        ("prompt_logprobs", json!(1)),
    ] {
        let (status, message) = ask(&app, Wire::Completions, &body(field, value))
            .await
            .expect_err(field);
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert!(message.contains(field), "{message}");
    }
}
