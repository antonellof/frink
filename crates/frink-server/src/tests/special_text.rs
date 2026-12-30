//! Which special tokens an answer is written with (#1135): `<think>` and
//! `</think>` are `CONTROL` in this vocabulary and `<call>` is
//! `USER_DEFINED`, and a grammar with a bias makes the model write
//! `<think>a</think>b<call>` with those three tokens.

use super::*;
use crate::request_defaults::RequestDefaults;
use crate::sampling_defaults::{SamplingDefaults, ServedDefaults};
use crate::serving::batch::{BatcherConfig, ContinuousBatcher};
use frink_api::routes::{COMPLETION, V1_CHAT_COMPLETIONS, V1_COMPLETIONS};
use frink_gguf::GgufValue;
use serde_json::{json, Value};

const FORCED: &str = "<think>a</think>b<call>";
/// With the token the grammar ends on.
const ALL: &str = "<think>a</think>b<call><｜end▁of▁sentence｜>";
const RAW: &str = "ab<call>";
const END: usize = 258;
const END_TEXT: &str = "<｜end▁of▁sentence｜>";

/// The byte vocabulary of the fixture with its special entries replaced.
fn vocabulary() -> frink_gguf::GgufFile {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../frink-models/tests/fixtures/bpe-specials-test-vocab.gguf"
    );
    let mut file = frink_gguf::GgufFile::open(path).expect("the vocabulary opens");
    let mut replace = |key: &str, with: [GgufValue; 3]| {
        let Some(GgufValue::Array(items)) = file.metadata.get_mut(key) else {
            panic!("no {key}");
        };
        for (id, value) in [256, 257, 259].into_iter().zip(with) {
            items[id] = value;
        }
    };
    let texts = ["<think>", "</think>", "<call>"];
    replace(
        "tokenizer.ggml.tokens",
        texts.map(|text| GgufValue::String(text.into())),
    );
    replace("tokenizer.ggml.token_type", [3, 3, 4].map(GgufValue::I32));
    file
}

/// A server over that vocabulary, its flags as `FRINK_SAMPLING_DEFAULTS`.
fn app(batched: bool, flags: Value) -> Router {
    let tokenizer = frink_models::GgufBpeTokenizer::from_gguf(&vocabulary()).unwrap();
    let mut cfg = test_dense_fixture();
    cfg.name = "qwen3".into();
    cfg.vocab_size = 260;
    let decoder = Arc::new(Decoder::new_random_small(cfg, 2, 260));
    let tokenizer = Arc::new(ServerTokenizer::Bpe(Box::new(tokenizer)));
    let batcher = batched.then(|| {
        let tokenizer = Arc::clone(&tokenizer);
        ContinuousBatcher::spawn_with_config(
            Arc::clone(&decoder),
            Arc::new(move |ids: &[usize]| tokenizer.decode_bytes(ids)),
            BatcherConfig::default(),
        )
    });
    let model = Model::Gguf(GgufModel {
        decoder,
        tokenizer,
        stop_tokens: StopTokens::from_eos(Some(END)),
        bos_id: None,
        facts: model::GgufFacts::default(),
        is_synthetic: false,
        chat_template: chat_template::PromptTemplate::from_gguf_metadata(
            Some("{{ messages[0].content }}"),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        ),
        draft: None,
        mmproj: None,
    });
    let mut state = test_state(model, ResponseCache::new(4, Duration::from_secs(60)));
    let active = state.active.get_mut().unwrap().as_mut().unwrap();
    let active = Arc::get_mut(active).expect("the only handle");
    active.batcher = batcher;
    let flags: SamplingDefaults = serde_json::from_value(flags).expect("valid flags");
    active.sampling = ServedDefaults {
        knobs: flags.knobs().unwrap(),
        request: Arc::new(RequestDefaults::from_defaults(&flags).unwrap()),
    };
    test_app_with_state(Arc::new(state))
}

/// The forced answer on `route`, with `extra` laid over the request.
fn forced(route: &str, extra: Value) -> Value {
    let mut body = json!({
        "model": "m", "temperature": 0, "max_tokens": 16,
        "grammar": format!("root ::= \"{FORCED}\""),
        "logit_bias": {"256": 100, "257": 100, "259": 100},
    });
    if route == V1_CHAT_COMPLETIONS {
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
    } else {
        body["prompt"] = json!("hi");
    }
    for (key, value) in extra.as_object().unwrap() {
        body[key] = value.clone();
    }
    body
}

async fn ask(app: &Router, route: &str, extra: Value) -> Value {
    let (status, answer) = post_json_uri(app, route, forced(route, extra)).await;
    assert_eq!(status, StatusCode::OK, "{route}: {answer}");
    answer
}

/// The text of both raw routes, and of `/completion`'s stream.
async fn raw_texts(app: &Router, extra: Value) -> [String; 3] {
    let v1 = ask(app, V1_COMPLETIONS, extra.clone()).await;
    let native = ask(app, COMPLETION, extra.clone()).await;
    let mut body = forced(COMPLETION, extra);
    body["stream"] = json!(true);
    let sse = post_sse_raw_uri(app, COMPLETION, body).await;
    let streamed = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str::<Value>(data).unwrap())
        .filter(|frame| frame["stop"] == false)
        .map(|frame| frame["content"].as_str().unwrap().to_string())
        .collect();
    [
        v1["choices"][0]["text"].as_str().unwrap().to_string(),
        native["content"].as_str().unwrap().to_string(),
        streamed,
    ]
}

/// The grammar reads the hidden tokens' text, or it would not end here.
///
/// Sabotage: `false` in `ControlText::hides`; red. `self.special` out of
/// `RequestDefaults::keep_special_tokens`; red.
#[tokio::test]
async fn a_raw_completion_hides_control_tokens_unless_asked() {
    for batched in [false, true] {
        let hiding = app(batched, json!({}));
        let special = app(batched, json!({"special": true}));
        for (app, extra, want) in [
            (&hiding, json!({}), RAW),
            (&hiding, json!({"skip_special_tokens": false}), ALL),
            (&special, json!({}), ALL),
            (&special, json!({"skip_special_tokens": true}), RAW),
        ] {
            let got = raw_texts(app, extra.clone()).await;
            assert_eq!(got, [want; 3], "batched {batched}, {extra}");
        }
        let answer = ask(&hiding, V1_COMPLETIONS, json!({})).await;
        assert_eq!(answer["usage"]["completion_tokens"], 5, "{answer}");
        assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
    }
}

/// The end marker is a control token: `--special` writes it, on chat too.
///
/// Sabotage: `keep_special_tokens: false` in `UnimplementedFields::params`;
/// red.
#[tokio::test]
async fn the_special_flag_writes_the_token_that_ends_the_answer() {
    let end = json!({"grammar": null, "logit_bias": {END.to_string(): 100}});
    for (flags, want) in [(json!({}), ""), (json!({"special": true}), END_TEXT)] {
        for batched in [false, true] {
            let app = app(batched, flags.clone());
            assert_eq!(raw_texts(&app, end.clone()).await, [want; 3], "{flags}");
            let chat = ask(&app, V1_CHAT_COMPLETIONS, end.clone()).await;
            let content = chat["choices"][0]["message"]["content"].as_str();
            assert_eq!(content.unwrap_or(""), want, "{chat}");
        }
    }
}

/// A reported token has the text it has in `text`, so `text_offset`
/// indexes it; an echoed prompt keeps its own.
///
/// Sabotage: `decode_piece` for the answer in `openai_extra`; red.
#[tokio::test]
async fn a_hidden_token_has_no_text_in_the_logprobs() {
    let app = app(false, json!({}));
    let answer = ask(&app, V1_COMPLETIONS, json!({"logprobs": 1})).await;
    let report = &answer["choices"][0]["logprobs"];
    assert_eq!(report["tokens"], json!(["", "a", "", "b", "<call>"]));
    assert_eq!(report["text_offset"], json!([0, 0, 1, 1, 2]));

    let extra = json!({"logprobs": 1, "echo": true, "prompt": "<think>"});
    let answer = ask(&app, V1_COMPLETIONS, extra).await;
    let choice = &answer["choices"][0];
    assert_eq!(choice["text"], format!("<think>{RAW}"));
    assert_eq!(
        choice["logprobs"]["tokens"],
        json!(["<think>", "", "a", "", "b", "<call>"])
    );
    assert_eq!(choice["logprobs"]["text_offset"][1], 7);

    let extra = json!({"logprobs": 1, "return_tokens_as_token_ids": true});
    let answer = ask(&app, V1_COMPLETIONS, extra).await;
    let report = &answer["choices"][0]["logprobs"];
    assert_eq!(report["tokens"][0], "token_id:256");
}

/// llama-server would never match this one: the token's text is empty.
///
/// Sabotage: take the `is_stop_token` test out of `AnswerTokens::choose`;
/// red.
#[tokio::test]
async fn a_stop_string_that_is_a_hidden_token_still_stops() {
    for batched in [false, true] {
        let app = app(batched, json!({}));
        let got = raw_texts(&app, json!({"stop": ["</think>"]})).await;
        assert_eq!(got, ["a"; 3], "batched {batched}");
    }
}

/// Sabotage: `ControlText::raw(false)` in `chat_params`; red.
#[tokio::test]
async fn a_chat_answer_still_finds_its_reasoning_block() {
    for batched in [false, true] {
        for (flags, end) in [(json!({}), ""), (json!({"special": true}), END_TEXT)] {
            let app = app(batched, flags);
            let chat = ask(&app, V1_CHAT_COMPLETIONS, json!({})).await;
            let message = &chat["choices"][0]["message"];
            assert_eq!(message["reasoning_content"], "a", "{chat}");
            assert_eq!(message["content"], format!("b<call>{end}"), "{chat}");
        }
    }
}
