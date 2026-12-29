//! How this server reads a reply, held to llama-server's reading.
//!
//! `tests/llama_replies/<template>.json` is what llama.cpp's own chat
//! code at the pin (`tools/oracle/chat_parse.cpp`) makes of each output
//! in `tests/llama_replies/cases.json`: the parse of the finished text,
//! and the sum of the deltas a stream of it sends. CI's oracle job
//! regenerates both from the pin. Here the same output takes this
//! server's path: the template picks the parsers
//! ([`crate::chat_template::PromptTemplate`]), the request makes the
//! posture ([`ChatCompletionRequest::output_posture`]), and the text
//! goes through [`crate::output::parse_output`] whole and through the
//! chat stream's [`ChoiceEmitter`] in pieces.

mod coder;
mod cohere;
mod continued;
mod cuts;
mod functionary;
mod gemma;
mod harmony;
mod json_list;
mod k2_horizon;
mod kimi;
mod lfm2;
mod llama;
mod minicpm5;
mod mistral;
mod muse;
mod olala;
mod solar;
mod tagged;
mod thoughts;

use coder::trimmed;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::chat_stream_choice::ChoiceEmitter;
use crate::chat_template::PromptTemplate;
use crate::output::{parse_output, OutputPosture};
use crate::{ChatCompletionRequest, ToolDef};

const TEMPLATE: &str = include_str!("../tests/llama_renders/mistralai-NemoChonk.jinja");

#[derive(Deserialize)]
struct Spec {
    tools: Vec<Value>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    output: String,
    #[serde(default = "yes")]
    tools: bool,
    tool_choice: Option<String>,
    parallel_tool_calls: Option<bool>,
    reasoning_format: Option<String>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
struct Reply {
    reasoning: String,
    content: String,
    calls: Vec<Call>,
    /// llama-server ends the stream with this instead.
    error: Option<String>,
}

#[derive(Debug, Default, Clone, PartialEq, Deserialize)]
struct Call {
    name: String,
    arguments: String,
    /// The one the model wrote, if it wrote one.
    #[serde(default)]
    id: Option<String>,
}

impl Reply {
    /// For the goldens that hold a call's name and arguments alone.
    fn without_ids(mut self) -> Self {
        for call in &mut self.calls {
            call.id = None;
        }
        self
    }
}

fn oracle() -> (Spec, Map<String, Value>) {
    (
        serde_json::from_str(include_str!("../tests/llama_replies/cases.json")).unwrap(),
        serde_json::from_str(include_str!(
            "../tests/llama_replies/mistralai-NemoChonk.json"
        ))
        .unwrap(),
    )
}

fn expected(replies: &Map<String, Value>, case: &str, way: &str) -> Reply {
    serde_json::from_value(replies[case][way].clone()).unwrap_or_else(|e| panic!("{case}: {e}"))
}

fn posture(spec: &Spec, case: &Case) -> (OutputPosture, Vec<ToolDef>) {
    // A served name of another family: the template decides.
    posture_of(TEMPLATE, "qwen3-alias", "", spec, case)
}

/// The posture and the live tools of one case's request, as the routes
/// resolve them for a template whose prompt ends in `generation_prompt`.
fn posture_of(
    source: &str,
    served: &str,
    generation_prompt: &str,
    spec: &Spec,
    case: &Case,
) -> (OutputPosture, Vec<ToolDef>) {
    let template = PromptTemplate::as_served(source, "<s>", "</s>", Map::new());
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "Hi"}]});
    if case.tools {
        body["tools"] = json!(spec.tools);
    }
    if let Some(choice) = &case.tool_choice {
        body["tool_choice"] = json!(choice);
    }
    if let Some(parallel) = case.parallel_tool_calls {
        body["parallel_tool_calls"] = json!(parallel);
    }
    if let Some(format) = &case.reasoning_format {
        body["reasoning_format"] = json!(format);
    }
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let posture = request.output_posture(
        template.reasoning_format(served),
        template.tool_call_format(served),
        generation_prompt,
    );
    let tools = if request.tools_active() {
        request.tools.clone()
    } else {
        Vec::new()
    };
    (posture, tools)
}

/// The deltas a chat stream sends when the output arrives as `pieces`,
/// added up as a client adds them.
fn streamed<'a>(
    (posture, tools): &(OutputPosture, Vec<ToolDef>),
    pieces: impl Iterator<Item = &'a str>,
) -> Reply {
    let mut emitter = ChoiceEmitter::new(posture, tools);
    let mut deltas: Vec<_> = pieces.map(|piece| emitter.push(piece)).collect();
    deltas.push(emitter.flush());
    let mut reply = Reply::default();
    for delta in deltas {
        reply.reasoning.push_str(&delta.reasoning);
        reply.content.push_str(&delta.content);
        for call in delta.tool_calls {
            let wire = serde_json::to_value(call).unwrap();
            let index = wire["index"].as_u64().unwrap() as usize;
            reply
                .calls
                .resize(reply.calls.len().max(index + 1), Call::default());
            let call = &mut reply.calls[index];
            let made_up = crate::chat_reply::call_id(index);
            if let Some(id) = wire["id"].as_str().filter(|id| *id != made_up) {
                call.id = Some(id.to_string());
            }
            let function = &wire["function"];
            call.name += function["name"].as_str().unwrap_or("");
            call.arguments += function["arguments"].as_str().unwrap_or("");
        }
    }
    reply
}

/// Every reply of `cases`, whole, cut in two at every character and a
/// character at a time, held to the pin's `golden` for `source`.
/// `differ` is what this server reads where it reads a reply otherwise.
fn check_replies(source: &str, prompt: &str, cases: &str, golden: &str, differ: &[(&str, Reply)]) {
    let spec: Spec = serde_json::from_str(cases).unwrap();
    let golden: Map<String, Value> = serde_json::from_str(golden).unwrap();
    assert_eq!(spec.cases.len(), golden.len());
    let mut wrong = Vec::new();
    let mut seen = 0;
    for case in &spec.cases {
        let read = posture_of(source, "served", prompt, &spec, case);
        let failed = golden[&case.name]["whole"]["error"].is_string();
        let theirs = || match golden[&case.name]["whole"]["error"].as_str() {
            Some(error) => Reply {
                error: Some(error.to_string()),
                ..Reply::default()
            },
            None => trimmed(expected(&golden, &case.name, "whole")),
        };
        let want = match differ.iter().find(|d| d.0 == case.name) {
            None => theirs(),
            Some((name, ours)) => {
                seen += 1;
                assert!(failed || *ours != theirs(), "{name} no longer differs");
                ours.clone()
            }
        };
        let parsed = parse_output(&case.output, &read.1, read.0.clone());
        let whole = Reply {
            reasoning: parsed.reasoning.unwrap_or_default(),
            content: parsed.content,
            calls: parsed
                .calls
                .into_iter()
                .map(|call| Call {
                    name: call.name,
                    arguments: call.arguments,
                    id: call.id,
                })
                .collect(),
            error: None,
        };
        let text = case.output.as_str();
        let mut got = vec![("whole".to_string(), whole)];
        for cut in (0..=text.len()).filter(|at| text.is_char_boundary(*at)) {
            let halves = [&text[..cut], &text[cut..]];
            got.push((format!("cut at {cut}"), streamed(&read, halves.into_iter())));
        }
        let each = text.split_inclusive(|_: char| true);
        got.push(("a character at a time".to_string(), streamed(&read, each)));
        for (way, got) in got {
            let got = trimmed(got);
            if got != want {
                wrong.push(format!(
                    "{} {way}\n  ours {got:?}\n  want {want:?}",
                    case.name
                ));
            }
        }
    }
    assert_eq!(seen, differ.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The finished reply reads as libllama reads it.
///
/// Sabotage: in `ministral3::Calls`, emit a `CallEnd` when the arguments
/// fail; the malformed cases go red.
#[test]
fn a_whole_reply_reads_as_llama_cpp_reads_it() {
    let (spec, replies) = oracle();
    assert_eq!(spec.cases.len(), replies.len());
    for case in &spec.cases {
        let (posture, tools) = posture(&spec, case);
        let parsed = parse_output(&case.output, &tools, posture);
        let got = Reply {
            reasoning: parsed.reasoning.unwrap_or_default(),
            content: parsed.content,
            calls: parsed
                .calls
                .into_iter()
                .map(|call| Call {
                    name: call.name,
                    arguments: call.arguments,
                    id: call.id,
                })
                .collect(),
            error: None,
        };
        assert_eq!(
            got,
            expected(&replies, &case.name, "whole"),
            "{}",
            case.name
        );
    }
}

/// And the stream sends what llama-server's stream sends, wherever the
/// tokens cut the text: every one cut, every two cuts, and one character
/// at a time. Where llama-server then ends the stream with an error
/// (the finished parse lost a call it had sent), the deltas before it
/// are still the same.
///
/// Sabotage: drop the hold-back in `ministral3::Calls`' text mode; red.
#[test]
fn a_streamed_reply_reads_as_llama_cpp_streams_it_at_every_cut() {
    let (spec, replies) = oracle();
    for case in &spec.cases {
        let want = Reply {
            error: None,
            ..expected(&replies, &case.name, "streamed")
        };
        let read = posture(&spec, case);
        let text = case.output.as_str();
        let cuts: Vec<usize> = (0..=text.len())
            .filter(|at| text.is_char_boundary(*at))
            .collect();
        for (n, &a) in cuts.iter().enumerate() {
            for &b in &cuts[n..] {
                let got = streamed(&read, [&text[..a], &text[a..b], &text[b..]].into_iter());
                assert_eq!(got, want, "{} cut at {a} and {b}", case.name);
            }
        }
        let got = streamed(&read, cuts.windows(2).map(|w| &text[w[0]..w[1]]));
        assert_eq!(got, want, "{} a character at a time", case.name);
    }
}

/// Arguments go out as they are written, not when the call ends.
///
/// Sabotage: take `Ministral3` out of `ToolCallFormat::streams_arguments`
/// and hold the fragments until the end; red.
#[test]
fn the_arguments_stream_before_the_call_ends() {
    let (spec, _) = oracle();
    let case = spec.cases.iter().find(|c| c.name == "one call").unwrap();
    let (posture, tools) = posture(&spec, case);
    let mut emitter = ChoiceEmitter::new(&posture, &tools);
    let sent = |delta: crate::chat_stream_choice::Delta| {
        delta
            .tool_calls
            .into_iter()
            .map(|call| serde_json::to_value(call).unwrap()["function"].clone())
            .collect::<Vec<_>>()
    };
    let first = sent(emitter.push("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Ro"));
    assert_eq!(first[0]["name"], "get_weather");
    let arguments: String = first
        .iter()
        .filter_map(|f| f["arguments"].as_str())
        .collect();
    assert_eq!(arguments, r#"{"city": "Ro"#);
    assert_eq!(sent(emitter.push("me"))[0]["arguments"], "me");
}

/// The Responses and Messages streams read the same events: one case
/// with a thought, text and two calls, and one cut off mid-call.
#[test]
fn the_other_two_streams_carry_the_same_calls() {
    let (spec, _) = oracle();
    let case = spec.cases.iter().find(|c| c.name == "one call").unwrap();
    let (posture, tools) = posture(&spec, case);
    let turn = "[THINK]need weather[/THINK]Looking.\
                [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Rome\"}\
                [TOOL_CALLS]send_mail[ARGS]{\"to\": \"a";
    for one in [false, true] {
        let posture = posture.clone().one_call(one);
        let calls = if one { 1 } else { 2 };

        let frames = crate::responses::frames_for(turn, &posture, &tools, "length");
        let done: Vec<&Value> = frames
            .iter()
            .filter(|(name, _)| *name == "response.output_item.done")
            .map(|(_, data)| &data["item"])
            .collect();
        assert_eq!(done[0]["type"], "reasoning");
        assert_eq!(done[0]["content"][0]["text"], "need weather");
        assert_eq!(done[1]["content"][0]["text"], "Looking.");
        assert_eq!(done[2]["name"], "get_weather");
        assert_eq!(done[2]["arguments"], r#"{"city": "Rome"}"#);
        assert_eq!(done.len(), 2 + calls);
        if !one {
            assert_eq!(done[3]["arguments"], r#"{"to": "a"#);
        }

        let frames = crate::anthropic::frames_for(turn, &posture, &tools, "length");
        let of = |kind: &str, field: &str| -> String {
            frames
                .iter()
                .filter(|(_, data)| data["delta"]["type"] == kind)
                .filter_map(|(_, data)| data["delta"][field].as_str())
                .collect()
        };
        assert_eq!(of("thinking_delta", "thinking"), "need weather");
        assert_eq!(of("text_delta", "text"), "Looking.");
        let tail = if one { "" } else { r#"{"to": "a"# };
        assert_eq!(
            of("input_json_delta", "partial_json"),
            format!("{}{tail}", r#"{"city": "Rome"}"#)
        );
        let opened = frames
            .iter()
            .filter(|(_, data)| data["content_block"]["type"] == "tool_use")
            .count();
        assert_eq!(opened, calls);
    }
}

/// One Hermes block may hold several calls with commas between them:
/// llama.cpp's grammar for these templates writes it, so it is read,
/// whole and at every cut.
#[test]
fn a_hermes_block_with_several_calls_is_all_of_them() {
    let source = include_str!("../tests/llama_grammars/Qwen-Qwen3-0.6B.jinja");
    let template = PromptTemplate::as_served(source, "<|im_start|>", "<|im_end|>", Map::new());
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "f"}},
                  {"type": "function", "function": {"name": "g"}}],
    }))
    .unwrap();
    let posture = request.output_posture(None, template.tool_call_format("m"), "");
    let text = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}, \
                {\"name\": \"g\", \"arguments\": {}}\n</tool_call>\n\
                <tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";
    let call = |name: &str, arguments: &str| Call {
        name: name.to_string(),
        arguments: arguments.to_string(),
        ..Call::default()
    };
    let calls = vec![call("f", "{\"a\":1}"), call("g", "{}"), call("f", "{}")];
    let whole: Vec<Call> = parse_output(text, &request.tools, posture.clone())
        .calls
        .iter()
        .map(|c| call(&c.name, &c.arguments))
        .collect();
    assert_eq!(whole, calls);
    let read = (posture, request.tools.clone());
    for at in 0..=text.len() {
        let (head, tail) = text.split_at(at);
        assert_eq!(
            streamed(&read, [head, tail].into_iter()).calls,
            calls,
            "cut at {at}"
        );
    }
}
