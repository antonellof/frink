//! The reply to a message that stops at any character, held to
//! llama.cpp's chat session: `tests/llama_replies/continued/` is
//! `tools/oracle/chat_parse.cpp --continued` on `continued.json`.
//!
//! The message goes through the render and the posture every route uses.
//! Compared as in [`super::cuts`].

use super::coder::trimmed;
use super::*;
use crate::policy::parser::json_list::Wrapper;
use crate::policy::parser::{ReasoningFormat, ToolCallFormat};
use crate::prompt_input::RenderedPrompt;
use crate::reply_reader::ReplyReader;

#[derive(Deserialize)]
struct Continued {
    tools: Vec<ToolDef>,
    cases: Vec<Message>,
}

#[derive(Deserialize)]
struct Message {
    name: String,
    format: String,
    reasoning: Option<String>,
    reasoning_format: Option<String>,
    #[serde(default = "offered")]
    tools: bool,
    template: String,
    thought: Option<String>,
    #[serde(rename = "in")]
    field: String,
    text: String,
}

fn offered() -> bool {
    true
}

#[derive(Deserialize)]
struct Golden {
    prompt: String,
    whole: Vec<Value>,
    echo: Vec<Value>,
    rows: Vec<(usize, Vec<Value>, Vec<Value>)>,
}

const GOLDENS: &[&str] = &[
    include_str!("../../tests/llama_replies/continued/muse-glimmer-1.5.json"),
    include_str!("../../tests/llama_replies/continued/GLM-4.6.json"),
    include_str!("../../tests/llama_replies/continued/GLM-4.7-Flash.json"),
    include_str!("../../tests/llama_replies/continued/Kimi-K2-Thinking.json"),
    include_str!("../../tests/llama_replies/continued/LFM2.5-8B-A1B.json"),
    include_str!("../../tests/llama_replies/continued/unsloth-Apriel-1.5.json"),
    include_str!("../../tests/llama_replies/continued/NVIDIA-Nemotron-Nano-v2.json"),
    include_str!("../../tests/llama_replies/continued/MiniMax-M1.json"),
    include_str!("../../tests/llama_replies/continued/GigaChat3-10B-A1.8B.json"),
    include_str!("../../tests/llama_replies/continued/GigaChat3.1-10B-A1.8B.json"),
    include_str!("../../tests/llama_replies/continued/Apertus-8B-Instruct.json"),
    include_str!("../../tests/llama_replies/continued/swiss-ai-Apertus-v1.5.json"),
    include_str!("../../tests/llama_replies/continued/OVHaiLLM-Olala-v1.0-mini.json"),
    include_str!("../../tests/llama_replies/continued/ByteDance-Seed-OSS.json"),
    include_str!("../../tests/llama_replies/continued/IFM-K2-Horizon.json"),
    include_str!("../../tests/llama_replies/continued/Cohere2MoE.json"),
    include_str!(
        "../../tests/llama_replies/continued/CohereForAI-c4ai-command-r7b-12-2024-tool_use.json"
    ),
    include_str!("../../tests/llama_replies/continued/meetkai-functionary-medium-v3.2.json"),
    include_str!("../../tests/llama_replies/continued/openbmb-MiniCPM5-1B.json"),
    include_str!("../../tests/llama_replies/continued/meetkai-functionary-medium-v3.1.json"),
    include_str!("../../tests/llama_replies/continued/upstage-Solar-Open-100B.json"),
    include_str!("../../tests/llama_replies/continued/MiniMax-M2.json"),
    include_str!("../../tests/llama_replies/continued/MiniMax-M3.json"),
    include_str!("../../tests/llama_replies/continued/Mistral-Small-3.2-24B-Instruct-2506.json"),
    include_str!("../../tests/llama_replies/continued/Qwen-Qwen3-0.6B.json"),
    include_str!("../../tests/llama_replies/continued/Qwen3-Coder.json"),
    include_str!("../../tests/llama_replies/continued/Qwen3.5-4B.json"),
    include_str!("../../tests/llama_replies/continued/deepseek-ai-DeepSeek-V3.2.json"),
    include_str!("../../tests/llama_replies/continued/deepseek-ai-DeepSeek-V4.json"),
    include_str!("../../tests/llama_replies/continued/google-gemma-4-31B-it.json"),
    include_str!("../../tests/llama_replies/continued/inclusionai-ling-3.0-flash.json"),
    include_str!("../../tests/llama_replies/continued/meta-llama-Llama-3.1-8B-Instruct.json"),
    include_str!("../../tests/llama_replies/continued/mistralai-Mistral-Nemo-Instruct-2407.json"),
    include_str!("../../tests/llama_replies/continued/mistralai-NemoChonk.json"),
];

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
                      {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

fn spec() -> (Continued, Map<String, Value>) {
    let spec =
        serde_json::from_str(include_str!("../../tests/llama_replies/continued.json")).unwrap();
    let goldens = GOLDENS
        .iter()
        .flat_map(|golden| serde_json::from_str::<Map<String, Value>>(golden).unwrap())
        .collect();
    (spec, goldens)
}

/// How a route reads the reply to `case` stopped after `stop` bytes.
fn read_of(
    spec: &Continued,
    template: &PromptTemplate,
    case: &Message,
    stop: usize,
    echo: bool,
) -> (OutputPosture, Vec<ToolDef>, RenderedPrompt) {
    let mut message = json!({"role": "assistant", "content": ""});
    if let Some(thought) = &case.thought {
        message["reasoning_content"] = json!(thought);
    }
    message[&case.field] = json!(case.text[..stop]);
    let mut body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Hi"}, message],
        "continue_final_message": case.field,
        "echo": echo,
    });
    if let Some(format) = &case.reasoning_format {
        body["reasoning_format"] = json!(format);
    }
    let mut request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    let tools = if case.tools {
        spec.tools.clone()
    } else {
        Vec::new()
    };
    request.tools = tools.clone();
    request
        .validate_supported_fields(crate::off_worker::OffWorker::TEST)
        .unwrap();
    let format = case
        .reasoning
        .as_deref()
        .map(|name| ReasoningFormat::parse(name).unwrap());
    let prompt = rendered(&request, template, format);
    let calls = ToolCallFormat::parse(&case.format).unwrap();
    let posture = request.posture_of(format, calls, &prompt);
    (posture, tools, prompt)
}

/// The case's template where it is checked in beside the goldens of its
/// prompts or grammars, as every one that writes a thought is.
fn template_of(case: &Message) -> Option<PromptTemplate> {
    let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let source = ["llama_renders", "llama_grammars"].iter().find_map(|dir| {
        std::fs::read_to_string(tests.join(dir).join(format!("{}.jinja", case.template))).ok()
    });
    assert!(
        source.is_some() || case.reasoning.is_none(),
        "{}",
        case.name
    );
    Some(PromptTemplate::as_served(
        &source?,
        "<s>",
        "</s>",
        Map::new(),
    ))
}

fn rendered(
    request: &ChatCompletionRequest,
    template: &PromptTemplate,
    format: Option<ReasoningFormat>,
) -> RenderedPrompt {
    let (mode, _) = request
        .continue_final_message
        .resolve(&request.messages)
        .unwrap();
    crate::continuation::prompt_continuing_final_message(
        &request.messages,
        template,
        &request.tools,
        Map::new(),
        format,
        mode,
    )
    .unwrap_or_else(|(_, body)| panic!("{}", body.0))
}

fn reply(row: &[Value]) -> Reply {
    let text = |at: usize| row[at].as_str().unwrap().to_string();
    Reply {
        reasoning: text(1),
        content: text(2),
        calls: (3..row.len())
            .step_by(2)
            .map(|at| Call {
                name: text(at),
                arguments: text(at + 1),
                ..Call::default()
            })
            .collect(),
        error: None,
    }
}

/// What a client holds that had `start` and added `rest` to it.
fn together(start: &Reply, rest: &Reply) -> Reply {
    let mut all = start.clone();
    all.reasoning += &rest.reasoning;
    all.content += &rest.content;
    for (at, call) in rest.calls.iter().enumerate() {
        if at == all.calls.len() {
            all.calls.push(Call::default());
        }
        all.calls[at].arguments += &call.arguments;
        if !call.name.is_empty() {
            all.calls[at].name = call.name.clone();
        }
    }
    all
}

/// Stopped at every character, the finished reply is the whole message,
/// and a stream sends what is new of it, or all of it under `echo`.
/// The calls it names are the pin's: the one the message ends in or after,
/// unless that one brought its id, and those that follow.
///
/// Sabotage, each red: in `parse_output`, read the new text alone; in
/// `ReplyReader::new`, take `echo` for set; in `past_start`, return the
/// fragment.
#[test]
fn a_continued_reply_reads_as_llama_cpp_reads_it_from_every_stop() {
    let (spec, goldens) = spec();
    assert_eq!(goldens.len(), spec.cases.len());
    let mut wrong = Vec::new();
    let (mut early, mut late, mut repeated) = (0, 0, 0);
    for case in &spec.cases {
        let golden: Golden = serde_json::from_value(goldens[&case.name].clone()).unwrap();
        let whole = trimmed(reply(&golden.whole));
        assert_eq!(trimmed(reply(&golden.echo)), whole, "{}", case.name);
        assert_eq!(golden.rows.len(), case.text.chars().count());
        let own = template_of(case);
        let chatml = || PromptTemplate::as_served(CHATML, "<s>", "</s>", Map::new());
        let template = own.clone().unwrap_or_else(chatml);
        for (at, (stop, start, rest)) in golden.rows.iter().enumerate() {
            let mut check = |way: &str, got: Reply, want: Reply| {
                if got != want {
                    let before = &case.text[..*stop];
                    wrong.push(format!(
                        "{} {way} {before:?}\n  ours {got:?}\n  want {want:?}",
                        case.name
                    ));
                }
            };
            let new = &case.text[*stop..];
            let each = || new.split_inclusive(|_: char| true);
            let read = read_of(&spec, &template, case, *stop, false);
            if own.is_some() {
                let (before, text) = read.2.reply_parts();
                let written = golden.prompt.clone() + &case.text[..*stop];
                // The pin's whole prompt has this too (`llama_renders`),
                // but not as the generation prompt.
                let before = match case.name.as_str() {
                    "solar" => before.strip_suffix("<|begin|>assistant").unwrap(),
                    _ => before,
                };
                assert_eq!(
                    format!("{before}{}", text.unwrap()),
                    written,
                    "{}",
                    case.name
                );
            }
            let parsed = parse_output(new, &read.1, read.0.clone());
            let finished = Reply {
                reasoning: parsed.reasoning.unwrap_or_default(),
                content: parsed.content,
                calls: parsed
                    .calls
                    .into_iter()
                    .map(|call| Call {
                        name: call.name,
                        arguments: call.arguments,
                        ..Call::default()
                    })
                    .collect(),
                error: None,
            };
            check("whole", trimmed(finished), whole.clone());

            let (posture, tools, _) = read_of(&spec, &template, case, *stop, true);
            check(
                "echoed",
                trimmed(streamed(&(posture, tools), each()).without_ids()),
                whole.clone(),
            );

            let (mut start, mut rest) = (reply(start), reply(rest));
            // The pin finds no id in Solar's call, so it names the call the
            // message ends in again. It has one here.
            if let ("solar", [had], [call]) =
                (case.format.as_str(), &start.calls[..], &mut rest.calls[..])
            {
                assert_eq!(had.name, std::mem::take(&mut call.name));
                if call.arguments.is_empty() {
                    rest.calls.clear();
                }
            }
            // As in [`super::super::cuts`]: the pin's tag ends with the
            // newline after it, and here it has ended.
            let ours = ReplyReader::new(&read.0, &read.1).start().clone();
            if case.text[..*stop].ends_with('>') && new.starts_with('\n') {
                let next = reply(&golden.rows[at + 1].1);
                if next.calls != start.calls {
                    early += 1;
                    start = next;
                }
            }
            // A Muse call is whole at its own closing tag here, and at the
            // block's there.
            if case.format == "muse_glimmer" && case.text[..*stop].contains("</atem:invoke>") {
                start = whole.clone();
            }
            // Ling 3's rule names a tool where its name is spelled; here
            // the name has to end, since a longer one may be offered.
            if case.format == "ling3" && ours.calls.len() < start.calls.len() {
                late += 1;
                start = reply(&golden.rows[at - 1].1);
            }
            assert_eq!(ours.calls.len(), start.calls.len(), "{} {stop}", case.name);
            let read = (read.0, read.1);
            for (way, mut got) in [
                ("streamed", streamed(&read, each()).without_ids()),
                (
                    "in one piece",
                    streamed(&read, [new].into_iter()).without_ids(),
                ),
            ] {
                let names = |reply: &Reply| Reply {
                    calls: reply
                        .calls
                        .iter()
                        .map(|call| Call {
                            name: call.name.clone(),
                            arguments: String::new(),
                            ..Call::default()
                        })
                        .collect(),
                    ..Reply::default()
                };
                check("named", names(&got), names(&rest));
                // The same in an argument: a newline before a closing tag.
                if let (Some(got), Some(theirs)) = (got.calls.last_mut(), rest.calls.last()) {
                    let newline = |call: &Call| call.arguments.starts_with("\\n");
                    let had = case.text[..*stop].ends_with('\n');
                    if had && newline(theirs) && !newline(got) {
                        repeated += 1;
                        got.arguments.insert_str(0, "\\n");
                    }
                }
                // The pin sends text again that could have begun a marker.
                // The client has it, so here it is not sent.
                for (got, theirs) in [
                    (&mut got.reasoning, &rest.reasoning),
                    (&mut got.content, &rest.content),
                ] {
                    let again = theirs.strip_suffix(got.as_str()).unwrap_or("");
                    if !again.trim().is_empty() && case.text[..*stop].ends_with(again) {
                        repeated += 1;
                        got.insert_str(0, again);
                    }
                }
                check(way, trimmed(together(&start, &got)), whole.clone());
            }
        }
    }
    assert_eq!((early, late, repeated), (12, 1, 60));
    assert!(
        wrong.is_empty(),
        "{} differ\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The format after `format`, so that a new one has to be given a place.
fn next(format: ToolCallFormat) -> Option<ToolCallFormat> {
    use ToolCallFormat::*;
    Some(match format {
        Qwen25 => Llama3,
        Llama3 => Mistral,
        Mistral => Ministral3,
        Ministral3 => Qwen3Coder,
        Qwen3Coder => Glm47,
        Glm47 => Ling3,
        Ling3 => DeepSeekV32,
        DeepSeekV32 => DeepSeekV4,
        DeepSeekV4 => MiniMax,
        MiniMax => MiniMaxM3,
        MiniMaxM3 => GptOss,
        GptOss => Gemma4,
        Gemma4 => MuseGlimmer,
        MuseGlimmer => Inkling,
        Inkling => KimiK2,
        KimiK2 => MistralSmall32,
        MistralSmall32 => Lfm2,
        Lfm2 => FunctionaryV31,
        FunctionaryV31 => Solar,
        Solar => MiniCpm5,
        MiniCpm5 => JsonList(Wrapper::Apriel),
        JsonList(Wrapper::Apriel) => JsonList(Wrapper::NemotronNano2),
        JsonList(Wrapper::NemotronNano2) => JsonList(Wrapper::MiniMaxM1),
        JsonList(Wrapper::MiniMaxM1) => JsonList(Wrapper::GigaChat3),
        JsonList(Wrapper::GigaChat3) => JsonList(Wrapper::GigaChat31),
        JsonList(Wrapper::GigaChat31) => JsonList(Wrapper::Apertus),
        JsonList(Wrapper::Apertus) => JsonList(Wrapper::Apertus15),
        JsonList(Wrapper::Apertus15) => JsonList(Wrapper::Cohere),
        JsonList(Wrapper::Cohere) => Olala,
        Olala => FunctionaryV32,
        FunctionaryV32 => SeedOss,
        SeedOss => K2Horizon,
        K2Horizon => return None,
    })
}

/// Every format is held to the pin here, or cannot continue a message.
///
/// Sabotage: rename the Nemo case's format in `continued.json`; red.
#[test]
fn every_format_has_a_continued_case_or_is_refused() {
    let (spec, _) = spec();
    for format in std::iter::successors(Some(ToolCallFormat::Qwen25), |f| next(*f)) {
        let name = format.as_str();
        // Where the thought and the calls share a grammar, its reasoning
        // format goes by the same name.
        let refused = ReasoningFormat::parse(name)
            .is_some_and(|format| format.continuation_markers().is_none());
        let held = spec.cases.iter().any(|case| case.format == name);
        assert!(held != refused, "{name}: case {held}, refused {refused}");
    }
}
