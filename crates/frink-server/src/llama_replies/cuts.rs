//! A reply that ends at any character of a call, in every format that
//! has one, held to what the pin makes of it: `tests/llama_replies/cuts/`
//! is `tools/oracle/chat_parse.cpp --cuts` on `cuts.json`.
//!
//! Whitespace at the edges of the thought and the text is not compared,
//! nor is the spelling of arguments that are whole JSON.

use super::coder::trimmed;
use super::*;
use crate::policy::parser::{ReasoningFormat, ToolCallFormat};

#[derive(Deserialize)]
struct Cuts {
    tools: Vec<ToolDef>,
    cases: Vec<CutCase>,
}

#[derive(Deserialize)]
struct CutCase {
    name: String,
    format: String,
    reasoning: Option<String>,
    prompt: String,
    output: String,
    parallel_tool_calls: Option<bool>,
}

const GOLDENS: &[&str] = &[
    include_str!("../../tests/llama_replies/cuts/GLM-4.6.json"),
    include_str!("../../tests/llama_replies/cuts/GLM-4.7-Flash.json"),
    include_str!("../../tests/llama_replies/cuts/MiniMax-M2.json"),
    include_str!("../../tests/llama_replies/cuts/MiniMax-M3.json"),
    include_str!("../../tests/llama_replies/cuts/Qwen-Qwen3-0.6B.json"),
    include_str!("../../tests/llama_replies/cuts/Qwen3-Coder.json"),
    include_str!("../../tests/llama_replies/cuts/deepseek-ai-DeepSeek-V3.2.json"),
    include_str!("../../tests/llama_replies/cuts/google-gemma-4-31B-it.json"),
    include_str!("../../tests/llama_replies/cuts/meta-llama-Llama-3.1-8B-Instruct.json"),
    include_str!("../../tests/llama_replies/cuts/mistralai-Mistral-Nemo-Instruct-2407.json"),
    include_str!("../../tests/llama_replies/cuts/mistralai-NemoChonk.json"),
    include_str!("../../tests/llama_replies/cuts/muse-glimmer.json"),
    include_str!("../../tests/llama_replies/cuts/openai-gpt-oss-120b.json"),
    include_str!("../../tests/llama_replies/cuts/thinkingmachines-Inkling.json"),
    include_str!("../../tests/llama_replies/cuts/Kimi-K2-Thinking.json"),
    include_str!("../../tests/llama_replies/cuts/Mistral-Small-3.2-24B-Instruct-2506.json"),
    include_str!("../../tests/llama_replies/cuts/LFM2.5-8B-A1B.json"),
    include_str!("../../tests/llama_replies/cuts/unsloth-Apriel-1.5.json"),
    include_str!("../../tests/llama_replies/cuts/NVIDIA-Nemotron-Nano-v2.json"),
    include_str!("../../tests/llama_replies/cuts/MiniMax-M1.json"),
    include_str!("../../tests/llama_replies/cuts/meetkai-functionary-medium-v3.1.json"),
    include_str!("../../tests/llama_replies/cuts/upstage-Solar-Open-100B.json"),
    include_str!("../../tests/llama_replies/cuts/openbmb-MiniCPM5-1B.json"),
    include_str!("../../tests/llama_replies/cuts/GigaChat3-10B-A1.8B.json"),
    include_str!("../../tests/llama_replies/cuts/GigaChat3.1-10B-A1.8B.json"),
    include_str!("../../tests/llama_replies/cuts/Apertus-8B-Instruct.json"),
    include_str!("../../tests/llama_replies/cuts/swiss-ai-Apertus-v1.5.json"),
    include_str!("../../tests/llama_replies/cuts/OVHaiLLM-Olala-v1.0-mini.json"),
    include_str!("../../tests/llama_replies/cuts/ByteDance-Seed-OSS.json"),
    include_str!("../../tests/llama_replies/cuts/IFM-K2-Horizon.json"),
    include_str!("../../tests/llama_replies/cuts/Cohere2MoE.json"),
    include_str!(
        "../../tests/llama_replies/cuts/CohereForAI-c4ai-command-r7b-12-2024-tool_use.json"
    ),
    include_str!("../../tests/llama_replies/cuts/meetkai-functionary-medium-v3.2.json"),
];

fn reply(row: &[Value]) -> Reply {
    let text = |at: usize| row[at].as_str().unwrap().to_string();
    trimmed(Reply {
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
    })
}

/// Whether `cut` ends in a MiniMax-M2 parameter's name, or the quote
/// after it.
fn named_key(cut: &str) -> bool {
    cut.rsplit_once("<parameter name=\"")
        .is_some_and(|(_, key)| {
            let key = key.strip_suffix('"').unwrap_or(key);
            ["text", "ok", "obj"].contains(&key)
        })
}

/// Sabotage, each red: in `ToolCallParser::end_cut_call`, push a closing
/// brace; let `cut_opener` return `None`; in `cut_value`, trim the text.
#[test]
fn a_reply_cut_off_anywhere_reads_as_llama_cpp_reads_it() {
    let spec: Cuts =
        serde_json::from_str(include_str!("../../tests/llama_replies/cuts.json")).unwrap();
    let goldens: Map<String, Value> = GOLDENS
        .iter()
        .flat_map(|golden| serde_json::from_str::<Map<String, Value>>(golden).unwrap())
        .collect();
    assert_eq!(goldens.len(), spec.cases.len());
    let mut wrong = Vec::new();
    let mut early = 0;
    for case in &spec.cases {
        let posture = OutputPosture::resolve_full(
            case.reasoning
                .as_deref()
                .map(|name| ReasoningFormat::parse(name).unwrap()),
            ToolCallFormat::parse(&case.format).unwrap(),
            &case.prompt,
        )
        .one_call(case.parallel_tool_calls == Some(false));
        let read = (posture, spec.tools.clone());
        let rows = goldens[&case.name].as_array().unwrap();
        let mut want = Reply::default();
        // What was there before the key a cut ends in.
        let mut before = Reply::default();
        for (at, row) in rows.iter().enumerate() {
            let row = row.as_array().unwrap();
            let cut = &case.output[..row[0].as_u64().unwrap() as usize];
            // llama-server ends a turn of one call with an error where a
            // second begins. Here the first is the answer.
            if row.len() > 1 {
                want = reply(row);
            } else {
                assert_eq!(case.parallel_tool_calls, Some(false), "{}", case.name);
            }
            let last = want.clone();
            if !named_key(cut) {
                before = want.clone();
            }
            if case.name == "muse-glimmer" && cut.contains("</atem:invoke>") {
                // A whole call once its own tag closes; the pin waits for
                // the one around it.
                want = reply(rows.last().unwrap().as_array().unwrap());
            } else if cut.ends_with('>') && case.output[cut.len()..].starts_with('\n') {
                // The pin's tag ends with the newline after it. Here it
                // has ended, as the pin sees it one character on.
                let next = reply(rows[at + 1].as_array().unwrap());
                early += usize::from(next != want);
                want = next;
            } else if case.name == "minimax" && named_key(cut) {
                // The pin sends a key once its name is written, this
                // server once its tag is.
                want = before.clone();
            } else if case.name.starts_with("gpt-oss") && "<|channel|".starts_with(cut)
                || case.name == "lfm2" && "<think".starts_with(cut)
            {
                // Part of one token, so no real reply ends in it.
                want.content = cut.to_string();
            }
            let parsed = parse_output(cut, &read.1, read.0.clone());
            let whole = trimmed(Reply {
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
            });
            let each = trimmed(streamed(&read, cut.split_inclusive(|_: char| true)).without_ids());
            let once = trimmed(streamed(&read, [cut].into_iter()).without_ids());
            for (way, got) in [("whole", whole), ("streamed", each), ("in one piece", once)] {
                if got != want {
                    wrong.push(format!(
                        "{} {way} {cut:?}\n  ours {got:?}\n  want {want:?}",
                        case.name
                    ));
                }
            }
            want = last;
        }
    }
    assert_eq!(early, 20, "cuts read a newline early");
    assert!(
        wrong.is_empty(),
        "{} differ\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
