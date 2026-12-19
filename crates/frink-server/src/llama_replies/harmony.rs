//! gpt-oss's replies, held to the pin's reading of
//! `tests/llama_replies/harmony_cases.json`. The served name says
//! nothing: the template picks both readers.

use super::coder::trimmed;
use super::*;

/// What this server reads of a reply that llama.cpp's parser fails:
/// the text, and never a call.
const FAILED: &[(&str, &str)] = &[
    ("unknown tool", ""),
    ("builtin", r#"{"q":1}"#),
    ("no channel", "Hello."),
];

/// Sabotage, each red: in `harmony::Header::read`, look for the function
/// in `own` alone; in `harmony_scan`, read on after the final message;
/// in `harmony::arguments`, end the body at the first `<|`.
#[test]
fn a_harmony_reply_reads_as_llama_cpp_reads_it_whole_and_at_every_cut() {
    let spec: Spec =
        serde_json::from_str(include_str!("../../tests/llama_replies/harmony_cases.json")).unwrap();
    let golden: Map<String, Value> = serde_json::from_str(include_str!(
        "../../tests/llama_replies/openai-gpt-oss-120b.json"
    ))
    .unwrap();
    assert_eq!(spec.cases.len(), golden.len());
    let source = include_str!("../../tests/llama_grammars/openai-gpt-oss-120b.jinja");
    let mut wrong = Vec::new();
    let mut failed = 0;
    for case in &spec.cases {
        let read = posture_of(source, "served", "<|start|>assistant", &spec, case);
        let want = if golden[&case.name]["whole"]["error"].is_string() {
            failed += 1;
            let (_, text) = FAILED.iter().find(|f| f.0 == case.name).unwrap();
            Reply {
                content: text.to_string(),
                ..Reply::default()
            }
        } else {
            trimmed(expected(&golden, &case.name, "whole"))
        };
        let parsed = parse_output(&case.output, &read.1, read.0.clone());
        let whole = trimmed(Reply {
            reasoning: parsed.reasoning.unwrap_or_default(),
            content: parsed.content,
            calls: parsed
                .calls
                .into_iter()
                .map(|call| Call {
                    name: call.name,
                    arguments: call.arguments,
                })
                .collect(),
            error: None,
        });
        let text = case.output.as_str();
        let mut got = vec![("whole".to_string(), whole)];
        for cut in 0..=text.len() {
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
    assert_eq!(failed, FAILED.len());
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
