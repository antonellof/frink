//! Qwen3-Coder's replies, on a template without a thought (Qwen3-Coder)
//! and one whose prompt opens it (Qwen3.5), held to the pin's reading of
//! `tests/llama_replies/coder_cases.json`.
//!
//! Two things are compared without the whitespace at their edges, where
//! this server's `<think>` reader and its text in front of a call differ
//! from llama.cpp's: the thought and the text. The cases in [`DIFFER`]
//! are read otherwise here.

use super::*;

const TEMPLATES: [(&str, &str, &str); 2] = [
    (
        include_str!("../../tests/llama_grammars/Qwen3-Coder.jinja"),
        include_str!("../../tests/llama_replies/Qwen3-Coder.json"),
        "<|im_start|>assistant\n",
    ),
    (
        include_str!("../../tests/llama_grammars/Qwen3.5-4B.jinja"),
        include_str!("../../tests/llama_replies/Qwen3.5-4B.json"),
        "<|im_start|>assistant\n<think>\n",
    ),
];

/// What this server makes of a reply that llama.cpp's reads otherwise:
/// the text and the arguments of the one call. Only a call sampled
/// without the grammar is any of them.
const DIFFER: &[(&str, &str, &str)] = &[
    // No newline on both sides of a closing tag, and none with both
    // after it: the first bare tag ends the value (docs/adr/0009).
    ("closer without a newline before", "", r#"{"path":"a.txt"}"#),
    (
        "newline before the closer, none after",
        "",
        r#"{"path":"a.txt"}"#,
    ),
    ("value ends at the reply's end", "", r#"{"path":"a""#),
    ("two inline values", "", r#"{"path":"a.txt","text":"b"}"#),
    (
        "newline argument, then an inline closer",
        "",
        r#"{"lines":3,"path":"a.txt"}"#,
    ),
    ("integer, inline closer", "", r#"{"path":"a","lines":3}"#),
    // llama.cpp drops the call.
    ("undeclared parameter", "", r#"{"path":"a","zz":3}"#),
    (
        "integer value that is not one",
        "",
        r#"{"path":"a","lines":"x"}"#,
    ),
    // The same for a space around a value that is no string, which
    // neither grammar writes: llama.cpp streams the value, then returns
    // no call.
    (r#"num = "3 ", with whitespace"#, "", r#"{"num":3}"#),
    (r#"num = " 3", with whitespace"#, "", r#"{"num":3}"#),
    (r#"num = "\n3", with whitespace"#, "", r#"{"num":3}"#),
    (r#"flag = "true ", with whitespace"#, "", r#"{"flag":true}"#),
    (
        r#"obj = "{\"a\":1} ", with whitespace"#,
        "",
        r#"{"obj":{"a":1}}"#,
    ),
    (r#"ref = "3 ", with whitespace"#, "", r#"{"ref":3}"#),
    (
        r#"lines = "3 ", with whitespace"#,
        "",
        r#"{"path":"a","lines":3}"#,
    ),
    (
        r#"lines = " 3", with whitespace"#,
        "",
        r#"{"path":"a","lines":3}"#,
    ),
    // llama.cpp drops the text.
    ("text after the call", "Done.", r#"{"path":"a"}"#),
];

/// The arguments without whitespace between their tokens: llama.cpp hands
/// a nested value on as it was written. They need not be whole JSON.
fn same_spelling(arguments: &str) -> String {
    if let Ok(value) = serde_json::from_str::<Value>(arguments) {
        return value.to_string();
    }
    let (mut string, mut escaped) = (false, false);
    arguments
        .chars()
        .filter(|&c| {
            let keep = string || !c.is_whitespace();
            string ^= c == '"' && !escaped;
            escaped = string && c == '\\' && !escaped;
            keep
        })
        .collect()
}

pub(super) fn trimmed(mut reply: Reply) -> Reply {
    reply.reasoning = reply.reasoning.trim().to_string();
    reply.content = reply.content.trim().to_string();
    reply.error = None;
    for call in &mut reply.calls {
        call.arguments = same_spelling(&call.arguments);
    }
    reply
}

#[test]
fn a_reply_reads_as_llama_cpp_reads_it_whole_and_at_every_cut() {
    let spec: Spec =
        serde_json::from_str(include_str!("../../tests/llama_replies/coder_cases.json")).unwrap();
    let mut wrong = Vec::new();
    for (source, golden, prompt) in TEMPLATES {
        let golden: Map<String, Value> = serde_json::from_str(golden).unwrap();
        for case in &spec.cases {
            let read = posture_of(source, "served", prompt, &spec, case);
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
            let mut want = trimmed(expected(&golden, &case.name, "whole"));
            if let Some((_, text, arguments)) = DIFFER.iter().find(|d| d.0 == case.name) {
                assert_ne!(whole, want, "{} no longer differs", case.name);
                let (_, tool) = case.output.split_once("<function=").unwrap();
                let (tool, _) = tool.split_once('>').unwrap();
                want.content = text.to_string();
                want.calls = vec![Call {
                    name: tool.to_string(),
                    arguments: arguments.to_string(),
                }];
            }
            if whole != want {
                wrong.push(format!("{}\n  ours {whole:?}\n  want {want:?}", case.name));
                continue;
            }
            let text = case.output.as_str();
            let cuts: Vec<usize> = (0..=text.len())
                .filter(|at| text.is_char_boundary(*at))
                .collect();
            for &cut in &cuts {
                let got = trimmed(streamed(&read, [&text[..cut], &text[cut..]].into_iter()));
                assert_eq!(got, want, "{} cut at {cut}", case.name);
            }
            let got = trimmed(streamed(&read, cuts.windows(2).map(|w| &text[w[0]..w[1]])));
            assert_eq!(got, want, "{} a character at a time", case.name);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// What a client was sent of a call never changes: nothing of a value
/// goes out while its end is in doubt, and a bare closing tag leaves it
/// in doubt until the full one arrives or the reply ends.
///
/// Sabotage: let `ToolCallParser::value_end` take a bare tag before the
/// end; red.
#[test]
fn a_value_is_held_until_its_end_is_certain() {
    let spec: Spec =
        serde_json::from_str(include_str!("../../tests/llama_replies/coder_cases.json")).unwrap();
    let (source, _, prompt) = TEMPLATES[0];
    let (posture, tools) = posture_of(source, "served", prompt, &spec, &spec.cases[0]);
    let head = "<tool_call>\n<function=write_file>\n<parameter=path>\na.xml</parameter>";
    for (tail, want) in [
        ("", r#"{"path":"a.xml""#),
        ("\n</function>\n</tool_call>", r#"{"path":"a.xml"}"#),
        (
            "b\n</parameter>\n</function>\n",
            r#"{"path":"a.xml</parameter>b"}"#,
        ),
    ] {
        let mut emitter = ChoiceEmitter::new(
            posture.reasoning_parser(),
            Some(posture.tool_call_parser(&tools)),
        );
        let sent = |delta: crate::chat_stream_choice::Delta| -> String {
            delta
                .tool_calls
                .into_iter()
                .filter_map(|call| {
                    let wire = serde_json::to_value(call).unwrap();
                    wire["function"]["arguments"].as_str().map(str::to_string)
                })
                .collect()
        };
        assert_eq!(sent(emitter.push(head)), "", "before {tail:?}");
        let arguments = sent(emitter.push(tail)) + &sent(emitter.flush());
        assert_eq!(arguments, want, "after {tail:?}");
    }
}
