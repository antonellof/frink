//! The tool-call parsers over replies no template would write.
//!
//! A reply is whatever the model wrote, and a client can steer that. So
//! each format is fed seeded random runs of every format's markers, JSON
//! pieces and stray characters, and held to what does not depend on the
//! reply meaning anything: no panic, events in order, and the same
//! answer wherever the stream happened to be cut into chunks.
//!
//! A failure prints the shortest reply found that still fails.

use super::json_list::Wrapper;
use super::tool_call::{ToolCallEvent, ToolCallFormat, ToolCallParser, ToolSchema, TOOL_MARKERS};

const FORMATS: [ToolCallFormat; 33] = [
    ToolCallFormat::Qwen25,
    ToolCallFormat::Llama3,
    ToolCallFormat::Mistral,
    ToolCallFormat::Ministral3,
    ToolCallFormat::Qwen3Coder,
    ToolCallFormat::Glm47,
    ToolCallFormat::Ling3,
    ToolCallFormat::DeepSeekV32,
    ToolCallFormat::DeepSeekV4,
    ToolCallFormat::MiniMax,
    ToolCallFormat::SeedOss,
    ToolCallFormat::K2Horizon,
    ToolCallFormat::MiniMaxM3,
    ToolCallFormat::GptOss,
    ToolCallFormat::Gemma4,
    ToolCallFormat::MuseGlimmer,
    ToolCallFormat::Inkling,
    ToolCallFormat::KimiK2,
    ToolCallFormat::MistralSmall32,
    ToolCallFormat::Lfm2,
    ToolCallFormat::FunctionaryV31,
    ToolCallFormat::Solar,
    ToolCallFormat::Olala,
    ToolCallFormat::FunctionaryV32,
    ToolCallFormat::MiniCpm5,
    ToolCallFormat::JsonList(Wrapper::Apriel),
    ToolCallFormat::JsonList(Wrapper::NemotronNano2),
    ToolCallFormat::JsonList(Wrapper::MiniMaxM1),
    ToolCallFormat::JsonList(Wrapper::GigaChat3),
    ToolCallFormat::JsonList(Wrapper::GigaChat31),
    ToolCallFormat::JsonList(Wrapper::Apertus),
    ToolCallFormat::JsonList(Wrapper::Apertus15),
    ToolCallFormat::JsonList(Wrapper::Cohere),
];

const ROUNDS: usize = 400;

const PIECES: &[&str] = &[
    "f",
    "g",
    "k",
    "n",
    " ",
    "\n",
    "\"",
    "\\",
    "\\u12",
    "{",
    "}",
    "[",
    "]",
    ",",
    ":",
    "<",
    ">",
    "|",
    "/",
    "=",
    "1",
    "-",
    "é",
    "漢",
    "🦀",
    "\u{fffd}",
    "null",
    "{}",
    "{\"k\":1}",
    "{\"k\":\"v\"}",
    "\"name\"",
    "\"arguments\"",
    "{\"name\":\"f\",\"arguments\":{\"k\":1}}",
    "{\"name\": \"f\"",
    "<tool_call>",
    "</tool_call>",
    "<function=f>",
    "</function>",
    "<parameter=k>",
    "</parameter>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "[TOOL_CALLS]",
    "[ARGS]",
    "f[ARGS]{",
    "<|python_tag|>",
    "<minimax:tool_call>",
    "</minimax:tool_call>",
    "<invoke name=\"f\">",
    "</invoke>",
    "<parameter name=\"k\">",
    "]<]minimax[>[",
    "]<]minimax[>[<tool_call>",
    "]<]minimax[>[<invoke name=\"f\">",
    "]<]minimax[>[<k>",
    "]<]minimax[>[</k>",
    "<｜DSML｜function_calls>",
    "</｜DSML｜function_calls>",
    "<｜DSML｜invoke name=\"f\">",
    "</｜DSML｜invoke>",
    "<｜DSML｜parameter name=\"k\" string=\"true\">",
    "</｜DSML｜parameter>",
    "<|start|>",
    "assistant",
    "<|channel|>",
    "commentary to=functions.f",
    "analysis",
    "final",
    "<|constrain|>json",
    "<|message|>",
    "<|call|>",
    "<|end|>",
    " to=self",
    " to=f",
    "<|tool_call>",
    "<tool_call|>",
    "call:f{",
    "k:<|\"|>",
    "<|\"|>",
    "<atem:function_calls>",
    "</atem:function_calls>",
    "<atem:invoke name=\"f\">",
    "</atem:invoke>",
    "<atem:parameter name=\"k\">",
    "</atem:parameter>",
];

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn tools() -> Vec<ToolSchema> {
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"k": {"type": "string"}, "n": {"type": "integer"}},
    });
    vec![
        ToolSchema::with_parameters("f", schema),
        ToolSchema::new("g"),
    ]
}

/// The text and the calls a client puts together from the events, or
/// what is wrong with them.
fn read<'a>(
    format: ToolCallFormat,
    chunks: impl Iterator<Item = &'a str>,
) -> Result<(String, Vec<(String, String)>), String> {
    let mut parser = ToolCallParser::new(format, tools());
    let mut events = Vec::new();
    for chunk in chunks {
        events.extend(parser.push(chunk));
    }
    events.extend(parser.finish());
    let (mut text, mut calls, mut open) = (String::new(), Vec::new(), None::<(String, String)>);
    for event in events {
        match event {
            ToolCallEvent::Text(t) => text.push_str(&t),
            ToolCallEvent::CallStart { index, name, .. } => {
                if index != calls.len() || open.is_some() {
                    return Err(format!("call {index} starts out of turn"));
                }
                open = Some((name, String::new()));
            }
            ToolCallEvent::CallArguments { index, fragment } => match &mut open {
                Some((_, arguments)) if index == calls.len() => arguments.push_str(&fragment),
                _ => return Err(format!("arguments for call {index}, which is not open")),
            },
            ToolCallEvent::CallEnd { index, arguments } => match open.take() {
                Some((name, streamed)) if index == calls.len() => {
                    if streamed != arguments {
                        return Err(format!("streamed {streamed:?}, ended with {arguments:?}"));
                    }
                    calls.push((name, arguments));
                }
                _ => return Err(format!("call {index} ends, which is not open")),
            },
        }
    }
    match open {
        // Arguments that turned out not to be JSON: `ministral3`'s docs.
        Some(call) if format == ToolCallFormat::Ministral3 => {
            calls.push(call);
            Ok((text, calls))
        }
        Some((name, _)) => Err(format!("the call of {name} never ends")),
        None => Ok((text, calls)),
    }
}

fn wrong(format: ToolCallFormat, reply: &str) -> Option<String> {
    let outcome = std::panic::catch_unwind(|| {
        let whole = read(format, std::iter::once(reply))?;
        let ends: Vec<usize> = reply.char_indices().map(|(i, _)| i).collect();
        for step in [1, 2, 5] {
            let mut cuts: Vec<usize> = ends.iter().copied().step_by(step).collect();
            cuts.push(reply.len());
            let cut = read(format, cuts.windows(2).map(|w| &reply[w[0]..w[1]]))?;
            if cut != whole {
                return Err(format!("whole: {whole:?}\n  by {step}: {cut:?}"));
            }
        }
        Ok(())
    });
    match outcome {
        Ok(result) => result.err(),
        Err(_) => Some("panicked".into()),
    }
}

fn shortest(format: ToolCallFormat, mut pieces: Vec<&str>) -> String {
    let mut at = 0;
    while at < pieces.len() {
        let mut fewer = pieces.clone();
        fewer.remove(at);
        if wrong(format, &fewer.concat()).is_some() {
            pieces = fewer;
            at = 0;
        } else {
            at += 1;
        }
    }
    pieces.concat()
}

#[test]
fn a_reply_reads_the_same_however_it_is_cut() {
    let mut failures = Vec::new();
    for format in FORMATS {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let markers = format.markers();
        let mut own = vec![markers.open, markers.close];
        own.extend(TOOL_MARKERS);
        let mut found = std::collections::BTreeSet::new();
        for _ in 0..ROUNDS {
            let pieces: Vec<&str> = (0..1 + rng.below(14))
                .map(|_| match rng.below(4) {
                    0 => own[rng.below(2)],
                    1 => own[rng.below(own.len())],
                    _ => PIECES[rng.below(PIECES.len())],
                })
                .collect();
            if wrong(format, &pieces.concat()).is_some() {
                let reply = shortest(format, pieces);
                let why = wrong(format, &reply).expect("still wrong");
                found.insert((reply.len(), reply, why));
            }
        }
        if !found.is_empty() {
            failures.push(format!("{format:?}: {} replies", found.len()));
            failures.extend(
                found
                    .iter()
                    .take(4)
                    .map(|(_, r, w)| format!("  {r:?}\n  {w}")),
            );
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

const TWO_CALLS: &str = "<minimax:tool_call>\n<invoke name=\"f\">\
    <parameter name=\"k\">v</parameter></invoke>\n<invoke name=\"g\">\
    <parameter name=\"k\">w</parameter></invoke>\n</minimax:tool_call>";

/// MiniMax-M2's template writes every call of a turn into one block. The
/// second one's tag used to go out as text when it arrived in pieces.
#[test]
fn a_second_call_in_a_minimax_block_is_a_call_in_a_stream() {
    let pieces = TWO_CALLS
        .char_indices()
        .map(|(i, c)| &TWO_CALLS[i..i + c.len_utf8()]);
    let (text, calls) = read(ToolCallFormat::MiniMax, pieces).unwrap();
    assert_eq!(text.trim(), "");
    let call = |name: &str, value: &str| (name.to_string(), format!("{{\"k\":\"{value}\"}}"));
    assert_eq!(calls, [call("f", "v"), call("g", "w")]);
}

/// Outside a block llama.cpp reads the same tag as text.
#[test]
fn a_minimax_invoke_outside_a_block_is_text() {
    let reply = "Write <invoke name=\"f\"> to call it.";
    let read = read(ToolCallFormat::MiniMax, std::iter::once(reply)).unwrap();
    assert_eq!(read, (reply.to_string(), vec![]));
}
