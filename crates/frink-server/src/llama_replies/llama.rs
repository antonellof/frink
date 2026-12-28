//! Llama 3.x's replies, held to the pin's reading of
//! `tests/llama_replies/llama_cases.json`. The served name says nothing:
//! the call the template writes picks the reader.

use super::*;
use crate::policy::parser::tool_call::ToolSchema;
use crate::policy::parser::{ToolCallEvent, ToolCallFormat, ToolCallParser};

/// Where llama.cpp's parser fails the reply, this server returns its text
/// and what it can read as a call. A `<|python_tag|>` before a call is not
/// text here.
///
/// Sabotage, each red: in `ToolCallParser::find_llama`, look at the first
/// `{` alone; in `drain_llama`, keep the text between two calls; in
/// `undecided_llama`, release a blank start.
#[test]
fn a_llama_reply_reads_as_llama_cpp_reads_it_whole_and_at_every_cut() {
    let reply = |content: &str, calls: &[(&str, &str)]| Reply {
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(name, arguments)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                ..Call::default()
            })
            .collect(),
        ..Reply::default()
    };
    let text = |content: &str| reply(content, &[]);
    let weather = ("get_weather", r#"{"city":"Rome"}"#);
    let mail = ("send_mail", r#"{"to":"a@b","body":"hi"}"#);
    check_replies(
        include_str!("../../tests/llama_grammars/meta-llama-Llama-3.1-8B-Instruct.jinja"),
        "",
        include_str!("../../tests/llama_replies/llama_cases.json"),
        include_str!("../../tests/llama_replies/meta-llama-Llama-3.1-8B-Instruct.json"),
        &[
            ("python tag", reply("", &[weather])),
            ("text, python tag", reply("Hm.", &[weather])),
            ("text after a call", reply("Done.", &[weather])),
            ("arguments for parameters", reply("", &[weather])),
            ("parameters first", reply("", &[weather])),
            ("two calls, semicolon", reply("", &[weather, mail])),
            ("two calls, newline", reply("", &[weather, mail])),
            ("a list", reply("[]", &[weather])),
            (
                "unknown tool",
                text(r#"{"name": "nope", "parameters": {"city": "Rome"}}"#),
            ),
            ("missing parameters", reply("", &[("get", "{}")])),
            ("plain JSON", text(r#"{"a": 1}"#)),
            ("text then JSON", text(r#"The object {"a": 1} is fine."#)),
            ("name in JSON", text(r#"{"name": "Rome", "size": 3}"#)),
            (
                "text then name in JSON",
                text(r#"See {"name": "Rome", "size": 3}."#),
            ),
            (
                "text with a brace first",
                reply("Use { to open.", &[weather]),
            ),
        ],
    );
}

/// Whitespace before a call never reaches a client, which could not take
/// it back. The replies above are compared without it.
///
/// Sabotage: in `undecided_llama`, release a blank start.
#[test]
fn a_blank_start_is_held_until_it_is_known_to_be_text() {
    let events = |chunks: &[&str]| {
        let tool = ToolSchema::new("ping");
        let mut parser = ToolCallParser::new(ToolCallFormat::Llama3, vec![tool]);
        let mut events: Vec<_> = chunks.iter().flat_map(|c| parser.push(c)).collect();
        events.extend(parser.finish());
        let text = events.iter().filter_map(|event| match event {
            ToolCallEvent::Text(text) => Some(text.as_str()),
            _ => None,
        });
        (text.collect::<String>(), events.len())
    };
    let call = r#"{"name": "ping", "parameters": {}}"#;
    assert_eq!(events(&["\n", "\n ", call]), (String::new(), 3));
    assert_eq!(events(&["\n", "\n ", "Hi"]).0, "\n\n Hi");
    assert_eq!(events(&["\n", "\n "]).0, "\n\n ");
}

/// A Llama template names no marker, so the call it writes is what picks
/// the reader, whatever the checkpoint is served as.
///
/// Sabotage: in `PromptTemplate`, leave `implied_tools` as the probe
/// found it.
#[test]
fn the_template_picks_the_reader_under_any_name() {
    let template = PromptTemplate::as_served(
        include_str!("../../tests/llama_grammars/meta-llama-Llama-3.1-8B-Instruct.jinja"),
        "<s>",
        "</s>",
        Map::new(),
    );
    assert_eq!(ToolCallFormat::infer("not-qwen"), ToolCallFormat::Qwen25);
    assert_eq!(
        template.tool_call_format("not-qwen"),
        ToolCallFormat::Llama3
    );
}
