//! Muse's replies: a message for each one it speaks to. Upstream has one
//! parser for Muse Glimmer and Muse Spark, and it reads these alike with
//! all three templates.

use super::*;
use crate::policy::parser::ReasoningFormat;

const SOURCE: &str = include_str!("../../tests/llama_grammars/muse-glimmer-1.5.jinja");

/// Where llama.cpp fails a reply its grammar would not have let the model
/// write, this server returns the text and the calls in it.
///
/// Sabotage, each red: in `muse::Messages::step`, let a message follow the
/// answer, or end a preamble as the answer ends; in its `text`, keep no
/// thought; in `ToolCallParser::invoke_opener`, take Muse's bare; in
/// `emit_text`, leave Muse out of the families whose calls end the text.
#[test]
fn a_muse_reply_reads_as_llama_cpp_reads_it() {
    let read = |reasoning: &str, content: &str, calls: &[(&str, &str)]| Reply {
        reasoning: reasoning.to_string(),
        content: content.to_string(),
        calls: calls
            .iter()
            .map(|(name, arguments)| Call {
                name: name.to_string(),
                arguments: arguments.to_string(),
                id: None,
            })
            .collect(),
        ..Reply::default()
    };
    let weather = |arguments| read("", "", &[("get_weather", arguments)]);
    let put = |arguments| read("", "", &[("put", arguments)]);
    let rome = r#"{"city":"Rome"}"#;
    let markup = "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
                  <atem:invoke name=\"get_weather\">\n\
                  <atem:parameter name=\"city\">Rome</atem:parameter>\n\
                  </atem:invoke>\n</atem:function_calls>";
    check_replies(
        SOURCE,
        "<|start|>assistant",
        include_str!("../../tests/llama_replies/muse_cases.json"),
        include_str!("../../tests/llama_replies/muse-glimmer-1.5.json"),
        &[
            ("integer with space", weather(r#"{"city":"Rome","days":3}"#)),
            (
                "integer that is a word",
                weather(r#"{"city":"Rome","days":"three"}"#),
            ),
            ("bad object", put(r#"{"obj":"{\"a\": "}"#)),
            ("bad boolean", put(r#"{"ok":true}"#)),
            ("unknown argument", weather(r#"{"city":"Rome","nope":1}"#)),
            ("unknown tool", read("", "", &[])),
            ("thought, unknown tool", read("Hm.", "", &[])),
            ("header and block disagree", weather(rome)),
            ("recipient tool", weather(rome)),
            ("text in front of the block", weather(rome)),
            (
                "two invokes",
                read("", "", &[("ping", "{}"), ("ping", "{}")]),
            ),
            ("no header", read("", "Hello.", &[])),
            ("choice none, call", read("Hm.", markup, &[])),
            ("no tools, a call", read("Hm.", markup, &[])),
            ("required, final", read("Hm.", "Hi.", &[])),
            (
                "required, two thoughts",
                read("Hm.Hm.", "", &[("get_weather", rome)]),
            ),
        ],
    );
}

/// `<|eom|>` closes the thought too, so a turn that stopped there would hold
/// no answer.
///
/// Sabotage: in `PromptTemplate::new`, leave `muse` out of the filter; red.
#[test]
fn a_muse_turn_does_not_stop_after_its_thought() {
    let template = PromptTemplate::as_served(SOURCE, "<s>", "</s>", Map::new());
    assert_eq!(template.end_of_turn(), None);
}

/// A thinking budget counts from the thought's header, whose start the
/// prompt wrote.
///
/// Sabotage: in `prompt_prefill`, feed nothing where the block is absent;
/// red.
#[test]
fn a_muse_budget_sees_the_whole_header() {
    use crate::reasoning_budget::{BudgetTokens, ReasoningBudget};
    let bytes = |text: &str| text.bytes().map(usize::from).collect::<Vec<_>>();
    let armed = ReasoningBudget::from_tokens(BudgetTokens::Tokens(3), None)
        .armed(
            Some(ReasoningFormat::MuseGlimmer),
            "<|start|>assistant",
            bytes,
            false,
        )
        .unwrap();
    let ReasoningBudget::Armed(plan, _) = armed else {
        panic!("a budget of three arms");
    };
    let mut seen = plan.prefill.clone();
    seen.extend(bytes(" to=self<|message|>"));
    assert_eq!(vec![seen], plan.start_seqs);
    assert_eq!(plan.forced, bytes("<|eom|>"));
}
