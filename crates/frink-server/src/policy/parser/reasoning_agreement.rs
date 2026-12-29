//! Streaming equals buffered for the reasoning split, at every cut
//! (#679).
//!
//! Kept beside [`super::reasoning`] rather than inside it so that file
//! stays about the parser. Every fixture is cut once at every char
//! boundary and once at every char, and the concatenated stream must be
//! the whole-text parse.

use super::reasoning::{
    PromptBlock, ReasoningDelta, ReasoningFormat, ReasoningParser, TOOL_HOLD_MAX,
};

/// Feed `pieces` one push each, then flush.
fn stream(parser: &mut ReasoningParser, pieces: &[&str]) -> ReasoningDelta {
    let mut out = ReasoningDelta::default();
    for piece in pieces {
        let delta = parser.push(piece);
        out.reasoning.push_str(&delta.reasoning);
        out.content.push_str(&delta.content);
    }
    let tail = parser.flush();
    out.reasoning.push_str(&tail.reasoning);
    out.content.push_str(&tail.content);
    out
}

/// Every output shape the parsers have to agree on: blocks opened
/// by the output, by the prompt, and closed by the prompt; quoted
/// tags; whitespace on both sides of each marker; split and
/// multi-byte markers; tool markers inside and past the hold window;
/// the adaptive leading closer; and both channel grammars.
fn agreement_fixtures() -> Vec<(ReasoningFormat, PromptBlock, String)> {
    use PromptBlock::{Absent, Closed, Open};
    use ReasoningFormat as F;
    let mut fixtures: Vec<(ReasoningFormat, PromptBlock, String)> = [
        (
            F::Think,
            Absent,
            "<think>step one.\nstep two.</think>The answer is 4.",
        ),
        (F::Think, Absent, "\n\n<think>\n\nhmm  \n</think>\n\nHi \n"),
        (F::Think, Absent, "  plain answer, no block\n"),
        (
            F::Think,
            Absent,
            "Use the <think> tag to reason. Then answer.",
        ),
        (F::Think, Absent, "<thinking>is not the opener</thinking>"),
        (F::Think, Absent, "<think></think>"),
        (F::Think, Absent, "<think>  \n </think>  \n "),
        (F::Think, Absent, "<think>cut off </th"),
        (F::Think, Absent, "<thi"),
        (F::Think, Open, "\nOkay, so\n</think>\n\nHello!\n"),
        (
            F::Think,
            Open,
            "weighing</think>Use <think> here </think> too.",
        ),
        (F::Think, Open, "no closer, trailing space \n"),
        (F::Think, Open, "   "),
        (F::Think, Closed, "\n<think>x</think>  Paris."),
        (
            F::Qwen3Coder,
            Open,
            "\nlook it up\n<tool_call>\n<function=f>\n<parameter=a>\n</think>\n</parameter>\n",
        ),
        (F::Qwen3Coder, Absent, "<think>a <tool_</think>\n\nhi"),
        (F::Think, Open, "r é ü</think>\n\nçontent"),
        (
            F::DeepSeekV32,
            Open,
            "I could call <｜DSML｜function_calls> here, but I won't. </think> No tool.",
        ),
        (
            F::DeepSeekV32,
            Open,
            "look it up \n<｜DSML｜function_calls>{\"a\":1}",
        ),
        (
            F::MiniMaxM3,
            Absent,
            "</mm:think>\n\nStraight to the answer.",
        ),
        (F::MiniMaxM3, Absent, "  \n</mm:think>Straight."),
        (
            F::MiniMaxM3,
            Absent,
            "<mm:think>\nweighing\n</mm:think>\ndone",
        ),
        (F::MiniMaxM3, Absent, "</mm:thought> hmm"),
        (
            F::SeedOss,
            Absent,
            "<seed:think>weigh </seed:th it</seed:think>done",
        ),
        (F::SeedOss, Open, "weighing</seed:think>\ndone"),
        (
            F::Gemma4,
            Absent,
            "<|channel>thought\nmulling<channel|>the answer",
        ),
        (
            F::GptOss,
            Absent,
            "<|channel|>analysis<|message|>step one<|end|>\
             <|channel|>final<|message|>done<|return|>",
        ),
        (F::GptOss, Absent, "plain answer"),
        (
            F::MuseGlimmer,
            Open,
            " to=self<|message|>quick thought to=user<|message|>Here you go.<|eot|>",
        ),
        (
            F::MuseGlimmer,
            Open,
            " to=self<|message|>step one\nstep two<|eom|>\
             <|start|>assistant to=user<|message|>Done: 42.<|eot|>",
        ),
        (
            F::Inkling,
            Absent,
            "<|message_model|><|content_thinking|>weigh <|content_text|> it<|end_message|>\
             <|message_model|><|content_text|>done<|end_mes",
        ),
        (
            F::Inkling,
            Open,
            "<|content_text|>hi<|end_message|><|message_model|>f\
             <|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":[1,2]}}<|end_message|>",
        ),
        (F::Inkling, Absent, "no header, dropped"),
        (
            F::Olala,
            Open,
            "weigh <|chan it<|channel_end|><|channel_start|>final<|content|>done<|channel_end|>\
             <|channel_start|>tools<|content|><toolcalls></toolcalls><|channel_end|>",
        ),
        (
            F::Cohere2,
            Open,
            "weigh <|END_ it<|START_TEXT|>done <|END_x<|END_TEXT|><|START_ACTION|>[\"<|END_ACTION|>\"]\
             <|END_ACTION|><|END_OF_TURN_TOKEN|>",
        ),
        (
            F::CommandR7b,
            Absent,
            "<|START_THINKING|>weigh <|START_ACTION|> it<|END_THINKING|><|START_RESPONSE|>done",
        ),
        (
            F::Olala,
            Open,
            "cut in the header<|channel_end|><|channel_sta",
        ),
    ]
    .into_iter()
    .map(|(f, b, t)| (f, b, t.to_string()))
    .collect();
    // A closer that completes inside the tool-hold window wins; one
    // past it loses to the tool call, however the text arrives.
    let inside = "x".repeat(TOOL_HOLD_MAX - 40);
    let past = "x".repeat(TOOL_HOLD_MAX + 1);
    fixtures.push((
        F::DeepSeekV32,
        Open,
        format!("quoting <｜DSML｜ {inside}</think>answer"),
    ));
    fixtures.push((
        F::DeepSeekV32,
        Open,
        format!("calling <｜DSML｜{past}</think>tail"),
    ));
    fixtures
}

/// Feed `pieces` one push each, then flush.
fn streamed(format: ReasoningFormat, block: PromptBlock, pieces: &[&str]) -> ReasoningDelta {
    let mut parser = ReasoningParser::with_block(format, block, true);
    stream(&mut parser, pieces)
}

/// #679's done-when: the concatenated stream equals the whole-text
/// parse for every fixture, cut once at every char boundary, and
/// cut at every char. Chunks are whole chars because the
/// detokenizer never hands the parser half of one.
///
/// Sabotage: put `parse_complete`'s old `.trim()` back; every
/// fixture with whitespace at an edge goes red.
#[test]
fn the_stream_equals_the_whole_text_parse_at_every_cut() {
    for (format, block, text) in agreement_fixtures() {
        let whole = ReasoningParser::with_block(format, block, true).parse_complete(&text);
        let cuts: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        for &cut in &cuts {
            let (a, b) = text.split_at(cut);
            assert_eq!(
                streamed(format, block, &[a, b]),
                whole,
                "{format:?}/{block:?} cut at {cut}: {text:?}"
            );
        }
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(
            streamed(format, block, &pieces),
            whole,
            "{format:?}/{block:?} one char per chunk: {text:?}"
        );
    }
}

/// The fixtures above are worth nothing if they split to nothing:
/// pin a few whole-text answers so a parser that dropped everything
/// cannot pass the agreement test by agreeing with itself.
#[test]
fn the_agreement_fixtures_split_the_way_upstream_does() {
    let split = |format, block, text: &str| {
        ReasoningParser::with_block(format, block, true).parse_complete(text)
    };
    let s = split(
        ReasoningFormat::Think,
        PromptBlock::Absent,
        "\n\n<think>\n\nhmm  \n</think>\n\nHi \n",
    );
    assert_eq!((s.reasoning.as_str(), s.content.as_str()), ("hmm", "Hi \n"));
    let s = split(
        ReasoningFormat::Think,
        PromptBlock::Absent,
        "<think>  \n </think>  \n ",
    );
    assert_eq!((s.reasoning.as_str(), s.content.as_str()), ("", ""));
    let past = "x".repeat(TOOL_HOLD_MAX + 1);
    let s = split(
        ReasoningFormat::DeepSeekV32,
        PromptBlock::Open,
        &format!("calling <｜DSML｜{past}</think>tail"),
    );
    assert_eq!(s.reasoning, "calling");
    assert!(s.content.starts_with("<｜DSML｜") && s.content.ends_with("</think>tail"));
    let inside = "x".repeat(TOOL_HOLD_MAX - 40);
    let s = split(
        ReasoningFormat::DeepSeekV32,
        PromptBlock::Open,
        &format!("quoting <｜DSML｜ {inside}</think>answer"),
    );
    assert!(s.reasoning.ends_with(&inside));
    assert_eq!(s.content, "answer");
    let s = split(
        ReasoningFormat::MiniMaxM3,
        PromptBlock::Absent,
        "  \n</mm:think>Straight.",
    );
    assert_eq!(
        (s.reasoning.as_str(), s.content.as_str()),
        ("", "Straight.")
    );
}
