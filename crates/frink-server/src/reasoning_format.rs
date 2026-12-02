//! A request's `reasoning_format`: whether the chain of thought is split
//! out of `content` for THIS request.
//!
//! llama.cpp reads the field per request (`server-common.cpp:1469-1471`)
//! and resolves the name with `common_reasoning_format_from_name`
//! (`common/chat.cpp:1026-1040`), whose four names and refusal are the
//! ones below. Every parser at the pin asks one question of it,
//! `reasoning_format != NONE` (`chat-auto-parser-generator.cpp:104` and
//! each `common/parsers/*.cpp`), so `auto`, `deepseek` and
//! `deepseek-legacy` all split the thought into `reasoning_content`, the
//! server default. `deepseek-legacy` differs only in the
//! `reasoning_in_content` flag `/props` reports (`server-task.cpp:78`),
//! which nothing at the pin acts on.
//!
//! `none` leaves the thought where the model wrote it. llama.cpp parses
//! the generation prompt and the output as one text
//! (`common/chat.cpp:1801`), and its prefix rule hands everything from
//! the reasoning opener onward to `content`
//! (`chat-auto-parser-generator.cpp:133`,
//! `chat-peg-parser.cpp:876-884`): a template that opened the block in
//! the prompt has the opener at the head of `content`, and one that
//! wrote an empty block to turn thinking off has that block there too.
//! [`verbatim_prefix`] is that rule.

use serde::Deserialize;

use crate::policy::parser::ReasoningFormat;

/// The wire value of `reasoning_format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RequestReasoningFormat {
    /// `none`: no split; the thought stays in `content`.
    None,
    /// `auto`, `deepseek`, `deepseek-legacy`: the split every request
    /// gets without the field.
    Split,
}

impl RequestReasoningFormat {
    /// `common_reasoning_format_from_name`, message included.
    pub(crate) fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "none" => Ok(RequestReasoningFormat::None),
            "auto" | "deepseek" | "deepseek-legacy" => Ok(RequestReasoningFormat::Split),
            other => Err(format!("Unknown reasoning format: {other}")),
        }
    }
}

impl<'de> Deserialize<'de> for RequestReasoningFormat {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::from_name(&name).map_err(serde::de::Error::custom)
    }
}

/// Why `reasoning_format: "none"` cannot be served for `format`, or
/// `None` when it can.
///
/// A channel grammar (harmony, ATEM) has no marker pair a verbatim
/// answer could carry: llama.cpp's `none` for those keeps the channel
/// headers in `content` and still lifts the final channel out
/// (`common/parsers/gpt-oss.cpp:79-83`), a parse frink's channel readers
/// do not have. Refused by name rather than served split.
pub(crate) fn unsupported_none_for(format: Option<ReasoningFormat>) -> Option<String> {
    let format = format?;
    if format.continuation_markers().is_some() {
        return None;
    }
    Some(format!(
        "reasoning_format \"none\" is not implemented for the {} reasoning format: its chain \
         of thought is a channel grammar, not a marker pair that can stay in content. Omit \
         the field to receive it as reasoning_content.",
        format.as_str()
    ))
}

/// What llama.cpp's `none` puts at the head of `content` before the
/// generated text: the prompt's tail from the last reasoning opener,
/// when that tail is the generation prompt's own block (the opener,
/// optionally its closer, and whitespace). Empty when the prompt did
/// not open a block, or when the last opener belongs to an earlier turn.
pub(crate) fn verbatim_prefix(format: Option<ReasoningFormat>, prompt: &str) -> String {
    let Some((start, end)) = format.and_then(ReasoningFormat::continuation_markers) else {
        return String::new();
    };
    let Some(at) = prompt.rfind(start) else {
        return String::new();
    };
    let tail = &prompt[at..];
    let after_open = &tail[start.len()..];
    let rest = after_open
        .trim_start()
        .strip_prefix(end)
        .unwrap_or(after_open);
    if rest.trim().is_empty() {
        tail.to_string()
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four names `common_reasoning_format_from_name` accepts, and
    /// its message for anything else, which reaches the client as a 400.
    #[test]
    fn the_wire_names_are_llama_cpps() {
        assert_eq!(
            RequestReasoningFormat::from_name("none"),
            Ok(RequestReasoningFormat::None)
        );
        for split in ["auto", "deepseek", "deepseek-legacy"] {
            assert_eq!(
                RequestReasoningFormat::from_name(split),
                Ok(RequestReasoningFormat::Split),
                "{split}"
            );
        }
        for bad in ["None", "qwen3", ""] {
            assert_eq!(
                RequestReasoningFormat::from_name(bad),
                Err(format!("Unknown reasoning format: {bad}"))
            );
        }
        assert!(serde_json::from_value::<RequestReasoningFormat>(serde_json::json!(true)).is_err());
    }

    /// The prefix rule, on the three shapes a generation prompt takes:
    /// opened, opened and closed empty, and none at all (the last
    /// opener belongs to a replayed turn).
    #[test]
    fn the_verbatim_prefix_is_the_generation_prompts_own_block() {
        let think = Some(ReasoningFormat::Think);
        assert_eq!(
            verbatim_prefix(think, "<|im_start|>assistant\n<think>\n"),
            "<think>\n"
        );
        assert_eq!(
            verbatim_prefix(think, "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "<think>\n\n</think>\n\n"
        );
        assert_eq!(
            verbatim_prefix(
                think,
                "<think>old</think>hi<|im_end|>\n<|im_start|>assistant\n"
            ),
            ""
        );
        assert_eq!(verbatim_prefix(think, "<|im_start|>assistant\n"), "");
        assert_eq!(verbatim_prefix(None, "<think>\n"), "");
    }

    /// A channel grammar is refused by name; a marker family and a model
    /// that does not reason are served.
    #[test]
    fn none_is_refused_for_a_channel_grammar_only() {
        for channel in [ReasoningFormat::GptOss, ReasoningFormat::MuseGlimmer] {
            let why = unsupported_none_for(Some(channel)).expect("refused");
            assert!(why.contains(channel.as_str()), "{why}");
        }
        assert_eq!(unsupported_none_for(Some(ReasoningFormat::Think)), None);
        assert_eq!(unsupported_none_for(None), None);
    }
}
