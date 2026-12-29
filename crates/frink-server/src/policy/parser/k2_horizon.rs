//! K2 Horizon's marks (`common/parsers/k2-horizon.cpp`).
//!
//! ```text
//! <ifm|think>
//! …</ifm|think>text<ifm|tool_calls>
//! <ifm|tool_call>get_weather
//! <ifm|arg_key>city</ifm|arg_key><ifm|arg_value>Rome</ifm|arg_value>
//! </ifm|tool_call>
//! </ifm|tool_calls>
//! ```
//!
//! The thought's tag names the effort the prompt asked for, so which one a
//! reply closes is read off the generation prompt
//! ([`super::reasoning::ReasoningFormat::in_prompt`]). The calls are GLM's
//! pairs in a section, read by [`super::tool_call`].

/// Around the calls of a turn. The first ends an open thought as well.
pub(crate) const SECTION: (&str, &str) = ("<ifm|tool_calls>", "</ifm|tool_calls>");
/// Around one call.
pub(crate) const CALL: (&str, &str) = ("<ifm|tool_call>", "</ifm|tool_call>");

/// What closes a thought of any effort: the model writes it for the others
/// too.
const THINK_CLOSE: &str = "</ifm|think>";

/// The template's name for how calls are written, and the value of it that
/// has no reader here.
pub(crate) const CALL_FORMAT: (&str, &str) = ("tool_call_format", "json");

/// How long the model was asked to think.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    High,
    Medium,
    Low,
}

impl Effort {
    pub(super) const ALL: [Effort; 3] = [Effort::High, Effort::Medium, Effort::Low];

    pub(super) fn tags(self) -> (&'static str, &'static str) {
        match self {
            Effort::High => ("<ifm|think>", THINK_CLOSE),
            Effort::Medium => ("<ifm|think_fast>", "</ifm|think_fast>"),
            Effort::Low => ("<ifm|think_faster>", "</ifm|think_faster>"),
        }
    }

    /// The other closer a thought may end at.
    pub(super) fn other_closer(self) -> Option<&'static str> {
        (self != Effort::High).then_some(THINK_CLOSE)
    }
}

/// The templates upstream reads with its K2 Horizon parser
/// (`common/chat.cpp`).
pub(crate) fn is_template(source: &str) -> bool {
    source.contains("<|ifm|im_start|>") && source.contains(SECTION.0)
}
