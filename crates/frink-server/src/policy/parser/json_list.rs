//! Calls as JSON objects between a pair of tags of the family's own:
//! Apriel, Nemotron Nano v2, MiniMax-M1 and Apertus, or after one tag:
//! GigaChat 3; and Cohere's. The reader is the Hermes one ([`super::tool_call`]); what
//! differs is told by a [`Wrapper`].

/// Whose tags stand around the calls. The template selects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrapper {
    /// `<tool_calls>[{…}, {…}]</tool_calls>`.
    Apriel,
    /// `<TOOLCALL>[{…}, {…}]</TOOLCALL>`.
    NemotronNano2,
    /// `<tool_calls>`, a call per line, `</tool_calls>`.
    MiniMaxM1,
    /// GigaChat 3's one call, a message of its own: the end of the answer,
    /// the role `function call`, and `{…}` (`common/parsers/gigachat-v3.cpp`).
    GigaChat3,
    /// GigaChat 3.1: `<|function_call|>{…}`, to the end of the reply.
    GigaChat31,
    /// Apertus: `<|tools_prefix|>[{"name": {…}}]<|tools_suffix|>`, the
    /// tool's name for the key of its arguments.
    Apertus,
    /// Apertus 1.5's, the same but for a closer that may be left out
    /// (`common/parsers/apertus.cpp`).
    Apertus15,
    /// Cohere's `<|START_ACTION|>[{…}]<|END_ACTION|>`, each call with an id
    /// and keys of its own ([`super::cohere`]).
    Cohere,
}

/// The keys of a call's name and id. Its arguments are under `arguments` or
/// `parameters`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Keys {
    pub(crate) name: &'static str,
    pub(crate) id: &'static str,
}

pub(crate) const USUAL_KEYS: Keys = Keys {
    name: "name",
    id: "id",
};

/// Where `close` ends the JSON `text` begins with: the first one that is in
/// no string, whose text may be anything.
pub(crate) fn closer_at(text: &str, close: &str) -> Option<usize> {
    let (mut in_string, mut escaped) = (false, false);
    for (at, c) in text.char_indices() {
        if in_string {
            in_string = escaped || c != '"';
            escaped = !escaped && c == '\\';
        } else if c == '"' {
            in_string = true;
        } else if text[at..].starts_with(close) {
            return Some(at);
        }
    }
    None
}

/// The token GigaChat ends a message with.
const MESSAGE_SEP: &str = "<|message_sep|>";
const ROLE_SEP: &str = "<|role_sep|>";
/// The end of an answer, after which GigaChat 3 says nothing to the user.
pub(crate) const GIGACHAT3_END: &str = "<|message_sep|>\n\n";
/// The role after it, which makes what follows a call.
pub(crate) const GIGACHAT3_ROLE: &str = "function call<|role_sep|>\n";
/// The two together.
const GIGACHAT3_OPEN: &str = "<|message_sep|>\n\nfunction call<|role_sep|>\n";
pub(crate) const GIGACHAT31_OPEN: &str = "<|function_call|>";

impl Wrapper {
    #[cfg(test)]
    pub(crate) const ALL: [Wrapper; 8] = [
        Wrapper::Apriel,
        Wrapper::NemotronNano2,
        Wrapper::MiniMaxM1,
        Wrapper::GigaChat3,
        Wrapper::GigaChat31,
        Wrapper::Apertus,
        Wrapper::Apertus15,
        Wrapper::Cohere,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Wrapper::Apriel => "apriel",
            Wrapper::NemotronNano2 => "nemotron_nano_v2",
            Wrapper::MiniMaxM1 => "minimax_m1",
            Wrapper::GigaChat3 => "gigachat3",
            Wrapper::GigaChat31 => "gigachat3_1",
            Wrapper::Apertus => "apertus",
            Wrapper::Apertus15 => "apertus1_5",
            Wrapper::Cohere => "cohere",
        }
    }

    /// The opener, and the closer or nothing where the reply ends the calls.
    pub(crate) fn tags(self) -> (&'static str, &'static str) {
        match self {
            Wrapper::Apriel | Wrapper::MiniMaxM1 => ("<tool_calls>", "</tool_calls>"),
            Wrapper::NemotronNano2 => ("<TOOLCALL>", "</TOOLCALL>"),
            Wrapper::GigaChat3 => (GIGACHAT3_END, ""),
            Wrapper::GigaChat31 => (GIGACHAT31_OPEN, ""),
            Wrapper::Apertus | Wrapper::Apertus15 => ("<|tools_prefix|>", "<|tools_suffix|>"),
            Wrapper::Cohere => super::cohere::ACTION,
        }
    }

    /// Whether the calls are the members of a JSON array.
    pub(crate) fn is_array(self) -> bool {
        !matches!(
            self,
            Wrapper::MiniMaxM1 | Wrapper::GigaChat3 | Wrapper::GigaChat31
        )
    }

    /// Whether a call is `{"name": {…}}`, with no key for either.
    pub(crate) fn is_keyed_by_name(self) -> bool {
        matches!(self, Wrapper::Apertus | Wrapper::Apertus15)
    }

    pub(crate) fn keys(self) -> Keys {
        match self {
            Wrapper::Cohere => Keys {
                name: "tool_name",
                id: "tool_call_id",
            },
            _ => USUAL_KEYS,
        }
    }

    /// See [`super::ToolCallFormat::calls_bring_an_id`].
    pub(crate) fn brings_an_id(self) -> bool {
        self == Wrapper::Cohere
    }

    /// Whether upstream's rule lets the turn end without the closer.
    pub(crate) fn may_leave_out_the_closer(self) -> bool {
        self == Wrapper::Apertus15
    }

    /// What a turn's lazy grammar waits for: the opener as upstream's
    /// template analysis ends it. A forced call begins with it too.
    pub(crate) fn auto_open(self) -> &'static str {
        match self {
            Wrapper::MiniMaxM1 => "<tool_calls>\n",
            Wrapper::GigaChat3 => GIGACHAT3_OPEN,
            _ => self.tags().0,
        }
    }

    /// Whether upstream's rule is one call with no space around it, also
    /// with `parallel_tool_calls`.
    pub(crate) fn is_one_call(self) -> bool {
        self == Wrapper::GigaChat3
    }

    /// Whether what ends an answer also begins a call, so that a turn must
    /// not stop at it.
    pub(crate) fn opens_with_the_end_of_an_answer(self) -> bool {
        self == Wrapper::GigaChat3
    }

    /// Whether upstream's rule lets a second block follow the first.
    pub(crate) fn repeats(self) -> bool {
        self == Wrapper::NemotronNano2
    }

    /// The family whose template `source` is. A template writes the newline
    /// after MiniMax-M1's opener as itself or escaped.
    pub(crate) fn of_template(source: &str) -> Option<Wrapper> {
        let has = |text: &str| source.contains(text);
        if super::cohere::of_template(source).is_some() {
            Some(Wrapper::Cohere)
        } else if has("<TOOLCALL>[") {
            Some(Wrapper::NemotronNano2)
        } else if has("<tool_calls>[") {
            Some(Wrapper::Apriel)
        } else if has("<tool_calls>\\n{\"name\"") || has("<tool_calls>\n{\"name\"") {
            Some(Wrapper::MiniMaxM1)
        } else if has("<|tools_prefix|>") && has("<|tools_suffix|>") {
            Some(match has("You are Apertus 1.5 Omni") {
                true => Wrapper::Apertus15,
                false => Wrapper::Apertus,
            })
        } else if has(ROLE_SEP) && has(MESSAGE_SEP) {
            Some(match has(GIGACHAT31_OPEN) {
                true => Wrapper::GigaChat31,
                false => Wrapper::GigaChat3,
            })
        } else {
            None
        }
    }
}
