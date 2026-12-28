//! Calls as JSON objects between a pair of tags of the family's own:
//! Apriel, Nemotron Nano v2 and MiniMax-M1. The reader is the Hermes one
//! ([`super::tool_call`]); what differs is told by a [`Wrapper`].

/// Whose tags stand around the calls. The template selects it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wrapper {
    /// `<tool_calls>[{…}, {…}]</tool_calls>`.
    Apriel,
    /// `<TOOLCALL>[{…}, {…}]</TOOLCALL>`.
    NemotronNano2,
    /// `<tool_calls>`, a call per line, `</tool_calls>`.
    MiniMaxM1,
}

impl Wrapper {
    #[cfg(test)]
    pub(crate) const ALL: [Wrapper; 3] =
        [Wrapper::Apriel, Wrapper::NemotronNano2, Wrapper::MiniMaxM1];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Wrapper::Apriel => "apriel",
            Wrapper::NemotronNano2 => "nemotron_nano_v2",
            Wrapper::MiniMaxM1 => "minimax_m1",
        }
    }

    pub(crate) fn tags(self) -> (&'static str, &'static str) {
        match self {
            Wrapper::Apriel | Wrapper::MiniMaxM1 => ("<tool_calls>", "</tool_calls>"),
            Wrapper::NemotronNano2 => ("<TOOLCALL>", "</TOOLCALL>"),
        }
    }

    /// Whether the calls are the members of a JSON array.
    pub(crate) fn is_array(self) -> bool {
        self != Wrapper::MiniMaxM1
    }

    /// What a turn's lazy grammar waits for: the opener as upstream's
    /// template analysis ends it.
    pub(crate) fn auto_open(self) -> &'static str {
        match self {
            Wrapper::MiniMaxM1 => "<tool_calls>\n",
            _ => self.tags().0,
        }
    }

    /// Whether upstream's rule lets a second block follow the first.
    pub(crate) fn repeats(self) -> bool {
        self == Wrapper::NemotronNano2
    }

    /// The family whose template `source` is. A template writes the newline
    /// after MiniMax-M1's opener as itself or escaped.
    pub(crate) fn of_template(source: &str) -> Option<Wrapper> {
        let has = |text: &str| source.contains(text);
        if has("<TOOLCALL>[") {
            Some(Wrapper::NemotronNano2)
        } else if has("<tool_calls>[") {
            Some(Wrapper::Apriel)
        } else if has("<tool_calls>\\n{\"name\"") || has("<tool_calls>\n{\"name\"") {
            Some(Wrapper::MiniMaxM1)
        } else {
            None
        }
    }
}
