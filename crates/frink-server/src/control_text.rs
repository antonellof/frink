//! Whether the text of a control token is part of the answer.
//!
//! llama-server gives a generated token no text when its type is `CONTROL`
//! or `UNKNOWN`, unless `--special` was given or the request's chat format
//! reads the token (`accept_special_token`,
//! `tools/server/server-context.cpp:5280`). A `USER_DEFINED` token always
//! has its text. The token counts, and the grammar reads it, either way.

use frink_models::tokenizer::HiddenTokens;

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub(crate) enum ControlText {
    /// The chat routes: the reasoning and tool-call parsers find their
    /// markers in the text, and many of those are control tokens.
    /// llama-server names the ones a format reads (`preserved_tokens`);
    /// here all of them are written.
    #[default]
    Written,
    /// Written without these, which are none until
    /// [`Self::resolved`] has read them from the model.
    Hidden(HiddenTokens),
}

impl ControlText {
    /// For a route that returns the text as the model wrote it. `keep` is
    /// `skip_special_tokens: false`, or the server's `--special`.
    pub(crate) fn raw(keep: bool) -> Self {
        if keep {
            ControlText::Written
        } else {
            ControlText::Hidden(HiddenTokens::default())
        }
    }

    /// With the tokens `model` hides.
    pub(crate) fn resolved(&self, model: &crate::Model) -> Self {
        match self {
            ControlText::Written => ControlText::Written,
            ControlText::Hidden(_) => ControlText::Hidden(model.control_tokens()),
        }
    }

    pub(crate) fn hides(&self, token: usize) -> bool {
        match self {
            ControlText::Written => false,
            ControlText::Hidden(tokens) => tokens.contains(token),
        }
    }
}
