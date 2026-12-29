//! Finding conversations by what was said in them.

use super::{Conversation, Summary};

/// Characters of a message shown before what was found, and in all.
const SNIPPET_LEAD: usize = 30;
const SNIPPET_CHARS: usize = 120;

/// The words looked for, in lower case. All of them have to be in the
/// title, or all in one message.
pub(super) struct Query {
    words: Vec<String>,
}

impl Query {
    pub(super) fn new(text: &str) -> Self {
        Self {
            words: text
                .to_lowercase()
                .split_whitespace()
                .map(Into::into)
                .collect(),
        }
    }

    /// The conversation's summary, if it is one of those looked for. No
    /// words look for every one.
    pub(super) fn find(&self, conversation: &Conversation) -> Option<Summary> {
        let mut summary = conversation.summary();
        if self.is_in(conversation.title.as_deref().unwrap_or_default()) {
            return Some(summary);
        }
        // The newest one: it is the one more likely meant.
        let found = conversation
            .messages
            .iter()
            .rev()
            .find(|m| self.is_in(&m.content))?;
        summary.snippet = Some(self.snippet(&found.content));
        Some(summary)
    }

    fn is_in(&self, text: &str) -> bool {
        if self.words.is_empty() {
            return true;
        }
        let text = text.to_lowercase();
        self.words.iter().all(|word| text.contains(word.as_str()))
    }

    fn snippet(&self, text: &str) -> String {
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        // By character: a letter's lower case can be longer than it is.
        let chars: Vec<char> = text.chars().collect();
        let at = self.words.first().map_or(0, |word| {
            (0..chars.len())
                .find(|&i| {
                    let mut lower = chars[i..].iter().flat_map(|c| c.to_lowercase());
                    word.chars().all(|w| lower.next() == Some(w))
                })
                .unwrap_or(0)
        });
        let start = at.saturating_sub(SNIPPET_LEAD);
        let end = chars.len().min(start + SNIPPET_CHARS);
        let mut out = String::new();
        if start > 0 {
            out.push('…');
        }
        out.extend(&chars[start..end]);
        if end < chars.len() {
            out.push('…');
        }
        out
    }
}
