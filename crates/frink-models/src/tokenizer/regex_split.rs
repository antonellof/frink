//! Text cut by a SEQUENCE of regexes, each one re-splitting the fragments
//! the one before it produced: upstream's `llama_vocab_regex_split`.
//!
//! Its own module because it is reviewed against that function, while
//! [`super::pretokenize`] is the table of which `tokenizer.ggml.pre`
//! selects which sequence.
//!
//! # Classes
//!
//! Upstream matches codepoints against its own generated Unicode tables.
//! The regex crate carries tables of another Unicode version, so [`expand`]
//! writes every `\p{..}`, `\s`, `\S` and `\d` of a pattern out as the
//! ranges of upstream's tables before it is compiled. Two of upstream's
//! classes are not the Unicode ones: `\p{Lm}` and `\p{Lo}` are one class,
//! every letter that is not `Lu`, `Ll` or `Lt`.
//!
//! # Matching
//!
//! Upstream's engine is leftmost-first, as `fancy_regex` is. Each regex
//! sees one fragment at a time, never the whole text: its lookarounds stop
//! at the fragment's edges, and what it does not match comes out as a
//! fragment of its own.

use super::unicode::{self, Class};

/// A compiled pre-tokenizer: one or more regexes, applied in order.
pub(super) struct PreTokenizer {
    steps: Vec<fancy_regex::Regex>,
}

/// The classes a pattern may name. `\p{Lm}` and `\p{Lo}` are one.
const CLASSES: &[(&str, &[Class])] = &[
    (r"\p{L}", &[Class::Letter]),
    (r"\p{Lu}", &[Class::Upper]),
    (r"\p{Ll}", &[Class::Lower]),
    (r"\p{Lt}", &[Class::Title]),
    (r"\p{Lm}", &[Class::OtherLetter]),
    (r"\p{Lo}", &[Class::OtherLetter]),
    (r"\p{M}", &[Class::Mark]),
    (r"\p{N}", &[Class::Number]),
    (r"\p{P}", &[Class::Punctuation]),
    (r"\p{S}", &[Class::Symbol]),
    (r"\p{Han}", &[Class::Han]),
    (r"\s", &[Class::Whitespace]),
    (r"\d", &[Class::Decimal]),
];

/// The inside of a regex class holding `class`.
fn class_ranges(class: Class) -> String {
    unicode::class_ranges(class)
        .iter()
        .map(|(lo, hi)| format!(r"\x{{{lo:X}}}-\x{{{hi:X}}}"))
        .collect()
}

/// `pattern` with every class written out. A name [`CLASSES`] does not
/// know, and an escape whose meaning would come from the regex crate's
/// tables, is a mistake in [`super::pre_patterns`] and panics.
fn expand(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut depth = 0usize;
    let mut rest = pattern;
    while let Some(c) = rest.chars().next() {
        if c != '\\' {
            match c {
                '[' => depth += 1,
                ']' => depth = depth.saturating_sub(1),
                _ => {}
            }
            out.push(c);
            rest = &rest[c.len_utf8()..];
            continue;
        }
        if let Some(after) = rest.strip_prefix(r"\S") {
            assert_eq!(depth, 0, "`\\S` inside a class: {pattern}");
            out.push_str(&format!("[^{}]", class_ranges(Class::Whitespace)));
            rest = after;
            continue;
        }
        let known = CLASSES
            .iter()
            .find_map(|(name, classes)| Some((rest.strip_prefix(name)?, classes)));
        if let Some((after, classes)) = known {
            let ranges: String = classes.iter().map(|&c| class_ranges(c)).collect();
            if depth == 0 {
                out.push_str(&format!("[{ranges}]"));
            } else {
                out.push_str(&ranges);
            }
            rest = after;
            continue;
        }
        let e = rest[1..].chars().next().expect("a trailing backslash");
        assert!(
            !matches!(e, 'p' | 'P' | 'D' | 'w' | 'W' | 'b' | 'B'),
            "`\\{e}` would not read upstream's tables: {pattern}"
        );
        out.push('\\');
        out.push(e);
        rest = &rest[1 + e.len_utf8()..];
    }
    out
}

impl PreTokenizer {
    pub(super) fn sequence(patterns: &[&str]) -> Self {
        let steps = patterns
            .iter()
            .map(|p| {
                fancy_regex::Regex::new(&expand(p))
                    .unwrap_or_else(|e| panic!("pre-tokenization pattern {p:?} must compile: {e}"))
            })
            .collect();
        PreTokenizer { steps }
    }

    /// Cuts `text` into the chunks BPE then merges over. The chunks
    /// concatenate back to `text` exactly; none is empty.
    pub(super) fn split<'t>(&self, text: &'t str) -> Vec<&'t str> {
        let mut fragments = vec![text];
        for step in &self.steps {
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                split_with_gaps(step, fragment, &mut next);
            }
            fragments = next;
        }
        fragments
    }
}

/// Every match of `re` in `text`, in order.
///
/// After a non-empty match the next search starts where it ended, and
/// after an empty one it starts a character later. (Upstream first retries
/// a NON-empty match at the same place; no pattern here can match both
/// empty and non-empty, so that retry never finds anything and is not
/// carried.) A `fancy_regex` run-time error (its backtrack limit) stops
/// matching and hands back the rest as one piece, so a pathological input
/// degrades the split and never loses text.
fn matches(re: &fancy_regex::Regex, text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos <= text.len() {
        let Ok(Some(m)) = re.find_from_pos(text, pos) else {
            break;
        };
        out.push((m.start(), m.end()));
        pos = if m.end() > m.start() {
            m.end()
        } else {
            match text[m.end()..].chars().next() {
                Some(c) => m.end() + c.len_utf8(),
                None => break,
            }
        };
    }
    out
}

/// Pushes the matches of `re` in `text` and the gaps between them.
fn split_with_gaps<'t>(re: &fancy_regex::Regex, text: &'t str, out: &mut Vec<&'t str>) {
    let mut cursor = 0;
    for (start, end) in matches(re, text) {
        if start > cursor {
            out.push(&text[cursor..start]);
        }
        if end > start {
            out.push(&text[start..end]);
        }
        cursor = end;
    }
    if cursor < text.len() {
        out.push(&text[cursor..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(patterns: &[&str], text: &str) -> Vec<String> {
        PreTokenizer::sequence(patterns)
            .split(text)
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// A class outside brackets gets them, one inside does not, and an
    /// escaped bracket opens nothing.
    #[test]
    fn classes_are_written_out_as_upstream_s_ranges() {
        assert_eq!(expand(r"[a\d]").matches('[').count(), 1);
        assert!(expand(r"\d").starts_with(r"[\x{30}-\x{39}"));
        assert!(expand(r"\S").starts_with(r"[^\x{9}-\x{D}\x{20}-\x{20}"));
        assert!(expand(r"\[\d\]").starts_with(r"\[[\x{30}"));
        assert_eq!(expand(r"[^\r\n]+\$"), r"[^\r\n]+\$");
    }

    #[test]
    #[should_panic(expected = "would not read upstream's tables")]
    fn an_escape_of_the_regex_crate_s_own_is_refused() {
        expand(r"\w+");
    }

    /// `\d` is `Nd`, so an Arabic-Indic digit is one and a superscript is
    /// not; a titlecase letter is neither upper nor lower nor other.
    #[test]
    fn the_classes_are_upstream_s() {
        assert_eq!(split(&[r"\d+"], "1٣²"), ["1٣", "²"]);
        assert_eq!(split(&[r"\p{Ll}+"], "ǅa"), ["ǅ", "a"]);
        assert_eq!(split(&[r"\p{Lo}+"], "日ʰǅ"), ["日ʰ", "ǅ"]);
        assert_eq!(
            split(&[r"\s+"], "a\u{3000}\u{200b}"),
            ["a", "\u{3000}", "\u{200b}"]
        );
    }

    /// A zero-length match is a cut, not a piece, and the search moves
    /// on past it rather than matching there forever.
    #[test]
    fn a_lookahead_only_pattern_cuts_without_emitting_empty_pieces() {
        let p = [r"(?=(\d{3})+(?!\d))"];
        assert_eq!(split(&p, "1234567"), ["1", "234", "567"]);
        assert_eq!(split(&p, "123456"), ["123", "456"]);
    }

    /// Each step sees one fragment: a lookahead stops at its edge.
    #[test]
    fn a_step_does_not_see_past_its_fragment() {
        assert_eq!(split(&[r"\p{N}{2}", r"a(?!1)"], "xa12"), ["x", "a", "12"]);
        assert_eq!(split(&[r"xa(?!1)"], "xa12"), ["xa12"]);
    }
}
