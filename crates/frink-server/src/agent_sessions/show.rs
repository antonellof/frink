//! Text for a question's card, which must show all of what will run.
//!
//! What may pass is listed, not what may not: any other character stands as
//! its number, `⟦U+202E⟧`. So a control character, a mark that reverses the
//! text around it, one that has no width, and one that nobody thought of are
//! all seen. `⟦` itself is not in the list, so a command cannot write such a
//! mark of its own.
//!
//! Letters that only look like others (a Cyrillic `а`) are letters, and pass.
//! So are those of right-to-left scripts, but they turn the order of the
//! text around them: `echo א > 1 && 2 ב` is not drawn as it runs. What is
//! run or opened goes through [`in_order`], which marks them too. The text
//! of a file goes through [`visible`], or a file in Hebrew could not be read.

/// Letters by their class that are drawn as nothing.
const BLANK_LETTERS: &[char] = &[
    '\u{115f}',
    '\u{1160}',
    '\u{3164}',
    '\u{ffa0}',
    '\u{13441}',
    '\u{13442}',
];

/// The blocks that Unicode sets aside for right-to-left scripts. Every
/// strong right-to-left letter is in one, and the Arabic digits are.
const RIGHT_TO_LEFT: &[std::ops::RangeInclusive<char>] = &[
    '\u{590}'..='\u{8ff}',
    '\u{fb1d}'..='\u{fdff}',
    '\u{fe70}'..='\u{feff}',
    '\u{10800}'..='\u{10fff}',
    '\u{1e800}'..='\u{1efff}',
];

/// Punctuation, currencies, symbols, East Asian punctuation, full-width
/// forms and pictures. None of them is blank or changes its neighbours.
const SEEN: &[std::ops::RangeInclusive<char>] = &[
    '\u{a1}'..='\u{ac}',
    '\u{ae}'..='\u{bf}',
    '\u{d7}'..='\u{d7}',
    '\u{f7}'..='\u{f7}',
    '\u{2010}'..='\u{2027}',
    '\u{2030}'..='\u{205e}',
    '\u{20a0}'..='\u{20bf}',
    '\u{2100}'..='\u{27bf}',
    '\u{3001}'..='\u{3020}',
    '\u{ff01}'..='\u{ff5e}',
    '\u{1f300}'..='\u{1f64f}',
    '\u{1f680}'..='\u{1f6c5}',
    '\u{1f900}'..='\u{1f9ff}',
];

fn is_seen(c: char) -> bool {
    match c {
        ' ' | '\n' => true,
        c if c.is_ascii() => c.is_ascii_graphic(),
        c => {
            (c.is_alphanumeric() && !BLANK_LETTERS.contains(&c))
                || SEEN.iter().any(|range| range.contains(&c))
        }
    }
}

/// A text of which no character is unseen.
pub(super) fn visible(text: &str) -> String {
    marked(text, is_seen)
}

/// The same, and it stands in the order in which it is read by a program.
pub(super) fn in_order(text: &str) -> String {
    marked(text, |c| {
        is_seen(c) && !RIGHT_TO_LEFT.iter().any(|range| range.contains(&c))
    })
}

fn marked(text: &str, passes: impl Fn(char) -> bool) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if passes(c) {
            out.push(c);
        } else {
            let _ = write!(out, "⟦U+{:04X}⟧", c as u32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_in_a_command_is_invisible_or_moves_the_rest() {
        for (raw, shown) in [
            ("ls\u{1b}[2K\rrm -rf x", "ls⟦U+001B⟧[2K⟦U+000D⟧rm -rf x"),
            ("a\u{202e}txt.sh", "a⟦U+202E⟧txt.sh"),
            ("a\u{2066}b\u{2069}", "a⟦U+2066⟧b⟦U+2069⟧"),
            (
                "cu\u{200b}rl \u{feff}x\u{ad}",
                "cu⟦U+200B⟧rl ⟦U+FEFF⟧x⟦U+00AD⟧",
            ),
            ("a\tb\u{8}\u{7f}\u{0}", "a⟦U+0009⟧b⟦U+0008⟧⟦U+007F⟧⟦U+0000⟧"),
            ("x\u{a0}y\u{3000}z\u{2028}w", "x⟦U+00A0⟧y⟦U+3000⟧z⟦U+2028⟧w"),
            (
                "\u{3164}=1\u{e0041}\u{34f}\u{2800}",
                "⟦U+3164⟧=1⟦U+E0041⟧⟦U+034F⟧⟦U+2800⟧",
            ),
            ("a\u{13441}b\u{13442}", "a⟦U+13441⟧b⟦U+13442⟧"),
            // One that pretends to be a mark of ours.
            ("⟦U+200B⟧", "⟦U+27E6⟧U+200B⟦U+27E7⟧"),
        ] {
            assert_eq!(visible(raw), shown, "{raw:?}");
        }
    }

    #[test]
    fn a_command_stands_in_the_order_it_runs_in() {
        let command = "echo א > 1 && 2 ב";
        assert_eq!(in_order(command), "echo ⟦U+05D0⟧ > 1 && 2 ⟦U+05D1⟧");
        assert_eq!(visible(command), command, "a file's text");
        for c in [
            'ا',
            '٣',
            'ܐ',
            'ހ',
            'ﬡ',
            'ﷲ',
            'ﻼ',
            '\u{10900}',
            '\u{1e900}',
            '\u{1ee00}',
        ] {
            assert!(in_order(&c.to_string()).starts_with('⟦'), "{c}");
        }
        assert_eq!(in_order("echo \"perché\" 日本 я"), "echo \"perché\" 日本 я");
    }

    #[test]
    fn ordinary_text_is_as_it_was() {
        let text = "echo \"perché — ’sì’ €5 日本語。\" && a\\b | c\n  # 🙂 ok…";
        assert_eq!(visible(text), text);
    }
}
