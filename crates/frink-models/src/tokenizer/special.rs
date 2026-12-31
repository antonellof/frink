//! Special tokens: which vocabulary entries are one, and whether a
//! literal marker in the input is parsed as the token it names.
//!
//! Shared by every GGUF tokenizer in this crate (BPE, SPM, Unigram,
//! WordPiece), so the four cannot come to disagree about what a special
//! token is. Transcribed from llama.cpp's `src/llama-vocab.cpp`, and
//! every rule below cites the line it came from.
//!
//! # The two questions
//!
//! **Which entries are special?** llama.cpp's `cache_special_tokens`
//! (`llama-vocab.cpp:2948-2952`): every token whose attribute is
//! `CONTROL`, `USER_DEFINED` or `UNKNOWN`. The attribute starts as the
//! file's `tokenizer.ggml.token_type` (`:2447-2458`) and is then
//! adjusted by name: every text in [`EOG_TOKEN_TEXTS`] is promoted to
//! `CONTROL` whatever the file said (`:2800-2832`, "control-looking
//! token ... its type will be overridden"), and two family-specific
//! demotions follow (`:2880-2937`).
//!
//! That is the WHOLE rule. This module used to add one of its own -- any
//! vocabulary entry shaped like `<...>` was treated as special -- and
//! that made Qwen2.5's `<s>`, which its vocabulary carries as an ordinary
//! NORMAL entry, tokenize as one id where llama.cpp gives three (`<`,
//! `s`, `>`), under BOTH `parse_special` settings. A document that
//! mentions `<s>` in prose was off by one token per mention.
//!
//! **Is a marker in the text parsed?** llama.cpp's `parse_special`
//! (`llama.h`, `llama_tokenize`: "Allow tokenizing special and/or
//! control tokens which otherwise are not exposed and treated as
//! plaintext"). Its `tokenizer_st_partition` (`:3163-3175`) skips
//! `CONTROL` and `UNKNOWN` entries when it is false and still carves
//! out `USER_DEFINED` ones, because HuggingFace's tokenizers do. The
//! library default is `false` (`common/common.h:1015`), and this crate
//! used to behave as if it were always `true`: prose that mentioned
//! `<|im_end|>` inside backticks became the end-of-turn token. Every
//! `encode` now takes a [`SpecialTokens`] so a caller says which it
//! wants, and the callers are matched to llama.cpp's one by one -- the
//! table is in the PR that introduced this module.
//!
//! **Which entries spell nothing?** The same type read answers it:
//! `token_to_piece` copies text only for NORMAL, BYTE and the three
//! special attributes, so an UNUSED or UNDEFINED entry that is not
//! special renders as empty text (`llama-vocab.cpp:4116-4159`). The
//! table keeps those ids, and every decoder but PLaMo-2's skips them
//! through [`SpecialTokenTable::decode_with`] (#743).
//!
//! **Which specials eat the whitespace after them?** llama.cpp sets
//! `LSTRIP`/`RSTRIP` by name at load (`llama-vocab.cpp:3544-3575` at
//! `752103e9`), and `tokenizer_st_partition` then drops the ASCII
//! whitespace (`isspace`) before an `LSTRIP` special or after an
//! `RSTRIP` one (`:3748-3777`). Ported: the `aion` row, `RSTRIP` on its
//! ten chat markers (`:3562-3567`), because `aion` is served and its
//! chat template puts a newline after each. Ported too: `LSTRIP` on the
//! mask token of the jina-v2, mmbert, nomic-bert-moe, jina-bert-v3 and
//! modern-bert rows. Not ported: the phi-3 row, whose checkpoints no
//! fixture carries.

use super::eog::{self, EOG_TOKEN_TEXTS};

/// Whether a literal special-token marker in the input (`<s>`,
/// `<|im_end|>`, `[SEP]`) is carved out as the token it names or
/// tokenized as the characters it is written with.
///
/// llama.cpp's `parse_special`. Callers choose per site, because the
/// right answer differs: a rendered chat prompt needs its template's own
/// markers parsed, while a stop string, a DRY sequence breaker or a
/// rerank document is plain text whatever it happens to mention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialTokens {
    /// `parse_special = false`, llama.cpp's library default. `CONTROL`
    /// and `UNKNOWN` entries are ordinary text; `USER_DEFINED` ones are
    /// still carved out (`llama-vocab.cpp:3169-3174`).
    AsText,
    /// `parse_special = true`: every special entry is matched as an
    /// atomic substring before normal tokenization runs.
    Parse,
}

/// Tokens an answer is written without: a vocabulary's
/// `CONTROL` and `UNKNOWN` entries, or none (the default).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HiddenTokens(std::sync::Arc<[usize]>);

impl HiddenTokens {
    pub fn contains(&self, id: usize) -> bool {
        self.0.binary_search(&id).is_ok()
    }
}

/// The attribute that makes an entry special, from llama.cpp's
/// `llama_token_attr` (`include/llama.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecialKind {
    /// `LLAMA_TOKEN_ATTR_CONTROL`: parsed only under [`SpecialTokens::Parse`].
    Control,
    /// `LLAMA_TOKEN_ATTR_USER_DEFINED`: parsed under both settings.
    UserDefined,
    /// `LLAMA_TOKEN_ATTR_UNKNOWN`: parsed only under [`SpecialTokens::Parse`].
    Unknown,
}

impl SpecialKind {
    /// `tokenizer_st_partition`'s gate (`llama-vocab.cpp:3169`): with
    /// `parse_special == false`, control and unknown tokens are skipped.
    fn is_parsed(self, mode: SpecialTokens) -> bool {
        match mode {
            SpecialTokens::Parse => true,
            SpecialTokens::AsText => self == SpecialKind::UserDefined,
        }
    }
}

/// GGUF's `tokenizer.ggml.token_type` per-token integer tag, matching
/// llama.cpp's `llama_token_type` enum (`include/llama.h`) and its
/// GGUF-loading switch (`llama-vocab.cpp:2447-2458`). A plain sequential
/// enum on disk (`1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED,
/// 5=UNUSED, 6=BYTE`), which is a different and simpler representation
/// than llama.cpp's internal bit-flag `llama_token_attr`.
pub(crate) const GGML_TOKEN_TYPE_NORMAL: i64 = 1;
pub(crate) const GGML_TOKEN_TYPE_UNKNOWN: i64 = 2;
pub(crate) const GGML_TOKEN_TYPE_CONTROL: i64 = 3;
pub(crate) const GGML_TOKEN_TYPE_USER_DEFINED: i64 = 4;
pub(crate) const GGML_TOKEN_TYPE_UNUSED: i64 = 5;
pub(crate) const GGML_TOKEN_TYPE_BYTE: i64 = 6;

/// Each entry's `tokenizer.ggml.token_type` as the file states it,
/// before any of the loader's by-name adjustments: NORMAL for an entry
/// the array does not cover or does not hold as an integer, which is
/// also what the loader assumes without the key
/// (`llama-vocab.cpp:2885`).
///
/// [`SpecialTokenTable::from_gguf`] adjusts these; the Unigram matcher
/// reads them as they are, because upstream builds that tokenizer
/// (`init_tokenizer`, `llama-vocab.cpp:2925`) before any adjustment
/// runs.
pub(crate) fn file_token_types(file: &impl frink_gguf::TensorSource, n: usize) -> Vec<i64> {
    let mut types = vec![GGML_TOKEN_TYPE_NORMAL; n];
    if let Some(frink_gguf::GgufValue::Array(items)) = file.metadata("tokenizer.ggml.token_type") {
        for (ty, v) in types.iter_mut().zip(items) {
            match v {
                frink_gguf::GgufValue::I32(t) => *ty = *t as i64,
                frink_gguf::GgufValue::U32(t) => *ty = *t as i64,
                _ => {}
            }
        }
    }
    types
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpecialToken {
    pub text: String,
    pub id: u32,
    pub kind: SpecialKind,
    /// `LLAMA_TOKEN_ATTR_RSTRIP`: [`SpecialTokenTable::split`] drops the
    /// ASCII whitespace that follows this special.
    pub rstrip: bool,
    /// Drops the whitespace before it, the same way.
    pub lstrip: bool,
}

/// `aion`'s `RSTRIP` specials (`llama-vocab.cpp:3562-3567` at
/// `752103e9`), set when `general.architecture` is `aion` and the
/// earlier arms of that `else if` chain did not fire.
const AION_RSTRIP: &[&str] = &[
    "<|assistant|>",
    "<|end|>",
    "<|user|>",
    "<|system|>",
    "<|tool|>",
    "<|/tool|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|tag|>",
];

/// The texts `llama-vocab.cpp:3836-3869` marks `LSTRIP` and `RSTRIP` for
/// this file, among the arms ported here. The chain is `else if`: a
/// `pre` naming a jina-v2 or mmbert tokenizer, or a `general.name` naming
/// phi-3, takes an earlier arm than `aion`'s and `modern-bert`'s.
fn strip_texts(
    file: &impl frink_gguf::TensorSource,
) -> (&'static [&'static str], &'static [&'static str]) {
    let pre = file.metadata_str("tokenizer.ggml.pre").unwrap_or("");
    let name = file
        .metadata_str("general.name")
        .unwrap_or("")
        .to_ascii_lowercase();
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if ["jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert"]
        .iter()
        .any(|p| pre.contains(p))
        || ["nomic-bert-moe", "jina-bert-v3"]
            .iter()
            .any(|a| arch.contains(a))
    {
        (&["<mask>"], &[])
    } else if ["phi-3", "phi3"].iter().any(|n| name.contains(n)) {
        (&[], &[])
    } else if arch == "aion" {
        (&[], AION_RSTRIP)
    } else if name.contains("modern-bert") {
        (&["[MASK]"], &[])
    } else {
        (&[], &[])
    }
}

/// `isspace` in the C locale: the six ASCII whitespace bytes.
fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// One chunk of [`SpecialTokenTable::split`]'s output: either a raw
/// text run to tokenize normally, or an already-resolved special id.
pub(crate) enum TextOrSpecial<'a> {
    Text(&'a str),
    Special(u32),
}

/// The special entries of one vocabulary, in the order llama.cpp
/// partitions on them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpecialTokenTable {
    /// Longest text first (`llama-vocab.cpp:2954-2958`); ties keep id
    /// order, which llama.cpp's unstable sort leaves unspecified.
    entries: Vec<SpecialToken>,
    /// Where each id's entry is in `entries`, by id: a decoder asks for
    /// every token, and a vocabulary can hold thousands of specials.
    by_id: Vec<(u32, usize)>,
    /// Ids whose piece is empty, sorted: see [`Self::renders_nothing`].
    silent: Vec<u32>,
}

impl SpecialTokenTable {
    /// Reads `tokenizer.ggml.token_type` and applies llama.cpp's by-name
    /// adjustments. `id_to_token` is the vocabulary in id order.
    pub fn from_gguf(file: &impl frink_gguf::TensorSource, id_to_token: &[String]) -> Self {
        let types = file_token_types(file, id_to_token.len());
        let mut kinds: Vec<Option<SpecialKind>> = types
            .iter()
            .map(|&ty| match ty {
                GGML_TOKEN_TYPE_CONTROL => Some(SpecialKind::Control),
                GGML_TOKEN_TYPE_USER_DEFINED => Some(SpecialKind::UserDefined),
                GGML_TOKEN_TYPE_UNKNOWN => Some(SpecialKind::Unknown),
                _ => None,
            })
            .collect();
        // The type is neither NORMAL, BYTE nor one of the three special
        // ones: UNUSED (5), UNDEFINED (0) or any value the loader's
        // switch sends to UNDEFINED (`llama-vocab.cpp:2888-2897`).
        let mut silent: Vec<bool> = types
            .iter()
            .map(|&ty| {
                !matches!(
                    ty,
                    GGML_TOKEN_TYPE_NORMAL
                        | GGML_TOKEN_TYPE_UNKNOWN
                        | GGML_TOKEN_TYPE_CONTROL
                        | GGML_TOKEN_TYPE_USER_DEFINED
                        | GGML_TOKEN_TYPE_BYTE
                )
            })
            .collect();

        // `llama-vocab.cpp:2800-2832`: every end-of-generation text is
        // CONTROL whatever the file said. Yi-1.5-6B-Chat ships
        // `<|im_end|>` as NORMAL; this is what makes it one token there
        // (and `<|im_start|>`, which is not on the list, stays
        // shattered -- on llama.cpp too).
        for (id, text) in id_to_token.iter().enumerate() {
            if EOG_TOKEN_TEXTS.contains(&text.as_str()) {
                kinds[id] = Some(SpecialKind::Control);
            }
        }

        // The two texts taken off the stop set again ([`eog::removed`]).
        // gpt-oss and Solar Open render `<|end|>` as USER_DEFINED, so it
        // is parsed even as plain text; `</s>` is NORMAL outright, so an
        // UNUSED type in the file no longer silences it.
        let vocab: Vec<(&str, u32)> = id_to_token.iter().map(String::as_str).zip(0..).collect();
        for gone in eog::over(file, &vocab).1 {
            for (id, text) in id_to_token.iter().enumerate() {
                if text == gone {
                    (kinds[id], silent[id]) = match gone {
                        "<|end|>" => (Some(SpecialKind::UserDefined), silent[id]),
                        _ => (None, false),
                    };
                }
            }
        }

        let mut table = Self::from_entries(
            kinds
                .iter()
                .enumerate()
                .filter_map(|(id, kind)| Some((id_to_token[id].as_str(), id as u32, (*kind)?))),
        );
        let (lstrip, rstrip) = strip_texts(file);
        for e in table.entries.iter_mut() {
            e.lstrip = lstrip.contains(&e.text.as_str());
            e.rstrip = rstrip.contains(&e.text.as_str());
        }
        // A special keeps its text whatever else its type said: upstream
        // ORs CONTROL into an UNUSED end-of-generation entry, and
        // `token_to_piece` tests the special bits first.
        table.silent = (0..id_to_token.len())
            .filter(|&id| silent[id] && kinds[id].is_none())
            .map(|id| id as u32)
            .collect();
        table
    }

    /// A table from `(text, id, kind)` triples: for a vocabulary that
    /// carries its specials outside GGUF metadata (Kimi's
    /// `tokenizer_config.json`), and for tests. The GGUF constructor
    /// above ends here too, so there is one ordering rule.
    pub fn from_entries<'a>(
        entries: impl IntoIterator<Item = (&'a str, u32, SpecialKind)>,
    ) -> Self {
        let mut entries: Vec<SpecialToken> = entries
            .into_iter()
            // An empty special would match everywhere and nowhere.
            .filter(|(text, _, _)| !text.is_empty())
            .map(|(text, id, kind)| SpecialToken {
                text: text.to_string(),
                id,
                kind,
                lstrip: false,
                rstrip: false,
            })
            .collect();
        // Stable, so equal lengths keep id order.
        entries.sort_by_key(|e| std::cmp::Reverse(e.text.len()));
        let mut by_id: Vec<(u32, usize)> = entries.iter().map(|e| e.id).zip(0..).collect();
        by_id.sort_unstable();
        SpecialTokenTable {
            entries,
            by_id,
            silent: Vec::new(),
        }
    }

    /// Whether `id`'s piece is empty: its type is UNUSED or UNDEFINED
    /// and it is not special. `token_to_piece` copies text only for the
    /// NORMAL, BYTE and special attributes and returns 0 for anything
    /// else, with `special` true or false (`llama-vocab.cpp:4116-4159`,
    /// SPM, UGM, WPM and BPE alike), so such an id spells nothing in a
    /// generated stream, in `/detokenize` and in the prompt echo.
    /// PLaMo-2 copies every text whatever its type (`:4177-4197`) and
    /// does not ask.
    pub fn renders_nothing(&self, id: u32) -> bool {
        self.silent.binary_search(&id).is_ok()
    }

    /// `ids` without the ones that render nothing.
    fn rendered_ids<'a>(&'a self, ids: &'a [u32]) -> impl Iterator<Item = u32> + 'a {
        ids.iter().copied().filter(|&id| !self.renders_nothing(id))
    }

    /// The text of special entry `id`, or `None` when `id` is not one.
    /// A special renders as its own text under `unparse_special`
    /// (`token_to_piece`, `llama-vocab.cpp:4116-4120` and `:4139-4141`),
    /// where a normal entry goes through the vocabulary's unescaping.
    pub fn special_text(&self, id: u32) -> Option<&str> {
        let at = self.by_id.partition_point(|&(i, _)| i < id);
        let &(found, entry) = self.by_id.get(at)?;
        (found == id).then(|| self.entries[entry].text.as_str())
    }

    /// The bytes `ids` spell, as `token_to_piece` gives them: nothing for
    /// an id that renders nothing, its own text for a special one, and
    /// what `normal` writes for the rest. Every decoder ends here, so
    /// none can put a special through its unescaping: GPT-2's byte map
    /// has no `｜` and no space, and would take both out (#1125).
    pub fn decode_with(&self, ids: &[u32], mut normal: impl FnMut(u32, &mut Vec<u8>)) -> Vec<u8> {
        let mut out = Vec::new();
        for id in self.rendered_ids(ids) {
            match self.special_text(id) {
                Some(text) => out.extend_from_slice(text.as_bytes()),
                None => normal(id, &mut out),
            }
        }
        out
    }

    /// The ids whose final attribute is `USER_DEFINED`, after the
    /// loader's adjustments: what `llama_vocab::is_user_defined` answers
    /// at tokenize time.
    pub fn user_defined_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries
            .iter()
            .filter(|e| e.kind == SpecialKind::UserDefined)
            .map(|e| e.id)
    }

    /// The ids whose final attribute is `CONTROL` or `UNKNOWN`: the ones
    /// `token_to_piece` gives no text without its `special` argument
    /// (`llama-vocab.cpp:4420-4426`). A `USER_DEFINED` one always has text.
    pub fn control_tokens(&self) -> HiddenTokens {
        let mut ids: Vec<usize> = self
            .entries
            .iter()
            .filter(|e| match e.kind {
                SpecialKind::Control | SpecialKind::Unknown => true,
                SpecialKind::UserDefined => false,
            })
            .map(|e| e.id as usize)
            .collect();
        ids.sort_unstable();
        HiddenTokens(ids.into())
    }

    /// Splits `text` around every literal occurrence of every special
    /// entry `mode` lets through, leaving the text runs between them
    /// for the caller's normal tokenization pass.
    ///
    /// A port of `tokenizer_st_partition` (`llama-vocab.cpp:3163-3268`):
    /// specials are taken longest first, and each one splits every raw
    /// fragment left by the ones before it. Order matters when two
    /// specials overlap, and this is llama.cpp's order.
    pub fn split<'a>(&self, text: &'a str, mode: SpecialTokens) -> Vec<TextOrSpecial<'a>> {
        let mut fragments = vec![TextOrSpecial::Text(text)];
        for special in self.entries.iter().filter(|s| s.kind.is_parsed(mode)) {
            let mut next = Vec::with_capacity(fragments.len());
            for fragment in fragments {
                match fragment {
                    TextOrSpecial::Special(id) => next.push(TextOrSpecial::Special(id)),
                    TextOrSpecial::Text(run) => {
                        let mut rest = run;
                        while let Some(at) = rest.find(special.text.as_str()) {
                            let mut before = &rest[..at];
                            if special.lstrip {
                                before = before.trim_end_matches(is_c_space);
                            }
                            if !before.is_empty() {
                                next.push(TextOrSpecial::Text(before));
                            }
                            next.push(TextOrSpecial::Special(special.id));
                            rest = &rest[at + special.text.len()..];
                            if special.rstrip {
                                rest = rest.trim_start_matches(is_c_space);
                            }
                        }
                        if !rest.is_empty() {
                            next.push(TextOrSpecial::Text(rest));
                        }
                    }
                }
            }
            fragments = next;
        }
        fragments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_gguf::{GgufError, GgufValue, TensorInfo, TensorSource};

    fn text_of<'a>(seg: &TextOrSpecial<'a>) -> Option<&'a str> {
        match seg {
            TextOrSpecial::Text(t) => Some(t),
            TextOrSpecial::Special(_) => None,
        }
    }

    fn table(specials: &[(&str, u32)]) -> SpecialTokenTable {
        SpecialTokenTable::from_entries(
            specials
                .iter()
                .map(|&(t, id)| (t, id, SpecialKind::Control)),
        )
    }

    #[test]
    fn an_empty_table_returns_the_whole_text_unsplit() {
        let segs = table(&[]).split("hello world", SpecialTokens::Parse);
        assert_eq!(segs.len(), 1);
        assert_eq!(text_of(&segs[0]), Some("hello world"));
    }

    #[test]
    fn splits_around_a_single_special_token_in_the_middle() {
        let segs = table(&[("<|sep|>", 99)]).split("before<|sep|>after", SpecialTokens::Parse);
        assert_eq!(segs.len(), 3);
        assert_eq!(text_of(&segs[0]), Some("before"));
        assert!(matches!(segs[1], TextOrSpecial::Special(99)));
        assert_eq!(text_of(&segs[2]), Some("after"));
    }

    #[test]
    fn multiple_occurrences_and_multiple_distinct_specials_all_split() {
        let segs = table(&[("<a>", 1), ("<b>", 2)]).split("<a>x<b>y<a>", SpecialTokens::Parse);
        let ids: Vec<u32> = segs
            .iter()
            .filter_map(|s| match s {
                TextOrSpecial::Special(id) => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec![1, 2, 1]);
        let texts: Vec<&str> = segs.iter().filter_map(text_of).collect();
        assert_eq!(texts, vec!["x", "y"]);
    }

    /// llama.cpp partitions longest-first, so a marker that is a prefix
    /// of a longer one never steals the longer one's match.
    #[test]
    fn the_longest_special_is_carved_out_before_a_prefix_of_it() {
        let segs = table(&[("<s>", 1), ("<s>x", 2)]).split("<s>x", SpecialTokens::Parse);
        assert_eq!(segs.len(), 1);
        assert!(matches!(segs[0], TextOrSpecial::Special(2)));
    }

    /// `token_to_piece`'s test without `special`: CONTROL and UNKNOWN, and
    /// not USER_DEFINED (id 100 of the vocabulary).
    ///
    /// Sabotage: leave `SpecialKind::Unknown` out; red.
    #[test]
    fn the_hidden_tokens_are_the_control_and_unknown_ones() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/unigram-flags-test-vocab.gguf"
        );
        let file = frink_gguf::ShardedGguf::open(path).unwrap();
        let tokenizer = crate::GgufTokenizer::from_gguf(&file).unwrap();
        let hidden = tokenizer.control_tokens();
        let ids: Vec<usize> = (0..110).filter(|&id| hidden.contains(id)).collect();
        assert_eq!(ids, [0, 1, 2, 101, 102, 104]);
    }

    #[test]
    fn no_match_at_all_returns_the_whole_text_as_one_segment() {
        let segs = table(&[("<|zzz|>", 5)]).split("nothing here", SpecialTokens::Parse);
        assert_eq!(segs.len(), 1);
        assert_eq!(text_of(&segs[0]), Some("nothing here"));
    }

    /// The gate this module exists for. `tokenizer_st_partition` skips
    /// CONTROL and UNKNOWN entries when `parse_special` is false and
    /// still carves out USER_DEFINED ones (`llama-vocab.cpp:3169-3174`).
    #[test]
    fn as_text_leaves_control_and_unknown_markers_as_prose_but_still_parses_user_defined() {
        let t = SpecialTokenTable::from_entries(vec![
            ("<|im_end|>", 7, SpecialKind::Control),
            ("<unk>", 0, SpecialKind::Unknown),
            ("<|user|>", 9, SpecialKind::UserDefined),
        ]);
        let segs = t.split("a<|im_end|>b<unk>c<|user|>d", SpecialTokens::AsText);
        let texts: Vec<&str> = segs.iter().filter_map(text_of).collect();
        assert_eq!(texts, vec!["a<|im_end|>b<unk>c", "d"]);
        assert!(matches!(segs[1], TextOrSpecial::Special(9)));

        let segs = t.split("a<|im_end|>b<unk>c<|user|>d", SpecialTokens::Parse);
        let ids: Vec<u32> = segs
            .iter()
            .filter_map(|s| match s {
                TextOrSpecial::Special(id) => Some(*id),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec![7, 0, 9]);
    }

    struct MetaOnly(std::collections::HashMap<String, GgufValue>);

    impl TensorSource for MetaOnly {
        fn metadata(&self, key: &str) -> Option<&GgufValue> {
            self.0.get(key)
        }
        fn find_tensor(&self, _name: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
            Err(GgufError::TensorNotFound(name.to_string()))
        }
        fn tensor_mapped_range(
            &self,
            name: &str,
        ) -> Result<
            (
                std::sync::Arc<frink_gguf::MmapHandle>,
                std::ops::Range<usize>,
            ),
            GgufError,
        > {
            Err(GgufError::TensorNotFound(name.to_string()))
        }
    }

    fn vocab(tokens: &[(&str, i32)]) -> (MetaOnly, Vec<String>) {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "tokenizer.ggml.token_type".to_string(),
            GgufValue::Array(tokens.iter().map(|&(_, ty)| GgufValue::I32(ty)).collect()),
        );
        let id_to_token = tokens.iter().map(|&(t, _)| t.to_string()).collect();
        (MetaOnly(m), id_to_token)
    }

    /// Qwen2.5-1.5B's vocabulary carries `<s>` (id 128245) as NORMAL,
    /// and llama.cpp tokenizes it as `<`, `s`, `>` under both settings.
    /// A shape-based promotion made it one token here; that is the
    /// off-by-one `frink imatrix` measured on `docs/CLI.md`.
    #[test]
    fn a_normal_typed_entry_shaped_like_a_marker_is_not_special() {
        let (file, ids) = vocab(&[("<", 1), ("s", 1), (">", 1), ("<s>", 1), ("<|im_end|>", 3)]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        let segs = t.split("<s><|im_end|>", SpecialTokens::Parse);
        let texts: Vec<&str> = segs.iter().filter_map(text_of).collect();
        assert_eq!(texts, vec!["<s>"]);
        assert!(matches!(segs[1], TextOrSpecial::Special(4)));
    }

    /// `llama-vocab.cpp:2800-2832`: an end-of-generation text is CONTROL
    /// whatever the file says. Yi-1.5-6B-Chat is the checkpoint that
    /// needs it -- `<|im_end|>` is NORMAL in its file.
    #[test]
    fn an_end_of_generation_text_is_control_even_when_the_file_says_normal() {
        let (file, ids) = vocab(&[("<|im_start|>", 1), ("<|im_end|>", 1)]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        assert_eq!(
            t.entries,
            vec![SpecialToken {
                text: "<|im_end|>".to_string(),
                id: 1,
                kind: SpecialKind::Control,
                lstrip: false,
                rstrip: false,
            }]
        );
    }

    #[test]
    fn user_defined_and_unknown_types_are_special_and_normal_byte_and_unused_are_not() {
        let (file, ids) = vocab(&[
            ("<unk>", 2),
            ("<ctl>", 3),
            ("<usr>", 4),
            ("<unused>", 5),
            ("<0x00>", 6),
            ("word", 1),
        ]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        let kinds: Vec<(u32, SpecialKind)> = t.entries.iter().map(|e| (e.id, e.kind)).collect();
        assert_eq!(
            kinds,
            vec![
                (0, SpecialKind::Unknown),
                (1, SpecialKind::Control),
                (2, SpecialKind::UserDefined)
            ]
        );
    }

    /// `llama-vocab.cpp:2914-2937`: gemma-4 ships `</s>` beside
    /// `<|tool_response>`, and there it is an ordinary word.
    #[test]
    fn gemma4_style_end_of_sentence_is_demoted_beside_tool_response() {
        let (file, ids) = vocab(&[("</s>", 3), ("<|tool_response>", 3)]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        assert_eq!(t.entries.iter().map(|e| e.id).collect::<Vec<_>>(), vec![1]);
    }

    /// `llama-vocab.cpp:2880-2912`: gpt-oss's `<|end|>` becomes
    /// USER_DEFINED, so it is parsed even as plain text.
    #[test]
    fn harmony_end_is_user_defined_when_return_and_call_are_present() {
        let (file, ids) = vocab(&[("<|end|>", 3), ("<|return|>", 3), ("<|call|>", 3)]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        let end = t.entries.iter().find(|e| e.text == "<|end|>").unwrap();
        assert_eq!(end.kind, SpecialKind::UserDefined);
        let segs = t.split("x<|end|>y", SpecialTokens::AsText);
        assert!(matches!(segs[1], TextOrSpecial::Special(0)));
    }

    /// `token_to_piece` returns 0 for UNUSED, UNDEFINED (0) and any
    /// type the loader maps to UNDEFINED (7 here); a special keeps its
    /// text even when the file typed it UNUSED, and so does the `</s>`
    /// upstream resets to NORMAL beside `<|tool_response>`.
    #[test]
    fn unused_and_undefined_types_render_nothing_unless_special() {
        let (file, ids) = vocab(&[
            ("word", 1),
            ("<unused0>", 5),
            ("<undef>", 0),
            ("<bad>", 7),
            ("<0x00>", 6),
            ("<|im_end|>", 5),
            ("<usr>", 4),
        ]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        let silent: Vec<u32> = (0..ids.len() as u32)
            .filter(|&id| t.renders_nothing(id))
            .collect();
        assert_eq!(silent, vec![1, 2, 3]);
        assert_eq!(
            t.rendered_ids(&[0, 1, 5, 3, 4]).collect::<Vec<_>>(),
            vec![0, 5, 4]
        );

        let (file, ids) = vocab(&[("</s>", 5), ("<|tool_response>", 3)]);
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        assert!(!t.renders_nothing(0));
        assert_eq!(t.special_text(0), None);

        let file = MetaOnly(std::collections::HashMap::new());
        let ids = vec!["a".to_string()];
        assert!(!SpecialTokenTable::from_gguf(&file, &ids).renders_nothing(0));
    }

    #[test]
    fn a_file_without_token_types_has_only_the_by_name_specials() {
        let file = MetaOnly(std::collections::HashMap::new());
        let ids: Vec<String> = ["a", "<|eot_id|>", "b"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let t = SpecialTokenTable::from_gguf(&file, &ids);
        assert_eq!(t.entries.iter().map(|e| e.id).collect::<Vec<_>>(), vec![1]);
    }

    /// `aion`'s chat markers are `RSTRIP` (`llama-vocab.cpp:3562-3567` at
    /// `752103e9`): the newline its template writes after `<|user|>` is
    /// dropped by the partition, and only after the ten listed markers,
    /// and only in an `aion` file whose `general.name` does not send
    /// the chain to the phi-3 arm first.
    #[test]
    fn aion_markers_strip_the_whitespace_after_them_and_nothing_else_does() {
        let tokens = [("<|user|>", 3), ("<|im_end|>", 3), ("hi", 1)];
        let text = "<|user|>\n \thi<|im_end|>\nok";
        let runs = |arch: &str, name: &str| {
            let (mut file, ids) = vocab(&tokens);
            file.0.insert(
                "general.architecture".into(),
                GgufValue::String(arch.into()),
            );
            file.0
                .insert("general.name".into(), GgufValue::String(name.into()));
            let t = SpecialTokenTable::from_gguf(&file, &ids);
            t.split(text, SpecialTokens::Parse)
                .iter()
                .filter_map(text_of)
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(runs("aion", "Aion 8B"), vec!["hi", "\nok"]);
        assert_eq!(runs("qwen3", "Aion 8B"), vec!["\n \thi", "\nok"]);
        assert_eq!(runs("aion", "Phi3-aion"), vec!["\n \thi", "\nok"]);
    }

    /// Which mask token takes the spaces before it is told by the
    /// pre-tokenizer, the architecture or the model's name
    /// (`llama-vocab.cpp:3805-3850`).
    #[test]
    fn the_mask_that_eats_its_spaces_is_told_three_ways() {
        use crate::test_source::StubSource;
        let of = |key: &str, value: &str| {
            let file = StubSource::default().with_key(key, GgufValue::String(value.into()));
            strip_texts(&file).0
        };
        for (key, value) in [
            ("tokenizer.ggml.pre", "mmbert"),
            ("general.architecture", "nomic-bert-moe"),
            ("general.architecture", "jina-bert-v3"),
        ] {
            assert!(of(key, value).contains(&"<mask>"), "{key} {value}");
        }
        assert!(of("general.name", "ModernBERT-base").is_empty());
        assert_eq!(of("general.name", "A Modern-BERT"), ["[MASK]"]);
        assert!(of("general.architecture", "bert").is_empty());
    }
}
