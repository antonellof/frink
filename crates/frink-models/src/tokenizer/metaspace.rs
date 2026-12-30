//! `tokenizer.ggml.metaspace.prepend_scheme`: where a `▁` (U+2581) is
//! put in front of raw text, as llama.cpp reads and honours the key at
//! the `ee467158` pin.
//!
//! gguf-py writes the key from any `Metaspace` pre-tokenizer in a
//! tokenizer.json (`gguf-py/gguf/vocab.py:207-208`), so it reaches SPM
//! `llama` and `mistral` files as well as BPE ones. Upstream
//! (`llama-vocab.cpp`):
//!
//! * the read (`:3030-3043`) takes `never`, `first` or `always`, refuses
//!   any other value for every vocabulary type, and defaults to `never`
//!   when the key is absent;
//! * SPM (`:3837-3863`) gives the first raw-text fragment a `▁` when
//!   `add_space_prefix` is set, unless the scheme is `first` and the
//!   fragment already starts with one; after a special token the next
//!   fragment gets one only when the scheme is not `first`
//!   ([`SpmPrefix`]). With `never` or `always` that is the rule from
//!   before the pin: every fragment after a special, and the start;
//! * BPE with `first` (`:3904-3908`) gives a `▁` to the first fragment
//!   of the input when it is raw text and does not start with one;
//! * BPE with `always` runs a metaspace word splitter over the
//!   pre-tokenized words ([`always_words`], `:1019-1040` at `447c7e64`),
//!   which is `mmbert`'s scheme when the file has no key. Over the GPT-2
//!   byte map, where upstream would put a raw `▁` among remapped bytes and
//!   which no converter writes, the file is refused by name;
//! * the unigram, WordPiece and PLaMo-2 tokenizers read the key and
//!   ignore it (`:3957`, "TODO: honor metaspace_prepend_scheme");
//! * `llama_detokenize` with `first` strips the leading space of the
//!   first rendered SPM or BPE piece (`:4244-4252`), but the text the
//!   server and CLI emit goes through `llama_token_to_piece` with
//!   `lstrip = 0`, which strips nothing under any scheme. frink's
//!   `decode` is that piece path; the test
//!   `spm_decode_is_libllamas_unstripped_pieces_for_every_scheme` says
//!   why no caller needs the stripping one.

use super::TokenizerLoadError;

/// The GGUF key.
pub(super) const KEY: &str = "tokenizer.ggml.metaspace.prepend_scheme";

/// `llama_metaspace_prepend_scheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrependScheme {
    Never,
    First,
    Always,
}

impl PrependScheme {
    /// The scheme a file declares, `Never` when it declares none.
    /// Upstream throws on a value it does not know, and on a value that
    /// is not a string, for every vocabulary type; so does this.
    pub(super) fn from_gguf(
        file: &impl frink_gguf::TensorSource,
    ) -> Result<Self, TokenizerLoadError> {
        let Some(value) = file.metadata(KEY) else {
            return Ok(PrependScheme::Never);
        };
        match value.as_str() {
            Some("never") => Ok(PrependScheme::Never),
            Some("first") => Ok(PrependScheme::First),
            Some("always") => Ok(PrependScheme::Always),
            Some(other) => Err(TokenizerLoadError::UnknownPrependScheme {
                value: format!("{other:?}"),
            }),
            None => Err(TokenizerLoadError::UnknownPrependScheme {
                value: format!("a non-string value ({value:?})"),
            }),
        }
    }

    /// The scheme of a BPE file: its key, or `default` without one.
    /// `raw_utf8` is whether its merges are over the text and not over the
    /// GPT-2 byte map, under which `always` is refused.
    pub(super) fn for_bpe(
        file: &impl frink_gguf::TensorSource,
        default: Self,
        raw_utf8: bool,
    ) -> Result<Self, TokenizerLoadError> {
        if file.metadata(KEY).is_none() {
            return Ok(default);
        }
        match Self::from_gguf(file)? {
            PrependScheme::Always if !raw_utf8 => Err(TokenizerLoadError::UnservedPrependScheme {
                scheme: "always",
                reason: "its merges are over the GPT-2 byte map, and llama-vocab.cpp:1019-1040 \
                         would put a raw `▁` in front of each remapped word",
            }),
            scheme => Ok(scheme),
        }
    }
}

/// The words of one BPE chunk under `always`: a `▁` in front of a chunk
/// that does not start with one, and a cut before every `▁` after it. The
/// chunk's spaces are `▁` already. A chunk of newlines is not given here.
pub(super) fn always_words(chunk: &str) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    for c in chunk.chars() {
        match words.last_mut() {
            Some(word) if c != '\u{2581}' => word.push(c),
            None if c != '\u{2581}' => words.push(format!("\u{2581}{c}")),
            _ => words.push(c.to_string()),
        }
    }
    words
}

/// Upstream's SPM `prepend_space` flag, carried across the fragments of
/// one input: [`Self::text`] for a raw-text fragment, [`Self::special`]
/// for a special token.
pub(super) struct SpmPrefix {
    add_space_prefix: bool,
    first: bool,
    pending: bool,
}

impl SpmPrefix {
    pub(super) fn new(add_space_prefix: bool, scheme: PrependScheme) -> Self {
        SpmPrefix {
            add_space_prefix,
            first: scheme == PrependScheme::First,
            pending: add_space_prefix,
        }
    }

    /// Whether this raw-text fragment gets a leading `▁`. Upstream asks
    /// after escaping, so a fragment that starts with a space starts
    /// with a `▁` too.
    pub(super) fn text(&mut self, fragment: &str) -> bool {
        let starts_escaped = fragment.starts_with([' ', '\u{2581}']);
        let prefix = self.pending && (!self.first || !starts_escaped);
        self.pending = false;
        prefix
    }

    /// A special token came between two fragments.
    pub(super) fn special(&mut self) {
        self.pending = self.add_space_prefix && !self.first;
    }
}

/// BPE `first`: whether the input's first fragment, raw text, gets a
/// leading `▁`. `escape_whitespaces` is whether upstream has already
/// turned its spaces into `▁` when it asks.
pub(super) fn bpe_first_prefix(fragment: &str, escape_whitespaces: bool) -> bool {
    let escaped_start =
        fragment.starts_with('\u{2581}') || (escape_whitespaces && fragment.starts_with(' '));
    !escaped_start
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_gguf::GgufValue;

    use crate::tokenizer::scored_vocab::MetadataOnlyGguf;
    use crate::tokenizer::{GgufBpeTokenizer, GgufSpmTokenizer, SpecialTokens};

    fn meta(v: Option<GgufValue>) -> MetadataOnlyGguf {
        match v {
            Some(v) => MetadataOnlyGguf::new().with(KEY, v),
            None => MetadataOnlyGguf::new(),
        }
    }

    fn scheme(v: Option<GgufValue>) -> Result<PrependScheme, TokenizerLoadError> {
        PrependScheme::from_gguf(&meta(v))
    }

    #[test]
    fn the_key_reads_as_upstream_reads_it() {
        assert_eq!(scheme(None).unwrap(), PrependScheme::Never);
        for (s, want) in [
            ("never", PrependScheme::Never),
            ("first", PrependScheme::First),
            ("always", PrependScheme::Always),
        ] {
            assert_eq!(scheme(Some(GgufValue::String(s.into()))).unwrap(), want);
        }
        for bad in [GgufValue::String("First".into()), GgufValue::Bool(true)] {
            assert!(matches!(
                scheme(Some(bad)),
                Err(TokenizerLoadError::UnknownPrependScheme { .. })
            ));
        }
    }

    #[test]
    fn bpe_takes_always_over_raw_text_only() {
        use PrependScheme::{Always, First, Never};
        let always = meta(Some(GgufValue::String("always".into())));
        let err = PrependScheme::for_bpe(&always, Never, false).unwrap_err();
        assert!(err.to_string().contains("always"), "{err}");
        assert_eq!(
            PrependScheme::for_bpe(&always, Never, true).unwrap(),
            Always
        );
        // The file's own key goes before the vocabulary's default.
        let first = meta(Some(GgufValue::String("first".into())));
        assert_eq!(PrependScheme::for_bpe(&first, Always, true).unwrap(), First);
        assert_eq!(
            PrependScheme::for_bpe(&meta(None), Always, true).unwrap(),
            Always
        );
    }

    #[test]
    fn always_starts_each_word_with_its_space() {
        assert_eq!(always_words("ab▁c"), ["▁ab", "▁c"]);
        assert_eq!(always_words("▁ab▁▁c▁"), ["▁ab", "▁", "▁c", "▁"]);
    }

    /// The SPM flag over `text special text special text`, per scheme.
    fn spm(add_space_prefix: bool, scheme: PrependScheme, fragments: &[Option<&str>]) -> Vec<bool> {
        let mut p = SpmPrefix::new(add_space_prefix, scheme);
        let mut out = Vec::new();
        for f in fragments {
            match f {
                Some(t) => out.push(p.text(t)),
                None => p.special(),
            }
        }
        out
    }

    #[test]
    fn spm_first_prefixes_only_the_opening_fragment() {
        let frags = [Some("Hello"), None, Some("world"), None, Some(" x")];
        assert_eq!(
            spm(true, PrependScheme::First, &frags),
            [true, false, false]
        );
        assert_eq!(spm(true, PrependScheme::Never, &frags), [true, true, true]);
        assert_eq!(spm(true, PrependScheme::Always, &frags), [true, true, true]);
        assert_eq!(
            spm(false, PrependScheme::Never, &frags),
            [false, false, false]
        );
        assert_eq!(
            spm(false, PrependScheme::First, &frags),
            [false, false, false]
        );
    }

    /// `first` does not double a space the text already has; the other
    /// schemes do, as upstream does.
    #[test]
    fn spm_first_skips_a_fragment_that_already_starts_with_a_space() {
        assert_eq!(spm(true, PrependScheme::First, &[Some(" Hello")]), [false]);
        assert_eq!(
            spm(true, PrependScheme::First, &[Some("\u{2581}Hello")]),
            [false]
        );
        assert_eq!(spm(true, PrependScheme::Never, &[Some(" Hello")]), [true]);
        assert_eq!(spm(true, PrependScheme::Always, &[Some(" Hello")]), [true]);
    }

    /// A special token before any text spends the opening prefix under
    /// `first`.
    #[test]
    fn spm_first_after_a_leading_special_prefixes_nothing() {
        assert_eq!(
            spm(true, PrependScheme::First, &[None, Some("Hello")]),
            [false]
        );
        assert_eq!(
            spm(true, PrependScheme::Never, &[None, Some("Hello")]),
            [true]
        );
    }

    #[test]
    fn bpe_first_checks_the_escaped_start() {
        assert!(bpe_first_prefix("Hello", false));
        assert!(
            bpe_first_prefix(" Hello", false),
            "a raw space is not `▁` unescaped"
        );
        assert!(!bpe_first_prefix(" Hello", true));
        assert!(!bpe_first_prefix("\u{2581}Hello", false));
    }

    /// A real vocabulary fixture with `prepend_scheme` set to `scheme`
    /// (or absent), as the oracle saw it: the same file with the one
    /// string key appended.
    fn fixture(name: &str, scheme: Option<&str>) -> frink_gguf::GgufFile {
        let path = format!("{}/../../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        let mut file = frink_gguf::GgufFile::open(path).expect("vocab fixture");
        if let Some(s) = scheme {
            file.metadata
                .insert(KEY.to_string(), GgufValue::String(s.to_string()));
        }
        file
    }

    /// Token ids from libllama at `ee467158` (`llama_tokenize`,
    /// `add_special = false`, `parse_special = true`) on
    /// `tests/fixtures/llama-spm-vocab.gguf` with the key appended.
    /// `</s>` and `<s>` are CONTROL there. 15043 is `▁Hello`, 10994
    /// `Hello`, 3186 `▁world`, 11526 `world`, 29871 a lone `▁`.
    #[rustfmt::skip]
    const SPM_GOLDEN: &[(Option<&str>, &str, &[u32])] = &[
        (None,           "Hello world",       &[15043, 3186]),
        (None,           " Hello world",      &[29871, 15043, 3186]),
        (None,           "Hello</s>world",    &[15043, 2, 3186]),
        (None,           "Hello</s> world",   &[15043, 2, 29871, 3186]),
        (None,           "</s>Hello",         &[2, 15043]),
        (None,           "<s>Hello</s>world", &[1, 15043, 2, 3186]),
        (Some("never"),  "Hello</s>world",    &[15043, 2, 3186]),
        (Some("never"),  " Hello world",      &[29871, 15043, 3186]),
        (Some("always"), "Hello</s>world",    &[15043, 2, 3186]),
        (Some("always"), " Hello world",      &[29871, 15043, 3186]),
        (Some("first"),  "Hello world",       &[15043, 3186]),
        (Some("first"),  " Hello world",      &[15043, 3186]),
        (Some("first"),  "Hello</s>world",    &[15043, 2, 11526]),
        (Some("first"),  "Hello</s> world",   &[15043, 2, 3186]),
        (Some("first"),  "</s>Hello",         &[2, 10994]),
        (Some("first"),  "<s>Hello</s>world", &[1, 10994, 2, 11526]),
    ];

    #[test]
    fn spm_matches_libllama_for_every_scheme() {
        for &(scheme, text, want) in SPM_GOLDEN {
            let file = fixture("llama-spm-vocab.gguf", scheme);
            let tok = GgufSpmTokenizer::from_gguf(&file).expect("loads");
            assert_eq!(
                tok.encode(text, SpecialTokens::Parse),
                want,
                "{scheme:?} on {text:?}"
            );
        }
    }

    /// The other direction, ids to text, from libllama at `ee467158` on
    /// the same fixture with the key appended (or absent): the pieces
    /// `llama_token_to_piece(.., lstrip = 0, special = true)` writes,
    /// concatenated. That is the call every text llama-server and
    /// llama-completion emit goes through (`common_token_to_piece`):
    /// each streamed delta, the final `content`, `/detokenize`
    /// (`tokens_to_str`). None of them strips a space, under any scheme.
    ///
    /// `llama_detokenize` does strip one (`llama-vocab.cpp:4228-4252`):
    /// the first piece's with `add_space_prefix`, and with `first` the
    /// first RENDERED piece's even past a skipped BOS. Measured on the
    /// same file, it gives `Hello world` for `[15043, 3186]` under
    /// every scheme, and `Hello world` for `[1, 15043, 3186]` and
    /// `Hello` for `[2, 15043]` under `first` only (unparse_special
    /// off). Its only callers in the server are `server_tokens::
    /// detokenize`, for the native response's `prompt` and the infill
    /// echo, both with unparse_special ON, where the BOS or FIM token
    /// that opens the prompt renders and spends the strip first. So
    /// `decode` is the piece path and has no stripping twin to keep.
    ///
    /// 15043 `▁Hello`, 3186 `▁world`, 10994 `Hello`, 11526 `world`,
    /// 29871 a lone `▁`, 1 `<s>`, 2 `</s>`.
    #[rustfmt::skip]
    const SPM_PIECES_GOLDEN: &[(&[u32], &str)] = &[
        (&[15043, 3186],         " Hello world"),
        (&[1, 15043, 3186],      "<s> Hello world"),
        (&[2, 15043],            "</s> Hello"),
        (&[29871, 15043, 3186],  "  Hello world"),
        (&[1, 10994, 2, 11526],  "<s>Hello</s>world"),
        (&[10994, 3186],         "Hello world"),
    ];

    /// #709: the same pieces under `first`, `never` and no key.
    #[test]
    fn spm_decode_is_libllamas_unstripped_pieces_for_every_scheme() {
        for scheme in [None, Some("never"), Some("first")] {
            let file = fixture("llama-spm-vocab.gguf", scheme);
            let tok = GgufSpmTokenizer::from_gguf(&file).expect("loads");
            for &(ids, want) in SPM_PIECES_GOLDEN {
                assert_eq!(tok.decode(ids), want, "{scheme:?} on {ids:?}");
                // The streaming path decodes one id at a time; its first
                // delta keeps the space as upstream's `text_to_send` does.
                let streamed: String = ids.iter().map(|&id| tok.decode(&[id])).collect();
                assert_eq!(streamed, want, "{scheme:?} streamed {ids:?}");
            }
        }
    }

    /// The same, on `tests/fixtures/llama-bpe-vocab.gguf` (GPT-2 byte
    /// map, so the `▁` is the three bytes 10634, 223 spell). 128009 is
    /// `<|eot_id|>`, 128000 `<|begin_of_text|>`.
    #[rustfmt::skip]
    const BPE_GOLDEN: &[(Option<&str>, &str, &[u32])] = &[
        (None,          "Hello world",                &[9906, 1917]),
        (None,          "Hello<|eot_id|>world",       &[9906, 128009, 14957]),
        (Some("first"), "Hello world",                &[10634, 223, 9906, 1917]),
        (Some("first"), " Hello world",               &[10634, 223, 22691, 1917]),
        (Some("first"), "Hello<|eot_id|>world",       &[10634, 223, 9906, 128009, 14957]),
        (Some("first"), "<|begin_of_text|>Hello",     &[128000, 9906]),
        (Some("first"), "\u{2581}Hello",              &[10634, 223, 9906]),
    ];

    #[test]
    fn bpe_first_matches_libllama() {
        for &(scheme, text, want) in BPE_GOLDEN {
            let file = fixture("llama-bpe-vocab.gguf", scheme);
            let tok = GgufBpeTokenizer::from_gguf(&file).expect("loads");
            assert_eq!(
                tok.encode(text, SpecialTokens::Parse),
                want,
                "{scheme:?} on {text:?}"
            );
        }
    }

    #[test]
    fn a_bpe_file_declaring_always_is_refused_and_an_spm_one_is_not() {
        let bpe = fixture("llama-bpe-vocab.gguf", Some("always"));
        let err = GgufBpeTokenizer::from_gguf(&bpe).err().expect("refused");
        assert!(matches!(
            err,
            TokenizerLoadError::UnservedPrependScheme {
                scheme: "always",
                ..
            }
        ));
        let spm = fixture("llama-spm-vocab.gguf", Some("sometimes"));
        assert!(matches!(
            GgufSpmTokenizer::from_gguf(&spm),
            Err(TokenizerLoadError::UnknownPrependScheme { .. })
        ));
    }
}
