//! llama.cpp's `llama_detokenize(..., remove_special = false,
//! unparse_special = true)`: the text a sequence of ids spells with
//! every special token written out, as `server_tokens::detokenize(ctx,
//! true)` returns it for `/completion`'s `prompt` field
//! (`tools/server/server-context.cpp:2425`).
//!
//! Two rules sit on top of the per-token pieces, and both are flags the
//! loader sets per vocabulary (`llama_vocab::impl::detokenize`,
//! `llama-vocab.cpp:4211-4320` at the `ee467158` pin):
//!
//! * one leading space of the FIRST piece is dropped when the
//!   vocabulary has `add_space_prefix`, or, for a BPE or SPM
//!   vocabulary, `metaspace.prepend_scheme = first`. With
//!   `unparse_special` both flags clear after the first token, so a BOS
//!   in front means nothing is dropped (`<s> Hello`).
//! * `clean_spaces` (HF's `clean_up_tokenization_spaces`) removes the
//!   space before `?!.,`, around a lone `'`, and before `'s`, `'m`,
//!   `'re` and `'ve`. On for the BPE arms listed in
//!   [`BPE_KEEPS_CLEAN_SPACES`] and for WordPiece, off elsewhere, and
//!   `tokenizer.ggml.clean_spaces` overrides it either way.

use std::borrow::Cow;

/// The `tokenizer.ggml.pre` values whose arm of the loader's chain
/// leaves `clean_spaces` at the `true` every BPE vocabulary starts with
/// (`llama-vocab.cpp:2453-2716`): every other arm sets it false. Read
/// out of that chain mechanically (each `} else if (` block, whether it
/// contains `clean_spaces = false`), not by eye. A missing `pre` is the
/// `DEFAULT` arm, which keeps it too.
const BPE_KEEPS_CLEAN_SPACES: &[&str] = &[
    "",
    "default",
    "llama3",
    "llama-v3",
    "llama-bpe",
    "falcon3",
    "falcon-h1",
    "midm-2.0",
    "jina-v5-nano",
    "falcon",
    "mpt",
    "starcoder",
    "gpt-2",
    "phi-2",
    "jina-es",
    "jina-de",
    "gigachat",
    "jina-v2-es",
    "jina-v2-de",
    "a.x-4.0",
    "mellum",
    "modern-bert",
    "jais-2",
    "mmbert",
    "jina-v1-en",
    "jina-v2-code",
    "roberta-bpe",
    "whitespace",
    "refact",
    "stablelm2",
    "olmo",
    "smaug-bpe",
    "jais",
    "codeshell",
    "bloom",
    "gpt3-finnish",
    "exaone",
    "minerva-7b",
    "domyn-small",
    "megrez",
    "nemotron-3.5-embed",
    "soprano",
];

/// `clean_spaces` for a BPE vocabulary before the file's own key is
/// read. `None` is the `gemma4` model, whose arm sets it false.
pub(super) fn bpe_clean_spaces_default(pre: Option<&str>) -> bool {
    pre.is_some_and(|pre| BPE_KEEPS_CLEAN_SPACES.contains(&pre))
}

/// The two per-vocabulary flags the rendering reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Rendering {
    /// `add_space_prefix || prepend_scheme == first` (the latter only
    /// for BPE and SPM): drop one leading space of the first piece.
    pub(super) strip_first_space: bool,
    pub(super) clean_spaces: bool,
}

impl Rendering {
    /// The flags as the loader leaves them: the type's defaults, then
    /// `tokenizer.ggml.add_space_prefix` and `tokenizer.ggml.clean_spaces`
    /// (`llama-vocab.cpp:2811-2813`), which every type reads.
    pub(super) fn from_gguf(
        file: &impl frink_gguf::TensorSource,
        add_space_prefix_default: bool,
        clean_spaces_default: bool,
        prepend_first: bool,
    ) -> Self {
        let flag = |key: &str, default: bool| match file.metadata(key) {
            Some(frink_gguf::GgufValue::Bool(v)) => *v,
            _ => default,
        };
        Rendering {
            strip_first_space: flag("tokenizer.ggml.add_space_prefix", add_space_prefix_default)
                || prepend_first,
            clean_spaces: flag("tokenizer.ggml.clean_spaces", clean_spaces_default),
        }
    }

    /// Renders `ids`: a special entry as its own text, every other id
    /// as `piece` decodes it, joined under this vocabulary's two rules.
    pub(super) fn render_ids(
        &self,
        ids: &[u32],
        specials: &super::SpecialTokenTable,
        piece: impl Fn(u32) -> Vec<u8>,
    ) -> String {
        self.render(ids.iter().map(|&id| match specials.special_text(id) {
            Some(text) => Cow::Borrowed(text.as_bytes()),
            None => Cow::Owned(piece(id)),
        }))
    }

    /// Joins the per-token pieces under this vocabulary's two rules.
    pub(super) fn render<'a>(&self, pieces: impl IntoIterator<Item = Cow<'a, [u8]>>) -> String {
        let mut out = Vec::new();
        for (i, piece) in pieces.into_iter().enumerate() {
            // `lstrip` is the bool `remove_space || remove_first_space`
            // converted to an int: at most ONE space goes.
            let piece: &[u8] = &piece;
            let piece = match piece {
                [b' ', rest @ ..] if i == 0 && self.strip_first_space => rest,
                _ => piece,
            };
            out.extend_from_slice(piece);
        }
        if self.clean_spaces {
            out = clean_spaces(out);
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// libmtmd's `lookup_token` (`tools/mtmd/mtmd.cpp:1640`): the first of
/// `n_vocab` ids whose own text (`token_to_piece` with specials written
/// out, no space stripped) is exactly `text`. Not the tokenizer's answer
/// for `text`, which may take several tokens or merge differently.
pub(super) fn find_piece(
    n_vocab: usize,
    specials: &super::SpecialTokenTable,
    piece: impl Fn(u32) -> Vec<u8>,
    text: &str,
) -> Option<u32> {
    (0..n_vocab as u32).find(|&id| match specials.special_text(id) {
        Some(special) => special == text,
        None => piece(id) == text.as_bytes(),
    })
}

/// The three passes of `detokenize`'s `clean_spaces` block, on bytes as
/// upstream runs them.
fn clean_spaces(text: Vec<u8>) -> Vec<u8> {
    // First pass: " ?", " !", " ." and " ," lose the space.
    let mut a: Vec<u8> = Vec::with_capacity(text.len());
    for (i, &x) in text.iter().enumerate() {
        if i > 0 && text[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            a.pop();
        }
        a.push(x);
    }
    // Second pass: " ' " becomes "'". Upstream compares against the
    // ORIGINAL bytes of this pass and zeroes the space it skips, so a
    // skipped byte is also what the next comparison sees as `text[i-1]`.
    let mut src = a;
    let mut b: Vec<u8> = Vec::with_capacity(src.len());
    let mut i = 0;
    while i < src.len() {
        let x = src[i];
        if i > 0 && x == b'\'' && i + 1 < src.len() && src[i - 1] == b' ' && src[i + 1] == b' ' {
            b.pop();
            src[i + 1] = 0;
            b.push(x);
            i += 2;
            continue;
        }
        b.push(x);
        i += 1;
    }
    // Third pass: " 's", " 'm", " 're" and " 've" lose the space.
    let mut c: Vec<u8> = Vec::with_capacity(b.len());
    for (i, &x) in b.iter().enumerate() {
        if i > 0 && b[i - 1] == b' ' && x == b'\'' && i + 1 < b.len() {
            let x1 = b[i + 1];
            let x2 = b.get(i + 2).copied();
            let drop = matches!(x1, b's' | b'm')
                || (i + 2 < b.len() && matches!((x1, x2), (b'r', Some(b'e')) | (b'v', Some(b'e'))));
            if drop {
                c.pop();
            }
        }
        c.push(x);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(rules: Rendering, pieces: &[&str]) -> String {
        rules.render(pieces.iter().map(|p| Cow::Borrowed(p.as_bytes())))
    }

    /// Only the first piece loses a space, and only one.
    #[test]
    fn the_first_piece_loses_one_space_and_only_with_the_flag() {
        let strip = Rendering {
            strip_first_space: true,
            clean_spaces: false,
        };
        assert_eq!(render(strip, &["  two", " x"]), " two x");
        assert_eq!(render(strip, &["<s>", " Hi"]), "<s> Hi");
        assert_eq!(render(Rendering::default(), &[" Hi"]), " Hi");
    }

    /// libllama's output on the llama3 fixture (`clean_spaces` on), from
    /// `llama_detokenize(remove_special = false, unparse_special = true)`
    /// at the pin: `"Hello , world . isn ' t it 's"` comes back as
    /// `"Hello, world. isn't it's"`.
    #[test]
    fn clean_spaces_matches_libllama() {
        let clean = |s: &str| String::from_utf8(clean_spaces(s.as_bytes().to_vec())).unwrap();
        assert_eq!(
            clean("Hello , world . isn ' t it 's"),
            "Hello, world. isn't it's"
        );
        // " 't", " 'd" and " 'll" keep the space; " 're" and " 've" do not.
        assert_eq!(clean("a 't b 'd c 'll"), "a 't b 'd c 'll");
        assert_eq!(clean("we 're they 've I 'm"), "we're they've I'm");
        assert_eq!(clean("ok ?!"), "ok?!");
    }

    fn open(path: &str) -> frink_gguf::GgufFile {
        frink_gguf::GgufFile::open(path).expect("vocab fixture must open")
    }

    /// Goldens from libllama at the `ee467158` pin: each prompt through
    /// `llama_tokenize(add_special = true, parse_special = true)` and
    /// `llama_detokenize(remove_special = false, unparse_special = true)`,
    /// which is `/completion`'s `prompt` field upstream
    /// (`server-context.cpp:2425`). `#` rows are ids rendered as given.
    const SPM: &[(&str, &[u32], &str)] = &[
        ("Hello world", &[1, 15043, 3186], "<s> Hello world"),
        (" Hello", &[1, 29871, 15043], "<s>  Hello"),
        (
            "Hello , world . isn ' t it 's",
            &[1, 15043, 1919, 3186, 869, 3508, 525, 260, 372, 525, 29879],
            "<s> Hello , world . isn ' t it 's",
        ),
        (
            "  two  spaces",
            &[1, 259, 1023, 29871, 8162],
            "<s>   two  spaces",
        ),
        ("", &[1], "<s>"),
        ("#", &[15043, 3186], "Hello world"),
        ("#", &[29871, 15043], " Hello"),
        ("#", &[2, 15043], "</s> Hello"),
    ];

    const BPE: &[(&str, &[u32], &str)] = &[
        (
            "Hello world",
            &[128000, 9906, 1917],
            "<|begin_of_text|>Hello world",
        ),
        (" Hello", &[128000, 22691], "<|begin_of_text|> Hello"),
        (
            "Hello , world . isn ' t it 's",
            &[128000, 9906, 1174, 1917, 662, 4536, 364, 259, 433, 364, 82],
            "<|begin_of_text|>Hello, world. isn't it's",
        ),
        (
            "Hello ?! we 're",
            &[128000, 9906, 949, 0, 584, 364, 265],
            "<|begin_of_text|>Hello?! we're",
        ),
        (
            "<s>Hi</s> there",
            &[128000, 45147, 29, 13347, 524, 82, 29, 1070],
            "<|begin_of_text|><s>Hi</s> there",
        ),
        (
            "  two  spaces",
            &[128000, 220, 1403, 220, 12908],
            "<|begin_of_text|>  two  spaces",
        ),
        ("#", &[9906, 1174, 1917], "Hello, world"),
        ("#", &[128009, 22691], "<|eot_id|> Hello"),
    ];

    /// The control-typed vocabulary: a special in the middle keeps its
    /// text and the space after it.
    const SPM_SPECIALS: &[(&str, &[u32], &str)] = &[
        ("#", &[3, 85, 5, 6, 6, 7], "Hello"),
        ("#", &[269, 3, 85], "<|user|> H"),
        (
            "#",
            &[1, 1, 3, 85, 118, 2, 3, 3, 129, 4, 5, 9, 5],
            "<s><s> Hi</s>  there",
        ),
    ];

    /// T5 vocabulary: no leading-space rule, and `<unk>` is written out.
    const UNIGRAM: &[(&str, &[u32], &str)] = &[
        ("#", &[3, 94, 4, 95, 8, 1], " Hello<s>"),
        (
            "#",
            &[
                94, 4, 95, 8, 3, 9, 3, 36, 14, 11, 3, 6, 3, 56, 12, 3, 0, 3, 64, 3, 16, 64, 3, 0,
                5, 1,
            ],
            "Hello , world . isn <unk> t it <unk>s<s>",
        ),
    ];

    /// The ids each prompt tokenizes to, BOS included, and what they
    /// render to: both libllama's.
    fn check(
        cases: &[(&str, &[u32], &str)],
        encode: impl Fn(&str) -> Vec<u32>,
        bos: Option<u32>,
        render: impl Fn(&[u32]) -> String,
    ) {
        for &(text, ids, want) in cases {
            if text != "#" {
                let mut got = encode(text);
                super::super::prepend_bos(&mut got, bos);
                assert_eq!(got, ids, "ids of {text:?}");
            }
            assert_eq!(render(ids), want, "render of {ids:?}");
        }
    }

    #[test]
    fn spm_renders_as_libllama() {
        let f = open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/llama-spm-vocab.gguf"
        ));
        let t = super::super::GgufSpmTokenizer::from_gguf(&f).unwrap();
        let encode = |s: &str| t.encode(s, super::super::SpecialTokens::Parse);
        check(SPM, encode, Some(1), |ids| t.render(ids));

        // Ids only: libllama's `<s><s>` is a second BOS that frink's
        // `prepend_bos` would not push.
        let f = open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/spm-special-tokens-test-vocab.gguf"
        ));
        let t = super::super::GgufSpmTokenizer::from_gguf(&f).unwrap();
        check(SPM_SPECIALS, |_| unreachable!(), None, |ids| t.render(ids));
    }

    #[test]
    fn bpe_renders_as_libllama() {
        let f = open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/llama-bpe-vocab.gguf"
        ));
        let t = super::super::GgufBpeTokenizer::from_gguf(&f).unwrap();
        let encode = |s: &str| t.encode(s, super::super::SpecialTokens::Parse);
        check(BPE, encode, Some(128000), |ids| t.render(ids));
    }

    #[test]
    fn unigram_renders_as_libllama() {
        let f = open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/unigram-test-vocab.gguf"
        ));
        let t = super::super::GgufUnigramTokenizer::from_gguf(&f).unwrap();
        check(UNIGRAM, |_| unreachable!(), None, |ids| t.render(ids));
    }

    /// Fixtures with an UNUSED-typed entry (`l` in SPM, `ll` in BPE and
    /// Unigram) and an UNDEFINED-typed one (`w`, `Ġw`, `▁the`). Goldens
    /// from libllama at the pin as for [`SPM`]: both pieces are empty,
    /// with `special` true or false (`token_to_piece`,
    /// `llama-vocab.cpp:4116-4159`), so the prompt echo drops them.
    const SPM_UNUSED: &[(&str, &[u32], &str)] = &[
        (
            "Hello world",
            &[1, 3, 85, 5, 6, 6, 7, 3, 8, 7, 9, 6, 10],
            "<s> Heo ord",
        ),
        (
            "hello, world!",
            &[1, 3, 4, 5, 6, 6, 7, 11, 3, 8, 7, 9, 6, 10, 12],
            "<s> heo, ord!",
        ),
        (" low", &[1, 3, 3, 6, 7, 8], "<s>  o"),
        // An empty first piece still uses up the leading-space rule.
        ("#", &[6, 3, 5], " e"),
        ("#", &[3, 5], "e"),
    ];

    const BPE_UNUSED: &[(&str, &[u32], &str)] = &[
        (
            "Hello world",
            &[260, 256, 257, 111, 259, 258, 108, 100],
            "<|bos|>Heoorld",
        ),
        ("all wall", &[260, 97, 257, 259, 97, 257], "<|bos|>aa"),
        // `clean_spaces` runs on the joined text: " " + "" + "." closes.
        ("Hi ll.", &[260, 72, 105, 32, 257, 46], "<|bos|>Hi."),
    ];

    /// Ids only, as libllama tokenizes the prompts `Hello world` and
    /// `all the ll` (the trailing `<s>` is the EOS T5 appends).
    const UNIGRAM_UNUSED: &[(&str, &[u32], &str)] = &[
        ("#", &[94, 4, 95, 8, 3, 36, 14, 11, 1], "Heo world<s>"),
        ("#", &[59, 14, 71, 4, 3, 95, 1], "all the <s>"),
        ("#", &[19, 3, 95], " "),
    ];

    fn fixture(name: &str) -> frink_gguf::GgufFile {
        open(&format!(
            "{}/tests/fixtures/{name}",
            env!("CARGO_MANIFEST_DIR")
        ))
    }

    #[test]
    fn unused_and_undefined_tokens_render_nothing_as_in_libllama() {
        let f = fixture("spm-unused-test-vocab.gguf");
        let t = super::super::GgufSpmTokenizer::from_gguf(&f).unwrap();
        let encode = |s: &str| t.encode(s, super::super::SpecialTokens::Parse);
        check(SPM_UNUSED, encode, Some(1), |ids| t.render(ids));
        // A generated token's streamed piece is the same empty text.
        assert!(t.decode_bytes(&[6]).is_empty() && t.decode_bytes(&[8]).is_empty());
        assert_eq!(t.decode(&[4, 5, 6, 6, 7]), "heo");

        let f = fixture("bpe-unused-test-vocab.gguf");
        let t = super::super::GgufBpeTokenizer::from_gguf(&f).unwrap();
        let encode = |s: &str| t.encode(s, super::super::SpecialTokens::Parse);
        check(BPE_UNUSED, encode, Some(260), |ids| t.render(ids));
        assert!(t.decode_bytes(&[257]).is_empty() && t.decode_bytes(&[259]).is_empty());

        let f = fixture("unigram-unused-test-vocab.gguf");
        let t = super::super::GgufUnigramTokenizer::from_gguf(&f).unwrap();
        check(
            UNIGRAM_UNUSED,
            |_| unreachable!(),
            None,
            |ids| t.render(ids),
        );
        assert!(t.decode_bytes(&[95]).is_empty() && t.decode_bytes(&[19]).is_empty());
    }

    /// What a generated answer shows for a special, not only the prompt
    /// echo (#1125): libllama's `llama_token_to_piece` at `447c7e64` on
    /// this vocabulary. DeepSeek-V4 opens a tool call with `｜DSML｜`,
    /// and GPT-NeoX indents with entries that are runs of spaces.
    #[test]
    fn a_generated_special_is_its_own_text_as_in_libllama() {
        let f = fixture("bpe-specials-test-vocab.gguf");
        let t = super::super::GgufBpeTokenizer::from_gguf(&f).unwrap();
        for (id, text) in [
            (256, "｜DSML｜"),
            (257, "    "),
            (258, "<｜end▁of▁sentence｜>"),
            (259, "Ġ▁<0x41>"),
            (32, " "),
        ] {
            assert_eq!(t.decode(&[id]), text, "id {id}");
            assert_eq!(t.render(&[id]), text, "id {id}");
        }
        assert_eq!(t.decode(&[60, 256, 97, 62]), "<｜DSML｜a>");
    }

    /// A special is its own text, never the normal piece decoding: a
    /// DeepSeek-style `<｜begin▁of▁sentence｜>` keeps its `▁` and its
    /// full-width bars, which the SPM unescape and the GPT-2 byte map
    /// would each mangle (`token_to_piece`, `llama-vocab.cpp:4116-4141`).
    #[test]
    fn a_special_renders_as_its_own_text() {
        let bos = "<｜begin▁of▁sentence｜>";
        let specials = super::super::SpecialTokenTable::from_entries([(
            bos,
            0,
            super::super::SpecialKind::Control,
        )]);
        let unescape = |id: u32| match id {
            0 => bos.replace('▁', " ").into_bytes(),
            _ => b" Hi".to_vec(),
        };
        let rules = Rendering {
            strip_first_space: true,
            clean_spaces: false,
        };
        assert_eq!(
            rules.render_ids(&[0, 1], &specials, unescape),
            format!("{bos} Hi")
        );
    }

    #[test]
    fn llama3_keeps_clean_spaces_and_qwen2_does_not() {
        assert!(bpe_clean_spaces_default(Some("llama-bpe")));
        assert!(bpe_clean_spaces_default(Some("")));
        assert!(!bpe_clean_spaces_default(Some("qwen2")));
        assert!(!bpe_clean_spaces_default(None));
    }
}
