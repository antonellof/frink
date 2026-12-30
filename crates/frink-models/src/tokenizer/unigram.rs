//! The SentencePiece Unigram tokenizer, `tokenizer.ggml.model = "t5"`.
//!
//! A transcription of llama.cpp's `llm_tokenizer_ugm` and
//! `llm_tokenizer_ugm_session` (`src/llama-vocab.cpp:1003-1362` at the
//! `ee467158` pin). Three parts, each as upstream has it:
//!
//! * **Normalization** (`normalize`, `:1188-1225`). Each input byte run
//!   goes through the user-defined matcher, then the precompiled charsmap
//!   ([`ugm_charsmap`](super::ugm_charsmap)), then out unchanged. Spaces
//!   in the result become `▁` (`escape_whitespaces` is always on for
//!   UGM); `tokenizer.ggml.add_space_prefix` puts one `▁` before the
//!   first non-space run, and `tokenizer.ggml.remove_extra_whitespaces`
//!   drops every space and puts one `▁` before EVERY non-space run. Both
//!   keys default to false for UGM (`:2140`, `:2147`, read at
//!   `:2811-2812`); `treat_whitespace_as_suffix` is never set from a
//!   file. This runs once per raw-text fragment the special-token split
//!   leaves, so each fragment gets its own prefix.
//! * **The matcher** (`:1025-1043`). Only NORMAL, USER_DEFINED and UNUSED
//!   entries can be matched; CONTROL, UNKNOWN, UNDEFINED and BYTE ones
//!   cannot. The types are the file's own, read before the loader's
//!   by-name adjustments, because `init_tokenizer` (`:2925`) builds this
//!   before they run; one of those adjustments marks a CONTROL entry
//!   whose text contains `unused` as UNUSED, and it comes too late for
//!   the matcher. The unknown-token penalty is the lowest NORMAL score
//!   minus 10, in `f32`.
//! * **Viterbi** (`tokenize`, `:1079-1180`) over the normalized bytes, a
//!   code point at a time: every matcher entry starting there is a
//!   candidate (a USER_DEFINED one scores 0), and the unknown token is
//!   one only when no entry covers exactly that code point. Sums are
//!   `f64`; a challenger must beat the champion strictly. The backtrack
//!   folds a run of unknown ids into one.
//!
//! Two inputs refuse at load: `tokenizer.ggml.normalizer.nfc = true`
//! (frink has no NFC tables, and upstream composes before normalizing,
//! `:1086-1097`), and an unknown-token id that resolves to nothing (the
//! default is 2, `:2365`, overridden by `tokenizer.ggml.unknown_token_id`
//! when that is in range, `:2977-2995`), which upstream would push into
//! the output as `-1`.
//!
//! Not ported: upstream asks whether a matched entry is USER_DEFINED at
//! tokenize time, after its by-name adjustments; frink answers with the
//! file's USER_DEFINED entries plus the ones [`SpecialTokenTable`] makes
//! USER_DEFINED. That differs only for an entry the loader resets from
//! USER_DEFINED to NORMAL by name (Gemma-4's `</s>`), which a Unigram
//! vocabulary does not carry.

use std::collections::{HashMap, HashSet};

use super::special::{
    file_token_types, GGML_TOKEN_TYPE_BYTE, GGML_TOKEN_TYPE_NORMAL, GGML_TOKEN_TYPE_UNUSED,
    GGML_TOKEN_TYPE_USER_DEFINED,
};
use super::ugm_charsmap::Charsmap;
use super::{
    detokenize, metaspace, ScoredVocab, SpecialTokenTable, SpecialTokens, TextOrSpecial,
    TokenizerLoadError,
};

/// `escaped_space`, U+2581 (`llama-vocab.cpp:32`).
const ESCAPED_SPACE: &[u8] = "\u{2581}".as_bytes();

/// `unknown_token_score_penalty` (`:1058`).
const UNKNOWN_TOKEN_SCORE_PENALTY: f32 = 10.0;

/// One matchable entry.
#[derive(Clone, Copy)]
struct Piece {
    id: u32,
    /// The entry's score, or 0 for a USER_DEFINED one (`:1129`).
    score: f64,
}

/// A SentencePiece Unigram tokenizer read from a GGUF file. See the
/// module docs.
pub struct GgufUnigramTokenizer {
    /// The vocabulary and its per-token scores; decode reads it.
    vocab: ScoredVocab,
    /// The matcher: entry bytes to the entry, NORMAL, USER_DEFINED and
    /// UNUSED entries only. A later id replaces an earlier one with the
    /// same text, as `naive_trie::insert` overwrites.
    pieces: HashMap<Vec<u8>, Piece>,
    /// The longest key of `pieces`, in bytes. Testing every length up to
    /// it finds exactly the entries the trie walk finds, in the same
    /// order (shortest first).
    max_piece_len: usize,
    /// Every prefix of every USER_DEFINED entry: the
    /// `user_defined_token_matcher` trie, as a prefix-closed set.
    user_defined_prefixes: HashSet<Vec<u8>>,
    unk_id: u32,
    /// The BYTE entry of each byte, when the vocabulary has all 256: an
    /// unmatched span is then spelled in bytes and not as `unk_id`
    /// (`has_byte_fallback`, `:1360`).
    byte_ids: Option<Box<[u32; 256]>>,
    /// What each BYTE entry spells, however many there are.
    byte_values: HashMap<u32, u8>,
    /// `min_score - unknown_token_score_penalty`, over NORMAL entries.
    unknown_token_score: f32,
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
    charsmap: Option<Charsmap>,
    /// The vocabulary's special entries, carved out of the input before
    /// Viterbi runs on what is left -- see [`SpecialTokenTable`].
    special_tokens: SpecialTokenTable,
    /// What [`Self::render`] does beyond the pieces: see [`detokenize`].
    rendering: detokenize::Rendering,
}

/// `unicode_len_utf8`: a lead byte's sequence length, 1 for a
/// continuation byte (`src/unicode.cpp:17-21`).
fn utf8_len(lead: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[(lead >> 4) as usize]
}

impl GgufUnigramTokenizer {
    pub fn from_gguf(file: &impl frink_gguf::TensorSource) -> Result<Self, TokenizerLoadError> {
        let vocab = ScoredVocab::from_gguf(file)?;
        // Read and ignored, as upstream does for this vocabulary type
        // (`:3957`); a value upstream does not know is still refused.
        metaspace::PrependScheme::from_gguf(file)?;
        if file.metadata_bool("tokenizer.ggml.normalizer.nfc") == Some(true) {
            return Err(TokenizerLoadError::UnigramNfcNormalizer);
        }

        let n = vocab.len();
        let unk_id =
            file.metadata("tokenizer.ggml.unknown_token_id")
                .and_then(|v| v.as_u64())
                .filter(|&id| (id as usize) < n)
                .or(Some(2).filter(|&id| id < n as u64))
                .ok_or(TokenizerLoadError::UnigramNoUnknownToken { vocab: n })? as u32;

        let special_tokens = SpecialTokenTable::from_gguf(file, vocab.tokens());
        let adjusted_user_defined: HashSet<u32> = special_tokens.user_defined_ids().collect();
        let types = file_token_types(file, n);

        let mut min_score = f32::MAX;
        let mut pieces = HashMap::new();
        let mut user_defined_prefixes = HashSet::new();
        let mut byte_values = HashMap::new();
        for (id, text, score) in vocab.entries() {
            let ty = types[id as usize];
            if ty == GGML_TOKEN_TYPE_BYTE {
                let hex = text.get(3..5).and_then(|h| u8::from_str_radix(h, 16).ok());
                byte_values.extend(hex.map(|byte| (id, byte)));
            }
            if ty == GGML_TOKEN_TYPE_NORMAL {
                min_score = min_score.min(score);
            }
            if matches!(
                ty,
                GGML_TOKEN_TYPE_NORMAL | GGML_TOKEN_TYPE_USER_DEFINED | GGML_TOKEN_TYPE_UNUSED
            ) {
                let user_defined =
                    ty == GGML_TOKEN_TYPE_USER_DEFINED || adjusted_user_defined.contains(&id);
                let score = if user_defined { 0.0 } else { score as f64 };
                pieces.insert(text.as_bytes().to_vec(), Piece { id, score });
            }
            if ty == GGML_TOKEN_TYPE_USER_DEFINED {
                let bytes = text.as_bytes();
                for end in 1..=bytes.len() {
                    user_defined_prefixes.insert(bytes[..end].to_vec());
                }
            }
        }
        let mut byte_ids = None;
        if types.iter().filter(|&&t| t == GGML_TOKEN_TYPE_BYTE).count() == 256 {
            let mut ids = Box::new([0u32; 256]);
            for (byte, slot) in ids.iter_mut().enumerate() {
                let name = format!("<0x{byte:02X}>");
                *slot = vocab
                    .entries()
                    .find(|&(_, text, _)| text == name)
                    .map(|(id, ..)| id)
                    .ok_or(TokenizerLoadError::UnigramByteTokenMissing { name })?;
            }
            byte_ids = Some(ids);
        }
        let max_piece_len = pieces.keys().map(Vec::len).max().unwrap_or(0);

        Ok(GgufUnigramTokenizer {
            vocab,
            pieces,
            max_piece_len,
            user_defined_prefixes,
            unk_id,
            byte_ids,
            byte_values,
            unknown_token_score: min_score - UNKNOWN_TOKEN_SCORE_PENALTY,
            add_space_prefix: file
                .metadata_bool("tokenizer.ggml.add_space_prefix")
                .unwrap_or(false),
            remove_extra_whitespaces: file
                .metadata_bool("tokenizer.ggml.remove_extra_whitespaces")
                .unwrap_or(false),
            charsmap: Charsmap::from_gguf(file)?,
            special_tokens,
            // UGM sets neither flag in the loader's chain; the keys
            // still apply (`llama-vocab.cpp:2811-2813`).
            rendering: detokenize::Rendering::from_gguf(file, false, false, false),
        })
    }

    /// See [`crate::GgufTokenizer::control_tokens`].
    pub fn control_tokens(&self) -> super::HiddenTokens {
        self.special_tokens.control_tokens()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Tokenizes `text`: special entries that `specials` lets through
    /// are carved out first, then each raw-text fragment is normalized
    /// and segmented on its own (`llama-vocab.cpp:3952-3966`).
    pub fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<u32> {
        let mut out = Vec::new();
        for seg in self.special_tokens.split(text, specials) {
            match seg {
                TextOrSpecial::Special(id) => out.push(id),
                TextOrSpecial::Text(t) => self.encode_fragment(t, &mut out),
            }
        }
        out
    }

    /// `normalize_prefix` (`:1281-1355`): the normalized bytes for the
    /// start of `input` and how many input bytes they consume. `input`
    /// is a `&str`'s bytes, so the U+FFFD arm for malformed UTF-8 has
    /// nothing to do here.
    fn normalize_prefix<'a>(&'a self, input: &'a [u8]) -> (&'a [u8], usize) {
        // Upstream's `get_longest_prefix` returns how far the walk got,
        // whether or not it ended on a whole entry, and that many input
        // bytes pass through without the charsmap.
        let walked = (1..=input.len())
            .take_while(|&end| self.user_defined_prefixes.contains(&input[..end]))
            .last()
            .unwrap_or(0);
        if walked > 0 {
            return (&input[..walked], walked);
        }
        if let Some(hit) = self.charsmap.as_ref().and_then(|m| m.longest_prefix(input)) {
            return hit;
        }
        let len = utf8_len(input[0]).min(input.len());
        (&input[..len], len)
    }

    /// `normalize` (`:1188-1225`) with `escape_whitespaces` on and
    /// `treat_whitespace_as_suffix` off, as every UGM file has them.
    fn normalize(&self, input: &str) -> Vec<u8> {
        let input = input.as_bytes();
        let mut out = Vec::with_capacity(input.len() * 3);
        let shall_prepend_space = self.add_space_prefix;
        let shall_merge_spaces = self.remove_extra_whitespaces;
        let mut is_space_prepended = false;
        let mut processing_non_ws = false;
        let mut offset = 0;
        while offset < input.len() {
            let (normalized, consumed) = self.normalize_prefix(&input[offset..]);
            for &c in normalized {
                if c != b' ' {
                    if !processing_non_ws {
                        processing_non_ws = true;
                        if (shall_prepend_space && !is_space_prepended) || shall_merge_spaces {
                            out.extend_from_slice(ESCAPED_SPACE);
                            is_space_prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    processing_non_ws = false;
                    if !shall_merge_spaces {
                        out.extend_from_slice(ESCAPED_SPACE);
                    }
                }
            }
            offset += consumed;
        }
        out
    }

    /// `llm_tokenizer_ugm_session::tokenize` (`:1079-1180`).
    fn encode_fragment(&self, text: &str, output: &mut Vec<u32>) {
        let normalized = self.normalize(text);
        let input_len = normalized.len();
        if input_len == 0 {
            return;
        }

        #[derive(Clone, Copy)]
        struct Best {
            token_id: u32,
            input_offset: usize,
            score_sum: f64,
        }
        // `-DBL_MAX`, so any reached position beats an unreached one.
        let mut best = vec![
            Best {
                token_id: self.unk_id,
                input_offset: 0,
                score_sum: f64::MIN,
            };
            input_len + 1
        ];
        best[0].score_sum = 0.0;

        let mut input_offset = 0;
        while input_offset < input_len {
            let n_code_units = utf8_len(normalized[input_offset]).min(input_len - input_offset);
            let current = best[input_offset].score_sum;
            let mut single_codepoint_token_found = false;
            let longest = self.max_piece_len.min(input_len - input_offset);
            for len in 1..=longest {
                let end = input_offset + len;
                let Some(piece) = self.pieces.get(&normalized[input_offset..end]) else {
                    continue;
                };
                if len == n_code_units {
                    single_codepoint_token_found = true;
                }
                let challenger = current + piece.score;
                if challenger > best[end].score_sum {
                    best[end] = Best {
                        token_id: piece.id,
                        input_offset,
                        score_sum: challenger,
                    };
                }
            }
            if !single_codepoint_token_found {
                let challenger = current + self.unknown_token_score as f64;
                let end = input_offset + n_code_units;
                if challenger > best[end].score_sum {
                    best[end] = Best {
                        token_id: self.unk_id,
                        input_offset,
                        score_sum: challenger,
                    };
                }
            }
            input_offset += n_code_units;
        }

        // Backtrack, spelling an unknown span in bytes where the
        // vocabulary can, else folding consecutive unknown ids into one: an
        // entry matched with the unknown token's id folds too, since
        // upstream compares ids.
        let start = output.len();
        let mut is_prev_unknown = false;
        let mut at = input_len;
        loop {
            let b = best[at];
            let is_unknown = b.token_id == self.unk_id;
            if let (true, Some(byte_ids)) = (is_unknown, &self.byte_ids) {
                let span = &normalized[b.input_offset..at];
                output.extend(span.iter().rev().map(|&v| byte_ids[v as usize]));
            } else if !(is_prev_unknown && is_unknown) {
                output.push(b.token_id);
            }
            if b.input_offset == 0 {
                break;
            }
            is_prev_unknown = is_unknown;
            at = b.input_offset;
        }
        output[start..].reverse();
    }

    /// [`Self::decode_bytes`] as text.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Each entry's text with `▁` as a space, a BYTE entry as its byte
    /// (`token_to_byte`), and an UNUSED or UNDEFINED one as nothing
    /// (`SpecialTokenTable::renders_nothing`).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        self.special_tokens.decode_with(ids, |id, out| {
            if let Some(&byte) = self.byte_values.get(&id) {
                out.push(byte);
            } else if let Some(token) = self.vocab.token(id) {
                out.extend_from_slice(token.replace('\u{2581}', " ").as_bytes());
            }
        })
    }

    /// llama.cpp's `llama_detokenize(remove_special = false,
    /// unparse_special = true)`; see [`super::GgufBpeTokenizer::render`].
    pub fn render(&self, ids: &[u32]) -> String {
        self.rendering
            .render_ids(ids, &self.special_tokens, |id| self.decode_bytes(&[id]))
    }

    /// The token whose own text is `text`, by libmtmd's `lookup_token`
    /// ([`super::detokenize::find_piece`]).
    pub fn find_piece(&self, text: &str) -> Option<u32> {
        super::detokenize::find_piece(
            self.vocab_size(),
            &self.special_tokens,
            |id| self.decode_bytes(&[id]),
            text,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::scored_vocab;
    use super::*;

    fn fixture(name: &str) -> GgufUnigramTokenizer {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
        GgufUnigramTokenizer::from_gguf(&file).expect("fixture loads")
    }

    /// `(text, parse_special, ids)` checked against `fixture`.
    fn check(name: &str, cases: &[(&str, bool, &[u32])]) {
        let tok = fixture(name);
        for &(text, parse, want) in cases {
            let mode = if parse {
                SpecialTokens::Parse
            } else {
                SpecialTokens::AsText
            };
            assert_eq!(
                tok.encode(text, mode),
                want,
                "{name}: {text:?} parse={parse}"
            );
        }
    }

    // Every id list below is libllama's at ee467158: `llama_tokenize`
    // with `add_special = false` on a `vocab_only` load of the same
    // fixture, `parse_special` as the middle column says.

    /// A real trained SentencePiece model, 100 entries, every one
    /// NORMAL, no flags: no leading `▁` and no whitespace merging, and
    /// `<s>`, being NORMAL, matched as an entry with specials parsed or
    /// not.
    #[test]
    fn plain_vocab_tokenizes_as_libllama() {
        check(
            "unigram-test-vocab.gguf",
            &[
                ("Hello world", false, &[94, 4, 95, 8, 3, 36, 14, 11]),
                ("the pain", false, &[64, 63, 4, 24, 21]),
                ("  the  pain  ", false, &[3, 19, 3, 24, 21, 3, 3]),
                (
                    "The unigram tokenizer",
                    false,
                    &[98, 63, 4, 35, 17, 61, 23, 31, 53],
                ),
                ("naïve café", false, &[12, 13, 91, 33, 3, 62, 13, 25, 18]),
                ("xyz@#$€", false, &[30, 28, 90, 0]),
                ("ll the", false, &[95, 19]),
                ("a\nb\tc", false, &[13, 0, 15, 0, 62]),
                ("<s>hi</s>", false, &[1, 63, 16, 2]),
                ("", false, &[]),
                ("   ", false, &[3, 3, 3]),
                ("\u{2581}the", false, &[19]),
                (
                    "über, 12345!",
                    false,
                    &[92, 15, 53, 9, 3, 75, 76, 77, 81, 82, 80],
                ),
                ("Hello world", true, &[94, 4, 95, 8, 3, 36, 14, 11]),
                ("<s>hi</s>", true, &[1, 63, 16, 2]),
                ("<unk>", true, &[0]),
            ],
        );
    }

    /// The #747 fixture: `<unk>` UNKNOWN, `<s>` and `</s>` CONTROL,
    /// `▁the` UNDEFINED and `ll` UNUSED. The UNDEFINED and CONTROL
    /// entries cannot be matched, the UNUSED one can, and a run of
    /// unmatched characters folds into one unknown id.
    #[test]
    fn entry_types_filter_the_matcher_as_libllama() {
        check(
            "unigram-unused-test-vocab.gguf",
            &[
                ("Hello world", false, &[94, 4, 95, 8, 3, 36, 14, 11]),
                ("  the  pain  ", false, &[3, 71, 4, 3, 24, 21, 3, 3]),
                ("ll the", false, &[95, 71, 4]),
                ("<s>hi</s>", false, &[0, 5, 0, 63, 16, 0, 5, 0]),
                ("\u{2581}the", false, &[71, 4]),
                ("xyz@#$€", false, &[30, 28, 90, 0]),
                ("Hello world", true, &[94, 4, 95, 8, 3, 36, 14, 11]),
                ("<s>hi</s>", true, &[1, 63, 16, 2]),
                ("<unk>", true, &[0]),
            ],
        );
    }

    /// `unigram-test-vocab` with the 256 BYTE entries: an unmatched
    /// character is spelled in bytes, a run of them is not folded, and the
    /// bytes read back as the text. Ids are libllama's at `447c7e64`.
    /// Sabotage: keep folding to the unknown id.
    #[test]
    fn a_full_byte_set_spells_unmatched_text_as_libllama() {
        let cases: &[(&str, bool, &[u32])] = &[
            ("Hello world", false, &[94, 4, 95, 8, 3, 36, 14, 11]),
            (
                "xyz@#$€",
                false,
                &[30, 28, 90, 164, 135, 136, 326, 230, 272],
            ),
            ("a\nb\tc", false, &[13, 110, 15, 109, 62]),
            (
                "日x€€",
                false,
                &[330, 251, 265, 30, 326, 230, 272, 326, 230, 272],
            ),
        ];
        check("unigram-bytes-test-vocab.gguf", cases);
        let tok = fixture("unigram-bytes-test-vocab.gguf");
        for (text, _, ids) in cases {
            assert_eq!(tok.decode(ids), *text);
        }
        assert_eq!(tok.decode_bytes(&[330]), [0xE6], "one byte of a character");
    }

    /// `unigram-test-vocab` with `add_space_prefix = true`: one `▁`
    /// before the first non-space run of each fragment, spaces kept.
    #[test]
    fn add_space_prefix_tokenizes_as_libllama() {
        check(
            "unigram-prefix-test-vocab.gguf",
            &[
                ("Hello world", false, &[3, 94, 4, 95, 8, 3, 36, 14, 11]),
                (
                    "  Hello   world  ",
                    false,
                    &[3, 3, 3, 94, 4, 95, 8, 3, 3, 3, 36, 14, 11, 3, 3],
                ),
                ("the world", false, &[19, 3, 36, 14, 11]),
                ("<s>hi</s>", false, &[3, 1, 63, 16, 2]),
                ("   ", false, &[3, 3, 3]),
                ("", false, &[]),
                // `</s>` is an end-of-generation text, so CONTROL; the
                // fragment after it gets its own `▁`.
                ("<s>hi</s><unk>", true, &[3, 1, 63, 16, 2, 3, 0]),
            ],
        );
    }

    /// `unigram-flags-test-vocab`: `add_space_prefix` and
    /// `remove_extra_whitespaces` on, a precompiled charsmap (`A`->`a`,
    /// tab->space, `!!`->`!`, `ﬁ`->`fi`, `Q`->` q `), and ten more
    /// entries: `<A>` USER_DEFINED (100), `<unused0>` CONTROL (101,
    /// which the loader later marks UNUSED, too late for the matcher),
    /// `▁world` CONTROL (102), `ld` UNUSED (103), `orl` UNKNOWN (104),
    /// `rld` UNDEFINED (105), `<0x61>` BYTE (106), `Ho` NORMAL at -9
    /// (107, the lowest NORMAL score), and `§` (108, -100) and `@q`
    /// (109, -30) UNUSED.
    #[test]
    fn flags_charsmap_and_types_tokenize_as_libllama() {
        check(
            "unigram-flags-test-vocab.gguf",
            &[
                ("Hello world", false, &[3, 94, 4, 95, 8, 3, 36, 103]),
                ("  Hello   world  ", false, &[3, 94, 4, 95, 8, 3, 36, 103]),
                ("Ho", false, &[3, 107]),
                ("the world", false, &[19, 3, 36, 103]),
                // The user-defined walk passes `<A` through unmapped.
                ("<A>x<A", false, &[100, 3, 30, 0, 93]),
                ("<unused0>", false, &[3, 0, 10, 12, 10, 5, 4, 11, 0]),
                ("A!!!", false, &[58, 80, 80]),
                ("a\tb", false, &[58, 57]),
                ("Q", false, &[3, 89]),
                ("xQy", false, &[3, 30, 3, 89, 3, 28]),
                ("\u{FB01}ne", false, &[54, 41, 4]),
                ("<s>hi</s>", false, &[3, 0, 5, 0, 63, 16, 0, 5, 0]),
                ("orld", false, &[52, 7, 103]),
                ("a\nb", false, &[58, 0, 15]),
                ("", false, &[]),
                ("   ", false, &[]),
                ("<0x61>", false, &[3, 0, 30, 0, 75, 0]),
                ("Hello World", false, &[3, 94, 4, 95, 8, 3, 0, 8, 7, 103]),
                // `§` is matched although the unknown path scores higher:
                // the unknown token is a candidate only where no entry
                // covers the code point.
                ("\u{A7}", false, &[3, 108]),
                ("a\u{A7}b", false, &[58, 108, 15]),
                // `@q` loses to unknown-then-`q`: the penalty is the
                // lowest NORMAL score minus 10, and `@q` (-30) is not
                // NORMAL.
                ("@q", false, &[3, 0, 89]),
                ("x@q", false, &[3, 30, 0, 89]),
                ("<s>hi</s><unk>", true, &[1, 3, 63, 16, 2, 0]),
                ("<A>x<A", true, &[100, 3, 30, 0, 93]),
            ],
        );
    }

    #[test]
    fn an_nfc_normalizer_is_refused_by_name() {
        let file = scored_vocab::MetadataOnlyGguf::new()
            .with_tokens(&["<unk>", "a", "b"])
            .with(
                "tokenizer.ggml.normalizer.nfc",
                frink_gguf::GgufValue::Bool(true),
            );
        assert!(matches!(
            GgufUnigramTokenizer::from_gguf(&file),
            Err(TokenizerLoadError::UnigramNfcNormalizer)
        ));
    }

    /// The default unknown id is 2; a two-entry vocabulary without the
    /// key has none, and upstream would emit `-1` for it.
    #[test]
    fn a_vocabulary_with_no_unknown_id_is_refused() {
        let file = scored_vocab::MetadataOnlyGguf::new().with_tokens(&["a", "b"]);
        assert!(matches!(
            GgufUnigramTokenizer::from_gguf(&file),
            Err(TokenizerLoadError::UnigramNoUnknownToken { vocab: 2 })
        ));
        let file = file.with(
            "tokenizer.ggml.unknown_token_id",
            frink_gguf::GgufValue::U32(0),
        );
        assert!(GgufUnigramTokenizer::from_gguf(&file).is_ok());
    }

    #[test]
    fn a_malformed_charsmap_is_refused_at_load() {
        let file = scored_vocab::MetadataOnlyGguf::new()
            .with_tokens(&["<unk>", "a", "b"])
            .with(
                "tokenizer.ggml.precompiled_charsmap",
                frink_gguf::GgufValue::Array(vec![frink_gguf::GgufValue::U8(1)]),
            );
        assert!(matches!(
            GgufUnigramTokenizer::from_gguf(&file),
            Err(TokenizerLoadError::BadPrecompiledCharsmap { .. })
        ));
    }

    #[test]
    fn decode_maps_the_escaped_space_back() {
        let tok = fixture("unigram-prefix-test-vocab.gguf");
        let ids = tok.encode("hello world", SpecialTokens::AsText);
        assert_eq!(tok.decode(&ids), " hello world");
    }

    /// A hundred tokens and three scores.
    fn short_scores_gguf() -> scored_vocab::MetadataOnlyGguf {
        let tokens: Vec<String> = (0..100).map(|i| format!("\u{2581}piece{i}")).collect();
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        scored_vocab::MetadataOnlyGguf::new()
            .with_tokens(&refs)
            .with_scores(&[-1.0, -2.0, -3.0])
    }

    /// Issue #34, and the reason the two tokenizers now share one
    /// vocabulary type. This file used to LOAD CLEANLY -- accepted by
    /// `/admin/models/load`, listed as the loaded model -- and then
    /// panic with an index-out-of-bounds inside the generation task on
    /// the first prompt whose Viterbi pass matched a piece with id >=
    /// 3, once per request, forever. The SPM twin survived the same
    /// file only because its copy of the lookup happened to be the
    /// guarded spelling.
    ///
    /// Both must now refuse it at load, and refuse it the same way:
    /// one lookup, one check, no room for the two to disagree again.
    #[test]
    fn a_scores_array_too_short_for_the_vocabulary_is_refused_at_load_by_both_tokenizers() {
        let file = short_scores_gguf();
        let unigram = GgufUnigramTokenizer::from_gguf(&file)
            .err()
            .expect("unigram must refuse a vocabulary its scores do not cover");
        assert!(
            matches!(
                unigram,
                TokenizerLoadError::ScoresVocabLengthMismatch {
                    tokens: 100,
                    scores: 3
                }
            ),
            "unigram={unigram:?}"
        );
        let spm = super::super::GgufSpmTokenizer::from_gguf(&file)
            .err()
            .expect("spm must refuse the same file the same way");
        assert!(
            matches!(
                spm,
                TokenizerLoadError::ScoresVocabLengthMismatch {
                    tokens: 100,
                    scores: 3
                }
            ),
            "spm={spm:?}"
        );
    }

    /// The refusal above must be about the DISAGREEMENT, not about
    /// synthetic vocabularies in general: the same 100 pieces with 100
    /// scores load and encode, reaching ids far past the three the
    /// broken file carried.
    #[test]
    fn the_same_vocabulary_with_one_score_per_token_loads_and_encodes() {
        let tokens: Vec<String> = (0..100).map(|i| format!("\u{2581}piece{i}")).collect();
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let scores: Vec<f32> = (0..100).map(|i| -(i as f32)).collect();
        let file = scored_vocab::MetadataOnlyGguf::new()
            .with_tokens(&refs)
            .with_scores(&scores)
            .with(
                "tokenizer.ggml.add_space_prefix",
                frink_gguf::GgufValue::Bool(true),
            );
        let tok = GgufUnigramTokenizer::from_gguf(&file).expect("lengths agree");
        assert_eq!(tok.vocab_size(), 100);
        let ids = tok.encode("piece97", SpecialTokens::AsText);
        assert!(
            ids.contains(&97),
            "the piece with the highest id must be reachable: ids={ids:?}"
        );
    }
}
