//! RWKV's tokenizer (`tokenizer.ggml.model == "rwkv"`), a port of llama.cpp's
//! `llm_tokenizer_rwkv` (`src/llama-vocab.cpp:1692-1802` at `447c7e64`).
//!
//! A token is a run of bytes, not text: the World vocabulary has every single
//! byte and parts of characters. A GGUF holds strings, so each is stored as
//! Python writes the bytes (`\n`, `\xe6`) and read back here. A text is cut
//! from the front, each time at the longest token it goes on with. There are
//! no scores and no merges.
//!
//! Every entry is in the table, as upstream: a control token's spelling in a
//! plain text is that token under either [`SpecialTokens`] setting, and so is
//! a padding entry's. An entry of any type renders as its bytes, the padding
//! ones too, where the other vocabularies leave them out.

use std::collections::HashMap;

use super::special::{SpecialTokenTable, TextOrSpecial};
use super::{SpecialTokens, TokenizerLoadError};

pub struct GgufRwkvTokenizer {
    /// What each id spells.
    pieces: Vec<Vec<u8>>,
    table: ByteTable,
    /// `vocab.token_unk()`: of a byte that starts no token.
    unknown: Option<u32>,
    special_tokens: SpecialTokenTable,
    rendering: super::detokenize::Rendering,
}

/// `naive_trie`: the tokens by their bytes. Node 0 is the root.
#[derive(Default)]
struct ByteTable {
    children: HashMap<(u32, u8), u32>,
    /// The token that ends at each node, the last one of those that spell
    /// the same.
    ends: Vec<Option<u32>>,
}

impl ByteTable {
    fn of(pieces: &[Vec<u8>]) -> Self {
        let mut table = Self {
            children: HashMap::new(),
            ends: vec![None],
        };
        for (id, piece) in pieces.iter().enumerate() {
            let mut node = 0;
            for &byte in piece {
                let next = table.ends.len() as u32;
                node = *table.children.entry((node, byte)).or_insert(next);
                if node == next {
                    table.ends.push(None);
                }
            }
            table.ends[node as usize] = Some(id as u32);
        }
        table
    }

    /// The longest token `text` starts with, and its length; `None` where no
    /// token starts with its first byte.
    fn longest(&self, text: &[u8]) -> Option<(u32, usize)> {
        let (mut node, mut found) = (0, None);
        for (i, &byte) in text.iter().enumerate() {
            match self.children.get(&(node, byte)) {
                Some(&next) => node = next,
                None => break,
            }
            if let Some(id) = self.ends[node as usize] {
                found = Some((id, i + 1));
            }
        }
        found
    }
}

/// `llama_unescape_rwkv_token`: the bytes of an entry's text. A letter it
/// does not know after a backslash is itself, and so a quote and a backslash
/// are. Hex digits are the lower-case ones Python writes; another character
/// gives what the same subtraction gives upstream.
fn unescape(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    while let Some(c) = bytes.next() {
        if c != b'\\' {
            out.push(c);
            continue;
        }
        match bytes.next() {
            Some(b't') => out.push(b'\t'),
            Some(b'n') => out.push(b'\n'),
            Some(b'r') => out.push(b'\r'),
            Some(b'x') => {
                let digit = |c: u8| match c as i8 >= b'a' as i8 {
                    true => c - b'a' + 10,
                    false => c.wrapping_sub(b'0'),
                };
                if let (Some(high), Some(low)) = (bytes.next(), bytes.next()) {
                    out.push((digit(high) << 4).wrapping_add(digit(low)));
                }
            }
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

impl GgufRwkvTokenizer {
    pub fn from_gguf(file: &impl frink_gguf::TensorSource) -> Result<Self, TokenizerLoadError> {
        let Some(tokens) = file.metadata("tokenizer.ggml.tokens") else {
            return Err(TokenizerLoadError::MissingTokens);
        };
        let texts: Option<Vec<String>> = match tokens {
            frink_gguf::GgufValue::Array(items) => {
                items.iter().map(|v| v.as_str().map(String::from)).collect()
            }
            _ => None,
        };
        let texts = texts.ok_or(TokenizerLoadError::TokensNotStringArray)?;
        if texts.is_empty() {
            return Err(TokenizerLoadError::EmptyVocabulary);
        }
        let pieces: Vec<Vec<u8>> = texts.iter().map(|t| unescape(t)).collect();
        let table = ByteTable::of(&pieces);
        let unknown = file
            .metadata_u64("tokenizer.ggml.unknown_token_id")
            .map(|id| id as u32)
            .filter(|&id| (id as usize) < pieces.len());
        for byte in 0..=u8::MAX {
            match table.children.get(&(0, byte)) {
                Some(&node) if table.ends[node as usize].is_none() => {
                    return Err(TokenizerLoadError::RwkvByteOnlyStartsTokens { byte });
                }
                None if unknown.is_none() => {
                    return Err(TokenizerLoadError::RwkvNoUnknownToken { byte });
                }
                _ => {}
            }
        }
        Ok(Self {
            table,
            unknown,
            special_tokens: SpecialTokenTable::from_gguf(file, &texts),
            // The loader sets neither flag for this type
            // (`llama-vocab.cpp:3137-3142`).
            rendering: super::detokenize::Rendering::from_gguf(file, false, false, false),
            pieces,
        })
    }

    /// See [`crate::GgufTokenizer::control_tokens`].
    pub fn control_tokens(&self) -> super::HiddenTokens {
        self.special_tokens.control_tokens()
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<u32> {
        let mut out = Vec::new();
        for run in self.special_tokens.split(text, specials) {
            let mut rest = match run {
                TextOrSpecial::Special(id) => {
                    out.push(id);
                    continue;
                }
                TextOrSpecial::Text(text) => text.as_bytes(),
            };
            while !rest.is_empty() {
                let (id, length) = match (self.table.longest(rest), self.unknown) {
                    (Some(found), _) => found,
                    (None, Some(unknown)) => (unknown, 1),
                    (None, None) => unreachable!("from_gguf found every byte or an unknown token"),
                };
                out.push(id);
                rest = &rest[length..];
            }
        }
        out
    }

    fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// `token_to_piece` (`llama-vocab.cpp:4503-4513`), which looks at no type.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&id| self.piece(id)).copied().collect()
    }

    /// llama.cpp's `llama_detokenize(remove_special = false,
    /// unparse_special = true)`; see [`super::GgufBpeTokenizer::render`].
    pub fn render(&self, ids: &[u32]) -> String {
        self.rendering
            .render(ids.iter().map(|&id| self.piece(id).into()))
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
    use super::*;
    use crate::tokenizer::scored_vocab::MetadataOnlyGguf as MetaOnly;
    use frink_gguf::GgufValue;

    fn load(tokens: &[String], unknown: Option<u32>) -> Result<GgufRwkvTokenizer, String> {
        let texts: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let mut meta = MetaOnly::new().with_tokens(&texts);
        if let Some(id) = unknown {
            meta = meta.with("tokenizer.ggml.unknown_token_id", GgufValue::U32(id));
        }
        GgufRwkvTokenizer::from_gguf(&meta).map_err(|e| e.to_string())
    }

    /// The bytes but those left out, and then `more`.
    fn vocab(without: &[u8], more: &[&str]) -> Vec<String> {
        let bytes = (0..=u8::MAX).filter(|b| !without.contains(b));
        bytes
            .map(|b| format!("\\x{b:02x}"))
            .chain(more.iter().map(|t| t.to_string()))
            .collect()
    }

    /// Python's escapes, and what it writes as it is.
    ///
    /// Sabotage: push the letter for `\r`, or read one hex digit.
    #[test]
    fn an_entry_is_read_back_from_pythons_repr() {
        for (text, bytes) in [
            (r"\t\n\r", &b"\t\n\r"[..]),
            (r"\xe6\x97", b"\xe6\x97"),
            (r"\x00a\xffb", b"\x00a\xffb"),
            (r#"\'""#, b"'\""),
            (r"\\x41", b"\\x41"),
            ("it's", b"it's"),
        ] {
            assert_eq!(unescape(text), bytes, "{text}");
        }
    }

    /// llama.cpp cuts such a text at length 0 and starts it over for ever
    /// (`llama-vocab.cpp:1760-1795`).
    ///
    /// Sabotage: drop the `ends` check in `from_gguf`; the load succeeds.
    #[test]
    fn a_byte_that_starts_a_token_and_is_none_is_refused() {
        let why = load(&vocab(b"q", &["qu"]), Some(0)).err().unwrap();
        assert!(why.contains("0x71") && why.contains("for ever"), "{why}");
        assert!(load(&vocab(b"", &["qu"]), Some(0)).is_ok());
    }

    /// A byte that starts no token is the unknown token, one a byte, and the
    /// text goes on behind it.
    ///
    /// Sabotage: give the unknown token the rest of the text.
    #[test]
    fn a_byte_that_starts_no_token_is_the_unknown_one() {
        let t = load(&vocab(b"q", &["ab"]), Some(7)).unwrap();
        let ids = t.encode("qabqq", SpecialTokens::AsText);
        assert_eq!(ids, [7, 255, 7, 7]);
    }

    /// Without one, upstream answers token -1, which no model takes.
    ///
    /// Sabotage: drop the `unknown.is_none()` arm.
    #[test]
    fn a_byte_that_starts_no_token_needs_an_unknown_one() {
        let why = load(&vocab(b"q", &["ab"]), None).err().unwrap();
        assert!(why.contains("0x71") && why.contains("unknown"), "{why}");
        assert!(load(&vocab(b"", &["ab"]), None).is_ok());
    }
}
