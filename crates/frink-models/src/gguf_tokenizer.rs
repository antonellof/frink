//! The tokenizer a GGUF names, whichever kind it is: one type for the
//! CLI, the server and the library.

use frink_gguf::TensorSource;

use crate::dry::DryVocab;
use crate::tokenizer::{
    ByteTokenizer, GgufBpeTokenizer, GgufPlamo2Tokenizer, GgufRwkvTokenizer, GgufSpmTokenizer,
    GgufUnigramTokenizer, HiddenTokens, SpecialTokens,
};
use crate::TextTokenizer;

/// Whichever real tokenizer a loaded GGUF file's own metadata named, or
/// the byte-level fallback when no real vocabulary is available.
pub enum GgufTokenizer {
    // The large ones are boxed: every value, `Byte` too, is as large as
    // the largest variant.
    Bpe(Box<GgufBpeTokenizer>),
    Spm(GgufSpmTokenizer),
    Unigram(Box<GgufUnigramTokenizer>),
    Plamo2(Box<GgufPlamo2Tokenizer>),
    Rwkv(Box<GgufRwkvTokenizer>),
    Byte,
}

impl GgufTokenizer {
    /// The tokenizer the file's `tokenizer.ggml.model` names, or a
    /// refusal. A vocabulary read as another one gives fluent text that is
    /// wrong, so nothing falls back.
    pub fn from_gguf(file: &impl TensorSource) -> anyhow::Result<Self> {
        Ok(match file.metadata_str("tokenizer.ggml.model") {
            Some("gpt2" | "gemma4") => {
                GgufTokenizer::Bpe(Box::new(GgufBpeTokenizer::from_gguf(file)?))
            }
            Some("llama") => GgufTokenizer::Spm(GgufSpmTokenizer::from_gguf(file)?),
            // SentencePiece Unigram, as llama.cpp's vocabulary loader
            // reads the tag.
            Some("t5") => GgufTokenizer::Unigram(Box::new(GgufUnigramTokenizer::from_gguf(file)?)),
            Some("plamo2") => {
                GgufTokenizer::Plamo2(Box::new(GgufPlamo2Tokenizer::from_gguf(file)?))
            }
            Some("rwkv") => GgufTokenizer::Rwkv(Box::new(GgufRwkvTokenizer::from_gguf(file)?)),
            // Frink has WordPiece; what is missing is anything to generate.
            Some("bert") => anyhow::bail!(
                "this checkpoint's tokenizer is `bert` (WordPiece), which means it is a \
                 BERT-family ENCODER: it has no output head and cannot generate text. Frink can \
                 embed with it: start frink-server with FRINK_EMBEDDING_MODEL_PATH pointing at \
                 this file and POST /v1/embeddings."
            ),
            Some(known @ "none") => anyhow::bail!(
                "this checkpoint's tokenizer is `{known}`, which frink cannot read yet. \
                 Supported: `llama` (SentencePiece), `gpt2` and `gemma4` (BPE), `t5` (Unigram), \
                 `plamo2`, `rwkv`."
            ),
            other => anyhow::bail!(
                "this checkpoint declares tokenizer.ggml.model = {other:?}, which frink does \
                 not recognise. Supported: `llama`, `gpt2`, `gemma4`, `t5`, `plamo2`, `rwkv`. Serving it \
                 would mean feeding the model ids from a vocabulary it was not trained on, which \
                 produces fluent text that is wrong rather than an error."
            ),
        })
    }

    /// `specials` is llama.cpp's `parse_special`. Every route picks the
    /// setting its llama.cpp counterpart uses; see the callers of
    /// `Model::encode`.
    pub fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<usize> {
        match self {
            GgufTokenizer::Bpe(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            GgufTokenizer::Spm(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            GgufTokenizer::Unigram(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            GgufTokenizer::Plamo2(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            GgufTokenizer::Rwkv(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
            // A byte vocabulary has no special entries, so the setting
            // has nothing to select.
            GgufTokenizer::Byte => ByteTokenizer::encode(text)
                .into_iter()
                .map(|id| id as usize)
                .collect(),
        }
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let ids32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        match self {
            GgufTokenizer::Bpe(t) => t.decode(&ids32),
            GgufTokenizer::Spm(t) => t.decode(&ids32),
            GgufTokenizer::Unigram(t) => t.decode(&ids32),
            GgufTokenizer::Plamo2(t) => t.decode(&ids32),
            GgufTokenizer::Rwkv(t) => t.decode(&ids32),
            GgufTokenizer::Byte => ByteTokenizer::decode(&ids32),
        }
    }

    /// libmtmd's `lookup_token`: the token whose own text is `text`. A
    /// byte vocabulary has none of a projector's markers.
    pub fn find_piece(&self, text: &str) -> Option<usize> {
        match self {
            GgufTokenizer::Bpe(t) => t.find_piece(text),
            GgufTokenizer::Spm(t) => t.find_piece(text),
            GgufTokenizer::Unigram(t) => t.find_piece(text),
            GgufTokenizer::Plamo2(t) => t.find_piece(text),
            GgufTokenizer::Rwkv(t) => t.find_piece(text),
            GgufTokenizer::Byte => None,
        }
        .map(|id| id as usize)
    }

    /// The text `ids` spell with every special token written out, as
    /// llama.cpp's `common_detokenize(ctx, tokens, true)` gives it: what
    /// llama-server echoes as `/completion`'s `prompt`. Unlike
    /// [`Self::decode`] it follows upstream's leading-space and
    /// `clean_spaces` rules (`crate::tokenizer`'s `detokenize`).
    pub fn render(&self, ids: &[usize]) -> String {
        let ids32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        match self {
            GgufTokenizer::Bpe(t) => t.render(&ids32),
            GgufTokenizer::Spm(t) => t.render(&ids32),
            GgufTokenizer::Unigram(t) => t.render(&ids32),
            GgufTokenizer::Plamo2(t) => t.render(&ids32),
            GgufTokenizer::Rwkv(t) => t.render(&ids32),
            // No llama.cpp counterpart, and no special entries.
            GgufTokenizer::Byte => ByteTokenizer::decode(&ids32),
        }
    }

    /// The raw bytes, before any UTF-8 decision is made about them.
    /// See `crate::utf8_stream` for why a per-token caller needs them.
    pub fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        let ids32: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        match self {
            GgufTokenizer::Bpe(t) => t.decode_bytes(&ids32),
            GgufTokenizer::Spm(t) => t.decode_bytes(&ids32),
            GgufTokenizer::Unigram(t) => t.decode_bytes(&ids32),
            GgufTokenizer::Plamo2(t) => t.decode_bytes(&ids32),
            GgufTokenizer::Rwkv(t) => t.decode_bytes(&ids32),
            GgufTokenizer::Byte => crate::tokenizer::ByteTokenizer::decode_bytes(&ids32),
        }
    }

    /// The tokens llama.cpp writes only under `--special`.
    pub fn control_tokens(&self) -> HiddenTokens {
        match self {
            GgufTokenizer::Bpe(t) => t.control_tokens(),
            GgufTokenizer::Spm(t) => t.control_tokens(),
            GgufTokenizer::Unigram(t) => t.control_tokens(),
            GgufTokenizer::Plamo2(t) => t.control_tokens(),
            GgufTokenizer::Rwkv(t) => t.control_tokens(),
            GgufTokenizer::Byte => HiddenTokens::default(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            GgufTokenizer::Bpe(t) => t.vocab_size(),
            GgufTokenizer::Spm(t) => t.vocab_size(),
            GgufTokenizer::Unigram(t) => t.vocab_size(),
            GgufTokenizer::Plamo2(t) => t.vocab_size(),
            GgufTokenizer::Rwkv(t) => t.vocab_size(),
            GgufTokenizer::Byte => 256,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            GgufTokenizer::Bpe(_) => "gguf-bpe",
            GgufTokenizer::Spm(_) => "gguf-spm",
            GgufTokenizer::Unigram(_) => "gguf-unigram",
            GgufTokenizer::Plamo2(_) => "gguf-plamo2",
            GgufTokenizer::Rwkv(_) => "gguf-rwkv",
            GgufTokenizer::Byte => "byte (no real vocabulary loaded)",
        }
    }
}

impl TextTokenizer for GgufTokenizer {
    fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<usize> {
        GgufTokenizer::encode(self, text, specials)
    }

    fn decode(&self, ids: &[usize]) -> String {
        GgufTokenizer::decode(self, ids)
    }

    fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        GgufTokenizer::decode_bytes(self, ids)
    }
}

/// What the DRY sampler needs to tokenise its sequence breakers.
impl DryVocab for GgufTokenizer {
    fn n_tokens(&self) -> usize {
        self.vocab_size()
    }

    fn detokenize(&self, token: usize) -> String {
        self.decode(&[token])
    }

    fn tokenize(&self, text: &str) -> Vec<usize> {
        self.encode(text, SpecialTokens::AsText)
    }
}
