//! What a vocabulary puts around a text, and between the query and the
//! document of a rerank pair. The tokenizers encode text only
//! ([`crate::encoder::TextEncoder::wrap_special`]).

use frink_gguf::TensorSource;

use crate::encoder::PairSequence;
use crate::tokenizer::should_add_bos_token;

/// llama.cpp's `tokenizer_model == "bert"` ids, for a file without its own
/// (`llama-vocab.cpp`).
const DEFAULT_CLS_ID: u32 = 101;
const DEFAULT_SEP_ID: u32 = 102;

/// The pre-tokenizers of `llama-vocab.cpp:2879-2885`, whose pairs have a
/// separator unless the file says no.
const ADD_SEP_PRE: [&str; 3] = ["jina-v1-en", "jina-v2-code", "roberta-bpe"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextSpecials {
    /// `[CLS] text [SEP]`, whatever the flags say
    /// (`llama-vocab.cpp`, `case LLAMA_VOCAB_TYPE_WPM`). The ids are
    /// `tokenizer.ggml.bos_token_id` and `seperator_token_id` (the key's
    /// own spelling).
    WordPiece { cls: u32, sep: u32 },
    /// Each token when the file's flag for it is on, in every other
    /// vocabulary. The separator is only for a pair.
    Flagged {
        bos: Option<u32>,
        eos: Option<u32>,
        sep: Option<u32>,
    },
}

impl TextSpecials {
    pub(crate) fn from_gguf(file: &impl TensorSource) -> Self {
        let id = |name: &str| {
            file.metadata_u64(&format!("tokenizer.ggml.{name}_token_id"))
                .map(|v| v as u32)
        };
        let (bos, sep) = (id("bos"), id("seperator"));
        let model = file.metadata_str("tokenizer.ggml.model").unwrap_or("bert");
        if model == "bert" {
            return Self::WordPiece {
                cls: bos.unwrap_or(DEFAULT_CLS_ID),
                sep: sep.unwrap_or(DEFAULT_SEP_ID),
            };
        }
        let pre = file.metadata_str("tokenizer.ggml.pre").unwrap_or_default();
        let flag = |name: &str, default: bool| {
            file.metadata_bool(&format!("tokenizer.ggml.add_{name}_token"))
                .unwrap_or(default)
        };
        // Unigram ends a text with its EOS unless told not to
        // (`llama-vocab.cpp:3138-3142`).
        let unigram = model == "t5";
        Self::Flagged {
            bos: bos.filter(|_| should_add_bos_token(file)),
            // The server's pair ends in SEP where a file has no EOS.
            eos: id("eos").or(sep).filter(|_| flag("eos", unigram)),
            sep: sep.filter(|_| flag("sep", ADD_SEP_PRE.contains(&pre))),
        }
    }

    /// [`Self::text`] of the vocabulary in `file`, for the prompt an
    /// encoder-decoder or a masked-diffusion model reads.
    pub fn encoder_prompt(file: &impl TensorSource, pieces: &[usize]) -> Vec<usize> {
        let pieces: Vec<u32> = pieces.iter().map(|&t| t as u32).collect();
        let ids = Self::from_gguf(file).text(&pieces);
        ids.into_iter().map(|t| t as usize).collect()
    }

    pub(crate) fn text(&self, pieces: &[u32]) -> Vec<u32> {
        let (before, after) = match *self {
            Self::WordPiece { cls, sep } => (Some(cls), Some(sep)),
            Self::Flagged { bos, eos, .. } => (bos, eos),
        };
        let text = pieces.iter().copied();
        before.into_iter().chain(text).chain(after).collect()
    }

    /// A cross-encoder's input.
    ///
    /// WordPiece: `[CLS] a [SEP] b [SEP]` with segments `0…0 1…1`, which is
    /// what HuggingFace's `tokenizer(query, document)` builds and what the
    /// checkpoints were trained on. The boundary is defined once, here, and
    /// both vectors are cut on it: the first `[SEP]` closes segment 0.
    ///
    /// Any other vocabulary: `format_prompt_rerank`
    /// (`tools/server/server-common.cpp:2371-2395`), `bos a eos sep b eos`,
    /// each when its flag is on, all of segment 0. `None` when the file
    /// puts nothing between the two: the model would read them as one text.
    pub(crate) fn pair(&self, a: &[u32], b: &[u32]) -> Option<PairSequence> {
        match *self {
            Self::WordPiece { cls, sep } => {
                let mut tokens = vec![cls];
                tokens.extend_from_slice(a);
                tokens.push(sep);
                let mut segments = vec![0; tokens.len()];
                tokens.extend_from_slice(b);
                tokens.push(sep);
                segments.resize(tokens.len(), 1);
                Some(PairSequence { tokens, segments })
            }
            Self::Flagged { bos, eos, sep } => {
                eos.or(sep)?;
                let mut tokens: Vec<u32> = bos.into_iter().collect();
                tokens.extend_from_slice(a);
                tokens.extend(eos.into_iter().chain(sep));
                tokens.extend_from_slice(b);
                tokens.extend(eos);
                let segments = vec![0; tokens.len()];
                Some(PairSequence { tokens, segments })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flagged_pair_is_llama_servers() {
        let all = TextSpecials::Flagged {
            bos: Some(1),
            eos: Some(2),
            sep: Some(3),
        };
        assert_eq!(all.text(&[7, 8]), [1, 7, 8, 2]);
        let pair = all.pair(&[7, 8], &[9]).unwrap();
        assert_eq!(pair.tokens, [1, 7, 8, 2, 3, 9, 2]);
        assert_eq!(pair.segments, [0; 7]);
        let bare = TextSpecials::Flagged {
            bos: Some(1),
            eos: None,
            sep: None,
        };
        assert_eq!(bare.text(&[7]), [1, 7]);
        assert_eq!(bare.pair(&[7], &[9]), None);
    }

    /// The flags' defaults: a separator for the RoBERTa pre-tokenizers, an
    /// EOS for Unigram, and the server's SEP where there is no EOS.
    #[test]
    fn a_file_without_flags_has_llama_cpps() {
        use crate::test_source::StubSource;
        use frink_gguf::GgufValue;
        let file = |model: &str, pre: &str, ids: &[(&str, u32)]| {
            let key = |k: &str| format!("tokenizer.ggml.{k}");
            let text = |s: &str| GgufValue::String(s.into());
            let mut f = StubSource::default()
                .with_key(&key("model"), text(model))
                .with_key(&key("pre"), text(pre));
            for (name, id) in ids {
                f = f.with_key(&key(&format!("{name}_token_id")), GgufValue::U32(*id));
            }
            match TextSpecials::from_gguf(&f) {
                TextSpecials::Flagged { eos, sep, .. } => (eos, sep),
                other => panic!("{other:?}"),
            }
        };
        let ids = [("eos", 2), ("seperator", 3)];
        assert_eq!(file("gpt2", "roberta-bpe", &ids), (None, Some(3)));
        assert_eq!(file("gpt2", "modern-bert", &ids), (None, None));
        assert_eq!(file("t5", "default", &ids), (Some(2), None));
        assert_eq!(file("t5", "default", &ids[1..]), (Some(3), None));
    }
}
