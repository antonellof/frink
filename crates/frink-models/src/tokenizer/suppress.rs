//! `tokenizer.ggml.suppress_tokens`: tokens a checkpoint must never sample.
//!
//! llama.cpp reads the key with the vocabulary (`llama-vocab.cpp:3088`) and
//! `common_sampler_init` bans each of them in the logit-bias sampler, after
//! the user's own biases (`common/sampling.cpp:337`). Its converter writes
//! the key for Gemma 4 Unified (the list in `generation_config.json`),
//! MiniMax-Text-01 and MiniMax-M1 (tokens whose embedding is all zero), and
//! the speech models Qwen3-TTS and Chatterbox (what is not a speech code).

use frink_gguf::{GgufValue, TensorSource};

use super::TokenizerLoadError;
use crate::sampling::logit_bias_arg::BiasEntry;

const KEY: &str = "tokenizer.ggml.suppress_tokens";

/// The bans a checkpoint's header asks for. A type of its own, so a sampler
/// cannot be set up without saying where they came from.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SuppressedTokens(Vec<BiasEntry>);

impl SuppressedTokens {
    /// Upstream's checks: the key is an array of INT32 or the file is
    /// refused, and an id outside the vocabulary is dropped. An empty array
    /// bans nothing whatever type it declares, which the reader does not keep.
    pub fn from_gguf(file: &impl TensorSource) -> Result<Self, TokenizerLoadError> {
        let ids = match file.metadata(KEY) {
            None => return Ok(Self::default()),
            Some(GgufValue::Array(ids)) => ids,
            Some(_) => return Err(TokenizerLoadError::SuppressTokensNotInt32Array),
        };
        let vocab = match file.metadata("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(tokens)) => tokens.len(),
            _ => 0,
        };
        let mut bans = Vec::with_capacity(ids.len());
        for id in ids {
            let GgufValue::I32(token) = *id else {
                return Err(TokenizerLoadError::SuppressTokensNotInt32Array);
            };
            if usize::try_from(token).is_ok_and(|id| id < vocab) {
                bans.push(BiasEntry {
                    token,
                    bias: f32::NEG_INFINITY,
                });
            }
        }
        Ok(Self(bans))
    }

    /// The sampler's bias: the user's entries, then the bans, which nothing
    /// finite lifts.
    pub fn after(&self, mut user: Vec<BiasEntry>) -> Vec<BiasEntry> {
        user.extend_from_slice(&self.0);
        user
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::SamplingParams;
    use crate::test_source::StubSource;

    /// A vocabulary of four tokens.
    fn file(suppress: GgufValue) -> StubSource {
        let tokens = ["a", "b", "c", "d"].map(|t| GgufValue::String(t.to_string()));
        StubSource::default()
            .with_key("tokenizer.ggml.tokens", GgufValue::Array(tokens.into()))
            .with_key(KEY, suppress)
    }

    fn ids(ids: &[i32]) -> GgufValue {
        GgufValue::Array(ids.iter().map(|&id| GgufValue::I32(id)).collect())
    }

    /// Sabotage: drop the vocabulary check; red.
    #[test]
    fn ids_outside_the_vocabulary_are_dropped() {
        let read = |source: &StubSource| SuppressedTokens::from_gguf(source).unwrap().after(vec![]);
        let bans = read(&file(ids(&[3, -1, 4, 0])));
        assert_eq!(bans.iter().map(|b| b.token).collect::<Vec<_>>(), [3, 0]);
        assert!(bans.iter().all(|b| b.bias == f32::NEG_INFINITY));
        assert_eq!(read(&file(ids(&[]))), []);
        assert_eq!(read(&StubSource::default()), []);
    }

    /// Sabotage: take an id of any integer type; red.
    #[test]
    fn a_key_that_is_no_int32_array_refuses_the_file() {
        for value in [
            GgufValue::I32(3),
            GgufValue::Array(vec![GgufValue::U32(3)]),
            GgufValue::Array(vec![GgufValue::String("3".into())]),
        ] {
            let refused = SuppressedTokens::from_gguf(&file(value.clone()));
            assert!(
                matches!(
                    refused,
                    Err(TokenizerLoadError::SuppressTokensNotInt32Array)
                ),
                "{value:?}"
            );
        }
    }

    /// A device that folds the argmax has no vocabulary to ban from.
    #[test]
    fn a_ban_keeps_the_greedy_choice_off_the_device() {
        let params = |source: &StubSource| SamplingParams {
            logit_bias: SuppressedTokens::from_gguf(source).unwrap().after(vec![]),
            ..SamplingParams::default()
        };
        assert!(!params(&file(ids(&[3]))).greedy_equals_raw_argmax());
        assert!(params(&file(ids(&[4]))).greedy_equals_raw_argmax());
    }
}
