//! `TextModel._set_vocab_sentencepiece`: a checkpoint with a
//! `tokenizer.model` becomes a `llama` (SentencePiece) vocabulary with
//! scores. Both `LlamaModel.set_vocab` and `Qwen2Model.set_vocab` try
//! it before anything else.
//!
//! `_create_vocab_sentencepiece`, statement for statement: every id
//! below the vocabulary size starts as `[PAD{id}]` with score -10000
//! and type UNUSED; the model's pieces fill their ids; then
//! `added_tokens.json` and `tokenizer_config.json`'s
//! `added_tokens_decoder` overwrite theirs with score -1000. An id at or
//! past the vocabulary size is skipped, as the converter skips it with a
//! warning. What follows is gguf-py's `SpecialVocab` without merges,
//! with ids at or past the vocabulary size skipped (`n_vocab`).

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Map, Value};

use super::config::{kind, Config};
use super::sentencepiece::{self, Kind, FILE};
use super::vocab::{invalid, looks_special, TOKENIZER_CONFIG};
use super::{read_json, special, HfError};
use crate::GgufValue;

/// `SentencePieceTokenTypes`.
const NORMAL: i32 = 1;
const UNKNOWN: i32 = 2;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;
const BYTE: i32 = 6;

const ADDED_TOKENS: &str = "added_tokens.json";

pub(super) struct SpmVocab {
    pub(super) tokens: Vec<String>,
    pub(super) scores: Vec<f32>,
    pub(super) types: Vec<i32>,
}

pub(super) fn write(
    dir: &Path,
    config: &Config,
    vocab_rows: u64,
    tok: Option<&Map<String, Value>>,
    tc: Option<Map<String, Value>>,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let v = create(dir, config, vocab_rows, tc.as_ref())?;
    let n = v.tokens.len() as u64;
    meta.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("llama".into()),
    );
    meta.insert(
        "tokenizer.ggml.pre".into(),
        GgufValue::String("default".into()),
    );
    meta.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(v.tokens.into_iter().map(GgufValue::String).collect()),
    );
    meta.insert(
        "tokenizer.ggml.scores".into(),
        GgufValue::Array(v.scores.into_iter().map(GgufValue::F32).collect()),
    );
    meta.insert(
        "tokenizer.ggml.token_type".into(),
        GgufValue::Array(v.types.into_iter().map(GgufValue::I32).collect()),
    );
    special::write(dir, tok, tc, config, Some(n), meta)
}

/// `_create_vocab_sentencepiece`.
pub(super) fn create(
    dir: &Path,
    config: &Config,
    vocab_rows: u64,
    tc: Option<&Map<String, Value>>,
) -> Result<SpmVocab, HfError> {
    let path = dir.join(FILE);
    let bytes = std::fs::read(&path).map_err(|source| HfError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let pieces = sentencepiece::parse(&bytes)?;

    // `find_hparam(["vocab_size_per_layer_input", "vocab_size"]) or
    // tokenizer.vocab_size()`. The first is Gemma 3n's and has no
    // business on a row this reader converts.
    if config.get("vocab_size_per_layer_input").is_some() {
        return Err(HfError::Unsupported(
            "config.json has vocab_size_per_layer_input, which the converter takes as the \
             SentencePiece vocabulary size; not read"
                .into(),
        ));
    }
    let vocab_size = match config.get("vocab_size") {
        None | Some(Value::Null) => pieces.len() as u64,
        Some(v) => match v.as_u64() {
            Some(0) => pieces.len() as u64,
            Some(n) => n,
            None => {
                return Err(invalid(
                    "config.json",
                    "vocab_size",
                    &v.to_string(),
                    "a count is a non-negative integer",
                ))
            }
        },
    };
    // llama.cpp requires the token embedding to have this many rows, and
    // the rows are bounded by the bytes of the file holding them: the
    // check that keeps a hostile size from sizing the lists below.
    if vocab_size != vocab_rows {
        return Err(invalid(
            "config.json",
            "vocab_size",
            &vocab_size.to_string(),
            "llama.cpp requires the vocabulary size (config.json's vocab_size, else the \
             SentencePiece piece count) to equal the token embedding's row count, and it does not",
        ));
    }
    let n = usize::try_from(vocab_size).map_err(|_| {
        invalid(
            "config.json",
            "vocab_size",
            &vocab_size.to_string(),
            "too large",
        )
    })?;

    let mut tokens: Vec<String> = (0..n).map(|i| format!("[PAD{i}]")).collect();
    let mut scores = vec![-10000.0f32; n];
    let mut types = vec![UNUSED; n];

    // Pieces past the vocabulary size are dropped (the converter warns
    // and stops).
    for (i, p) in pieces.into_iter().take(n).enumerate() {
        types[i] = match p.kind {
            Kind::Unknown => UNKNOWN,
            Kind::Control => CONTROL,
            Kind::Unused => UNUSED,
            Kind::Byte => BYTE,
            // A user-defined piece is not asked about, so it stays NORMAL.
            Kind::Normal | Kind::UserDefined => NORMAL,
        };
        tokens[i] = p.piece;
        scores[i] = p.score;
    }

    if let Some(added) = read_json(dir, ADDED_TOKENS)? {
        let Value::Object(added) = added else {
            return Err(invalid(
                ADDED_TOKENS,
                "<root>",
                kind(&added),
                "it is a JSON object",
            ));
        };
        for (content, id) in &added {
            let Some(i) = id_in(ADDED_TOKENS, content, id.as_u64(), id, n)? else {
                continue;
            };
            tokens[i] = content.clone();
            scores[i] = -1000.0;
            types[i] = USER_DEFINED;
        }
    }

    match tc.and_then(|tc| tc.get("added_tokens_decoder")) {
        None => {}
        Some(Value::Object(decoder)) => {
            for (key, data) in decoder {
                let id = key
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                    .then(|| key.parse::<u64>().ok())
                    .flatten();
                // The content is read before the range check, as there.
                let content = match data.get("content") {
                    Some(Value::String(s)) => s.as_str(),
                    _ => {
                        return Err(invalid(
                            TOKENIZER_CONFIG,
                            &format!("added_tokens_decoder.{key}"),
                            &data.to_string(),
                            "each entry needs a string 'content'",
                        ))
                    }
                };
                let Some(i) = id_in(
                    TOKENIZER_CONFIG,
                    "added_tokens_decoder",
                    id,
                    &Value::String(key.clone()),
                    n,
                )?
                else {
                    continue;
                };
                if special::truthy(data.get("special")) || looks_special(content) {
                    tokens[i] = content.to_string();
                    types[i] = CONTROL;
                } else {
                    // Pre-normalise user-defined spaces.
                    tokens[i] = content.replace('\u{2581}', " ");
                    types[i] = USER_DEFINED;
                }
                scores[i] = -1000.0;
            }
        }
        Some(other) => {
            return Err(invalid(
                TOKENIZER_CONFIG,
                "added_tokens_decoder",
                kind(other),
                "it is a JSON object",
            ))
        }
    }
    Ok(SpmVocab {
        tokens,
        scores,
        types,
    })
}

/// An added token's id as an index, `None` when the converter skips it
/// (at or past the vocabulary size). A negative or non-integer id is
/// refused: Python would index the list from its end, or fail.
fn id_in(
    file: &'static str,
    key: &str,
    id: Option<u64>,
    raw: &Value,
    n: usize,
) -> Result<Option<usize>, HfError> {
    let id = id.ok_or_else(|| {
        invalid(
            file,
            key,
            &raw.to_string(),
            "a token id is a non-negative integer",
        )
    })?;
    Ok(usize::try_from(id).ok().filter(|&i| i < n))
}
