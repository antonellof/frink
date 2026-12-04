//! `tokenizer.json` and `tokenizer_config.json` as the `tokenizer.*`
//! keys the converter writes: `TextModel.get_vocab_base` and
//! `_set_vocab_gpt2` for the vocabulary and merges, gguf-py's
//! `SpecialVocab` (`super::special`) for the special-token ids,
//! add-token flags, normalizer flags and chat template, and the few
//! keys `LlamaModel.set_vocab` adds around them.
//!
//! The converter names the pre-tokenizer (`tokenizer.ggml.pre`) by
//! hashing what the Hugging Face tokenizer does to a probe string. That
//! needs the tokenizer itself, so this reader names it from the
//! `tokenizer.json` that defines it instead: the pre-tokenizer, the
//! normalizer and the BPE model options together are what the hash
//! measures. Only the configurations in [`PRE_TOKENIZERS`] are named;
//! anything else is refused, as the converter refuses a hash it does
//! not know.

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Map, Value};

use super::arch::Class;
use super::config::{kind, Config};
use super::{read_json, sentencepiece, special, vocab_spm, HfError};
use crate::GgufValue;

pub(super) const TOKENIZER: &str = "tokenizer.json";
pub(super) const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
const TEKKEN: &str = "tekken.json";

/// gguf-py `TokenType`.
const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// A `tokenizer.json` pre-tokenizer this reader can name: the `Split`
/// regex (verbatim, as Hugging Face spells it), the BPE model's
/// `ignore_merges`, and the `tokenizer.ggml.pre` the converter's hash
/// table assigns to the tokenizers that use them. Every name the
/// converter can assign to one such pair selects the same llama.cpp
/// pre-tokenizer arm with the same `ignore_merges`, so naming the arm by
/// its canonical name is the same tokenization. (The names in one arm
/// may still differ in their `clean_spaces` and `add_bos` defaults,
/// which the `tokenizer.ggml.clean_spaces` and `add_bos_token` keys
/// override whenever `SpecialVocab` writes them.)
const PRE_TOKENIZERS: &[(&str, bool, &str)] = &[
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        false,
        "qwen2",
    ),
    // Llama 3: llama.cpp's `LLAMA_VOCAB_PRE_TYPE_LLAMA3` arm
    // (`llama-bpe`, `llama3`, `falcon3`, ...), which sets
    // `ignore_merges`. The same regex without it is `smaug-bpe` or
    // `dbrx`, another arm, and is refused.
    (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        true,
        "llama-bpe",
    ),
];

pub(crate) fn write(
    dir: &Path,
    class: Class,
    config: &Config,
    vocab_rows: u64,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let tc = read_object(dir, TOKENIZER_CONFIG)?;
    if let Some(class) = tc
        .as_ref()
        .and_then(|m| m.get("tokenizer_class"))
        .and_then(Value::as_str)
    {
        if class == "HybridDNATokenizer" {
            return Err(HfError::Unsupported(
                "tokenizer_class HybridDNATokenizer adds DNA k-mers the converter builds \
                 with remote code; not read"
                    .into(),
            ));
        }
    }
    // `LlamaModel.set_vocab` takes a Tekken tokenizer before trying
    // SentencePiece.
    if class == Class::Llama && dir.join(TEKKEN).is_file() && !dir.join(TOKENIZER).is_file() {
        return Err(HfError::Unsupported(format!(
            "{TEKKEN} with no {TOKENIZER} makes the converter build a Mistral Tekken \
             vocabulary (_set_vocab_mistral), which this reader does not write"
        )));
    }
    let config_vocab = config.get("vocab_size").and_then(Value::as_u64);
    if class == Class::Llama && config_vocab == Some(32016) {
        return Err(HfError::Unsupported(
            "vocab_size 32016 makes the converter add CodeLlama fill-in-the-middle token \
             ids, which this reader does not write"
                .into(),
        ));
    }
    // `LlamaModel.set_vocab` writes `add_prefix_space` before the
    // vocabulary.
    if class == Class::Llama {
        match tc.as_ref().and_then(|m| m.get("add_prefix_space")) {
            None | Some(Value::Null) => {}
            Some(Value::Bool(b)) => {
                meta.insert(
                    "tokenizer.ggml.add_space_prefix".into(),
                    GgufValue::Bool(*b),
                );
            }
            Some(other) => {
                return Err(invalid(
                    TOKENIZER_CONFIG,
                    "add_prefix_space",
                    &other.to_string(),
                    "the converter writes it as a bool",
                ))
            }
        }
    }

    // `Qwen2Model.set_vocab` and `LlamaModel.set_vocab` try
    // SentencePiece first and only fall back to `tokenizer.json` when
    // there is no `tokenizer.model`.
    if dir.join(sentencepiece::FILE).is_file() {
        let tok = read_object(dir, TOKENIZER)?;
        vocab_spm::write(dir, config, vocab_rows, tok.as_ref(), tc, meta)?;
        granite_small(class, config_vocab, meta);
        return Ok(());
    }
    let Some(tok) = read_object(dir, TOKENIZER)? else {
        return Err(HfError::Unsupported(format!(
            "{} has neither {} nor {TOKENIZER}",
            dir.display(),
            sentencepiece::FILE
        )));
    };
    let model = obj(&tok, TOKENIZER, "model")?;
    if class == Class::Llama
        && model.get("type").and_then(Value::as_str) == Some("BPE")
        && model.get("byte_fallback").and_then(Value::as_bool) == Some(true)
    {
        // `LlamaModel.set_vocab` then tries `LlamaHfVocab`, which
        // builds a SentencePiece-style vocabulary from it through
        // `transformers.AutoTokenizer`: its base size, added tokens and
        // special ids are whatever the installed `transformers` answers,
        // which the pin does not fix.
        return Err(HfError::Unsupported(format!(
            "{TOKENIZER} is a byte-fallback BPE with no {}, which the converter reads \
             through transformers' AutoTokenizer (LlamaHfVocab, tokenizer.ggml.model \
             'llama'), whose answers the pin does not fix; not read",
            sentencepiece::FILE
        )));
    }
    let pre = name_pre_tokenizer(&tok, model)?;
    // The vocabulary size. The converter takes config.json's
    // `vocab_size`; llama.cpp then requires the token embedding to have
    // that many rows. The embedding's rows are bounded by the bytes of
    // the file holding it, so requiring the two to agree BEFORE sizing
    // anything is what keeps a hostile `vocab_size` from sizing an
    // allocation.
    let vocab_size = match config.get("vocab_size") {
        Some(v) => v.as_u64().ok_or_else(|| {
            invalid(
                "config.json",
                "vocab_size",
                &v.to_string(),
                "a count is a non-negative integer",
            )
        })?,
        None => vocab_rows,
    };
    if vocab_size != vocab_rows {
        return Err(invalid(
            "config.json",
            "vocab_size",
            &vocab_size.to_string(),
            "llama.cpp requires it to equal the token embedding's row count, and it does not",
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

    let (tokens, types) = vocab_base(&tok, model, n)?;
    let merges = merges(model)?;

    meta.insert(
        "tokenizer.ggml.model".into(),
        GgufValue::String("gpt2".into()),
    );
    meta.insert("tokenizer.ggml.pre".into(), GgufValue::String(pre.into()));
    meta.insert(
        "tokenizer.ggml.tokens".into(),
        GgufValue::Array(tokens.into_iter().map(GgufValue::String).collect()),
    );
    meta.insert(
        "tokenizer.ggml.token_type".into(),
        GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
    );
    meta.insert(
        "tokenizer.ggml.merges".into(),
        GgufValue::Array(merges.into_iter().map(GgufValue::String).collect()),
    );
    special::write(dir, Some(&tok), tc, config, None, meta)?;
    granite_small(class, config_vocab, meta);
    Ok(())
}

/// `LlamaModel.set_vocab`, after `SpecialVocab`: "granite small models"
/// (any vocabulary of 49152) never add BOS.
fn granite_small(class: Class, config_vocab: Option<u64>, meta: &mut HashMap<String, GgufValue>) {
    if class == Class::Llama && config_vocab == Some(49152) {
        meta.insert(
            "tokenizer.ggml.add_bos_token".into(),
            GgufValue::Bool(false),
        );
    }
}

/// `dir/name` as a JSON object, or `None` when the file does not exist.
fn read_object(dir: &Path, name: &'static str) -> Result<Option<Map<String, Value>>, HfError> {
    match read_json(dir, name)? {
        None => Ok(None),
        Some(Value::Object(m)) => Ok(Some(m)),
        Some(other) => Err(invalid(name, "<root>", kind(&other), "it is a JSON object")),
    }
}

pub(super) fn invalid(file: &'static str, key: &str, value: &str, why: &'static str) -> HfError {
    HfError::Invalid {
        file,
        key: key.into(),
        value: value.into(),
        why,
    }
}

fn obj<'a>(
    m: &'a Map<String, Value>,
    file: &'static str,
    key: &str,
) -> Result<&'a Map<String, Value>, HfError> {
    match m.get(key) {
        Some(Value::Object(o)) => Ok(o),
        Some(other) => Err(invalid(file, key, kind(other), "expected a JSON object")),
        None => Err(HfError::Missing {
            file,
            key: key.into(),
            why: "a tokenizer is defined by it",
        }),
    }
}

/// `tokenizer.ggml.pre`, or a refusal naming what was not recognised.
fn name_pre_tokenizer(
    tok: &Map<String, Value>,
    model: &Map<String, Value>,
) -> Result<&'static str, HfError> {
    let unsupported = |what: String| {
        HfError::Unsupported(format!(
            "{TOKENIZER}: {what}; the converter names a pre-tokenizer by hashing the \
             tokenizer's output, and this reader recognises only the configurations it has \
             been checked against"
        ))
    };
    let is_false =
        |v: Option<&Value>| matches!(v, None | Some(Value::Null) | Some(Value::Bool(false)));
    let is_empty = |v: Option<&Value>| {
        matches!(v, None | Some(Value::Null)) || v.and_then(Value::as_str) == Some("")
    };
    if model.get("type").and_then(Value::as_str) != Some("BPE") {
        return Err(unsupported(format!(
            "model type {} is not byte-level BPE",
            model.get("type").map_or("absent".into(), Value::to_string)
        )));
    }
    if !is_false(model.get("byte_fallback")) {
        return Err(unsupported("model sets 'byte_fallback'".into()));
    }
    let ignore_merges = match model.get("ignore_merges") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            return Err(unsupported(format!(
                "model sets 'ignore_merges' to {other}"
            )))
        }
    };
    for key in ["continuing_subword_prefix", "end_of_word_suffix"] {
        if !is_empty(model.get(key)) {
            return Err(unsupported(format!("model sets '{key}'")));
        }
    }
    match tok.get("normalizer") {
        None | Some(Value::Null) => {}
        Some(n)
            if n.get("type").and_then(Value::as_str) == Some("NFC")
                && n.as_object().is_some_and(|o| o.len() == 1) => {}
        Some(n) => return Err(unsupported(format!("normalizer {n}"))),
    }
    let pre = tok.get("pre_tokenizer").cloned().unwrap_or(Value::Null);
    let steps = pre
        .get("pretokenizers")
        .and_then(Value::as_array)
        .filter(|_| pre.get("type").and_then(Value::as_str) == Some("Sequence"));
    let regex = match steps.map(Vec::as_slice) {
        Some([split, byte_level])
            if split.get("type").and_then(Value::as_str) == Some("Split")
                && split.get("behavior").and_then(Value::as_str) == Some("Isolated")
                && is_false(split.get("invert"))
                && byte_level.get("type").and_then(Value::as_str) == Some("ByteLevel")
                && is_false(byte_level.get("add_prefix_space"))
                && is_false(byte_level.get("use_regex")) =>
        {
            split
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
        }
        _ => None,
    };
    let regex = regex.ok_or_else(|| unsupported(format!("pre_tokenizer {pre}")))?;
    PRE_TOKENIZERS
        .iter()
        .find(|(r, im, _)| *r == regex && *im == ignore_merges)
        .map(|(_, _, name)| *name)
        .ok_or_else(|| {
            unsupported(format!(
                "pre-tokenizer regex {regex:?} with ignore_merges {ignore_merges}"
            ))
        })
}

/// One `added_tokens` entry of `tokenizer.json`.
pub(super) struct Added<'a> {
    pub(super) id: u64,
    pub(super) content: &'a str,
    special: bool,
}

pub(super) fn added_tokens(tok: &Map<String, Value>) -> Result<Vec<Added<'_>>, HfError> {
    let Some(list) = tok.get("added_tokens") else {
        return Ok(Vec::new());
    };
    let list = list
        .as_array()
        .ok_or_else(|| invalid(TOKENIZER, "added_tokens", kind(list), "expected an array"))?;
    list.iter()
        .map(|a| {
            let id = a.get("id").and_then(Value::as_u64);
            let content = a.get("content").and_then(Value::as_str);
            match (id, content) {
                (Some(id), Some(content)) => Ok(Added {
                    id,
                    content,
                    special: a.get("special").and_then(Value::as_bool).unwrap_or(false),
                }),
                _ => Err(invalid(
                    TOKENIZER,
                    "added_tokens[]",
                    &a.to_string(),
                    "each entry needs an integer 'id' and a string 'content'",
                )),
            }
        })
        .collect()
}

/// `TextModel.does_token_look_special`.
pub(super) fn looks_special(t: &str) -> bool {
    matches!(t, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (t.starts_with("<|") && t.ends_with("|>"))
        || (t.starts_with("<\u{ff5c}") && t.ends_with("\u{ff5c}>"))
        || (t.starts_with("<unused") && t.ends_with('>'))
}

/// `TextModel.get_vocab_base`: `n` token strings and types.
///
/// The tokenizer's vocabulary is the BPE model's, updated with the
/// added tokens (Hugging Face `get_vocab`); an id with no token is
/// `[PAD{id}]`. An added token is CONTROL when it is special or looks
/// special, else USER_DEFINED with `▁` pre-normalised to a space. The
/// converter also round-trips a non-normalised added token through
/// encode and decode; for byte-level BPE that returns the token
/// unchanged (an added token is matched whole and decoded verbatim),
/// so it is not repeated here.
fn vocab_base(
    tok: &Map<String, Value>,
    model: &Map<String, Value>,
    n: usize,
) -> Result<(Vec<String>, Vec<i32>), HfError> {
    let vocab = obj(model, TOKENIZER, "vocab")?;
    let added = added_tokens(tok)?;

    // Content -> id, in insertion order, with the added tokens
    // overriding (and keeping the position of) a model entry, as a
    // Python dict `update` does.
    let mut combined: Map<String, Value> = Map::new();
    for (content, id) in vocab {
        combined.insert(content.clone(), id.clone());
    }
    for a in &added {
        combined.insert(a.content.to_string(), Value::from(a.id));
    }
    let mut reverse: Vec<Option<&str>> = vec![None; n];
    for (content, id) in &combined {
        let id = id.as_u64().ok_or_else(|| {
            invalid(
                TOKENIZER,
                content,
                &id.to_string(),
                "a token id is an integer",
            )
        })?;
        let slot = usize::try_from(id)
            .ok()
            .and_then(|i| reverse.get_mut(i))
            .ok_or_else(|| {
                invalid(
                    TOKENIZER,
                    content,
                    &id.to_string(),
                    "token ids must be below config.json's vocab_size",
                )
            })?;
        *slot = Some(content.as_str());
    }

    let added_by_content: HashMap<&str, ()> = added.iter().map(|a| (a.content, ())).collect();
    let mut tokens = Vec::with_capacity(n);
    let mut types = Vec::with_capacity(n);
    for (i, slot) in reverse.into_iter().enumerate() {
        let Some(t) = slot else {
            tokens.push(format!("[PAD{i}]"));
            types.push(UNUSED);
            continue;
        };
        if !added_by_content.contains_key(t) {
            tokens.push(t.to_string());
            types.push(NORMAL);
            continue;
        }
        let decoder = added.iter().find(|a| a.id == i as u64).ok_or_else(|| {
            invalid(
                TOKENIZER,
                t,
                &i.to_string(),
                "an added token's id names a different token in added_tokens",
            )
        })?;
        if decoder.special || looks_special(t) {
            tokens.push(t.to_string());
            types.push(CONTROL);
        } else {
            tokens.push(t.replace('\u{2581}', " "));
            types.push(USER_DEFINED);
        }
    }
    Ok((tokens, types))
}

/// `SpecialVocab._try_load_from_tokenizer_json`'s merges: a list of
/// `"a b"` strings verbatim, or of `[a, b]` pairs joined with a space
/// after a space inside either half is spelled `chr(0x20 + 256)`.
fn merges(model: &Map<String, Value>) -> Result<Vec<String>, HfError> {
    let list = match model.get("merges") {
        Some(Value::Array(l)) if !l.is_empty() => l,
        _ => {
            return Err(HfError::Unsupported(format!(
                "{TOKENIZER} has no merges, so a BPE vocabulary built from it cannot merge"
            )))
        }
    };
    let bad = |m: &Value| {
        invalid(
            TOKENIZER,
            "model.merges[]",
            &m.to_string(),
            "unknown merges format",
        )
    };
    if list[0].is_string() {
        return list
            .iter()
            .map(|m| m.as_str().map(str::to_string).ok_or_else(|| bad(m)))
            .collect();
    }
    let space = |s: &str| s.replace(' ', "\u{120}");
    list.iter()
        .map(|m| match m.as_array().map(Vec::as_slice) {
            Some([Value::String(a), Value::String(b)]) => Ok(format!("{} {}", space(a), space(b))),
            _ => Err(bad(m)),
        })
        .collect()
}
