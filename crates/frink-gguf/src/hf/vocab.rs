//! `tokenizer.json` and `tokenizer_config.json` as the `tokenizer.*`
//! keys the converter writes: `TextModel.get_vocab_base` and
//! `_set_vocab_gpt2` for the vocabulary, gguf-py's `SpecialVocab` for
//! the merges, special-token ids, add-token flags, normalizer flags and
//! chat template.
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

use super::config::{kind, Config};
use super::{read_json, HfError};
use crate::GgufValue;

const TOKENIZER: &str = "tokenizer.json";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

/// gguf-py `TokenType`.
const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// A `tokenizer.json` pre-tokenizer this reader can name: the `Split`
/// regex (verbatim, as Hugging Face spells it), and the
/// `tokenizer.ggml.pre` the converter's hash table assigns to the
/// tokenizers that use it. Every name the converter can assign to one
/// regex selects the same llama.cpp pre-tokenizer arm, so naming the
/// arm by its canonical name is the same tokenization.
const PRE_TOKENIZERS: &[(&str, &str)] = &[(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "qwen2",
)];

pub(crate) fn write(
    dir: &Path,
    config: &Config,
    vocab_rows: u64,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    // `Qwen2Model.set_vocab` tries SentencePiece first and only falls
    // back to byte-level BPE when there is no `tokenizer.model`.
    if dir.join("tokenizer.model").is_file() {
        return Err(HfError::Unsupported(
            "tokenizer.model is present, so the converter would build a SentencePiece \
             vocabulary; only tokenizer.json byte-level BPE is read yet"
                .into(),
        ));
    }
    let tc = match read_json(dir, TOKENIZER_CONFIG)? {
        None => None,
        Some(Value::Object(m)) => Some(m),
        Some(other) => {
            return Err(invalid(
                TOKENIZER_CONFIG,
                "<root>",
                kind(&other),
                "it is a JSON object",
            ))
        }
    };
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
    let tok = match read_json(dir, TOKENIZER)? {
        Some(Value::Object(m)) => m,
        Some(other) => {
            return Err(invalid(
                TOKENIZER,
                "<root>",
                kind(&other),
                "it is a JSON object",
            ))
        }
        None => {
            return Err(HfError::Unsupported(format!(
                "{} has no {TOKENIZER}",
                dir.display()
            )))
        }
    };
    let model = obj(&tok, TOKENIZER, "model")?;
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
    special_vocab(dir, &tok, tc, config, meta)
}

fn invalid(file: &'static str, key: &str, value: &str, why: &'static str) -> HfError {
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
    for key in ["byte_fallback", "ignore_merges"] {
        if !is_false(model.get(key)) {
            return Err(unsupported(format!("model sets '{key}'")));
        }
    }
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
        .find(|(r, _)| *r == regex)
        .map(|(_, name)| *name)
        .ok_or_else(|| unsupported(format!("pre-tokenizer regex {regex:?}")))
}

/// One `added_tokens` entry of `tokenizer.json`.
struct Added<'a> {
    id: u64,
    content: &'a str,
    special: bool,
}

fn added_tokens(tok: &Map<String, Value>) -> Result<Vec<Added<'_>>, HfError> {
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
fn looks_special(t: &str) -> bool {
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

/// The special token types `SpecialVocab` looks for, in its order.
const SPECIAL_TYPES: &[&str] = &["bos", "eos", "unk", "sep", "pad", "cls", "mask"];

/// The GGUF key `GGUFWriter.add_{typ}_token_id` writes. `cls` has no
/// writer method, so the converter drops it; so does this.
fn id_key(typ: &str) -> Option<&'static str> {
    Some(match typ {
        "bos" => "tokenizer.ggml.bos_token_id",
        "eos" => "tokenizer.ggml.eos_token_id",
        "unk" => "tokenizer.ggml.unknown_token_id",
        "sep" => "tokenizer.ggml.seperator_token_id",
        "pad" => "tokenizer.ggml.padding_token_id",
        "mask" => "tokenizer.ggml.mask_token_id",
        _ => return None,
    })
}

/// `GGUFWriter.add_add_{typ}_token`; only these three exist.
fn add_key(typ: &str) -> Option<&'static str> {
    Some(match typ {
        "bos" => "tokenizer.ggml.add_bos_token",
        "eos" => "tokenizer.ggml.add_eos_token",
        "sep" => "tokenizer.ggml.add_sep_token",
        _ => return None,
    })
}

/// gguf-py `SpecialVocab(dir, load_merges=True)` minus the merges:
/// special-token ids, add-token flags, the chat template and the
/// normalizer and clean-up flags. The `TemplateProcessing` and
/// `RobertaProcessing` post-processors, whose parse rewrites the
/// special tokens, are refused rather than half-reproduced.
fn special_vocab(
    dir: &Path,
    tok: &Map<String, Value>,
    mut tc: Option<Map<String, Value>>,
    config: &Config,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let mut ids: Vec<(&str, u64)> = Vec::new();
    let mut add: Vec<(&str, bool)> = Vec::new();

    // `normalizer`: only NFC reaches here (see `name_pre_tokenizer`).
    if tok
        .get("normalizer")
        .and_then(|n| n.get("type"))
        .and_then(Value::as_str)
        == Some("NFC")
    {
        meta.insert(
            "tokenizer.ggml.normalizer.nfc".into(),
            GgufValue::Bool(true),
        );
    }

    let added = added_tokens(tok)?;
    if let Some(tc) = tc.as_mut() {
        // A missing BOS falls back to CLS and a missing EOS to SEP.
        let truthy = |v: Option<&Value>| match v {
            None | Some(Value::Null) | Some(Value::Bool(false)) => false,
            Some(Value::String(s)) => !s.is_empty(),
            Some(_) => true,
        };
        if !truthy(tc.get("bos_token")) && truthy(tc.get("cls_token")) {
            let cls = tc["cls_token"].clone();
            tc.insert("bos_token".into(), cls);
        }
        if !truthy(tc.get("eos_token")) && truthy(tc.get("sep_token")) {
            let sep = tc["sep_token"].clone();
            tc.insert("eos_token".into(), sep);
        }
    }
    if let Some(pp) = tok.get("post_processor").filter(|v| !v.is_null()) {
        let procs: Vec<&Value> = match pp.get("processors").and_then(Value::as_array) {
            Some(list) => list.iter().collect(),
            None => vec![pp],
        };
        for p in procs {
            match p.get("type").and_then(Value::as_str) {
                Some("ByteLevel") => {
                    for typ in ["bos", "eos"] {
                        if !add.iter().any(|(t, _)| *t == typ) {
                            add.push((typ, false));
                        }
                    }
                }
                other => {
                    return Err(HfError::Unsupported(format!(
                        "{TOKENIZER} post_processor {} decides which special tokens are added; \
                         only ByteLevel is read yet",
                        other.unwrap_or("of unknown type")
                    )))
                }
            }
        }
    }

    if let Some(tc) = &tc {
        if let Some(t) = chat_template(dir, tc)? {
            meta.insert("tokenizer.chat_template".into(), GgufValue::String(t));
        }
        if let Some(Value::Bool(b)) = tc.get("clean_up_tokenization_spaces") {
            meta.insert("tokenizer.ggml.clean_spaces".into(), GgufValue::Bool(*b));
        }
        for &typ in SPECIAL_TYPES {
            if let Some(Value::Bool(b)) = tc.get(&format!("add_{typ}_token")) {
                if !add.iter().any(|(t, _)| *t == typ) {
                    add.push((typ, *b));
                }
            }
            let content = match tc.get(&format!("{typ}_token")) {
                Some(Value::String(s)) => Some(s.as_str()),
                Some(Value::Object(o)) => o.get("content").and_then(Value::as_str),
                _ => None,
            };
            if let Some(content) = content {
                let id = added
                    .iter()
                    .find(|a| a.content == content)
                    .map(|a| Value::from(a.id));
                set_id(&mut ids, typ, id.as_ref())?;
            }
        }
    }
    // `_try_load_from_config_json`: ids not already set.
    let text_config = config.get("text_config");
    for &typ in SPECIAL_TYPES {
        let key = format!("{typ}_token_id");
        let v = config.get(&key).or_else(|| {
            text_config
                .and_then(|t| t.get(&key))
                .filter(|v| !v.is_null())
        });
        set_id(&mut ids, typ, v)?;
    }

    for (typ, id) in ids {
        if let Some(key) = id_key(typ) {
            let id = u32::try_from(id).map_err(|_| {
                invalid(
                    "special tokens",
                    typ,
                    &id.to_string(),
                    "written as a uint32",
                )
            })?;
            meta.insert(key.into(), GgufValue::U32(id));
        }
    }
    for (typ, b) in add {
        if let Some(key) = add_key(typ) {
            meta.insert(key.into(), GgufValue::Bool(b));
        }
    }
    Ok(())
}

/// `SpecialVocab._set_special_token`: an integer id, the first one
/// found for a type wins, a negative one is refused (the converter
/// raises). Anything that is not an integer is not an id and is
/// skipped, as there.
fn set_id(ids: &mut Vec<(&str, u64)>, typ: &'static str, v: Option<&Value>) -> Result<(), HfError> {
    let Some(v) = v.filter(|v| v.is_i64() || v.is_u64()) else {
        return Ok(());
    };
    let id = v.as_u64().ok_or_else(|| {
        invalid(
            "special tokens",
            typ,
            &v.to_string(),
            "a token id cannot be negative",
        )
    })?;
    if !ids.iter().any(|(t, _)| *t == typ) {
        ids.push((typ, id));
    }
    Ok(())
}

/// The chat template: `chat_template.jinja` wins over
/// `chat_template.json`, which wins over `tokenizer_config.json`. A
/// list of named templates is refused: the converter writes it as a
/// set of keys this reader does not produce yet.
fn chat_template(dir: &Path, tc: &Map<String, Value>) -> Result<Option<String>, HfError> {
    let jinja = dir.join("chat_template.jinja");
    if jinja.is_file() {
        if dir.join("additional_chat_templates").is_dir() {
            return Err(HfError::Unsupported(
                "additional_chat_templates/ makes the converter write a list of named chat \
                 templates, which this reader does not produce yet"
                    .into(),
            ));
        }
        return std::fs::read_to_string(&jinja)
            .map(Some)
            .map_err(|source| HfError::Io {
                path: jinja.display().to_string(),
                source,
            });
    }
    let value = match read_json(dir, "chat_template.json")? {
        Some(v) => v.get("chat_template").cloned(),
        None => tc.get("chat_template").cloned(),
    };
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Array(_)) => Err(HfError::Unsupported(
            "the chat template is a list of named templates, which the converter writes as \
             keys this reader does not produce yet"
                .into(),
        )),
        // The converter warns and drops a template of any other type.
        Some(_) => Ok(None),
    }
}
