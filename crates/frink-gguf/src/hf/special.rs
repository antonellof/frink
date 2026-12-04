//! gguf-py `SpecialVocab(dir, load_merges=True)` minus the merges
//! (`super::vocab` reads those): special-token ids, add-token flags, the
//! chat template and the normalizer and clean-up flags, from
//! `tokenizer.json`, `tokenizer_config.json` and `config.json`.
//!
//! Ported statement for statement, because its quirks are part of what
//! the converter writes: the `TemplateProcessing` parse it calls
//! "crude" decides `add_bos_token`, `add_eos_token` and
//! `add_sep_token`, may rewrite which token is EOS, and may add EOT or
//! EOM ids. `RobertaProcessing` and any other post-processor are
//! refused rather than half-reproduced.

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Map, Value};

use super::config::Config;
use super::vocab::{added_tokens, invalid, TOKENIZER};
use super::HfError;
use crate::GgufValue;

/// The special token types `SpecialVocab` looks for, in its order. A
/// `TemplateProcessing` post-processor may append `eot` and `eom`.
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
        "eot" => "tokenizer.ggml.eot_token_id",
        "eom" => "tokenizer.ggml.eom_token_id",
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

/// Python truthiness of a JSON value (`None` is an absent key).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Bool(true)) => true,
    }
}

/// `SpecialVocab.add_special_token`, a dict kept in insertion order.
#[derive(Default)]
struct AddFlags(Vec<(&'static str, bool)>);

impl AddFlags {
    fn set(&mut self, typ: &'static str, b: bool) {
        match self.0.iter_mut().find(|(t, _)| *t == typ) {
            Some(slot) => slot.1 = b,
            None => self.0.push((typ, b)),
        }
    }
    fn set_default(&mut self, typ: &'static str, b: bool) {
        if !self.has(typ) {
            self.0.push((typ, b));
        }
    }
    fn has(&self, typ: &str) -> bool {
        self.0.iter().any(|(t, _)| *t == typ)
    }
}

/// The parse state `_try_load_from_tokenizer_json` threads through the
/// post-processors: `tokenizer_config.json` (which it edits in place),
/// the special-token texts it read from there, the special types it
/// looks for and the add flags it decided.
struct State {
    /// `tokenizer_config`, `None` when absent or empty (both falsy).
    tc: Option<Map<String, Value>>,
    bos: Value,
    cls: Value,
    eos: Value,
    sep: Value,
    types: Vec<&'static str>,
    add: AddFlags,
}

impl State {
    fn set_tc(&mut self, key: &str, v: Value) {
        if let Some(tc) = self.tc.as_mut() {
            tc.insert(key.into(), v);
        }
    }
}

pub(crate) fn write(
    dir: &Path,
    tok: &Map<String, Value>,
    tc: Option<Map<String, Value>>,
    config: &Config,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let tc = tc.filter(|m| !m.is_empty());
    let get = |k: &str| {
        tc.as_ref()
            .and_then(|m| m.get(k))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let mut s = State {
        bos: get("bos_token"),
        cls: get("cls_token"),
        eos: get("eos_token"),
        sep: get("sep_token"),
        tc,
        types: SPECIAL_TYPES.to_vec(),
        add: AddFlags::default(),
    };

    // `normalizer`: only NFC reaches here (see `vocab::name_pre_tokenizer`).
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
    // A missing BOS falls back to CLS and a missing EOS to SEP.
    if !truthy(Some(&s.bos)) && truthy(Some(&s.cls)) && s.tc.is_some() {
        s.bos = s.cls.clone();
        s.set_tc("bos_token", s.bos.clone());
    }
    if !truthy(Some(&s.eos)) && truthy(Some(&s.sep)) && s.tc.is_some() {
        s.eos = s.sep.clone();
        s.set_tc("eos_token", s.eos.clone());
    }
    if let Some(pp) = tok.get("post_processor").filter(|v| truthy(Some(v))) {
        let procs: Vec<&Value> = match pp.get("processors") {
            Some(Value::Array(list)) => list.iter().collect(),
            None => vec![pp],
            Some(other) => {
                return Err(invalid(
                    TOKENIZER,
                    "post_processor.processors",
                    &other.to_string(),
                    "a list of post-processors",
                ))
            }
        };
        for p in procs {
            match p.get("type").and_then(Value::as_str) {
                Some("ByteLevel") => {
                    s.add.set_default("bos", false);
                    s.add.set_default("eos", false);
                }
                Some("TemplateProcessing") => template_processing(p, &mut s)?,
                other => {
                    return Err(HfError::Unsupported(format!(
                        "{TOKENIZER} post_processor {} decides which special tokens are added; \
                         only ByteLevel and TemplateProcessing are read yet",
                        other.unwrap_or("of unknown type")
                    )))
                }
            }
        }
    }

    let mut ids: Vec<(&'static str, u64)> = Vec::new();
    if let Some(tc) = &s.tc {
        if let Some(t) = chat_template(dir, tc)? {
            meta.insert("tokenizer.chat_template".into(), GgufValue::String(t));
        }
        if let Some(Value::Bool(b)) = tc.get("clean_up_tokenization_spaces") {
            meta.insert("tokenizer.ggml.clean_spaces".into(), GgufValue::Bool(*b));
        }
        for &typ in &s.types {
            if let Some(Value::Bool(b)) = tc.get(&format!("add_{typ}_token")) {
                s.add.set_default(typ, *b);
            }
            let content = match tc.get(&format!("{typ}_token")) {
                Some(Value::String(c)) => Some(c.as_str()),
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
    for &typ in &s.types {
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
    for (typ, b) in s.add.0 {
        if let Some(key) = add_key(typ) {
            meta.insert(key.into(), GgufValue::Bool(b));
        }
    }
    Ok(())
}

/// A template item's `SpecialToken` id, or `None` when it has none
/// (Python's `item.get('SpecialToken', {}).get('id')`, falsy).
fn special_id(item: &Value) -> Result<Option<&str>, HfError> {
    template_id(item, "SpecialToken")
}

/// A template item's `Sequence` id (`A` or `B`).
fn sequence_id(item: &Value) -> Result<Option<&str>, HfError> {
    template_id(item, "Sequence")
}

fn template_id<'a>(item: &'a Value, kind: &str) -> Result<Option<&'a str>, HfError> {
    let bad = || {
        invalid(
            TOKENIZER,
            "post_processor TemplateProcessing item",
            &item.to_string(),
            "each item is an object whose SpecialToken or Sequence has a string id",
        )
    };
    let Some(obj) = item.as_object() else {
        return Err(bad());
    };
    match obj.get(kind) {
        None => Ok(None),
        Some(Value::Object(o)) => match o.get("id") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(id)) => Ok(Some(id.as_str()).filter(|id| !id.is_empty())),
            Some(_) => Err(bad()),
        },
        Some(_) => Err(bad()),
    }
}

/// `SpecialVocab`'s `TemplateProcessing` branch.
fn template_processing(p: &Value, s: &mut State) -> Result<(), HfError> {
    let list = |key: &str| -> Result<&[Value], HfError> {
        match p.get(key) {
            None => Ok(&[]),
            Some(Value::Array(a)) => Ok(a.as_slice()),
            Some(other) => Err(invalid(
                TOKENIZER,
                key,
                &other.to_string(),
                "a TemplateProcessing template is a list",
            )),
        }
    };
    let single = list("single")?;
    let pair = list("pair")?;
    let is = |id: &str, v: &Value| v.as_str() == Some(id);

    let mut first = None;
    let mut last = None;
    if single.len() > 1 {
        if let Some(f) = special_id(&single[0])? {
            first = Some(f);
            if s.tc.is_none() {
                s.bos = Value::from(f);
            } else if !is(f, &s.bos) && !is(f, &s.cls) {
                if !truthy(Some(&s.bos)) {
                    s.bos = Value::from(f);
                    s.set_tc("bos_token", Value::from(f));
                }
                if !truthy(Some(&s.cls)) {
                    s.cls = Value::from(f);
                    s.set_tc("cls_token", Value::from(f));
                }
            }
            let known = is(f, &s.bos) || is(f, &s.cls);
            s.add.set("bos", known);
        }
        if let Some(l) = special_id(&single[single.len() - 1])? {
            last = Some(l);
            if s.tc.is_none() {
                s.eos = Value::from(l);
            } else if !is(l, &s.eos) {
                // The old EOS is kept as EOT, else EOM, else dropped.
                let old = s.eos.clone();
                if !s.types.contains(&"eot") {
                    s.types.push("eot");
                    s.set_tc("eot_token", old);
                } else if !s.types.contains(&"eom") {
                    s.types.push("eom");
                    s.set_tc("eom_token", old);
                }
                s.eos = Value::from(l);
                s.set_tc("eos_token", Value::from(l));
            }
            let known = is(l, &s.eos);
            s.add.set("eos", known);
        }
    }
    if pair.is_empty() {
        return Ok(());
    }
    let start = match first {
        Some(f) if special_id(&pair[0])? == Some(f) => 1,
        _ => 0,
    };
    let stop = match last {
        Some(l) if special_id(&pair[pair.len() - 1])? == Some(l) => pair.len() - 1,
        _ => pair.len(),
    };
    let mid = pair.get(start..stop).unwrap_or(&[]);
    if mid.is_empty() {
        return Ok(());
    }
    let a = sequence_id(&mid[0])?;
    let b = sequence_id(&mid[mid.len() - 1])?;
    // `A [sep] [eos] B`: what sits between the two sequences.
    if a != Some("A") || b != Some("B") || mid.len() <= 2 {
        return Ok(());
    }
    let inner = &mid[1..mid.len() - 1];
    let mut add_sep = false;
    if let Some(e) = special_id(&inner[0])? {
        if (is(e, &s.sep) || is(e, &s.eos)) && last.is_none() {
            add_sep = true;
        }
    }
    if inner.len() == 2 {
        if let Some(e) = special_id(&inner[1])? {
            if is(e, &s.sep) || is(e, &s.eos) {
                add_sep = true;
            }
        }
    }
    s.add.set("sep", add_sep);
    if add_sep && !truthy(Some(&s.sep)) && s.tc.is_some() {
        let eos = s.eos.clone();
        s.set_tc("sep_token", eos);
    }
    Ok(())
}

/// `SpecialVocab._set_special_token`: an integer id, the first one
/// found for a type wins, a negative one is refused (the converter
/// raises). Anything that is not an integer is not an id and is
/// skipped, as there.
fn set_id(
    ids: &mut Vec<(&'static str, u64)>,
    typ: &'static str,
    v: Option<&Value>,
) -> Result<(), HfError> {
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
    let value = match super::read_json(dir, "chat_template.json")? {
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
