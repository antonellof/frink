//! `config.json` and `generation_config.json`, read the way the
//! converter reads them.

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Map, Value};

use super::{read_json, HfError};
use crate::GgufValue;

pub(crate) const CONFIG: &str = "config.json";
const GENERATION: &str = "generation_config.json";

pub(crate) struct Config {
    map: Map<String, Value>,
}

impl Config {
    pub(crate) fn read(dir: &Path) -> Result<Self, HfError> {
        let value = read_json(dir, CONFIG)?
            .ok_or_else(|| HfError::Unsupported(format!("{} has no {CONFIG}", dir.display())))?;
        match value {
            Value::Object(map) => Ok(Config { map }),
            other => Err(HfError::Invalid {
                file: CONFIG,
                key: "<root>".into(),
                value: kind(&other).into(),
                why: "a model config is a JSON object",
            }),
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        self.map.get(key).filter(|v| !v.is_null())
    }

    /// The converter's `find_hparam`: the FIRST of `keys` that is
    /// present wins, even when its value is `null`, in which case the
    /// answer is "absent" and later keys are not consulted.
    pub(crate) fn find<'k>(&self, keys: &[&'k str]) -> Option<(&'k str, &Value)> {
        let key = *keys.iter().find(|k| self.map.contains_key(**k))?;
        self.map.get(key).filter(|v| !v.is_null()).map(|v| (key, v))
    }

    /// A required count that the converter writes as `uint32`.
    pub(crate) fn find_u32(&self, keys: &[&str], why: &'static str) -> Result<u32, HfError> {
        let (key, value) = self.find(keys).ok_or_else(|| HfError::Missing {
            file: CONFIG,
            key: keys.join("|"),
            why,
        })?;
        as_u32(key, value)
    }

    /// A required float that the converter writes as `float32`.
    pub(crate) fn find_f32(&self, keys: &[&str], why: &'static str) -> Result<f32, HfError> {
        let (key, value) = self.find(keys).ok_or_else(|| HfError::Missing {
            file: CONFIG,
            key: keys.join("|"),
            why,
        })?;
        as_f32(CONFIG, key, value)
    }

    pub(crate) fn has(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

pub(crate) fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

pub(crate) fn as_u32(key: &str, value: &Value) -> Result<u32, HfError> {
    value
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| HfError::Invalid {
            file: CONFIG,
            key: key.into(),
            value: value.to_string(),
            why: "the converter writes it as a uint32",
        })
}

/// A JSON number as the `float32` Python's `struct.pack('<f', x)`
/// writes: the double, rounded to nearest. `f64 as f32` rounds the same
/// way.
pub(crate) fn as_f32(file: &'static str, key: &str, value: &Value) -> Result<f32, HfError> {
    value
        .as_f64()
        .map(|f| f as f32)
        .ok_or_else(|| HfError::Invalid {
            file,
            key: key.into(),
            value: value.to_string(),
            why: "the converter writes it as a float32",
        })
}

/// `general.sampling.*` from `generation_config.json`, the keys and
/// types gguf-py's `Metadata.load` and `GGUFWriter` give them.
/// `penalty_repeat` falls back to `repetition_penalty`, as there. An
/// unreadable file is ignored, as there; a value of the wrong type is
/// refused, where the converter would crash packing it.
pub(crate) fn write_sampling(
    dir: &Path,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let Ok(Some(Value::Object(gen))) = read_json(dir, GENERATION) else {
        return Ok(());
    };
    enum Ty {
        I32,
        F32,
        Str,
    }
    const FIELDS: &[(&str, &str, Ty)] = &[
        ("sequence", "sequence", Ty::Str),
        ("top_k", "top_k", Ty::I32),
        ("top_p", "top_p", Ty::F32),
        ("min_p", "min_p", Ty::F32),
        ("xtc_probability", "xtc_probability", Ty::F32),
        ("xtc_threshold", "xtc_threshold", Ty::F32),
        ("temperature", "temp", Ty::F32),
        ("penalty_last_n", "penalty_last_n", Ty::I32),
        ("penalty_repeat", "penalty_repeat", Ty::F32),
        ("mirostat", "mirostat", Ty::I32),
        ("mirostat_tau", "mirostat_tau", Ty::F32),
        ("mirostat_eta", "mirostat_eta", Ty::F32),
    ];
    for (src, dst, ty) in FIELDS {
        let value = match (*src, gen.get(*src)) {
            ("penalty_repeat", None) => gen.get("repetition_penalty"),
            (_, v) => v,
        };
        let Some(value) = value.filter(|v| !v.is_null()) else {
            continue;
        };
        let bad = || HfError::Invalid {
            file: GENERATION,
            key: (*src).into(),
            value: value.to_string(),
            why: "gguf-py writes this key with a fixed type, and this value does not have it",
        };
        let v = match ty {
            Ty::I32 => GgufValue::I32(
                value
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(bad)?,
            ),
            Ty::F32 => GgufValue::F32(as_f32(GENERATION, src, value)?),
            Ty::Str => GgufValue::String(value.as_str().ok_or_else(bad)?.to_string()),
        };
        meta.insert(format!("general.sampling.{dst}"), v);
    }
    Ok(())
}
