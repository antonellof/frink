//! The sampling defaults a GGUF carries for itself (`general.sampling.*`),
//! read the way llama.cpp reads them.
//!
//! The converter writes these keys from the checkpoint's
//! `generation_config.json` (gguf-py's `Metadata.load`; frink-gguf's
//! `hf::config::write_sampling` for a Hugging Face directory), and
//! `common_init_sampler_from_model` (`common/common.cpp`) applies each
//! one over llama.cpp's built-in default unless a command-line flag set
//! that field. This module is the reading half; the precedence (file,
//! then flag, then request) is the server's (`frink-server`'s
//! `sampling_defaults`).
//!
//! # How a value is read
//!
//! Upstream does not read the typed value. It formats the key with
//! `llama_model_meta_val_str` (`gguf_kv_to_str`: an integer in decimal,
//! a float with `std::to_string`, which is `%f`, six decimals), copies
//! that into a fixed buffer (64 bytes for an integer field, 128 for a
//! float, 512 for the sequence) and reads it back with `strtol` or
//! `strtof`, keeping the value only when something was read. So:
//!
//! - a float key read as a float goes through six decimals:
//!   `0.0000001` is 0, and `0.6f` is 0.6 again;
//! - a float key read as an integer is truncated (`20.5` is 20);
//! - a boolean or an array reads nothing and the key is ignored;
//! - an empty string reads nothing (`llama_model_meta_val_str`
//!   returns 0 and the `> 0` test skips it).
//!
//! All of that is reproduced. Two things upstream reads are refused by
//! name instead: a string holding a hexadecimal float (Rust has no
//! `strtof` for it), and a sequence stored as an array (upstream turns
//! it into one unknown sampler name and drops it, leaving an empty
//! chain).
//!
//! `general.sampling.mirostat_tau` and `mirostat_eta` are not read:
//! only Mirostat reads them, and a Mirostat the file asks for is refused
//! by the server whatever they say.

use frink_gguf::{GgufValue, TensorSource};

use crate::c_number::{strtof, strtol, CFloat};

/// `llama_model_meta_val_str`'s buffers in `common_init_sampler_from_model`.
const INT_BUF: usize = 64;
const FLOAT_BUF: usize = 128;
const SEQUENCE_BUF: usize = 512;

/// `general.sampling.*`, each `None` when the file does not carry it
/// (or carries something upstream reads nothing from).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufSamplingDefaults {
    /// `general.sampling.sequence`: `;`-separated sampler names.
    pub sequence: Option<String>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub xtc_probability: Option<f32>,
    pub xtc_threshold: Option<f32>,
    /// `general.sampling.temp`.
    pub temp: Option<f32>,
    pub penalty_last_n: Option<i32>,
    /// `general.sampling.penalty_repeat`.
    pub penalty_repeat: Option<f32>,
    pub mirostat: Option<i32>,
}

impl GgufSamplingDefaults {
    /// The keys `file` carries. `Err` names the key upstream would read
    /// and frink cannot.
    pub fn from_gguf(file: &impl TensorSource) -> Result<Self, String> {
        Self::from_metadata(|key| file.metadata(key))
    }

    /// [`Self::from_gguf`] over any metadata lookup.
    pub fn from_metadata<'a>(get: impl Fn(&str) -> Option<&'a GgufValue>) -> Result<Self, String> {
        let int = |key: &str| read_int(get(key));
        let float = |key: &str| read_float(key, get(key));
        Ok(GgufSamplingDefaults {
            sequence: read_sequence(get("general.sampling.sequence"))?,
            top_k: int("general.sampling.top_k"),
            top_p: float("general.sampling.top_p")?,
            min_p: float("general.sampling.min_p")?,
            xtc_probability: float("general.sampling.xtc_probability")?,
            xtc_threshold: float("general.sampling.xtc_threshold")?,
            temp: float("general.sampling.temp")?,
            penalty_last_n: int("general.sampling.penalty_last_n"),
            penalty_repeat: float("general.sampling.penalty_repeat")?,
            mirostat: int("general.sampling.mirostat"),
        })
    }
}

/// `gguf_kv_to_str` for a scalar, cut to what `snprintf` copies into a
/// `buf`-byte buffer. `None` for an array: its text opens with `[`,
/// which neither `strtol` nor `strtof` reads.
fn as_text(value: &GgufValue, buf: usize) -> Option<String> {
    let mut text = match value {
        GgufValue::U8(v) => v.to_string(),
        GgufValue::I8(v) => v.to_string(),
        GgufValue::U16(v) => v.to_string(),
        GgufValue::I16(v) => v.to_string(),
        GgufValue::U32(v) => v.to_string(),
        GgufValue::I32(v) => v.to_string(),
        GgufValue::U64(v) => v.to_string(),
        GgufValue::I64(v) => v.to_string(),
        // `std::to_string(float)` is `%f` of the value widened to double.
        GgufValue::F32(v) => format!("{:.6}", f64::from(*v)),
        GgufValue::F64(v) => format!("{v:.6}"),
        GgufValue::Bool(v) => v.to_string(),
        GgufValue::String(s) => s.clone(),
        GgufValue::Array(_) => return None,
    };
    let mut cut = text.len().min(buf - 1);
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    text.truncate(cut);
    Some(text)
}

/// `get_int32`: `strtol`, the `long` narrowed to `int32_t` as the C
/// conversion does (keeping the low 32 bits).
fn read_int(value: Option<&GgufValue>) -> Option<i32> {
    let text = as_text(value?, INT_BUF)?;
    strtol(&text).map(|v| v as i32)
}

/// `get_float`: `strtof`, kept whenever it read something, `ERANGE`
/// included (upstream checks only `end != buf`).
fn read_float(key: &str, value: Option<&GgufValue>) -> Result<Option<f32>, String> {
    let Some(text) = value.and_then(|v| as_text(v, FLOAT_BUF)) else {
        return Ok(None);
    };
    match strtof(&text) {
        CFloat::NoConversion => Ok(None),
        CFloat::Value { value, .. } => Ok(Some(value)),
        CFloat::Hex => Err(format!(
            "{key} is the hexadecimal float {text:?}, which llama.cpp's strtof reads and frink \
             does not"
        )),
    }
}

fn read_sequence(value: Option<&GgufValue>) -> Result<Option<String>, String> {
    match value {
        None => Ok(None),
        Some(GgufValue::Array(_)) => Err(
            "general.sampling.sequence is an array; llama.cpp reads it as one unknown sampler \
             name and runs an empty chain. Write it as a `;`-separated string"
                .to_string(),
        ),
        Some(v) => Ok(as_text(v, SEQUENCE_BUF).filter(|s| !s.is_empty())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn read(kvs: &[(&str, GgufValue)]) -> Result<GgufSamplingDefaults, String> {
        let map: HashMap<String, GgufValue> = kvs
            .iter()
            .map(|(k, v)| (format!("general.sampling.{k}"), v.clone()))
            .collect();
        GgufSamplingDefaults::from_metadata(|k| map.get(k))
    }

    /// Every key, at the type the converter writes it.
    #[test]
    fn every_key_is_read() {
        let d = read(&[
            ("sequence", GgufValue::String("top_k;temperature".into())),
            ("top_k", GgufValue::I32(20)),
            ("top_p", GgufValue::F32(0.95)),
            ("min_p", GgufValue::F32(0.05)),
            ("xtc_probability", GgufValue::F32(0.5)),
            ("xtc_threshold", GgufValue::F32(0.1)),
            ("temp", GgufValue::F32(0.6)),
            ("penalty_last_n", GgufValue::I32(32)),
            ("penalty_repeat", GgufValue::F32(1.1)),
            ("mirostat", GgufValue::I32(0)),
        ])
        .expect("reads");
        assert_eq!(
            d,
            GgufSamplingDefaults {
                sequence: Some("top_k;temperature".into()),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(0.05),
                xtc_probability: Some(0.5),
                xtc_threshold: Some(0.1),
                temp: Some(0.6),
                penalty_last_n: Some(32),
                penalty_repeat: Some(1.1),
                mirostat: Some(0),
            }
        );
        assert_eq!(read(&[]).expect("reads"), GgufSamplingDefaults::default());
    }

    /// Through `%f` and back: six decimals, and a float read as an
    /// integer is truncated.
    #[test]
    fn values_go_through_upstreams_text() {
        let d = read(&[
            ("temp", GgufValue::F32(0.000_000_1)),
            ("min_p", GgufValue::F64(0.123_456_789)),
            ("top_k", GgufValue::F32(20.9)),
            ("penalty_last_n", GgufValue::F32(-0.5)),
            ("top_p", GgufValue::U32(1)),
        ])
        .expect("reads");
        assert_eq!(d.temp, Some(0.0), "six decimals of 1e-7 are zero");
        assert_eq!(d.min_p, Some(0.123_457));
        assert_eq!(d.top_k, Some(20));
        assert_eq!(d.penalty_last_n, Some(0));
        assert_eq!(d.top_p, Some(1.0));
    }

    /// What reads nothing upstream is ignored, and a string is read as
    /// C reads it.
    #[test]
    fn what_upstream_reads_nothing_from_is_ignored() {
        let d = read(&[
            ("temp", GgufValue::Bool(true)),
            ("top_k", GgufValue::Array(vec![GgufValue::I32(1)])),
            ("top_p", GgufValue::String("".into())),
            ("min_p", GgufValue::String("abc".into())),
            ("sequence", GgufValue::String("".into())),
            ("mirostat", GgufValue::String(" 2 please".into())),
            ("penalty_repeat", GgufValue::String("1.25x".into())),
            ("penalty_last_n", GgufValue::I64(1 << 33 | 5)),
        ])
        .expect("reads");
        assert_eq!(d.temp, None);
        assert_eq!(d.top_k, None);
        assert_eq!(d.top_p, None);
        assert_eq!(d.min_p, None);
        assert_eq!(d.sequence, None);
        assert_eq!(d.mirostat, Some(2));
        assert_eq!(d.penalty_repeat, Some(1.25));
        assert_eq!(d.penalty_last_n, Some(5), "the low 32 bits, as C narrows");
    }

    /// A value is cut where `snprintf` cuts it into upstream's buffer:
    /// 63 bytes of an integer field, so the `2` below is never read.
    #[test]
    fn a_value_is_cut_to_upstreams_buffer() {
        let long = format!("{}12", " ".repeat(INT_BUF - 2));
        let d = read(&[("top_k", GgufValue::String(long))]).expect("reads");
        assert_eq!(d.top_k, Some(1));
    }

    #[test]
    fn what_frink_cannot_read_is_refused_by_name() {
        let err = read(&[("temp", GgufValue::String("0x1p-1".into()))]).unwrap_err();
        assert!(err.contains("general.sampling.temp"), "{err}");
        let err = read(&[(
            "sequence",
            GgufValue::Array(vec![GgufValue::String("top_k".into())]),
        )])
        .unwrap_err();
        assert!(err.contains("general.sampling.sequence"), "{err}");
    }
}
