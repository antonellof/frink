//! The RoPE parameters the converter reads, and the `rope_freqs`
//! tensor `LlamaModel.generate_extra_tensors` writes for llama3 RoPE.
//!
//! `TextModel.__init__` builds `rope_parameters` from
//! `rope_parameters`, else `rope_scaling`, and mirrors the top-level
//! `rope_theta`, `type` and `original_max_position_embeddings` into it.
//! Plain RoPE and (for a row whose converter class reads it) llama3
//! RoPE are read; every other scaling type, a per-attention-type split
//! and M-RoPE sections are written by the converter as keys this reader
//! does not produce, so they are refused by name.

use serde_json::{Map, Value};

use super::config::{as_f32, kind, Config, CONFIG};
use super::HfError;

/// `LlamaModel.generate_extra_tensors`' llama3 parameters, each with
/// the converter's default when absent.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Llama3 {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

pub(crate) struct Rope {
    /// `{arch}.rope.freq_base`.
    pub theta: f32,
    /// Present when the converter writes a `rope_freqs` tensor.
    pub llama3: Option<Llama3>,
}

/// Reads the RoPE parameters. `llama3_allowed` is whether the row's
/// converter class generates `rope_freqs` (only `LlamaModel` does);
/// for any other class llama3 RoPE writes nothing the model reads, so
/// it is refused rather than silently dropped.
pub(crate) fn read(config: &Config, llama3_allowed: bool) -> Result<Rope, HfError> {
    let params = config
        .get("rope_parameters")
        .or_else(|| config.get("rope_scaling"));
    let params: Option<&Map<String, Value>> = match params {
        None => None,
        Some(Value::Object(m)) => Some(m),
        Some(other) => {
            return Err(HfError::Invalid {
                file: CONFIG,
                key: "rope_parameters".into(),
                value: kind(other).into(),
                why: "RoPE parameters are a JSON object",
            })
        }
    };
    let mut llama3 = None;
    if let Some(m) = params {
        for key in ["full_attention", "sliding_attention", "mrope_section"] {
            if m.contains_key(key) {
                return Err(HfError::Unsupported(format!(
                    "{CONFIG} RoPE parameters carry '{key}', which this reader does not convert"
                )));
            }
        }
        let ty = m
            .get("rope_type")
            .or_else(|| m.get("type"))
            .filter(|v| !v.is_null());
        match ty.map(|t| (t, t.as_str().map(str::to_lowercase))) {
            None => {}
            Some((_, Some(t))) if t == "default" => {}
            Some((_, Some(t))) if t == "llama3" && llama3_allowed => {
                llama3 = Some(read_llama3(config, m)?);
            }
            Some((ty, _)) => {
                return Err(HfError::Unsupported(format!(
                    "{CONFIG} sets RoPE scaling type {ty}, which this reader does not convert \
                     for this architecture yet"
                )))
            }
        }
        if let Some(theta) = m.get("rope_theta").filter(|v| !v.is_null()) {
            return Ok(Rope {
                theta: as_f32(CONFIG, "rope_parameters.rope_theta", theta)?,
                llama3,
            });
        }
    }
    let theta = config.find_f32(
        &[
            "global_rope_theta",
            "rope_global_theta",
            "rope_theta_global",
            "rope_theta",
            "rotary_emb_base",
        ],
        "the RoPE base frequency",
    )?;
    Ok(Rope { theta, llama3 })
}

fn read_llama3(config: &Config, m: &Map<String, Value>) -> Result<Llama3, HfError> {
    // `rope_params.get(key, default)`: an absent key takes the default;
    // a present one must be a number (the converter would crash on
    // anything else, a null included).
    let num = |key: &str, default: f64| -> Result<f64, HfError> {
        match m.get(key) {
            None => Ok(default),
            Some(v) => v.as_f64().ok_or_else(|| HfError::Invalid {
                file: CONFIG,
                key: format!("rope_parameters.{key}"),
                value: v.to_string(),
                why: "llama3 RoPE parameters are numbers",
            }),
        }
    };
    // `TextModel.__init__` mirrors a top-level
    // `original_max_position_embeddings` in when the parameters lack it.
    let ocl = match m.get("original_max_position_embeddings") {
        Some(_) => num("original_max_position_embeddings", 8192.0)?,
        None => match config.find(&["original_max_position_embeddings"]) {
            Some((key, v)) => v.as_f64().ok_or_else(|| HfError::Invalid {
                file: CONFIG,
                key: key.into(),
                value: v.to_string(),
                why: "a context length is a number",
            })?,
            None => 8192.0,
        },
    };
    let p = Llama3 {
        factor: num("factor", 8.0)?,
        low_freq_factor: num("low_freq_factor", 1.0)?,
        high_freq_factor: num("high_freq_factor", 4.0)?,
        original_max_position_embeddings: ocl,
    };
    if p.high_freq_factor == p.low_freq_factor {
        // The smoothing divides by their difference.
        return Err(HfError::Invalid {
            file: CONFIG,
            key: "rope_parameters.high_freq_factor".into(),
            value: p.high_freq_factor.to_string(),
            why: "llama3 RoPE divides by high_freq_factor - low_freq_factor",
        });
    }
    Ok(p)
}

/// The `rope_freqs` values `LlamaModel.generate_extra_tensors` computes
/// for llama3 RoPE over a head of `dim` dimensions: one factor per
/// rotated pair.
///
/// The converter computes in `torch.float32`, and this repeats it
/// operation for operation: `torch.arange(0, dim, 2) / dim` is an f32
/// division; `scalar / tensor` is torch's `__rtruediv__`, which is
/// `tensor.reciprocal() * scalar`, so it rounds twice; a Python scalar
/// meets a tensor as an f32. The one operation not repeated bit for bit
/// is `base ** x`: torch evaluates it with a vectorised `pow` accurate to
/// one ulp, and this takes the correctly rounded value (an f64 `pow`
/// rounded to f32). The two agree on every published llama3
/// configuration checked (base 500000, head dims 64 and 128); a
/// configuration where they differ moves one factor by one ulp.
pub(crate) fn llama3_factors(theta: f32, dim: u32, p: Llama3) -> Vec<f32> {
    // `base ** tensor` with a Python float base: torch casts the scalar
    // to the tensor's f32, so the base is the same f32 the metadata
    // holds. Widening it to f64 is exact.
    let base = theta as f64;
    let rdiv = |s: f64, x: f32| (1.0f32 / x) * s as f32;
    let factor = p.factor as f32;
    let low = p.low_freq_factor;
    let high = p.high_freq_factor;
    let ocl = p.original_max_position_embeddings;
    let low_wavelen = (ocl / low) as f32;
    let high_wavelen = (ocl / high) as f32;
    let span = (high - low) as f32;
    (0..dim)
        .step_by(2)
        .map(|i| {
            let e = i as f32 / dim as f32;
            let pow = base.powf(e as f64) as f32;
            let freq = rdiv(1.0, pow);
            let wavelen = rdiv(2.0 * std::f64::consts::PI, freq);
            if wavelen < high_wavelen {
                1.0
            } else if wavelen > low_wavelen {
                factor
            } else {
                let smooth = (rdiv(ocl, wavelen) - low as f32) / span;
                rdiv(1.0, (1.0 - smooth) / factor + smooth)
            }
        })
        .collect()
}
