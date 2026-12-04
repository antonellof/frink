//! A Hugging Face checkpoint directory read as a GGUF namespace.
//!
//! `frink -m <dir>` where `<dir>` holds `config.json`, safetensors
//! weights (`model.safetensors`, or shards behind
//! `model.safetensors.index.json`) and `tokenizer.json` or a
//! SentencePiece `tokenizer.model` (which the converter prefers when
//! both are there). The directory is read as the GGUF the pinned
//! `convert_hf_to_gguf.py` writes from it with its defaults
//! (`--outtype auto`): the same metadata keys with
//! the same values, the same tensor names, shapes and dtypes, the same
//! bytes. Nothing downstream knows the difference, which is the point:
//! every loader, tokenizer and engine already audited against
//! llama.cpp on that GGUF runs unchanged (ADR 0001), and the evidence
//! that a directory loads correctly is that it is byte-identical to
//! what the oracle's own converter produced
//! (`tests/hf_matches_converter.rs`).
//!
//! Zero copy where the converter copies verbatim: a BF16 or F16 matrix
//! is served straight out of the safetensors mmap. The converter widens
//! every 1-D tensor and every `*_norm.weight` to F32, permutes the rows
//! of a Llama `q_proj` and `k_proj` for ggml's RoPE layout, and
//! generates `rope_freqs` for llama3 RoPE; those, and only those, are
//! built once into an anonymous mapping here. Widening a 16-bit float
//! and reordering rows are exact, so they are the same bytes the
//! converter writes.
//!
//! What it does not do, it refuses by name (ADR 0002): an architecture
//! outside [`arch::ARCHS`], a config key the converter would turn into
//! metadata this reader does not write, a tensor the converter could
//! not map, a dtype it would round, a quantized checkpoint (FP8, GPTQ,
//! AWQ: #539's later steps), a tokenizer whose pre-tokenizer it cannot
//! name. A refusal is cheaper than a model that loads and answers as a
//! different one.

mod arch;
mod config;
mod rope;
mod sentencepiece;
mod special;
mod tensors;
mod vocab;
mod vocab_spm;

#[cfg(test)]
mod llama_tests;
#[cfg(test)]
mod spm_tests;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use frink_safetensors::{SafetensorsError, SafetensorsFile, ShardedSafetensors};
use serde_json::Value;
use thiserror::Error;

use crate::{GgufValue, ShardError, ShardedGguf};

/// Why a directory could not be read as a checkpoint. Every variant
/// names the file and the key, tensor or value it stopped at.
#[derive(Debug, Error)]
pub enum HfError {
    #[error("{path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("{path} is not valid JSON: {source}")]
    Json {
        path: String,
        source: serde_json::Error,
    },
    #[error(transparent)]
    Safetensors(#[from] SafetensorsError),
    #[error("{file} has no '{key}': {why}")]
    Missing {
        file: &'static str,
        key: String,
        why: &'static str,
    },
    #[error("{file}: '{key}' is {value}: {why}")]
    Invalid {
        file: &'static str,
        key: String,
        value: String,
        why: &'static str,
    },
    #[error("Hugging Face checkpoint not supported yet: {0}")]
    Unsupported(String),
}

/// Whether `dir` names an architecture this reader converts in its
/// `config.json`. Not a promise that it loads (it may still be refused
/// by name); it is for a caller that routes a directory to one of
/// several loaders, as the server does with the Kimi K3 engine.
pub fn is_convertible_hf_dir(dir: &Path) -> bool {
    config::Config::read(dir).is_ok_and(|c| arch::named_row(&c).is_some())
}

/// Reads `dir` as the GGUF the pinned converter would write from it.
pub(crate) fn open(dir: &Path) -> Result<ShardedGguf, ShardError> {
    let config = config::Config::read(dir)?;
    let arch = arch::resolve(&config, dir)?;
    let weights = open_weights(dir)?;
    let plan = tensors::plan(arch, &config, &weights)?;

    let mut meta: HashMap<String, GgufValue> = HashMap::new();
    meta.insert(
        "general.architecture".into(),
        GgufValue::String(arch.gguf.into()),
    );
    meta.insert("general.type".into(), GgufValue::String("model".into()));
    // Provenance only: the converter derives a display name from the
    // model card and the directory name by heuristic, and nothing that
    // computes reads it. The directory name says which checkpoint this
    // is without pretending to the converter's heuristic.
    let name = dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| arch.gguf.to_string());
    meta.insert("general.name".into(), GgufValue::String(name));
    meta.insert("general.file_type".into(), GgufValue::U32(plan.file_type()));
    // `GGML_QUANT_VERSION`, which the converter writes on every file.
    meta.insert("general.quantization_version".into(), GgufValue::U32(2));
    config::write_sampling(dir, &mut meta)?;
    arch::write_hparams(arch, &config, &mut meta)?;
    vocab::write(dir, arch.class, &config, plan.vocab_rows(), &mut meta)?;

    let (shards, paths) = plan.into_files(dir, meta)?;
    ShardedGguf::from_parts(shards, paths)
}

/// The safetensors files of a checkpoint, each with its path.
pub(crate) enum Weights {
    Single(PathBuf, SafetensorsFile),
    Sharded(ShardedSafetensors),
}

impl Weights {
    pub(crate) fn files(&self) -> Vec<(&Path, &SafetensorsFile)> {
        match self {
            Weights::Single(p, f) => vec![(p.as_path(), f)],
            Weights::Sharded(s) => s.shards(),
        }
    }
}

const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";

fn open_weights(dir: &Path) -> Result<Weights, HfError> {
    let index = dir.join(INDEX);
    if index.is_file() {
        let sharded = ShardedSafetensors::open_index(&index)?;
        // An index that promises a tensor its shard does not hold is
        // a checkpoint assembled from mismatched files.
        if let Some(name) = sharded
            .tensor_names()
            .find(|n| sharded.tensor_info(n).is_none())
        {
            return Err(HfError::Invalid {
                file: INDEX,
                key: name.to_string(),
                value: "listed".into(),
                why: "the shard the index names for it does not contain it",
            });
        }
        return Ok(Weights::Sharded(sharded));
    }
    let single = dir.join(SINGLE);
    if single.is_file() {
        let file = SafetensorsFile::open(&single)?;
        return Ok(Weights::Single(single, file));
    }
    Err(HfError::Unsupported(format!(
        "{} has neither {SINGLE} nor {INDEX} (PyTorch .bin weights are not read)",
        dir.display()
    )))
}

/// `dir/name` parsed as JSON, or `None` when the file does not exist.
pub(crate) fn read_json(dir: &Path, name: &str) -> Result<Option<Value>, HfError> {
    let path = dir.join(name);
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path).map_err(|source| HfError::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|source| HfError::Json {
            path: path.display().to_string(),
            source,
        })
}
