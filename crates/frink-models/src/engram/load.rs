//! The Engram header and weights: the same keys and tensors in every file
//! that has them.

use frink_gguf::{GgufValue, ShardedGguf, TensorSource};

use super::{Engram, Hash, Site};
use crate::loader::required::{opt_integers, refuse, req_u64};
use crate::loader::LoadError;
use crate::models::deepseek4::hc::HC_MULT;
use crate::models::deepseek4::load::Reader;
use crate::row_table::RowTable;

/// `LLAMA_MAX_PLE_NGRAM` and `LLAMA_MAX_PLE_HEADS`: what upstream has
/// room for over all Engram layers.
const MAX_MULTIPLIERS: usize = 8;
const MAX_COLUMNS: usize = 64;

/// The Engram header: the layers, the hash and the table's row width.
pub(crate) struct EngramHeader {
    pub layers: Vec<usize>,
    hash: Hash,
    width: usize,
}

/// `ple.*` and `engram.*` (`deepseek41.cpp:84-128`), each bound upstream
/// throws on refused by the key that breaks it.
pub(crate) fn engram_header(
    file: &impl TensorSource,
    arch: &str,
    n_layer: usize,
) -> Result<Option<EngramHeader>, LoadError> {
    let no = |why: String| refuse(arch, why);
    let key = |name: &str| format!("{arch}.{name}");
    let counts = |name: &str| opt_integers(file, arch, name, GgufValue::as_u64);
    let layers = counts("ple.layers")?.unwrap_or_default();
    if layers.is_empty() {
        return Ok(None);
    }
    let ascending = layers.is_sorted_by(|a, b| a < b);
    if !ascending || layers.iter().any(|&il| il >= n_layer as u64) {
        return Err(no(format!(
            "`{}` = {layers:?} must ascend and stay below {n_layer} layers",
            key("ple.layers")
        )));
    }
    let count = |name: &str| match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{}` = 0", key(name)))),
        v => Ok(v as usize),
    };
    let missing = |name: &str| LoadError::MissingHparam(key(name));
    let array = |name: &str| counts(name)?.ok_or_else(|| missing(name));
    let n_gram = count("ple.ngram_size")?;
    let heads_per_ngram = count("ple.heads_per_ngram")?;
    let width = count("embedding_length_per_layer_input")?;
    if n_gram < 2 {
        return Err(no(format!(
            "`{}` = {n_gram}: the hash needs at least 2",
            key("ple.ngram_size")
        )));
    }
    let n = layers.len();
    let sized = |name: &str, per_layer: Option<usize>, max: usize| {
        let values = array(name)?;
        let want = per_layer.and_then(|p| p.checked_mul(n));
        if want != Some(values.len()) || values.len() > max {
            return Err(no(format!(
                "`{}` has {} entries; {n} Engram layers need {} and llama.cpp has room \
                 for {max}",
                key(name),
                values.len(),
                want.map_or("more than it can count".into(), |w| w.to_string()),
            )));
        }
        Ok(values)
    };
    let columns = (n_gram - 1).checked_mul(heads_per_ngram);
    let multipliers = sized("ple.layer_multipliers", Some(n_gram), MAX_MULTIPLIERS)?;
    let offsets = sized("ple.head_offsets", columns, MAX_COLUMNS)?;
    let buckets = sized("ple.head_vocab_sizes", columns, MAX_COLUMNS)?;
    for (i, (&offset, &bucket)) in offsets.iter().zip(&buckets).enumerate() {
        if bucket < 2 {
            return Err(no(format!(
                "`{}` entry {i} is {bucket}; a hash needs at least 2 buckets",
                key("ple.head_vocab_sizes")
            )));
        }
        // Row ids are int32 upstream.
        if offset
            .checked_add(bucket)
            .is_none_or(|end| end > i32::MAX as u64)
        {
            return Err(no(format!(
                "`{}` entry {i}: rows {offset} and the {bucket} after it pass the largest \
                 row id",
                key("ple.head_offsets")
            )));
        }
    }
    let token_map = opt_integers(file, arch, "engram.token_map", |v| match v {
        GgufValue::I32(t) => Some(*t),
        v => v.as_u64().and_then(|t| i32::try_from(t).ok()),
    })?;
    let token_map = token_map.ok_or_else(|| missing("engram.token_map"))?;
    let pad_id = req_u64(file, &key("engram.pad_token_id"))? as usize;
    if pad_id >= token_map.len() {
        return Err(no(format!(
            "`{}` = {pad_id} is outside the {}-entry `{}`",
            key("engram.pad_token_id"),
            token_map.len(),
            key("engram.token_map")
        )));
    }
    Ok(Some(EngramHeader {
        layers: layers.into_iter().map(|il| il as usize).collect(),
        hash: Hash {
            n_gram,
            heads_per_ngram,
            multipliers,
            // Both fit: their sum is below `i32::MAX`.
            buckets: buckets.into_iter().map(|b| b as u32).collect(),
            offsets: offsets.into_iter().map(|o| o as u32).collect(),
            token_map,
            pad_id,
        },
        width,
    }))
}

/// The Engram weights, and the table opened but not read.
pub(crate) fn load_engram(
    file: &ShardedGguf,
    arch: &str,
    header: EngramHeader,
    n_embd: usize,
) -> Result<Engram, LoadError> {
    let EngramHeader {
        layers,
        hash,
        width,
    } = header;
    let table = RowTable::open(file, arch, width, hash.n_rows())?;
    let sites = layers
        .into_iter()
        .map(|layer| {
            let r = Reader::block(file, layer);
            Ok(Site {
                layer,
                kv: r.mat(
                    "engram_kv",
                    &[hash.columns() * width, (HC_MULT + 1) * n_embd],
                )?,
                gate: r.vec("engram_gate", &[n_embd, HC_MULT])?,
            })
        })
        .collect::<Result<_, LoadError>>()?;
    Ok(Engram { hash, table, sites })
}
