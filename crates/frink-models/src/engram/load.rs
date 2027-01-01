//! The Engram header and weights: the same keys and tensors in every file
//! that has them.

use frink_gguf::{GgufValue, ShardedGguf, TensorSource};

use super::{Dead, Delta, Engram, Hash, Scaled, Site};
use crate::loader::required::{opt_integers, refuse, req_u64};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;
use crate::row_table::RowTable;

/// `LLAMA_MAX_PLE_HEADS`: what upstream has room for over all Engram layers
/// (`deepseek41.cpp:105`, `hy-v4-flash.cpp:177`).
const MAX_COLUMNS: usize = 64;

/// What an architecture's graph makes of the keys and tensors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kind {
    pub arch: &'static str,
    pub dead: Dead,
    /// The multipliers upstream has room for over all Engram layers, where
    /// it has a limit: `LLAMA_MAX_PLE_NGRAM` in `deepseek41.cpp:105`, whose
    /// multipliers go into a fixed array, and none in `hy-v4-flash.cpp:195`,
    /// which keeps them in a vector.
    pub max_multipliers: Option<usize>,
    /// Whether the file has [`Scaled`]'s tensors.
    pub scaled: bool,
}

/// The Engram header: the layers, the hash and the table's row width.
#[derive(Clone, Debug)]
pub(crate) struct EngramHeader {
    pub layers: Vec<usize>,
    hash: Hash,
    width: usize,
    kind: Kind,
}

/// `ple.*` and `engram.*` (`deepseek41.cpp:84-128`,
/// `hy-v4-flash.cpp:155-199`), each bound upstream throws on refused by the
/// key that breaks it.
pub(crate) fn engram_header(
    file: &impl TensorSource,
    kind: Kind,
    n_layer: usize,
) -> Result<Option<EngramHeader>, LoadError> {
    let arch = kind.arch;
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
    let sized = |name: &str, per_layer: Option<usize>, max: Option<usize>| {
        let values = array(name)?;
        let want = per_layer.and_then(|p| p.checked_mul(n));
        if want != Some(values.len()) || max.is_some_and(|max| values.len() > max) {
            return Err(no(format!(
                "`{}` has {} entries; {n} Engram layers need {}{}",
                key(name),
                values.len(),
                want.map_or("more than it can count".into(), |w| w.to_string()),
                max.map_or(String::new(), |max| {
                    format!(" and llama.cpp has room for {max}")
                }),
            )));
        }
        Ok(values)
    };
    let columns = (n_gram - 1).checked_mul(heads_per_ngram);
    let max_columns = Some(MAX_COLUMNS);
    let multipliers = sized("ple.layer_multipliers", Some(n_gram), kind.max_multipliers)?;
    let offsets = sized("ple.head_offsets", columns, max_columns)?;
    let buckets = sized("ple.head_vocab_sizes", columns, max_columns)?;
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
            dead: kind.dead,
        },
        width,
        kind,
    }))
}

/// The Engram weights over `streams` streams `n_embd` wide, and the table
/// opened but not read. `eps` is that of the norms.
pub(crate) fn load_engram(
    file: &ShardedGguf,
    header: EngramHeader,
    (streams, n_embd): (usize, usize),
    eps: f32,
) -> Result<Engram, LoadError> {
    let EngramHeader {
        layers,
        hash,
        width,
        kind,
    } = header;
    let table = RowTable::open(file, kind.arch, width, hash.n_rows())?;
    let sites = layers
        .into_iter()
        .map(|layer| {
            let r = Reader::block(file, layer);
            Ok(Site {
                layer,
                kv: r.mat(
                    "engram_kv",
                    &[hash.columns() * width, (streams + 1) * n_embd],
                )?,
                gate: r.vec("engram_gate", &[n_embd, streams])?.into(),
                delta: match kind.scaled {
                    false => Delta::Value,
                    true => {
                        let norm = r.vec("engram_lookup_norm", &[width, hash.columns()])?;
                        Delta::Scaled(Box::new(Scaled {
                            width,
                            lookup_norm: norm.into(),
                            bias: r.vec("engram_kv_b", &[n_embd, streams + 1])?.into(),
                            gamma: r.vec("engram_pre_gamma", &[n_embd])?.into(),
                            scale: r.vec("engram_hc_scale", &[n_embd, streams])?.into(),
                        }))
                    }
                },
            })
        })
        .collect::<Result<_, LoadError>>()?;
    Ok(Engram {
        hash,
        table,
        sites,
        eps,
    })
}
