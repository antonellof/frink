//! `deepseek41` (DeepSeek-V4.1-Flash): `src/models/deepseek41.cpp` at the
//! pin (`752103e9`), as a text model on the host CPU.
//!
//! Upstream derives it from `deepseek4`, and so does frink: the engine is
//! [`super::deepseek4`]'s, and what V4.1 changes is data it reads from
//! here.
//!
//! | V4.1 | in the engine |
//! |---|---|
//! | one token or two to a block, no overlap, no `ape` | `compress::Geometry::plain` |
//! | blocks and selections shared between layers | `select::History` |
//! | the index key is projected from the pooled block | `attend::IndexKeys::Projected` |
//! | later indexers choose inside the candidate source's runs | `select::Candidates` |
//! | a sublayer is reduced with the previous one's gates | `Deepseek4Hparams::lagged_gates` |
//! | the last layers run only the end of a batch | `Deepseek4Hparams::tail_start` |
//! | weights over `sum + 1e-20` | `frink_moe::WeightNorm` |
//! | Engram | [`crate::engram`] |
//!
//! Evidence: `tests/deepseek41_graphs.rs` (libllama goldens at the pin)
//! and the oracle's `frink parity` rows for the `deepseek41*` fixtures.
//! No real checkpoint has been run. Plan: `docs/plans/deepseek4.md`.

use frink_gguf::{GgufValue, TensorSource};

use crate::engram::load::Kind;
use crate::engram::Dead;
use crate::loader::required::{opt_integers, refuse, req_u64};
use crate::loader::LoadError;
use crate::models::deepseek4::compress::Geometry;
use crate::models::deepseek4::select::{Candidates, History};

pub const DEEPSEEK41_ARCH: &str = "deepseek41";

/// Its Engram (`deepseek41.cpp:84-128,540-580`).
pub(super) const ENGRAM: Kind = Kind {
    arch: DEEPSEEK41_ARCH,
    dead: Dead::WithOlder,
    max_multipliers: Some(8),
    scaled: false,
};

fn no(why: impl Into<String>) -> LoadError {
    refuse(DEEPSEEK41_ARCH, why)
}

fn key(name: &str) -> String {
    format!("{DEEPSEEK41_ARCH}.{name}")
}

fn integers<T>(
    file: &impl TensorSource,
    name: &str,
    read: impl Fn(&GgufValue) -> Option<T>,
) -> Result<Option<Vec<T>>, LoadError> {
    opt_integers(file, DEEPSEEK41_ARCH, name, read)
}

fn counts(file: &impl TensorSource, name: &str) -> Result<Option<Vec<u64>>, LoadError> {
    integers(file, name, GgufValue::as_u64)
}

fn required<T>(name: &str, value: Option<T>) -> Result<T, LoadError> {
    value.ok_or_else(|| LoadError::MissingHparam(key(name)))
}

/// Who holds each layer's blocks and who chooses among them
/// (`deepseek41.cpp:29-66`): the latest source at or before it.
pub(super) fn histories(
    file: &impl TensorSource,
    ratios: &[u64],
) -> Result<Vec<Option<History>>, LoadError> {
    let sources = |name: &str| -> Result<Vec<usize>, LoadError> {
        let layers = required(name, counts(file, name)?)?;
        if let Some(il) = layers.iter().find(|&&il| il >= ratios.len() as u64) {
            return Err(no(format!(
                "`{}` names layer {il} of {}",
                key(name),
                ratios.len()
            )));
        }
        Ok(layers.into_iter().map(|il| il as usize).collect())
    };
    const ROWS: &str = "attention.kv_source_layers";
    const SELECT: &str = "attention.indexer.source_layers";
    let (row_sources, select_sources) = (sources(ROWS)?, sources(SELECT)?);
    let (mut rows, mut select) = (None, None);
    let mut out = Vec::with_capacity(ratios.len());
    for (il, &ratio) in ratios.iter().enumerate() {
        for (name, layers, latest) in [
            (ROWS, &row_sources, &mut rows),
            (SELECT, &select_sources, &mut select),
        ] {
            if layers.contains(&il) {
                if ratio == 0 {
                    return Err(no(format!(
                        "`{}` names layer {il}, whose compression ratio is 0",
                        key(name)
                    )));
                }
                *latest = Some(il);
            }
        }
        if ratio == 0 {
            out.push(None);
            continue;
        }
        if ratio > 2 {
            return Err(no(format!(
                "compression ratio {ratio} on layer {il}: only 0, 1 and 2 are defined \
                 (deepseek41.cpp:60)"
            )));
        }
        let matching = rows
            .zip(select)
            .filter(|&(r, s): &(usize, usize)| s >= r && ratios[r] == ratio && ratios[s] == ratio);
        let Some((rows, select)) = matching else {
            return Err(no(format!(
                "layer {il} has compression ratio {ratio} and no source of that ratio in \
                 `{}` and, at or after it, `{}`",
                key(ROWS),
                key(SELECT)
            )));
        };
        out.push(Some(History {
            geometry: Geometry::plain(ratio as usize),
            rows,
            select: Some(select),
        }));
    }
    Ok(out)
}

/// `attention.indexer.candidate_*` (`deepseek41.cpp:68-85`).
pub(super) fn candidates(
    file: &impl TensorSource,
    histories: &[Option<History>],
    top_k: usize,
) -> Result<Option<Candidates>, LoadError> {
    const SOURCE: &str = "attention.indexer.candidate_source_layer";
    let source = match file.metadata(&key(SOURCE)) {
        // Negative is upstream's "no candidate selection".
        None | Some(GgufValue::I32(..0)) | Some(GgufValue::I64(..0)) => return Ok(None),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| no(format!("`{}` is {v:?}", key(SOURCE))))? as usize,
    };
    let size = |name: &str| match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{}` = 0", key(name)))),
        v => Ok(v as usize),
    };
    let c = Candidates {
        source,
        top_blocks: size("attention.indexer.candidate_top_k_blocks")?,
        block: size("attention.indexer.candidate_block_size")?,
    };
    let chooses = |il: usize| {
        let own = histories.get(il).copied().flatten();
        own.filter(|h| h.select == Some(il))
    };
    let Some(from) = chooses(source) else {
        return Err(no(format!(
            "`{}` = {source} is not one of `attention.indexer.source_layers`",
            key(SOURCE)
        )));
    };
    let later: Vec<History> = (source + 1..histories.len()).filter_map(chooses).collect();
    if later.iter().any(|h| h.geometry != from.geometry) {
        return Err(no(format!(
            "an index source after `{}` = {source} has another compression ratio",
            key(SOURCE)
        )));
    }
    // The newest run can hold one row. With fewer candidates than
    // `top_k`, `ggml_top_k` fills up from rows that all score -inf, some
    // of them visible, in an order the C++ standard does not fix.
    let fewest = (c.top_blocks - 1).saturating_mul(c.block).saturating_add(1);
    if !later.is_empty() && fewest < top_k {
        return Err(no(format!(
            "`attention.indexer.candidate_top_k_blocks` = {} runs of \
             `candidate_block_size` = {} can hold only {fewest} rows, fewer than \
             `attention.indexer.top_k` = {top_k}: what llama.cpp attends to then is \
             unspecified",
            c.top_blocks, c.block
        )));
    }
    Ok(Some(c))
}

/// The first layer that runs only the end of a batch
/// (`prune_layer_id + 1` and `prune_enabled` in the graph): past the last
/// layer holding blocks, where neither the candidate source nor an Engram
/// layer follows.
pub(super) fn tail_start(
    histories: &[Option<History>],
    candidates: Option<&Candidates>,
    engram_layers: &[usize],
) -> Option<usize> {
    let holds = |(il, h): (usize, &Option<History>)| h.is_some_and(|h| h.rows == il);
    let last = (0..histories.len())
        .zip(histories)
        .rev()
        .find(|&l| holds(l))?
        .0;
    let tail = last + 1;
    let ready = candidates.is_none_or(|c| c.source < tail)
        && engram_layers.iter().all(|&il| il < tail)
        && tail < histories.len();
    ready.then_some(tail)
}

#[cfg(test)]
mod tests;
