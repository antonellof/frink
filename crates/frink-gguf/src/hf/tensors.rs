//! Which GGUF tensors a checkpoint becomes, with which dtype, and where
//! their bytes come from.
//!
//! The dtype rule is the converter's under `--outtype auto`
//! (`ModelBase.__init__` then `prepare_tensors`): the file type is the
//! dtype of the matrices, a 1-D tensor or a `*_norm.weight` becomes F32,
//! and every other tensor is written in the file type. A matrix already
//! in the file type is copied verbatim by the converter, so it is
//! served straight from the safetensors mmap here. A matrix in any
//! other dtype the converter would round, so this reader refuses it
//! rather than round differently.
//!
//! `LlamaModel` also reorders the rows of every `q_proj` and `k_proj`
//! (`undo_permute`, see [`permute_rows`]), and writes a generated
//! `rope_freqs` tensor for llama3 RoPE. Those cannot be served from the
//! mmap; they, and only they, are materialised next to the widened
//! tensors.
//!
//! The converter also forces F32 on a few tensor kinds whatever their
//! rank (`_tensor_requires_f32`: routers, position embeddings,
//! convolutions). No row in `super::arch::ARCHS` maps one; a row that
//! does must add it to the rule here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use frink_safetensors::SafetensorsDtype;
use memmap2::{Mmap, MmapMut};

use super::arch::{head_dim, is_skipped, map_tensor, HfArch};
use super::config::{Config, CONFIG};
use super::rope;
use super::{HfError, Weights};
use crate::{GgmlType, GgufFile, GgufValue, TensorInfo};

/// One GGUF tensor and where its bytes are.
struct Planned {
    gguf: String,
    /// GGUF order: the safetensors shape reversed.
    shape: Vec<u64>,
    source: Source,
}

enum Source {
    /// Verbatim: `file` (an index into [`Plan::files`]) holds the bytes
    /// at this absolute range, already in `dtype`.
    Mapped {
        file: usize,
        offset: u64,
        dtype: GgmlType,
    },
    /// A tensor the converter transforms: its rows permuted for RoPE
    /// (`permute`, the head count), then, if `widen`, a 16-bit float
    /// widened to F32. Both are exact.
    Build {
        file: usize,
        name: String,
        from: SafetensorsDtype,
        permute: Option<u32>,
        widen: bool,
    },
    /// A tensor the converter generates (`rope_freqs`), F32.
    Generated(Vec<f32>),
}

pub(crate) struct Plan<'w> {
    files: Vec<(&'w Path, &'w frink_safetensors::SafetensorsFile)>,
    tensors: Vec<Planned>,
    matrix_dtype: SafetensorsDtype,
    vocab_rows: u64,
}

pub(crate) fn plan<'w>(
    arch: &HfArch,
    config: &Config,
    weights: &'w Weights,
) -> Result<Plan<'w>, HfError> {
    let n_layer = config.find_u32(
        &["n_layers", "num_hidden_layers", "n_layer", "num_layers"],
        "the layer count",
    )?;
    let files = weights.files();
    let permute = arch
        .class
        .permutes_qk()
        .then(|| qk_heads(config))
        .transpose()?;
    let mut q_rows = None;

    // The file type: the one dtype every matrix shares. The converter
    // takes the first matrix it meets and rounds the rest to it; a
    // checkpoint that mixes matrix dtypes would be rounded, so it is
    // refused instead.
    let mut matrix_dtype: Option<(SafetensorsDtype, &str)> = None;
    for (_, file) in &files {
        for t in file.tensors.iter().filter(|t| t.shape.len() >= 2) {
            if is_skipped(&t.name) {
                continue;
            }
            match matrix_dtype {
                None => matrix_dtype = Some((t.dtype, t.name.as_str())),
                Some((d, first)) if d != t.dtype => {
                    return Err(HfError::Unsupported(format!(
                        "matrices of more than one dtype ('{first}' is {d:?}, '{}' is {:?}); \
                         the converter would round one to the other",
                        t.name, t.dtype
                    )))
                }
                Some(_) => {}
            }
        }
    }
    let (matrix_dtype, first) = matrix_dtype
        .ok_or_else(|| HfError::Unsupported("the checkpoint has no matrices".into()))?;
    if !matches!(matrix_dtype, SafetensorsDtype::BF16 | SafetensorsDtype::F16) {
        return Err(HfError::Unsupported(format!(
            "matrices are {matrix_dtype:?} ('{first}'); only BF16 and F16 checkpoints are read, \
             which the converter copies verbatim (it would round F32 to F16)"
        )));
    }

    let mut tensors = Vec::new();
    let mut vocab_rows = None;
    for (fi, (_, file)) in files.iter().enumerate() {
        for t in &file.tensors {
            if is_skipped(&t.name) {
                continue;
            }
            let gguf = map_tensor(arch, &t.name, n_layer).ok_or_else(|| {
                HfError::Unsupported(format!(
                    "tensor '{}' has no GGUF name for architecture '{}' (the converter \
                     could not map it either)",
                    t.name, arch.gguf
                ))
            })?;
            if gguf == "token_embd.weight" {
                vocab_rows = t.shape.first().map(|&r| r as u64);
            }
            let shape: Vec<u64> = t.shape.iter().rev().map(|&d| d as u64).collect();
            let to_f32 = t.shape.len() <= 1 || gguf.ends_with("_norm.weight");
            // `LlamaModel.modify_tensors` permutes `q_proj` with the head
            // count and `k_proj` with the key/value head count.
            let heads = match (&permute, base_of(&gguf)) {
                (Some((n_head, _)), "attn_q") => Some(*n_head),
                (Some((_, n_kv)), "attn_k") => Some(*n_kv),
                _ => None,
            };
            if let Some(h) = heads {
                let rows = t.shape.first().copied().unwrap_or(0) as u64;
                if rows == 0 || !rows.is_multiple_of(2 * h as u64) {
                    return Err(HfError::Invalid {
                        file: CONFIG,
                        key: "num_attention_heads|num_key_value_heads".into(),
                        value: h.to_string(),
                        why: "the converter reshapes q_proj/k_proj rows into (heads, 2, rows / \
                              heads / 2), which needs rows to be a positive multiple of \
                              2 * heads",
                    });
                }
                if base_of(&gguf) == "attn_q" {
                    q_rows = Some(rows);
                }
            }
            let mapped = |dtype| -> Result<Source, HfError> {
                let (_, range) = file.tensor_mapped_range(&t.name)?;
                Ok(Source::Mapped {
                    file: fi,
                    offset: range.start as u64,
                    dtype,
                })
            };
            let build = |from, widen| Source::Build {
                file: fi,
                name: t.name.clone(),
                from,
                permute: heads,
                widen,
            };
            let source = match (to_f32, t.dtype) {
                (true, SafetensorsDtype::F32) if heads.is_none() => mapped(GgmlType::F32)?,
                (true, d @ SafetensorsDtype::F32) => build(d, false),
                (true, d @ (SafetensorsDtype::BF16 | SafetensorsDtype::F16)) => build(d, true),
                (false, d) if d == matrix_dtype && heads.is_none() => mapped(ggml_of(d))?,
                (false, d) if d == matrix_dtype => build(d, false),
                (_, d) => {
                    return Err(HfError::Unsupported(format!(
                        "tensor '{}' is {d:?}, which the converter would not copy verbatim",
                        t.name
                    )))
                }
            };
            tensors.push(Planned {
                gguf,
                shape,
                source,
            });
        }
    }
    let vocab_rows = vocab_rows.ok_or_else(|| {
        HfError::Unsupported("the checkpoint has no token embedding (token_embd.weight)".into())
    })?;
    if let Some(p) = rope::read(config, arch.class.permutes_qk())?.llama3 {
        tensors.push(rope_freqs(arch, config, p, permute, q_rows)?);
    }
    Ok(Plan {
        files,
        tensors,
        matrix_dtype,
        vocab_rows,
    })
}

/// `blk.N.attn_q.weight` -> `attn_q`; `token_embd.weight` -> `token_embd`.
fn base_of(gguf: &str) -> &str {
    let stem = gguf
        .strip_suffix(".weight")
        .or_else(|| gguf.strip_suffix(".bias"))
        .unwrap_or(gguf);
    match stem.strip_prefix("blk.") {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, b)| b),
        None => stem,
    }
}

/// `LlamaModel.modify_tensors`' head counts: `find_hparam(["n_heads",
/// "num_attention_heads"])` for `q_proj`, and for `k_proj` the
/// key/value head count (its `permute` takes `n_head_kv` whenever it
/// differs from `n_head`).
fn qk_heads(config: &Config) -> Result<(u32, u32), HfError> {
    let n_head = config.find_u32(
        &["n_heads", "num_attention_heads"],
        "the attention head count",
    )?;
    let n_kv = config.find_u32(
        &["n_kv_heads", "num_key_value_heads"],
        "the key/value head count",
    )?;
    Ok((n_head, n_kv))
}

/// The generated `rope_freqs.weight`. Its length is half the head
/// width, a config value; the head width times the head count must be
/// the row count of `q_proj`, which the safetensors parser bounded by
/// the file's bytes, so a hostile `head_dim` is refused before it sizes
/// anything.
fn rope_freqs(
    arch: &HfArch,
    config: &Config,
    p: rope::Llama3,
    heads: Option<(u32, u32)>,
    q_rows: Option<u64>,
) -> Result<Planned, HfError> {
    let dim = head_dim(arch, config)?.expect("llama3 RoPE is read only for a Llama row");
    let n_head = heads.map(|(h, _)| h).expect("a Llama row permutes Q/K");
    if q_rows != Some(dim as u64 * n_head as u64) {
        return Err(HfError::Invalid {
            file: CONFIG,
            key: "head_dim".into(),
            value: dim.to_string(),
            why: "llama3 RoPE writes head_dim / 2 factors, and head_dim * num_attention_heads \
                  must be the row count of q_proj, which it is not",
        });
    }
    let theta = rope::read(config, true)?.theta;
    let values = rope::llama3_factors(theta, dim, p);
    Ok(Planned {
        gguf: "rope_freqs.weight".into(),
        shape: vec![values.len() as u64],
        source: Source::Generated(values),
    })
}

fn ggml_of(d: SafetensorsDtype) -> GgmlType {
    match d {
        SafetensorsDtype::F16 => GgmlType::F16,
        SafetensorsDtype::BF16 => GgmlType::BF16,
        other => unreachable!("plan admits only BF16 and F16 matrices, not {other:?}"),
    }
}

/// GGUF tensor data is 32-byte aligned by default; the widened tensors
/// keep that, so a kernel that assumes it is not surprised.
const ALIGN: usize = 32;

impl<'w> Plan<'w> {
    /// `general.file_type`: `MOSTLY_BF16` (32) or `MOSTLY_F16` (1), the
    /// `LlamaFileType` the converter's heuristic picks.
    pub(crate) fn file_type(&self) -> u32 {
        match self.matrix_dtype {
            SafetensorsDtype::BF16 => 32,
            _ => 1,
        }
    }

    /// Rows of the token embedding. Bounded by the bytes of the file
    /// that holds it (safetensors refuses a shape its span does not
    /// back), which is what makes it safe to size the vocabulary by.
    pub(crate) fn vocab_rows(&self) -> u64 {
        self.vocab_rows
    }

    /// The GGUF files: first a synthesized one holding all the metadata
    /// and the widened tensors, then one per safetensors file viewing
    /// that file's mmap in place.
    pub(crate) fn into_files(
        self,
        dir: &Path,
        meta: HashMap<String, GgufValue>,
    ) -> Result<(Vec<GgufFile>, Vec<PathBuf>), HfError> {
        // Materialised bytes: widened tensors (twice their source),
        // permuted ones (the size of their source) and generated ones
        // (bounded where they are planned). Each source span was checked
        // against its shape by the safetensors parser, so this total is
        // at most twice the checkpoint's own bytes plus padding and a
        // generated tensor no longer than a `q_proj`: a size derived
        // from the input, not one a header can choose.
        let mut built = Vec::new();
        let mut len = 0usize;
        for t in &self.tensors {
            let out = match &t.source {
                Source::Mapped { .. } => continue,
                Source::Build {
                    file, name, widen, ..
                } => {
                    let src = self.files[*file].1.tensor_bytes(name)?.len();
                    match widen {
                        true => (src / 2).checked_mul(4).ok_or_else(|| too_big(name))?,
                        false => src,
                    }
                }
                Source::Generated(v) => v.len() * 4,
            };
            let start = len.next_multiple_of(ALIGN);
            len = start.checked_add(out).ok_or_else(|| too_big(&t.gguf))?;
            built.push((start, out));
        }
        let mut anon = MmapMut::map_anon(len.max(1)).map_err(|source| HfError::Io {
            path: "anonymous mapping for converted tensors".into(),
            source,
        })?;
        let mut synth_tensors = Vec::new();
        let mut per_file: Vec<Vec<TensorInfo>> = vec![Vec::new(); self.files.len()];
        let mut starts = built.into_iter();
        for t in self.tensors {
            let (file, name, from, permute, widen) = match t.source {
                Source::Mapped {
                    file,
                    offset,
                    dtype,
                } => {
                    per_file[file].push(TensorInfo {
                        name: t.gguf,
                        shape: t.shape,
                        dtype,
                        offset,
                    });
                    continue;
                }
                Source::Generated(values) => {
                    let (start, out) = starts.next().expect("one span per built tensor");
                    let dst = &mut anon[start..start + out];
                    for (o, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
                        *o = v.to_le_bytes();
                    }
                    synth_tensors.push(TensorInfo {
                        name: t.gguf,
                        shape: t.shape,
                        dtype: GgmlType::F32,
                        offset: start as u64,
                    });
                    continue;
                }
                Source::Build {
                    file,
                    name,
                    from,
                    permute,
                    widen,
                } => (file, name, from, permute, widen),
            };
            let (start, out) = starts.next().expect("one span per built tensor");
            let src = self.files[file].1.tensor_bytes(&name)?;
            let rows = t.shape.last().copied().unwrap_or(1) as usize;
            let permuted;
            let src = match permute {
                Some(heads) => {
                    permuted = permute_rows(src, rows, heads as usize);
                    permuted.as_slice()
                }
                None => src,
            };
            let dst = &mut anon[start..start + out];
            let dtype = match widen {
                true => {
                    widen_into(from, src, dst);
                    GgmlType::F32
                }
                false => {
                    dst.copy_from_slice(src);
                    match from {
                        SafetensorsDtype::F32 => GgmlType::F32,
                        d => ggml_of(d),
                    }
                }
            };
            synth_tensors.push(TensorInfo {
                name: t.gguf,
                shape: t.shape,
                dtype,
                offset: start as u64,
            });
        }
        let anon: Mmap = anon.make_read_only().map_err(|source| HfError::Io {
            path: "anonymous mapping for converted tensors".into(),
            source,
        })?;

        // The synthesized file's "path" is the directory: a consumer
        // that does its own positional reads against a shard path (the
        // expert store) fails on it loudly instead of reading the wrong
        // bytes out of some real file.
        let mut shards = vec![GgufFile {
            version: 3,
            metadata: meta,
            tensors: synth_tensors,
            mmap: Arc::new(anon),
            data_start: 0,
        }];
        let mut paths = vec![dir.to_path_buf()];
        for ((path, file), tensors) in self.files.iter().zip(per_file) {
            let Some(first) = file.tensors.first() else {
                continue;
            };
            // Offsets are absolute file offsets (data_start 0), so the
            // ranges this view hands out are file ranges too, which is
            // what a positional-read consumer of `shard_paths` needs.
            let (mmap, _) = file.tensor_mapped_range(&first.name)?;
            shards.push(GgufFile {
                version: 3,
                metadata: HashMap::new(),
                tensors,
                mmap,
                data_start: 0,
            });
            paths.push(path.to_path_buf());
        }
        Ok((shards, paths))
    }
}

fn too_big(name: &str) -> HfError {
    HfError::Unsupported(format!(
        "tensor '{name}' widened to F32 does not fit in memory"
    ))
}

/// `LlamaModel.permute`: `w.reshape(heads, 2, rows / heads / 2,
/// ...).swapaxes(1, 2).reshape(w.shape)`. Within each head the first
/// half of the rows and the second half are interleaved: output row
/// `2i + j` of a head is input row `j * half + i`. A pure reordering of
/// whole rows, so it is the same bytes in any dtype. `src` is `rows`
/// rows of equal width (a 1-D bias is `rows` rows of one element); the
/// planner checked `rows` is a positive multiple of `2 * heads`.
pub(crate) fn permute_rows(src: &[u8], rows: usize, heads: usize) -> Vec<u8> {
    let width = src.len() / rows;
    let per_head = rows / heads;
    let half = per_head / 2;
    let mut out = Vec::with_capacity(src.len());
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let r = h * per_head + j * half + i;
                out.extend_from_slice(&src[r * width..(r + 1) * width]);
            }
        }
    }
    out
}

/// 16-bit floats to F32, the exact widening the converter's
/// `torch.Tensor.to(torch.float32)` performs.
fn widen_into(from: SafetensorsDtype, src: &[u8], dst: &mut [u8]) {
    let (pairs, _) = src.as_chunks::<2>();
    let (outs, _) = dst.as_chunks_mut::<4>();
    for (o, p) in outs.iter_mut().zip(pairs) {
        let bits = u16::from_le_bytes(*p);
        let f = match from {
            SafetensorsDtype::BF16 => f32::from_bits((bits as u32) << 16),
            _ => half::f16::from_bits(bits).to_f32(),
        };
        *o = f.to_le_bytes();
    }
}
