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
//! The converter also forces F32 on a few tensor kinds whatever their
//! rank (`_tensor_requires_f32`: routers, position embeddings,
//! convolutions). No row in `super::arch::ARCHS` maps one; a row that
//! does must add it to the rule here.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use frink_safetensors::SafetensorsDtype;
use memmap2::{Mmap, MmapMut};

use super::arch::{is_skipped, map_tensor, HfArch};
use super::config::Config;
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
    /// A 16-bit float tensor the converter widens to F32. Exact.
    Widen {
        file: usize,
        name: String,
        from: SafetensorsDtype,
    },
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
            let mapped = |dtype| -> Result<Source, HfError> {
                let (_, range) = file.tensor_mapped_range(&t.name)?;
                Ok(Source::Mapped {
                    file: fi,
                    offset: range.start as u64,
                    dtype,
                })
            };
            let source = match (to_f32, t.dtype) {
                (true, SafetensorsDtype::F32) => mapped(GgmlType::F32)?,
                (true, d @ (SafetensorsDtype::BF16 | SafetensorsDtype::F16)) => Source::Widen {
                    file: fi,
                    name: t.name.clone(),
                    from: d,
                },
                (false, d) if d == matrix_dtype => mapped(ggml_of(d))?,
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
    Ok(Plan {
        files,
        tensors,
        matrix_dtype,
        vocab_rows,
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
        // Widened bytes. Each source span was checked against its shape
        // by the safetensors parser, so this total is at most twice the
        // checkpoint's own bytes plus padding: a size derived from the
        // input, not one a header can choose.
        let mut widened = Vec::new();
        let mut len = 0usize;
        for t in &self.tensors {
            if let Source::Widen { file, name, .. } = &t.source {
                let src = self.files[*file].1.tensor_bytes(name)?;
                let out = (src.len() / 2)
                    .checked_mul(4)
                    .ok_or_else(|| too_big(name))?;
                let start = len.next_multiple_of(ALIGN);
                len = start.checked_add(out).ok_or_else(|| too_big(name))?;
                widened.push((t.gguf.clone(), start));
            }
        }
        let mut anon = MmapMut::map_anon(len.max(1)).map_err(|source| HfError::Io {
            path: "anonymous mapping for widened tensors".into(),
            source,
        })?;
        let mut synth_tensors = Vec::new();
        let mut per_file: Vec<Vec<TensorInfo>> = vec![Vec::new(); self.files.len()];
        let mut starts = widened.into_iter();
        for t in self.tensors {
            match t.source {
                Source::Widen { file, name, from } => {
                    let (_, start) = starts.next().expect("one start per widened tensor");
                    let src = self.files[file].1.tensor_bytes(&name)?;
                    let dst = &mut anon[start..start + src.len() / 2 * 4];
                    widen(from, src, dst);
                    synth_tensors.push(TensorInfo {
                        name: t.gguf,
                        shape: t.shape,
                        dtype: GgmlType::F32,
                        offset: start as u64,
                    });
                }
                Source::Mapped {
                    file,
                    offset,
                    dtype,
                } => per_file[file].push(TensorInfo {
                    name: t.gguf,
                    shape: t.shape,
                    dtype,
                    offset,
                }),
            }
        }
        let anon: Mmap = anon.make_read_only().map_err(|source| HfError::Io {
            path: "anonymous mapping for widened tensors".into(),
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

/// 16-bit floats to F32, the exact widening the converter's
/// `torch.Tensor.to(torch.float32)` performs.
fn widen(from: SafetensorsDtype, src: &[u8], dst: &mut [u8]) {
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
