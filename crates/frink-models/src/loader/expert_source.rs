//! Routed experts left on disk: the byte layout of one expert's three
//! matrices, the `ExpertSource` that reads them out of the GGUF shards
//! on demand, and the per-tensor specs it is built from.

use frink_core::expert_store::{ExpertKey, ExpertSource, RangeFile};
use frink_core::weight_matrix::quant_kind_for;
use frink_core::weight_matrix::{QuantKind, WeightBytes, WeightMatrix};
use frink_gguf::ShardedGguf;
use frink_moe::ExpertWeights;

use super::tensors::find_info;
use super::LoadError;
use crate::weight_scales::WeightScales;

/// One matrix's place inside a store-backed expert's combined byte
/// buffer (gate bytes, then up, then down, concatenated by
/// `GgufExpertSource::read_expert`).
#[derive(Debug, Clone, Copy)]
pub struct StoredMatrixSpec {
    pub offset: usize,
    pub len: usize,
    pub rows: usize,
    pub cols: usize,
    pub kind: QuantKind,
    /// What the expert's product is multiplied by
    /// (`crate::weight_scales`), which its buffer does not hold.
    pub scale: Option<f32>,
}

/// Byte-range layout of one store-backed routed expert.
#[derive(Debug, Clone, Copy)]
pub struct StoredExpertLayout {
    pub gate: StoredMatrixSpec,
    pub up: StoredMatrixSpec,
    pub down: StoredMatrixSpec,
}

impl StoredExpertLayout {
    /// The buffer one expert takes. The gate of an ungated expert is
    /// its `up` range over again and adds nothing.
    pub fn total_bytes(&self) -> usize {
        [self.gate, self.up, self.down]
            .iter()
            .map(|m| m.offset + m.len)
            .max()
            .unwrap_or(0)
    }

    /// Builds temporary zero-copy `WeightMatrix` views over a leased
    /// buffer. Each view's `WeightBytes::Shared` clone of the lease's
    /// `Arc` keeps the cache entry pinned for the view's lifetime.
    pub fn materialize(&self, lease: &frink_core::expert_store::ExpertLease) -> ExpertWeights {
        let mk = |spec: &StoredMatrixSpec| {
            let m = WeightMatrix::Quantized {
                data: WeightBytes::Shared {
                    buf: lease.shared_buf(),
                    range: spec.offset..spec.offset + spec.len,
                },
                rows: spec.rows,
                cols: spec.cols,
                kind: spec.kind,
            };
            match spec.scale {
                Some(scale) => m.scaled(scale),
                None => m,
            }
        };
        ExpertWeights {
            gate: mk(&self.gate),
            up: mk(&self.up),
            down: mk(&self.down),
        }
    }
}

/// [`ExpertSource`] over a (possibly sharded) GGUF checkpoint: each
/// expert's gate/up/down byte ranges are read positionally from the
/// owning shard file and concatenated ([`RangeFile`]), so a store miss
/// touches that expert's bytes and the blocks around their ends: no mmap
/// of the expert region, no copy of it in the file cache.
pub struct GgufExpertSource {
    pub(super) files: Vec<RangeFile>,
    /// (layer, expert) -> the three (file index, offset, len) segments
    /// in gate/up/down order.
    pub(super) segments: std::collections::HashMap<ExpertKey, [(usize, u64, usize); 3]>,
}

impl ExpertSource for GgufExpertSource {
    fn expert_len(&self, key: ExpertKey) -> Option<usize> {
        self.segments
            .get(&key)
            .map(|segs| segs.iter().map(|&(_, _, len)| len).sum())
    }

    fn read_expert(&self, key: ExpertKey) -> std::io::Result<Vec<u8>> {
        let segs = self
            .segments
            .get(&key)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, format!("{key:?}")))?;
        RangeFile::read_segments(&self.files, segs)
    }
}

/// Says `names` are streamed, once every one of a layer's tensors is:
/// Metal then leaves their pages out of the buffers it makes resident
/// (`frink_metal::weight_mmap`). A layer that falls back to resident
/// experts registers them instead. Nothing to do on other backends.
pub(crate) fn note_streamed(file: &ShardedGguf, names: &[&str]) -> Result<(), LoadError> {
    #[cfg(feature = "metal")]
    for name in names {
        let (mmap, range) = file.tensor_mapped_range(name)?;
        frink_metal::weight_mmap::note_streamed_tensor(&mmap, range);
    }
    #[cfg(not(feature = "metal"))]
    let _ = (file, names);
    Ok(())
}

/// Collects the per-expert `(file, offset, len)` segments and layout
/// for one packed 3D expert tensor -- the store-backed counterpart of
/// `split_expert_tensor`, sharing its shape/offset math. Only
/// quantized dtypes are supported (an F32/BF16 expert tensor keeps the
/// resident path; the store exists for the quantized multi-hundred-GB
/// case).
/// One packed 3D expert tensor's store-backed description: the owning
/// shard index, each expert's `(offset, len)` within that shard file,
/// the matrix spec shared by every expert's slice, and what is not
/// shared, each one's scale.
pub(super) struct StoredTensorSpecs {
    pub(super) shard: usize,
    pub(super) per_expert: Vec<(u64, usize)>,
    spec: StoredMatrixSpec,
    scales: WeightScales,
}

impl StoredTensorSpecs {
    pub(super) fn expert(&self, e: usize) -> StoredMatrixSpec {
        StoredMatrixSpec {
            scale: self.scales.of(e),
            ..self.spec
        }
    }

    /// The first and the second half of every expert's rows: the gate and
    /// the up projection of a fused `ffn_gate_up_exps`, as
    /// `build_moe_ffn` views them (`llama-graph.cpp:2740-2743`).
    pub(super) fn halves(self) -> [Self; 2] {
        assert!(
            self.spec.rows.is_multiple_of(2),
            "a gate and an up row each"
        );
        let len = self.spec.len / 2;
        [0, len].map(|from| Self {
            shard: self.shard,
            per_expert: self
                .per_expert
                .iter()
                .map(|&(at, _)| (at + from as u64, len))
                .collect(),
            spec: StoredMatrixSpec {
                len,
                rows: self.spec.rows / 2,
                ..self.spec
            },
            scales: self.scales.clone(),
        })
    }
}

/// Whether the store can hold `t` of an `arch` file: one of a layer's three
/// routed-expert tensors, quantized, or the gate and up in one tensor where
/// the engine reads it through the store
/// (`RoutedExperts::load_fused_layer`). The names are the ones the loaders
/// hand [`stored_expert_specs`], which decides by the same dtypes.
pub(crate) fn is_streamable_expert(arch: &str, t: &frink_gguf::TensorInfo) -> bool {
    let fused = [
        crate::models::zaya1::ZAYA1_ARCH,
        crate::models::metis16::METIS16_ARCH,
    ]
    .contains(&arch)
    .then_some("gate_up");
    ["gate", "up", "down"]
        .into_iter()
        .chain(fused)
        .any(|m| t.name.ends_with(&format!(".ffn_{m}_exps.weight")))
        && quant_kind_for(t.dtype).is_some()
}

pub(super) fn stored_expert_specs(
    file: &ShardedGguf,
    name: &str,
    n_experts: usize,
) -> Result<Option<StoredTensorSpecs>, LoadError> {
    let info = find_info(file, name)?;
    let [in_dim, out_dim, file_experts] = info.ne3().unwrap_or_default().map(|d| d as usize);
    if file_experts != n_experts {
        return Err(LoadError::ExpertCountMismatch(
            name.to_string(),
            file_experts,
            n_experts,
        ));
    }
    let Some(kind) = quant_kind_for(info.dtype) else {
        return Ok(None); // F32/BF16 (or unsupported): resident fallback
    };
    let shard = file
        .tensor_shard_index(name)
        .expect("find_info succeeded, shard index must exist");
    // The mmap range of a tensor within a GgufFile IS its byte offset
    // range within that shard file (the mmap covers the whole file).
    let (_, full_range) = file.tensor_mapped_range(name)?;
    let total_len = full_range.end - full_range.start;
    let bytes_per_expert = total_len / n_experts;
    let per_expert: Vec<(u64, usize)> = (0..n_experts)
        .map(|e| {
            (
                (full_range.start + e * bytes_per_expert) as u64,
                bytes_per_expert,
            )
        })
        .collect();
    let spec = StoredMatrixSpec {
        offset: 0, // caller assigns the position within the combined buffer
        len: bytes_per_expert,
        rows: out_dim,
        cols: in_dim,
        kind,
        scale: None, // `StoredTensorSpecs::expert`'s
    };
    Ok(Some(StoredTensorSpecs {
        shard,
        per_expert,
        spec,
        scales: WeightScales::read(file, name, info.dtype, n_experts)?,
    }))
}
