//! A `TensorSource` for unit tests that answers only "does this tensor
//! exist" and "what is this key": no bytes behind it.
//!
//! Five modules had each written their own copy of this stub (a
//! names-only one in `parallel_dense_ffn`, metadata-only ones in
//! `swa_layers`, `mtp_blocks`, `act_layers`, `tokenizer`), which is the
//! repo's dominant bug shape in miniature even in test code. New tests
//! use this one; the old copies move here as their modules are next
//! touched. A tensor added with [`StubSource::with_f32_tensor`] has
//! bytes behind it too, for a loader test that reads a small matrix.

use std::sync::Arc;

use frink_gguf::{GgmlType, GgufError, GgufValue, MmapHandle, TensorInfo, TensorSource};

/// Tensor names and metadata, and the bytes of any f32 tensor added
/// with them.
#[derive(Default)]
pub(crate) struct StubSource {
    tensors: Vec<TensorInfo>,
    metadata: Vec<(String, GgufValue)>,
    bytes: Vec<(String, Vec<u8>)>,
}

impl StubSource {
    /// A file holding exactly these tensor names and no metadata.
    pub(crate) fn with_tensors(names: &[&str]) -> Self {
        Self {
            tensors: names
                .iter()
                .map(|n| TensorInfo {
                    name: (*n).to_string(),
                    shape: Vec::new(),
                    dtype: GgmlType::F32,
                    offset: 0,
                })
                .collect(),
            metadata: Vec::new(),
            bytes: Vec::new(),
        }
    }

    /// Adds one tensor with a shape (ggml order, fastest first) and no
    /// bytes.
    pub(crate) fn with_shape(mut self, name: &str, shape: &[u64], dtype: GgmlType) -> Self {
        self.tensors.push(TensorInfo {
            name: name.to_string(),
            shape: shape.to_vec(),
            dtype,
            offset: 0,
        });
        self
    }

    /// Adds one f32 tensor with its shape (ggml order) and its values.
    pub(crate) fn with_f32_tensor(mut self, name: &str, shape: &[u64], values: &[f32]) -> Self {
        assert_eq!(
            shape.iter().product::<u64>() as usize,
            values.len(),
            "{name}: the shape and the values agree"
        );
        self.bytes.push((
            name.to_string(),
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        self.with_shape(name, shape, GgmlType::F32)
    }

    /// Adds one metadata key.
    pub(crate) fn with_key(mut self, key: &str, value: GgufValue) -> Self {
        self.metadata.push((key.to_string(), value));
        self
    }
}

impl TensorSource for StubSource {
    fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        self.bytes
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.as_slice())
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))
    }
    fn tensor_mapped_range(
        &self,
        name: &str,
    ) -> Result<(Arc<MmapHandle>, std::ops::Range<usize>), GgufError> {
        Err(GgufError::TensorNotFound(name.to_string()))
    }
}
