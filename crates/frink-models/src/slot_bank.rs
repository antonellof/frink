//! A stacked 3-D weight held as one matrix per slice, and the slice a
//! row selects.
//!
//! Two graphs index a `{cols, rows, n}` tensor per token with
//! `ggml_mul_mat_id`: `k2-horizon`'s value experts
//! (`crate::value_experts`, `k2-horizon.cpp:184-186`, the experts a
//! router picks) and `graniteswitch`'s per-token LoRA
//! (`crate::adapter_switch`, `granite-switch.cpp:194-209`, the adapter
//! slot the router layer picks). What they share is this: the tensor is
//! split once at load into `n` contiguous [`WeightMatrix`] slices
//! (`crate::loader::split_expert_tensor`), each checked at the width the
//! graph creates it, and a row is multiplied by the slice it selected.
//! What selects the slice is each caller's own.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::loader::{split_expert_tensor, LoadError};

/// `n` matrices of one shape, from one stacked tensor.
pub struct SlotBank {
    pub slices: Vec<WeightMatrix>,
}

impl std::fmt::Debug for SlotBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotBank")
            .field("slices", &self.slices.len())
            .field("rows", &self.rows())
            .finish()
    }
}

impl SlotBank {
    /// `name`, a `{cols, rows, n}` tensor on disk, as `n` slices of
    /// `rows x cols`. `what` names the graph line that creates it, for
    /// the refusal of any other shape.
    pub fn load(
        file: &impl TensorSource,
        name: &str,
        n: usize,
        rows: usize,
        cols: usize,
        what: &str,
    ) -> Result<Self, LoadError> {
        let slices = split_expert_tensor(file, name, n)?;
        if let Some(m) = slices.iter().find(|m| m.rows() != rows || m.cols() != cols) {
            return Err(LoadError::UnsupportedFeature(
                name.to_string(),
                format!(
                    "{name}'s slices are {}x{}, not {{{cols}, {rows}}}; {what} creates it so",
                    m.cols(),
                    m.rows()
                ),
            ));
        }
        Ok(Self { slices })
    }

    pub fn len(&self) -> usize {
        self.slices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    /// The width every slice writes.
    pub fn rows(&self) -> usize {
        self.slices.first().map_or(0, WeightMatrix::rows)
    }

    /// Slice `slot` times `x`: one row of `ggml_mul_mat_id`.
    pub fn apply(&self, slot: usize, x: &[f32]) -> Vec<f32> {
        self.slices[slot].apply(x)
    }
}
