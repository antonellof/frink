//! The last layer's FFN on the output row alone (#838).
//!
//! llama.cpp's graphs gather the rows whose logits are wanted
//! (`inp_out_ids`) right after the last layer's attention
//! (`src/models/llama.cpp`, `il == n_layer - 1`), so that layer's FFN
//! runs on one row with the one-row kernels. A prompt whose last logits
//! alone are wanted gets the same here. Running the whole batch through
//! that FFN put a K-quant's last row inside a GEMM quad and Q4_1's on
//! the two-row body: a last-bit difference `frink parity` read as KL
//! ~3e-7 on pure Q4_K and Q4_1 Llama-3.2-1B.

use super::ffn_block::BranchInputs;

/// Whether the batch body may drop every row but the last before the
/// last layer's FFN. Only where nothing after it reads another row: no
/// tensor dump, no tap after the stack, no per-row side state.
#[derive(Debug, Clone, Copy)]
pub(super) struct OutputRowTrim(bool);

impl OutputRowTrim {
    /// `last_only`: the caller wants the last row's logits alone.
    /// `rows_independent`: nothing past the last layer's attention
    /// reads the other rows.
    pub(super) fn new(last_only: bool, rows_independent: bool) -> Self {
        Self(last_only && rows_independent)
    }

    /// What a fused Metal run is asked for, which drops the rows itself
    /// where it `ends_the_stack`.
    #[cfg(feature = "metal")]
    pub(super) fn outputs(self, ends_the_stack: bool) -> frink_metal::attn::OutputRows {
        match self.0 && ends_the_stack {
            true => frink_metal::attn::OutputRows::Last,
            false => frink_metal::attn::OutputRows::All,
        }
    }

    /// The batch size layer `l`'s FFN runs at: `batch_size`, or 1 after
    /// dropping every row of `hidden` but the last when `l` is the last
    /// layer and its FFN reads nothing but the residual.
    pub(super) fn apply(
        self,
        l: usize,
        n_layers: usize,
        inputs: &BranchInputs,
        hidden: &mut Vec<f32>,
        batch_size: usize,
    ) -> usize {
        if !(self.0 && l + 1 == n_layers && inputs.reads_only_the_residual()) {
            return batch_size;
        }
        let row = hidden.len() / batch_size;
        hidden.drain(..(batch_size - 1) * row);
        1
    }
}
