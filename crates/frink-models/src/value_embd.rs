//! The VALUE EMBEDDING: a second token table whose row, gated per KV
//! head, is added to every gated layer's V.
//!
//! `src/models/limite.cpp` at the pin:
//!
//! ```text
//! value_embd : {n_embd_v_gqa, n_vocab}, REQUIRED                 // :41
//! inp_ve = get_rows(value_embd, tokens) -> [head_dim, n_head_kv, T]   // :104-105
//! if layer.attn_ve_gate:                     // {n_embd, n_head_kv}, optional, :59
//!     gate = sigmoid(attn_ve_gate · attn_in) -> [1, n_head_kv, T]     // :167-168
//!     Vcur = Vcur + inp_ve * gate                                     // :170
//! ```
//!
//! After `build_qkv` (its bias and clamp) and before the weightless QK
//! norm and RoPE (`:174-180`). The table is looked up by token id, so an
//! embeddings input cannot reach it (`:103`, and `limite` does not
//! support a mixed batch): frink feeds tokens only.
//!
//! # Where it lives
//!
//! Every host body captures the step's rows of the table once, before
//! layer 0 ([`crate::decoder::Decoder::value_inputs`], with the value
//! residual's embedding rows, `crate::value_residual`), and hands them
//! down as [`ValueInputs`]. The add is in
//! `Decoder::apply_qkv_bias_and_clamp`, the one place every body biases
//! and clamps V, so no body can project V and skip it. The fused views
//! refuse a layer with a gate.

use frink_core::WeightMatrix;
use frink_gguf::TensorSource;

use crate::loader::{load_weight_matrix, LoadError};

/// `value_embd.weight` where the graph creates it (`lines`,
/// `TensorFacts::value_embd`): REQUIRED there, one `kv_width` row per
/// token of the vocabulary. `None` elsewhere, so the tensor is refused
/// as unread.
pub fn load_table(
    file: &impl TensorSource,
    arch: &str,
    lines: Option<&str>,
    kv_width: usize,
    n_vocab: usize,
) -> Result<Option<WeightMatrix>, LoadError> {
    let Some(lines) = lines else {
        return Ok(None);
    };
    let name = "value_embd.weight";
    let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
    if file.find_tensor(name).is_none() {
        return Err(refuse(format!(
            "`{name}` is absent; {lines} creates it REQUIRED"
        )));
    }
    let table = load_weight_matrix(file, name)?;
    if (table.rows(), table.cols()) != (n_vocab, kv_width) {
        return Err(refuse(format!(
            "`{name}` is {} rows of {}; {lines} creates it {{n_embd_v_gqa, n_vocab}} \
             ({n_vocab} rows of {kv_width})",
            table.rows(),
            table.cols()
        )));
    }
    Ok(Some(table))
}

/// Layer `l`'s `attn_ve_gate`, `{n_embd, n_head_kv}`, where the graph
/// reads one; optional there.
pub fn load_gate(
    file: &impl TensorSource,
    arch: &str,
    lines: Option<&str>,
    l: usize,
    n_kv_heads: usize,
    hidden_dim: usize,
) -> Result<Option<WeightMatrix>, LoadError> {
    let Some(lines) = lines else {
        return Ok(None);
    };
    let name = format!("blk.{l}.attn_ve_gate.weight");
    if file.find_tensor(&name).is_none() {
        return Ok(None);
    }
    let gate = load_weight_matrix(file, &name)?;
    if (gate.rows(), gate.cols()) != (n_kv_heads, hidden_dim) {
        return Err(LoadError::UnsupportedFeature(
            arch.to_string(),
            format!(
                "`{name}` is {} rows of {}; {lines} creates it {{n_embd, n_head_kv}} \
                 ({n_kv_heads} rows of {hidden_dim})",
                gate.rows(),
                gate.cols()
            ),
        ));
    }
    Ok(Some(gate))
}

/// `V += row * sigmoid(gate · normed)` per KV head, for `rows` rows:
/// `v` and `table_rows` are `[rows][n_kv_heads * head_dim]`, `normed`
/// the attention input the gate projects (`limite.cpp:167-170`).
pub fn add_gated_rows(
    gate: &WeightMatrix,
    normed: &[f32],
    v: &mut [f32],
    table_rows: &[f32],
    rows: usize,
    head_dim: usize,
) {
    debug_assert_eq!(v.len(), table_rows.len());
    let logits = if rows == 1 {
        gate.apply(normed)
    } else {
        gate.apply_batch(normed, rows)
    };
    let n_kv_heads = gate.rows();
    for ((v_row, e_row), g_row) in v
        .chunks_mut(n_kv_heads * head_dim)
        .zip(table_rows.chunks(n_kv_heads * head_dim))
        .zip(logits.chunks(n_kv_heads))
    {
        for ((v_head, e_head), &g) in v_row
            .chunks_mut(head_dim)
            .zip(e_row.chunks(head_dim))
            .zip(g_row)
        {
            // `ggml_sigmoid`, then `ggml_mul` (rounded) and `ggml_add`.
            let s = 1.0 / (1.0 + (-g).exp());
            for (v, e) in v_head.iter_mut().zip(e_head) {
                *v += e * s;
            }
        }
    }
}

/// What a host body captured before layer 0 for V to read besides the
/// normed row: the embedding rows of a value-residual model
/// (`crate::value_residual`) and the value-embedding rows of the
/// step's tokens. Each `None` for a model without it.
#[derive(Debug, Default)]
pub(crate) struct ValueInputRows {
    x0: Option<Vec<f32>>,
    table: Option<Vec<f32>>,
    /// Layer 0's V rows, which it leaves here for every later layer of the
    /// step (`crate::value_anchor`). Empty for every other model.
    anchor: std::sync::OnceLock<Vec<f32>>,
}

impl ValueInputRows {
    /// The borrowed form every attention body takes.
    pub(crate) fn view(&self) -> ValueInputs<'_> {
        ValueInputs {
            x0: self.x0.as_deref(),
            table: self.table.as_deref(),
            anchor: Some(&self.anchor),
        }
    }
}

/// [`ValueInputRows`], borrowed, for the step's rows in the body's
/// order.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ValueInputs<'a> {
    /// The embedding rows a value-residual layer mixes into V's input.
    pub x0: Option<&'a [f32]>,
    /// The value-embedding rows a gated layer adds to V.
    pub table: Option<&'a [f32]>,
    /// Where layer 0 leaves its V rows and the other layers read them.
    pub anchor: Option<&'a std::sync::OnceLock<Vec<f32>>>,
}

impl crate::decoder::Decoder {
    /// The rows V reads besides the normed row, for the step's `tokens`
    /// whose embeddings are `hidden`: captured by every host body right
    /// after embedding and before layer 0 touches `hidden`.
    pub(crate) fn value_inputs(&self, hidden: &[f32], tokens: &[usize]) -> ValueInputRows {
        ValueInputRows {
            x0: self.value_residual_rows(hidden),
            anchor: Default::default(),
            table: self
                .value_embd
                .as_ref()
                .map(|t| tokens.iter().flat_map(|&id| t.dequant_row(id)).collect()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each KV head's slice moves by its own gate: with gate rows that
    /// pick different channels of `normed`, a gate shared across heads,
    /// a missing sigmoid, or the row added ungated each answers
    /// otherwise.
    #[test]
    fn each_kv_head_adds_its_row_slice_scaled_by_its_own_sigmoid_gate() {
        let gate = WeightMatrix::F32(frink_core::tensor::Tensor::new(
            vec![1.0, 0.0, 0.0, -2.0],
            vec![2, 2],
        ));
        let normed = [0.5f32, 1.5];
        let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
        let table = [10.0f32, 20.0, 30.0, 40.0];
        add_gated_rows(&gate, &normed, &mut v, &table, 1, 2);
        let s0 = 1.0 / (1.0 + (-0.5f32).exp());
        let s1 = 1.0 / (1.0 + (3.0f32).exp());
        let want = [
            1.0 + 10.0 * s0,
            2.0 + 20.0 * s0,
            3.0 + 30.0 * s1,
            4.0 + 40.0 * s1,
        ];
        for (g, w) in v.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{v:?} vs {want:?}");
        }
    }
}
