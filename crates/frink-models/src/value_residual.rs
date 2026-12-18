//! The VALUE RESIDUAL: every layer's V projected from a learned mix of
//! the layer's normed input and the token embeddings.
//!
//! `src/models/ricursive.cpp` at the pin, on a file whose layers carry
//! `blk.N.attn_vres_lambda.weight` (a `{1}` tensor, `TENSOR_NOT_REQUIRED`
//! at `:87`, in every layer or in none, `:103-105`):
//!
//! ```text
//! x0   = build_inp_embd(tok_embd)                 // :119-122, embedding_scale applied
//! mix  = sigmoid(lambda_il)                       // :151
//! v_in = x0 + (attn_norm(h) - x0) * mix           // :152, ggml_sub, ggml_mul, ggml_add
//! V    = wv · v_in                                 // :155
//! ```
//!
//! Q, K and the attention gate still read `attn_norm(h)` (`:145-146,185`);
//! only V moves. `x0` is the SAME tensor for every layer: the embedding
//! rows `Decoder::embed_token` returns, which carry the embedding scale
//! (`llama-graph.cpp`'s `build_inp_embd`).
//!
//! # Reach -- MEASURED
//!
//! `LLM_TENSOR_ATTN_VRES_LAMBDA` is created by one graph of the pin's,
//! `ricursive.cpp` (`git grep ATTN_VRES_LAMBDA src/models`), so the row
//! is one `Option<&str>` on `TensorFacts` (`value_residual`), stated in
//! `crate::models::ricursive`, and one `Option<f32>` per layer
//! (`AttnWeights::value_residual`, the raw lambda).
//!
//! # Where it lives
//!
//! The mix is applied in ONE place, `crate::value_experts::project_v_rows`,
//! which every host body (the row body, the batched prefill, the
//! multi-sequence body, the paged body) already takes V from. Each body
//! captures the embedding rows once, before layer 0
//! (`Decoder::value_residual_rows`), and hands them down. No fused
//! attention launch has a second input to V: the fused view refuses a
//! layer that carries a lambda, so `-ngl` keeps such a model on the host
//! bodies on every backend.

use frink_gguf::TensorSource;

use crate::loader::{load_f32_vec_optional, LoadError};

/// Layer `l`'s `attn_vres_lambda`, the raw learned scalar, where the
/// architecture's graph reads one (`lines`, `TensorFacts::value_residual`).
/// `None` for every other architecture, so the tensor stays UNREAD there
/// and is refused as such. Optional where read (`ricursive.cpp:87`); the
/// every-layer-or-none rule is the architecture's own load check.
pub fn load_lambda(
    file: &impl TensorSource,
    lines: Option<&str>,
    l: usize,
) -> Result<Option<f32>, LoadError> {
    let Some(lines) = lines else {
        return Ok(None);
    };
    let name = format!("blk.{l}.attn_vres_lambda.weight");
    match load_f32_vec_optional(file, &name)? {
        None => Ok(None),
        Some(v) if v.len() == 1 => Ok(Some(v[0])),
        Some(v) => Err(LoadError::UnsupportedFeature(
            name,
            format!("{} entries, expected 1 ({lines})", v.len()),
        )),
    }
}

/// `v_in = x0 + (normed - x0) * sigmoid(lambda)`, row for row over
/// `normed` and `x0` back to back, in ggml's order: the sigmoid of the
/// `{1}` tensor (`op_sigmoid`, `1 / (1 + expf(-x))`), then `ggml_sub`,
/// `ggml_mul` and `ggml_add`, each rounded to f32 (`ricursive.cpp:151-152`).
pub fn mix_rows(normed: &[f32], x0: &[f32], lambda: f32) -> Vec<f32> {
    assert_eq!(
        normed.len(),
        x0.len(),
        "the embedding rows are the normed rows' shape"
    );
    let mix = 1.0 / (1.0 + (-lambda).exp());
    normed
        .iter()
        .zip(x0)
        .map(|(&n, &e)| e + (n - e) * mix)
        .collect()
}

impl crate::decoder::Decoder {
    /// The embedding rows a value-residual model mixes into every layer's
    /// V, captured by a host body right after embedding and before layer
    /// 0 touches `hidden`: a copy of `hidden`, or `None` for a model
    /// whose layers carry no lambda. `ricursive.cpp:103-105` makes the
    /// lambda every layer's or none's, so layer 0 answers for the model.
    pub(crate) fn value_residual_rows(&self, hidden: &[f32]) -> Option<Vec<f32>> {
        self.layers
            .first()
            .is_some_and(|l| l.attn.value_residual.is_some())
            .then(|| hidden.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mix against the lerp it is: lambda's sigmoid weights the
    /// normed input, its complement the embedding. A sign slip
    /// (`sigmoid(-lambda)`) or the two inputs swapped answers otherwise
    /// for every lambda but 0.
    #[test]
    fn the_mix_is_a_lerp_from_the_embedding_toward_the_normed_input() {
        let normed = [1.0f32, -2.0, 0.5];
        let x0 = [0.25f32, 4.0, -1.0];
        for lambda in [-3.0f32, -0.7, 0.0, 1.3, 6.0] {
            let s = 1.0 / (1.0 + (-lambda).exp());
            let got = mix_rows(&normed, &x0, lambda);
            for i in 0..3 {
                let want = s * normed[i] + (1.0 - s) * x0[i];
                assert!((got[i] - want).abs() < 1e-6, "lambda {lambda}, [{i}]");
            }
        }
        // Saturated: all normed input, then all embedding.
        assert_eq!(mix_rows(&normed, &x0, 40.0), normed.to_vec());
        assert_eq!(mix_rows(&normed, &x0, -40.0), x0.to_vec());
    }

    #[test]
    fn a_lambda_is_read_only_where_the_graph_reads_one() {
        use crate::test_source::StubSource;
        let file = StubSource::with_tensors(&["blk.0.attn_vres_lambda.weight"]);
        // No row: the tensor is not read, and the loader's unread-tensor
        // audit refuses it.
        assert_eq!(load_lambda(&file, None, 0).expect("no row"), None);
        // Absent on a layer of a reading row: no mix there.
        assert_eq!(
            load_lambda(&file, Some("ricursive.cpp:87"), 1).expect("absent"),
            None
        );
    }
}
