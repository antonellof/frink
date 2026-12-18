//! A routed-expert width PER LAYER: llama.cpp's `hparams.n_ff_exp(il)`.
//!
//! The common loader reads `{arch}.expert_feed_forward_length` only in
//! the graphs that ask for it, each with `get_key_or_arr` into
//! `n_ff_exp_arr` (`llama-hparams.cpp:74-80`), so the key may be a
//! scalar or an `n_layer_all`-long array. What the array MEANS depends
//! on who indexes it:
//!
//! - most graphs size every layer's experts from layer 0's entry
//!   (`hparams.n_ff_exp()`, e.g. `maple.cpp:27`), so a varying array
//!   loads its other layers at the wrong width and is refused by
//!   `ModelConfig::from_gguf`;
//! - `clover-moe.cpp:70` and `ergo.cpp:61` read `n_ff_exp(il)` in the
//!   tensor loader, and the graph takes its width from the tensors, so
//!   each layer's experts are as wide as its own entry
//!   (`MoeFacts::per_layer_expert_width`).
//!
//! For the second kind `ModelConfig::expert_ffn_per_layer` carries the
//! widths and `moe.expert_ffn_dim` the widest, for budgets. The host
//! bodies read each expert's width off its own matrices, so nothing in
//! them changes; what [`check_layer`] adds is the shape check
//! `create_tensor` makes upstream, so a file whose tensors disagree with
//! its key is refused, not run at the tensors' width. The fused device
//! stacks take one expert geometry for every layer and are fenced off
//! such a model (`Decoder::metal_can_serve_scaled_layers`); a per-layer
//! launch reads its own layer's matrices, as the host bodies do.

use frink_gguf::TensorSource;

use crate::loader::LoadError;

/// The routed expert tensors of layer `l` against the layer's width
/// `n_ff_exp`, as `create_tensor` checks them (`clover-moe.cpp:103-104`,
/// `ergo.cpp:66-67`): `ffn_{gate,up}_exps` `{n_embd, n_ff_exp, n_expert}`
/// and `ffn_down_exps` `{n_ff_exp, n_embd, n_expert}`, GGUF order. An
/// absent tensor is left to the loader that reads it.
pub fn check_layer(
    file: &impl TensorSource,
    arch: &str,
    l: usize,
    n_ff_exp: usize,
) -> Result<(), LoadError> {
    for (suffix, axis) in [
        ("ffn_gate_exps", 1),
        ("ffn_up_exps", 1),
        ("ffn_down_exps", 0),
    ] {
        let name = format!("blk.{l}.{suffix}.weight");
        let Some(info) = file.find_tensor(&name) else {
            continue;
        };
        let got = info.shape.get(axis).copied();
        if got != Some(n_ff_exp as u64) {
            return Err(LoadError::UnsupportedFeature(
                arch.to_string(),
                format!(
                    "`{name}` has shape {:?} but layer {l}'s expert_feed_forward_length entry \
                     is {n_ff_exp}; llama.cpp creates the layer's experts at its own entry \
                     (n_ff_exp(il)) and refuses the file",
                    info.shape
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgmlType;

    fn layer(ff: u64) -> StubSource {
        StubSource::default()
            .with_shape("blk.1.ffn_up_exps.weight", &[8, ff, 4], GgmlType::F32)
            .with_shape("blk.1.ffn_down_exps.weight", &[ff, 8, 4], GgmlType::F32)
    }

    /// A layer whose tensors carry its own entry loads; one whose
    /// tensors carry another width is refused by name, as `create_tensor`
    /// refuses it, instead of running at the tensors' width.
    #[test]
    fn each_layer_is_held_to_its_own_width() {
        assert!(check_layer(&layer(12), "clover_moe", 1, 12).is_ok());
        let err = check_layer(&layer(12), "clover_moe", 1, 16).expect_err("refused");
        let msg = format!("{err}");
        assert!(msg.contains("blk.1.ffn_up_exps.weight"), "{msg}");
        assert!(msg.contains("entry is 16"), "{msg}");
        // The down projection's width is its FIRST axis.
        let down_only = StubSource::default().with_shape(
            "blk.1.ffn_down_exps.weight",
            &[8, 12, 4],
            GgmlType::F32,
        );
        assert!(check_layer(&down_only, "ergo", 1, 12).is_err());
    }
}
