//! A latent MoE on the generic decoder: the routed experts run in a
//! narrower width than the residual stream.
//!
//! `src/models/maion-coder.cpp:118-130` at the pin:
//!
//! ```text
//! router_logits = ffn_gate_inp · x          // x = ffn_norm(h), FULL width
//! latent        = ffn_latent_down · x       // {n_embd, moe_latent_size}
//! moe           = build_moe_ffn(latent, ..., probs_in = router_logits)
//! out           = ffn_latent_up · moe       // {moe_latent_size, n_embd}
//! ```
//!
//! So the router reads the full-width normed input, the experts read
//! and write `moe_latent_size` wide (`:54-58`: `ffn_{gate,up}_exps`
//! `{latent, n_ff_exp, n_expert}`, `ffn_down_exps` `{n_ff_exp, latent,
//! n_expert}`), their weighted sum is taken in the latent width, and
//! `ffn_latent_up` brings it back. A shared expert, where a graph has
//! one (`nemotron-h.cpp:206-231`), reads the unprojected input and is
//! added after the projection back.
//!
//! [`LatentProj`] is the pair of projections on one routed layer
//! (`MoeWeights::latent`), and the host FFN bodies
//! (`Decoder::combine_ffn_outputs_for_position`, `Decoder::moe_ffn_batch`)
//! are the one place each is applied: both run the experts on
//! [`LatentProj::down`] of the routed operand and close with
//! [`LatentProj::up`] before any shared expert. With no latent the two
//! bodies are the code they were, operation for operation.
//!
//! No fused kernel has the two projections, so
//! `Decoder::metal_can_serve_scaled_layers` keeps a latent model off
//! every device stack (Metal, CUDA, Vulkan), and the per-layer Metal MoE
//! launches refuse a latent layer: `-ngl` runs it on the host bodies.
//!
//! `crate::latent_moe` is a different thing with a similar name: Kimi
//! K3's safetensors block, its own decoder, sigmoid routing and a norm
//! in the latent width.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::loader::LoadError;

/// The two projections of one latent MoE layer.
pub struct LatentProj {
    /// `blk.N.ffn_latent_down.weight`, `[latent, hidden_dim]`.
    pub down: WeightMatrix,
    /// `blk.N.ffn_latent_up.weight`, `[hidden_dim, latent]`.
    pub up: WeightMatrix,
}

impl LatentProj {
    /// The width the experts run in.
    pub fn width(&self) -> usize {
        self.down.rows()
    }

    /// Layer `l`'s projections, both REQUIRED (`maion-coder.cpp:54,58`
    /// create them with flag 0), checked against the model's width and
    /// `latent`, the file's `moe_latent_size`; and the three expert
    /// tensors checked to read and write that width, which the generic
    /// loader never checks against `hidden_dim` either, so a wrong one
    /// would otherwise reach a matmul.
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        l: usize,
        hidden_dim: usize,
        latent: usize,
    ) -> Result<Self, LoadError> {
        let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
        let load = |suffix: &str| {
            let name = format!("blk.{l}.{suffix}.weight");
            if file.find_tensor(&name).is_none() {
                return Err(refuse(format!(
                    "`{name}` is absent; a latent MoE layer creates it as REQUIRED \
                     (maion-coder.cpp:54,58)"
                )));
            }
            crate::loader::load_weight_matrix(file, &name)
        };
        let down = load("ffn_latent_down")?;
        let up = load("ffn_latent_up")?;
        let shape = |m: &WeightMatrix| (m.rows(), m.cols());
        if shape(&down) != (latent, hidden_dim) || shape(&up) != (hidden_dim, latent) {
            return Err(refuse(format!(
                "blk.{l}: ffn_latent_down is {:?} and ffn_latent_up {:?} (rows, cols); a \
                 latent width of {latent} over {hidden_dim} needs ({latent}, {hidden_dim}) and \
                 ({hidden_dim}, {latent})",
                shape(&down),
                shape(&up)
            )));
        }
        // ggml order, fastest first: `{latent, n_ff_exp, n_expert}` for
        // gate and up, `{n_ff_exp, latent, n_expert}` for down.
        for (suffix, axis) in [
            ("ffn_gate_exps", 0),
            ("ffn_up_exps", 0),
            ("ffn_down_exps", 1),
        ] {
            let name = format!("blk.{l}.{suffix}.weight");
            if let Some(info) = file.find_tensor(&name) {
                if info.shape.get(axis).map(|&d| d as usize) != Some(latent) {
                    return Err(refuse(format!(
                        "`{name}` has shape {:?}; on a latent MoE layer its axis {axis} is the \
                         latent width {latent} (maion-coder.cpp:55-57)",
                        info.shape
                    )));
                }
            }
        }
        Ok(Self { down, up })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgmlType;

    const H: usize = 4;
    const L: usize = 2;

    /// A one-layer file: the two projections at `(down, up)` ggml
    /// shapes, the experts at a latent width of `exp`.
    fn file(down: [u64; 2], up: [u64; 2], exp: u64) -> StubSource {
        let f32s = |n: u64| vec![0.5f32; n as usize];
        StubSource::default()
            .with_f32_tensor(
                "blk.0.ffn_latent_down.weight",
                &down,
                &f32s(down[0] * down[1]),
            )
            .with_f32_tensor("blk.0.ffn_latent_up.weight", &up, &f32s(up[0] * up[1]))
            .with_shape("blk.0.ffn_gate_exps.weight", &[exp, 3, 2], GgmlType::F32)
            .with_shape("blk.0.ffn_up_exps.weight", &[exp, 3, 2], GgmlType::F32)
            .with_shape("blk.0.ffn_down_exps.weight", &[3, exp, 2], GgmlType::F32)
    }

    #[test]
    fn a_well_shaped_layer_loads_at_its_latent_width() {
        let got =
            LatentProj::load(&file([4, 2], [2, 4], 2), "maion-coder", 0, H, L).expect("loads");
        assert_eq!(got.width(), L);
        assert_eq!((got.up.rows(), got.up.cols()), (H, L));
    }

    #[test]
    fn a_projection_or_an_expert_of_the_wrong_width_is_refused() {
        for (f, want) in [
            (file([4, 3], [2, 4], 2), "ffn_latent_down is (3, 4)"),
            (file([4, 2], [4, 2], 2), "and ffn_latent_up (2, 4)"),
            (
                file([4, 2], [2, 4], 4),
                "blk.0.ffn_gate_exps.weight` has shape",
            ),
        ] {
            let err = LatentProj::load(&f, "maion-coder", 0, H, L)
                .err()
                .expect("refused");
            assert!(format!("{err}").contains(want), "{err}");
        }
    }

    #[test]
    fn an_absent_projection_is_refused_by_name() {
        let f = StubSource::default().with_f32_tensor(
            "blk.0.ffn_latent_down.weight",
            &[4, 2],
            &[0.0; 8],
        );
        let err = LatentProj::load(&f, "maion-coder", 0, H, L)
            .err()
            .expect("refused");
        assert!(
            format!("{err}").contains("blk.0.ffn_latent_up.weight` is absent"),
            "{err}"
        );
    }
}
