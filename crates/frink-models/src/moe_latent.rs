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
//! # The norms on either side of the experts
//!
//! `src/models/muse-spark.cpp:162-188` runs the same shape with two more
//! sites, both in the latent width and both REQUIRED (`:70-71`):
//!
//! ```text
//! latent = rms_norm(ffn_latent_down · x) * ffn_pre_exp_norm     // :162,165, f_norm_rms_eps
//! out_e  = rms_norm(expert_e(latent) * ffn_post_exp_norm)       // :184, f_post_norm_eps
//! moe    = sum_e w_e * out_e                                    // llama-graph.cpp:2772-2789
//! ```
//!
//! The second is `build_moe_ffn`'s `post_exp_norm` argument: the WEIGHT
//! first, then a weightless RMS (`llama-graph.cpp:2772-2775`,
//! [`crate::post_norm::weight_then_norm`]), on each selected expert's
//! output BEFORE its router weight multiplies it. [`LatentNorms`] holds
//! the two weights and their epsilons; [`LatentProj::enter`] and
//! [`LatentProj::expert_out`] are the only places they are applied, so
//! the row body and the bucketed body cannot spell them differently.
//! `maion-coder` has neither ([`LatentProj::norms`] `None`).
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
    /// The norms on either side of the experts (module doc), `Some`
    /// exactly where the row states them (`MoeFacts::latent_norms`).
    pub norms: Option<LatentNorms>,
}

/// `ffn_pre_exp_norm` and `ffn_post_exp_norm` of one layer, each
/// `{latent}`, with the epsilon each site runs at.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentNorms {
    /// `blk.N.ffn_pre_exp_norm.weight`: `build_norm` on the experts'
    /// operand, RMS then the weight (`muse-spark.cpp:165`).
    pub operand: Vec<f32>,
    /// The model's RMS epsilon (`build_norm`).
    pub operand_eps: f32,
    /// `blk.N.ffn_post_exp_norm.weight`: the weight, then a weightless
    /// RMS, on each expert's output (`llama-graph.cpp:2772-2775`).
    pub expert_out: Vec<f32>,
    /// `f_post_norm_eps` (`muse-spark.cpp:184`).
    pub expert_out_eps: f32,
}

/// The epsilons a row with [`LatentNorms`] runs them at: the model's
/// RMS epsilon for the operand, its post-norm epsilon for each expert's
/// output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatentNormEps {
    pub operand: f32,
    pub expert_out: f32,
}

impl LatentProj {
    /// The width the experts run in.
    pub fn width(&self) -> usize {
        self.down.rows()
    }

    /// The experts' operand for `rows` rows of the routed input:
    /// `ffn_latent_down` of it, then `ffn_pre_exp_norm` where the layer
    /// has one.
    pub fn enter(&self, routed: &[f32], rows: usize) -> Vec<f32> {
        let latent = if rows == 1 {
            self.down.apply(routed)
        } else {
            self.down.apply_batch(routed, rows)
        };
        match &self.norms {
            None => latent,
            Some(n) => latent
                .chunks(self.width())
                .flat_map(|row| frink_core::matmul::rms_norm(row, &n.operand, n.operand_eps))
                .collect(),
        }
    }

    /// One expert's output row, in place: `ffn_post_exp_norm` where the
    /// layer has one, before the router weight multiplies it.
    pub fn expert_out(&self, out: &mut [f32]) {
        if let Some(n) = &self.norms {
            let normed = crate::post_norm::weight_then_norm(out, &n.expert_out, n.expert_out_eps);
            out.copy_from_slice(&normed);
        }
    }

    /// Layer `l`'s projections, both REQUIRED (`maion-coder.cpp:54,58`
    /// create them with flag 0), checked against the model's width and
    /// `latent`, the file's `moe_latent_size`; and the three expert
    /// tensors checked to read and write that width, which the generic
    /// loader never checks against `hidden_dim` either, so a wrong one
    /// would otherwise reach a matmul.
    ///
    /// `norm_eps` is `Some` on a row whose latent layers carry the two
    /// norms (`MoeFacts::latent_norms`): both are then REQUIRED and
    /// `latent` wide (`muse-spark.cpp:70-71`).
    pub fn load(
        file: &impl TensorSource,
        arch: &str,
        l: usize,
        hidden_dim: usize,
        latent: usize,
        norm_eps: Option<LatentNormEps>,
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
        let norms = match norm_eps {
            None => None,
            Some(eps) => {
                let vec = |suffix: &str| -> Result<Vec<f32>, LoadError> {
                    let name = format!("blk.{l}.{suffix}.weight");
                    if file.find_tensor(&name).is_none() {
                        return Err(refuse(format!(
                            "`{name}` is absent; muse-spark.cpp:70-71 creates it as REQUIRED"
                        )));
                    }
                    let v = crate::loader::load_f32_vec(file, &name)?;
                    if v.len() != latent {
                        return Err(refuse(format!(
                            "`{name}` has {} entries; it norms the latent width {latent} \
                             (muse-spark.cpp:70-71)",
                            v.len()
                        )));
                    }
                    Ok(v)
                };
                Some(LatentNorms {
                    operand: vec("ffn_pre_exp_norm")?,
                    operand_eps: eps.operand,
                    expert_out: vec("ffn_post_exp_norm")?,
                    expert_out_eps: eps.expert_out,
                })
            }
        };
        Ok(Self { down, up, norms })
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
        let got = LatentProj::load(&file([4, 2], [2, 4], 2), "maion-coder", 0, H, L, None)
            .expect("loads");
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
            let err = LatentProj::load(&f, "maion-coder", 0, H, L, None)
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
        let err = LatentProj::load(&f, "maion-coder", 0, H, L, None)
            .err()
            .expect("refused");
        assert!(
            format!("{err}").contains("blk.0.ffn_latent_up.weight` is absent"),
            "{err}"
        );
    }

    const EPS: LatentNormEps = LatentNormEps {
        operand: 0.1,
        expert_out: 0.5,
    };

    /// `muse-spark.cpp:70-71`: both norms REQUIRED and `latent` wide, read
    /// only where the row asks for them.
    #[test]
    fn the_expert_norms_load_where_the_row_states_them() {
        let with = |pre: u64, post: Option<u64>| {
            let f = file([4, 2], [2, 4], 2).with_f32_tensor(
                "blk.0.ffn_pre_exp_norm.weight",
                &[pre],
                &vec![2.0; pre as usize],
            );
            match post {
                Some(n) => f.with_f32_tensor(
                    "blk.0.ffn_post_exp_norm.weight",
                    &[n],
                    &vec![3.0; n as usize],
                ),
                None => f,
            }
        };
        let got =
            LatentProj::load(&with(2, Some(2)), "muse-spark", 0, H, L, Some(EPS)).expect("loads");
        let n = got.norms.as_ref().expect("stated");
        assert_eq!(
            (n.operand.as_slice(), n.operand_eps),
            (&[2.0, 2.0][..], 0.1)
        );
        assert_eq!(
            (n.expert_out.as_slice(), n.expert_out_eps),
            (&[3.0, 3.0][..], 0.5)
        );
        // A row that does not state them reads neither.
        let got = LatentProj::load(&with(2, Some(2)), "maion-coder", 0, H, L, None).expect("loads");
        assert!(got.norms.is_none());
        for (f, want) in [
            (with(2, None), "blk.0.ffn_post_exp_norm.weight` is absent"),
            (with(3, Some(2)), "ffn_pre_exp_norm.weight` has 3 entries"),
        ] {
            let err = LatentProj::load(&f, "muse-spark", 0, H, L, Some(EPS))
                .err()
                .expect("refused");
            assert!(format!("{err}").contains(want), "{err}");
        }
    }

    /// `enter` norms the projected operand, RMS then the weight, and
    /// `expert_out` the expert's output, the weight then RMS.
    #[test]
    fn the_norms_apply_in_their_two_orders() {
        let f = file([4, 2], [2, 4], 2)
            .with_f32_tensor("blk.0.ffn_pre_exp_norm.weight", &[2], &[1.0, 3.0])
            .with_f32_tensor("blk.0.ffn_post_exp_norm.weight", &[2], &[1.0, 3.0]);
        let p = LatentProj::load(&f, "muse-spark", 0, H, L, Some(EPS)).expect("loads");
        // `down` is all 0.5: every latent entry is 0.5 * sum(x).
        let x = [1.0f32, 1.0, 1.0, 1.0];
        let latent = p.enter(&x, 1);
        let rms = |v: &[f32], eps: f32| {
            let ms = v.iter().map(|a| a * a).sum::<f32>() / v.len() as f32;
            1.0 / (ms + eps).sqrt()
        };
        let s = rms(&[2.0, 2.0], 0.1);
        assert!((latent[0] - 2.0 * s).abs() < 1e-6 && (latent[1] - 6.0 * s).abs() < 1e-6);
        let mut out = [1.0f32, 1.0];
        p.expert_out(&mut out);
        let s = rms(&[1.0, 3.0], 0.5);
        assert!((out[0] - s).abs() < 1e-6 && (out[1] - 3.0 * s).abs() < 1e-6);
    }
}
