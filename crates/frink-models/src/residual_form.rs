//! How a sublayer's output rejoins the residual stream.
//!
//! Every decoder here but one adds the branch to the stream,
//! `h = x + branch` (times `residual_scale` for Granite). `beam.cpp`
//! does not add: it mixes, scaling BOTH sides by a factor that depends
//! on how many adds came before.
//!
//! ```text
//!   // src/models/beam.cpp:109-113
//!   beam_residual_add(h, r, i) = h / sqrt(i) + r * sqrt((i - 1) / i)
//!
//!   ffn_inp = beam_residual_add(attn_branch, inpSA,   2 * (il + 1))      // :197-198
//!   l_out   = beam_residual_add(ffn_branch,  ffn_inp, 2 * (il + 1) + 1)  // :231
//! ```
//!
//! `i` counts the terms in the stream so far, the embedding being the
//! first: layer 0's attention is the second (`i = 2`), its FFN the
//! third, and so on. The two scales are each computed in `double` and
//! stored to `float` (`:110-111`), then `ggml_scale` multiplies each
//! side in f32 and `ggml_add` sums them; [`ResidualAdd`] holds exactly
//! those two floats.
//!
//! # Where it is applied
//!
//! At the one residual add, [`crate::scalar_multipliers::residual_add`],
//! which takes a [`ResidualAdd`] rather than a scalar. Every call site
//! obtains it from [`crate::ModelConfig::residual_add`] with the layer
//! index and the [`Sublayer`] it is closing, so a site cannot add a
//! branch without naming which add it is: the signature is the check
//! (ADR 0004), and a site that kept the plain sum does not compile.
//!
//! Every fused device launch (the Metal, CUDA and Vulkan stacks) adds
//! the branch to the stream inside its kernel with no uniform for a
//! stream scale, so `Decoder::metal_can_serve_scaled_layers` keeps a
//! model whose form is not [`ResidualForm::Sum`] on the host bodies,
//! the one fence every stack asks, and
//! [`ResidualForm::device_refusal`] names why.

/// Which residual arithmetic the graph uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidualForm {
    /// `h = x + branch`, the branch times `ModelConfig::residual_scale`
    /// where the file declares one.
    #[default]
    Sum,
    /// `h = branch / sqrt(i) + x * sqrt((i - 1) / i)`, `i` the add's
    /// position in the stream (`beam.cpp:109-113,197-198,231`).
    DepthScaled,
}

/// The two residual adds of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sublayer {
    /// The add after attention (or the layer's token mixer).
    Attention,
    /// The add after the FFN.
    Ffn,
}

/// One residual add's arithmetic: `hidden = branch * branch_scale +
/// hidden * stream_scale`, each `None` meaning the factor is 1 and is
/// not multiplied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualAdd {
    pub branch_scale: Option<f32>,
    pub stream_scale: Option<f32>,
}

impl ResidualAdd {
    /// `hidden += branch`.
    pub const PLAIN: Self = Self {
        branch_scale: None,
        stream_scale: None,
    };

    /// `hidden += scale * branch` (`residual_scale`).
    pub const fn scaled(scale: Option<f32>) -> Self {
        Self {
            branch_scale: scale,
            stream_scale: None,
        }
    }
}

impl ResidualForm {
    /// The add closing `site` of layer `layer`.
    ///
    /// `residual_scale` is the Granite multiplier, which only
    /// [`ResidualForm::Sum`] carries; no graph has both.
    pub fn add(self, residual_scale: Option<f32>, layer: usize, site: Sublayer) -> ResidualAdd {
        match self {
            ResidualForm::Sum => ResidualAdd::scaled(residual_scale),
            ResidualForm::DepthScaled => {
                debug_assert!(residual_scale.is_none(), "beam has no residual_scale");
                // `:197`: `i_attn = 2 * (il + 1)`; `:231`: `i_attn + 1`.
                let i = 2 * (layer + 1)
                    + match site {
                        Sublayer::Attention => 0,
                        Sublayer::Ffn => 1,
                    };
                let i = i as f64;
                // `:110-111`, in double, then stored to float.
                ResidualAdd {
                    branch_scale: Some((1.0 / i.sqrt()) as f32),
                    stream_scale: Some(((i - 1.0) / i).sqrt() as f32),
                }
            }
        }
    }

    /// Why no fused device stack serves this form, or `None` for the
    /// plain sum every stack folds into its kernels.
    pub fn device_refusal(self) -> Option<&'static str> {
        match self {
            ResidualForm::Sum => None,
            ResidualForm::DepthScaled => Some(
                "the depth-scaled residual (beam.cpp:109-113) scales the stream as well as \
                 the branch, and every fused device launch adds the branch to an unscaled \
                 stream; the host bodies serve it",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar_multipliers::residual_add;

    /// The scales are `beam.cpp:110-111`'s, at the first adds.
    #[test]
    fn the_depth_scales_are_beams() {
        let f = ResidualForm::DepthScaled;
        let a = f.add(None, 0, Sublayer::Attention);
        assert_eq!(a.branch_scale, Some((1.0 / 2f64.sqrt()) as f32));
        assert_eq!(a.stream_scale, Some(0.5f64.sqrt() as f32));
        let b = f.add(None, 0, Sublayer::Ffn);
        assert_eq!(b.branch_scale, Some((1.0 / 3f64.sqrt()) as f32));
        assert_eq!(b.stream_scale, Some((2.0f64 / 3.0).sqrt() as f32));
        let c = f.add(None, 3, Sublayer::Ffn);
        assert_eq!(c.branch_scale, Some((1.0 / 9f64.sqrt()) as f32));
        assert_eq!(c.stream_scale, Some((8.0f64 / 9.0).sqrt() as f32));
    }

    /// The add is `branch * hs + stream * rs` element by element, and
    /// the plain form is the old `+=`.
    #[test]
    fn residual_add_mixes_both_sides() {
        let add = ResidualForm::DepthScaled.add(None, 1, Sublayer::Attention);
        let (hs, rs) = (add.branch_scale.unwrap(), add.stream_scale.unwrap());
        let mut h = vec![1.0f32, -2.0, 3.0];
        residual_add(&mut h, &[4.0, 5.0, -6.0], add);
        assert_eq!(
            h,
            vec![4.0 * hs + rs, 5.0 * hs - 2.0 * rs, -6.0 * hs + 3.0 * rs]
        );

        let mut h = vec![1.0f32, 2.0];
        residual_add(
            &mut h,
            &[10.0, 20.0],
            ResidualForm::Sum.add(None, 5, Sublayer::Ffn),
        );
        assert_eq!(h, vec![11.0, 22.0]);
        let mut h = vec![1.0f32, 2.0];
        residual_add(
            &mut h,
            &[10.0, 20.0],
            ResidualForm::Sum.add(Some(0.5), 0, Sublayer::Ffn),
        );
        assert_eq!(h, vec![6.0, 12.0]);
    }

    #[test]
    fn only_the_sum_is_served_on_a_device() {
        assert_eq!(ResidualForm::Sum.device_refusal(), None);
        assert!(ResidualForm::DepthScaled
            .device_refusal()
            .is_some_and(|r| r.contains("beam.cpp:109-113")));
    }
}
