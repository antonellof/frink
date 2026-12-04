//! The norms around a branch that are not its pre-norm: the norm on
//! each branch's OUTPUT before its residual add, and a norm on the
//! attention heads before `wo`.
//!
//! Gemma-2's sandwich is `build_norm(branch, w)`, RMS then the weight,
//! and every post-normed graph on the generic path wrote it that way
//! until `muse-spark.cpp`, which writes the other two orders:
//!
//! ```text
//!   // src/models/muse-spark.cpp at ee467158
//!   cur = rms_norm(attn_heads, f_norm_rms_eps)              // :130-132, per head, no weight
//!   cur = wo · (cur * sigmoid(gate))                        // :135-140
//!   cur = rms_norm(cur, f_post_norm_eps)                    // :145, no weight
//!   ...
//!   cur = rms_norm(cur * ffn_post_norm, f_post_norm_eps)    // :191-192, weight FIRST
//! ```
//!
//! `rms(x * w)` is not `rms(x) * w`: the weight changes the mean square
//! it is divided by. So the form is a fact of the site
//! ([`PostNormForm`]) beside the weight the layer carries
//! (`AttnWeights::post_attn_norm` / `post_ffn_norm`), and every host
//! site applies the pair through [`PostNormForm::apply`], the one body.
//! The weight-first order is also `build_moe_ffn`'s `post_exp_norm` on
//! each expert's output (`llama-graph.cpp:2772-2775`,
//! `crate::moe_latent`), which shares [`weight_then_norm`].
//!
//! [`BlockNorms`] is the architecture's choice for the two sites and the
//! head norm, stated in its `crate::models` row (`NormFacts::
//! block_norms`) and carried on `ModelConfig::block_norms`. Every fused
//! device launch bakes the sandwich form into its kernel, so
//! `Decoder::metal_can_serve_scaled_layers` keeps any other on the host
//! bodies ([`BlockNorms::device_refusal`]).

use frink_core::matmul::rms_norm;

use crate::norm::rms_norm_no_params;

/// How one post-norm site combines the norm and its weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PostNormForm {
    /// `rms(x) * w` (`build_norm`), and nothing when the layer carries
    /// no weight there: every sandwich-normed graph but one.
    #[default]
    NormThenWeight,
    /// `rms(x)` with no weight at all (`muse-spark.cpp:145`).
    Weightless,
    /// `rms(x * w)`: the weight multiplies the branch BEFORE the norm
    /// (`muse-spark.cpp:191-192`).
    WeightThenNorm,
}

impl PostNormForm {
    /// The site applied to `x`, rows of `width`, with the layer's weight
    /// there (`None` when it carries none).
    ///
    /// # Panics
    ///
    /// On a [`Self::WeightThenNorm`] site without a weight, or a
    /// [`Self::Weightless`] one with a weight: the loader states the
    /// site's tensor from the same row and never builds either.
    pub fn apply(self, weight: Option<&[f32]>, x: Vec<f32>, width: usize, eps: f32) -> Vec<f32> {
        match (self, weight) {
            (Self::NormThenWeight, None) => x,
            (Self::NormThenWeight, Some(w)) => {
                debug_assert_eq!(w.len(), width);
                x.chunks(width)
                    .flat_map(|row| rms_norm(row, w, eps))
                    .collect()
            }
            (Self::Weightless, None) => x
                .chunks(width)
                .flat_map(|row| rms_norm_no_params(row, eps))
                .collect(),
            (Self::WeightThenNorm, Some(w)) => {
                debug_assert_eq!(w.len(), width);
                x.chunks(width)
                    .flat_map(|row| weight_then_norm(row, w, eps))
                    .collect()
            }
            (Self::Weightless, Some(_)) => {
                panic!("a weightless post-norm site was handed a weight")
            }
            (Self::WeightThenNorm, None) => {
                panic!("a weight-first post-norm site has no weight")
            }
        }
    }
}

/// `ggml_rms_norm(ggml_mul(x, w), eps)` over one row: the product
/// rounded to f32, then normed with no weight after.
pub fn weight_then_norm(row: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(row.len(), w.len());
    let scaled: Vec<f32> = row.iter().zip(w).map(|(a, b)| a * b).collect();
    rms_norm_no_params(&scaled, eps)
}

/// One architecture's norms around its branches, beyond the pre-norms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockNorms {
    /// The attention branch's output before the residual add.
    pub post_attn: PostNormForm,
    /// The FFN branch's output before the residual add.
    pub post_ffn: PostNormForm,
    /// A weightless RMS over each attention head's output, at the
    /// model's RMS epsilon, before the output gate and `wo`
    /// (`muse-spark.cpp:129-133`).
    pub attn_out_heads: bool,
}

impl BlockNorms {
    /// The sandwich as `build_norm` writes it, at both sites, and no
    /// head norm: every architecture but `muse-spark`.
    pub const SANDWICH: Self = Self {
        post_attn: PostNormForm::NormThenWeight,
        post_ffn: PostNormForm::NormThenWeight,
        attn_out_heads: false,
    };

    /// `muse-spark.cpp:129-133,145,191-192`.
    pub const MUSE_SPARK: Self = Self {
        post_attn: PostNormForm::Weightless,
        post_ffn: PostNormForm::WeightThenNorm,
        attn_out_heads: true,
    };

    /// Why no fused device stack serves these norms, or `None` for the
    /// sandwich every stack folds into its kernels.
    pub fn device_refusal(self) -> Option<&'static str> {
        (self != Self::SANDWICH).then_some(
            "the attention heads normed before wo, and a post-norm with no weight or with the \
             weight before the norm (muse-spark.cpp:129-133,145,191-192): every fused device \
             launch applies `rms(x) * w` at both post-norm sites and nothing before wo; the host \
             bodies serve them",
        )
    }
}

/// A weightless RMS over each `head_dim`-wide head of `x`, in place
/// (`muse-spark.cpp:130-132`: `ggml_rms_norm` over a `{n_embd_head,
/// n_head, n_tokens}` view).
pub fn norm_heads(x: &mut [f32], head_dim: usize, eps: f32) {
    debug_assert_eq!(x.len() % head_dim, 0);
    for head in x.chunks_mut(head_dim) {
        let scale = frink_core::matmul::rms_scale(head, eps);
        for v in head.iter_mut() {
            *v *= scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(x: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps as f64).sqrt();
        x.iter().map(|v| (*v as f64 * s) as f32).collect()
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    /// The three forms, row by row, against the arithmetic written out;
    /// and the two orders differ on a weight that is not uniform.
    #[test]
    fn the_three_forms_are_three_answers() {
        let x = vec![1.0f32, -2.0, 3.0, 0.5, 4.0, -1.0];
        let w = [0.5f32, 2.0, 1.5];
        let eps = 0.1;
        let want_ntw: Vec<f32> = x
            .chunks(3)
            .flat_map(|r| rms(r, eps).into_iter().zip(w).map(|(a, b)| a * b))
            .collect();
        let want_wtn: Vec<f32> = x
            .chunks(3)
            .flat_map(|r| {
                let s: Vec<f32> = r.iter().zip(w).map(|(a, b)| a * b).collect();
                rms(&s, eps)
            })
            .collect();
        let want_wl: Vec<f32> = x.chunks(3).flat_map(|r| rms(r, eps)).collect();
        let ntw = PostNormForm::NormThenWeight.apply(Some(&w), x.clone(), 3, eps);
        let wtn = PostNormForm::WeightThenNorm.apply(Some(&w), x.clone(), 3, eps);
        let wl = PostNormForm::Weightless.apply(None, x.clone(), 3, eps);
        assert!(close(&ntw, &want_ntw), "{ntw:?}");
        assert!(close(&wtn, &want_wtn), "{wtn:?}");
        assert!(close(&wl, &want_wl), "{wl:?}");
        assert!(
            !close(&ntw, &wtn),
            "the two orders agree on a non-uniform weight"
        );
        // No weight at a sandwich site: no norm.
        assert_eq!(
            PostNormForm::NormThenWeight.apply(None, x.clone(), 3, eps),
            x
        );
    }

    #[test]
    fn each_head_is_normed_on_its_own() {
        let mut x = vec![3.0f32, 4.0, 0.0, 2.0];
        norm_heads(&mut x, 2, 0.0);
        assert!(close(&x[..2], &rms(&[3.0, 4.0], 0.0)));
        assert!(close(&x[2..], &rms(&[0.0, 2.0], 0.0)));
    }

    #[test]
    fn only_the_sandwich_is_served_on_a_device() {
        assert_eq!(BlockNorms::default(), BlockNorms::SANDWICH);
        assert_eq!(BlockNorms::SANDWICH.device_refusal(), None);
        assert!(BlockNorms::MUSE_SPARK
            .device_refusal()
            .is_some_and(|r| r.contains("muse-spark.cpp")));
    }
}
