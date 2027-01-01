//! How a sublayer's output rejoins the residual stream.
//!
//! Every decoder here but three adds the branch to the stream,
//! `h = x + branch` (times `residual_scale` for Granite). `beam.cpp`
//! does not add: it mixes, scaling BOTH sides by a factor that depends
//! on how many adds came before. `muse-spark.cpp` mixes too, by a
//! learned weight per channel on each side, and `ergo.cpp` by a learned
//! weight per channel on the stream alone.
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
//! ```text
//!   // src/models/muse-spark.cpp:153-155,195-197
//!   ffn_inp = inpSA   * attn_resid_alpha + attn_branch * attn_resid_beta
//!   l_out   = ffn_inp * ffn_resid_alpha  + ffn_branch  * ffn_resid_beta
//! ```
//!
//! Each of the four is a `{n_embd}` tensor of the layer (`:54-60`,
//! [`ResidualGates`]), the converter's resolution of a learned gate
//! (`conversion/muse_spark.py:125-140`): the stream and the branch are
//! each multiplied by their vector in f32 (`ggml_mul`) and the two
//! products summed, so [`ResidualAdd`] borrows the pair for the add it
//! closes.
//!
//! ```text
//!   // src/models/ergo.cpp:133,180
//!   ffn_inp = attn_branch + inpSA   * attn_resid_scale
//!   l_out   = ffn_branch  + ffn_inp * ffn_resid_scale
//! ```
//!
//! The two `{n_embd}` tensors (`:45,55`) are the converter's resolution
//! of the same kind of learned gate (`conversion/ergo.py`, the residual
//! gate's `sigmoid(w)` merged into the post norm and the rest into the
//! scale): [`ResidualForm::StreamScaled`] is `PerChannel` with no branch
//! vector, so [`ResidualGates`] carries the branch side as an `Option`
//! and the add skips its multiply rather than multiplying by ones.
//!
//! ```text
//!   // src/models/limite.cpp:224,240
//!   ffn_inp = resid   * attn_resid_scale + attn_branch
//!   l_out   = ffn_inp * ffn_resid_scale  + ffn_branch
//! ```
//!
//! The same add with a `{1}` scale per site (`:62-63`), which `ggml_mul`
//! broadcasts over the row: [`ScaleWidth::Scalar`], loaded as the one
//! value repeated over the row so the add is the per-channel one
//! ([`ResidualGates`]), element for element the same product.
//!
//! # Where it is applied
//!
//! At the one residual add, [`crate::scalar_multipliers::residual_add`],
//! which takes a [`ResidualAdd`] rather than a scalar. Every call site
//! obtains it from [`crate::ModelConfig::residual_add`] with the layer
//! index, the [`Sublayer`] it is closing and the layer's
//! [`ResidualGates`], so a site cannot add a branch without naming
//! which add it is: the signature is the check (ADR 0004), and a site
//! that kept the plain sum does not compile.
//!
//! Every fused device launch (the Metal, CUDA and Vulkan stacks) adds
//! the branch to the stream inside its kernel with no uniform for a
//! stream scale, but Metal's two for the recurrent models
//! (`frink_metal::residual`), which serve Quark's.
//! [`ResidualForm::device_refusal`] is the one answer every stack's fence
//! asks, and names why the others stay on the host.

/// Which residual arithmetic the graph uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidualForm {
    /// `h = x + branch`, the branch times `ModelConfig::residual_scale`
    /// where the file declares one.
    #[default]
    Sum,
    /// `h = branch / sqrt(i) + x * sqrt((i - 1) / i)`, `i` the add's
    /// position in the stream (`beam.cpp:109-113,197-198,231`,
    /// `quark.cpp:178-179,223,239`).
    DepthScaled(ScaleSteps),
    /// `h = x * alpha + branch * beta`, `alpha` and `beta` the layer's
    /// learned `{n_embd}` vectors for the add ([`ResidualGates`],
    /// `muse-spark.cpp:54-60,153-155,195-197`).
    PerChannel,
    /// `h = x * scale + branch`, `scale` the layer's learned vector for
    /// the add ([`ResidualGates`] with no branch vectors): `{n_embd}`
    /// (`ergo.cpp:45,55,133,180`) or `{1}` (`limite.cpp:62-63,224,240`).
    StreamScaled(ScaleWidth),
}

/// The precision a [`ResidualForm::DepthScaled`] graph computes its two
/// scales in. The answers part in the last bit at 158 of the first 398
/// scales, the first at the add of position 6.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleSteps {
    /// `double`, stored to `float` at the end (`beam.cpp:110-111`).
    Double,
    /// Every step in `float`: `sqrtf((n - 1.0f) / n)` and
    /// `1.0f / sqrtf(n)` (`quark.cpp:178-179,223,239`).
    Single,
}

impl ScaleSteps {
    /// `(1 / sqrt(i), sqrt((i - 1) / i))`: the branch's scale and the
    /// stream's.
    fn scales(self, i: usize) -> (f32, f32) {
        match self {
            ScaleSteps::Double => {
                let i = i as f64;
                ((1.0 / i.sqrt()) as f32, ((i - 1.0) / i).sqrt() as f32)
            }
            ScaleSteps::Single => {
                let i = i as f32;
                (1.0 / i.sqrt(), ((i - 1.0) / i).sqrt())
            }
        }
    }
}

/// How wide a [`ResidualForm::StreamScaled`] scale is on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleWidth {
    /// `{n_embd}`, one per channel (`ergo.cpp:45,55`).
    Channel,
    /// `{1}`, broadcast over the row (`limite.cpp:62-63`).
    Scalar,
}

/// The per-channel vectors of one [`ResidualForm::PerChannel`] or
/// [`ResidualForm::StreamScaled`] layer, each `{n_embd}`, all created
/// with flag 0: `blk.N.{attn,ffn}_resid_{alpha,beta}.weight`
/// (`muse-spark.cpp:54-60`), or `blk.N.{attn,ffn}_resid_scale.weight`
/// as the stream's with no branch vector (`ergo.cpp:45,55`).
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualGates {
    pub attn_alpha: Vec<f32>,
    /// `None` on a [`ResidualForm::StreamScaled`] layer: the branch is
    /// added as it is.
    pub attn_beta: Option<Vec<f32>>,
    pub ffn_alpha: Vec<f32>,
    pub ffn_beta: Option<Vec<f32>>,
}

impl ResidualGates {
    /// Layer `l`'s vectors, each REQUIRED and `hidden_dim` long; `None`
    /// for every form but [`ResidualForm::PerChannel`] and
    /// [`ResidualForm::StreamScaled`], which read none of them.
    pub fn load(
        form: ResidualForm,
        file: &impl frink_gguf::TensorSource,
        arch: &str,
        l: usize,
        hidden_dim: usize,
    ) -> Result<Option<Self>, crate::loader::LoadError> {
        let (source, scalar) = match form {
            ResidualForm::PerChannel => ("muse-spark.cpp:54-60", false),
            ResidualForm::StreamScaled(ScaleWidth::Channel) => ("ergo.cpp:45,55", false),
            ResidualForm::StreamScaled(ScaleWidth::Scalar) => ("limite.cpp:62-63", true),
            ResidualForm::Sum | ResidualForm::DepthScaled(_) => return Ok(None),
        };
        let refuse =
            |why: String| crate::loader::LoadError::UnsupportedFeature(arch.to_string(), why);
        let load = |suffix: &str| -> Result<Vec<f32>, crate::loader::LoadError> {
            let name = format!("blk.{l}.{suffix}.weight");
            if file.find_tensor(&name).is_none() {
                return Err(refuse(format!(
                    "`{name}` is absent; {source} creates it as REQUIRED"
                )));
            }
            let v = crate::loader::load_f32_vec(file, &name)?;
            if scalar {
                // `{1}`, which `ggml_mul` broadcasts over the row.
                return match v[..] {
                    [s] => Ok(vec![s; hidden_dim]),
                    _ => Err(refuse(format!(
                        "`{name}` has {} entries; {source} creates it as {{1}}",
                        v.len()
                    ))),
                };
            }
            if v.len() != hidden_dim {
                return Err(refuse(format!(
                    "`{name}` has {} entries; the residual gate is one per channel ({hidden_dim})",
                    v.len()
                )));
            }
            Ok(v)
        };
        Ok(Some(if matches!(form, ResidualForm::StreamScaled(_)) {
            Self {
                attn_alpha: load("attn_resid_scale")?,
                attn_beta: None,
                ffn_alpha: load("ffn_resid_scale")?,
                ffn_beta: None,
            }
        } else {
            Self {
                attn_alpha: load("attn_resid_alpha")?,
                attn_beta: Some(load("attn_resid_beta")?),
                ffn_alpha: load("ffn_resid_alpha")?,
                ffn_beta: Some(load("ffn_resid_beta")?),
            }
        }))
    }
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
/// not multiplied; or, with [`Self::channels`], `hidden = hidden *
/// alpha + branch * beta` per channel (`+ branch` with no beta).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualAdd<'a> {
    pub branch_scale: Option<f32>,
    pub stream_scale: Option<f32>,
    /// `(alpha, beta)`: the stream's and the branch's per-channel
    /// vectors ([`ResidualForm::PerChannel`]; no beta for
    /// [`ResidualForm::StreamScaled`]), one row wide, applied to every
    /// row. Never `Some` beside a scalar.
    pub channels: Option<(&'a [f32], Option<&'a [f32]>)>,
}

impl ResidualAdd<'_> {
    /// `hidden += branch`.
    pub const PLAIN: Self = Self {
        branch_scale: None,
        stream_scale: None,
        channels: None,
    };

    /// `hidden += scale * branch` (`residual_scale`).
    pub const fn scaled(scale: Option<f32>) -> Self {
        Self {
            branch_scale: scale,
            stream_scale: None,
            channels: None,
        }
    }
}

impl ResidualForm {
    /// The add closing `site` of layer `layer`, whose per-channel
    /// vectors are `gates`.
    ///
    /// `residual_scale` is the Granite multiplier, which only
    /// [`ResidualForm::Sum`] carries; no graph has both.
    ///
    /// # Panics
    ///
    /// On a [`ResidualForm::PerChannel`] or [`ResidualForm::StreamScaled`]
    /// layer without its gates, which the loader
    /// ([`ResidualGates::load`]) never builds.
    pub fn add(
        self,
        residual_scale: Option<f32>,
        layer: usize,
        site: Sublayer,
        gates: Option<&ResidualGates>,
    ) -> ResidualAdd<'_> {
        match self {
            ResidualForm::Sum => ResidualAdd::scaled(residual_scale),
            ResidualForm::PerChannel | ResidualForm::StreamScaled(_) => {
                debug_assert!(
                    residual_scale.is_none(),
                    "no per-channel row has residual_scale"
                );
                let g = gates.unwrap_or_else(|| {
                    panic!("layer {layer}: a per-channel residual without its gates")
                });
                let (alpha, beta) = match site {
                    Sublayer::Attention => (&g.attn_alpha, &g.attn_beta),
                    Sublayer::Ffn => (&g.ffn_alpha, &g.ffn_beta),
                };
                ResidualAdd {
                    branch_scale: None,
                    stream_scale: None,
                    channels: Some((alpha, beta.as_deref())),
                }
            }
            ResidualForm::DepthScaled(steps) => {
                debug_assert!(
                    residual_scale.is_none(),
                    "no depth-scaled row has residual_scale"
                );
                // `beam.cpp:197`: `i_attn = 2 * (il + 1)`; `:231`: `i_attn + 1`.
                let i = 2 * (layer + 1)
                    + match site {
                        Sublayer::Attention => 0,
                        Sublayer::Ffn => 1,
                    };
                let (branch, stream) = steps.scales(i);
                ResidualAdd {
                    branch_scale: Some(branch),
                    stream_scale: Some(stream),
                    channels: None,
                }
            }
        }
    }

    /// Why no fused device stack serves this form, or `None` for the
    /// plain sum every stack folds into its kernels. `scaled` is for the
    /// stacks that take a factor for each side of an add: Metal's for the
    /// recurrent models, held to libllama with Quark's steps alone.
    pub fn device_refusal(self, scaled: bool) -> Option<&'static str> {
        match self {
            ResidualForm::Sum => None,
            ResidualForm::DepthScaled(ScaleSteps::Single) if scaled => None,
            ResidualForm::DepthScaled(_) => Some(
                "the depth-scaled residual (beam.cpp:109-113, quark.cpp:223,239) scales the stream as well as \
                 the branch, and every fused device launch adds the branch to an unscaled \
                 stream; the host bodies serve it",
            ),
            ResidualForm::PerChannel => Some(
                "the per-channel residual (muse-spark.cpp:153-155,195-197) multiplies the \
                 stream and the branch by a learned vector each, and every fused device launch \
                 adds the branch to an unscaled stream; the host bodies serve it",
            ),
            ResidualForm::StreamScaled(_) => Some(
                "the stream-scaled residual (ergo.cpp:133,180, limite.cpp:224,240) multiplies \
                 the stream by a learned scale, and every fused device launch adds the branch \
                 to an unscaled stream; the host bodies serve it",
            ),
        }
    }
}

#[cfg(feature = "metal")]
impl crate::ModelConfig {
    /// The factors of layer `l`'s two adds, as [`Self::residual_add`] gives
    /// them to the host, for the stacks that take one for each side.
    pub(crate) fn metal_residual(&self, l: usize) -> frink_metal::residual::ResidualScales {
        let of = |site| {
            let add = self.residual_add(l, site, None);
            frink_metal::residual::AddScales {
                stream: add.stream_scale,
                branch: add.branch_scale,
            }
        };
        frink_metal::residual::ResidualScales {
            attn: of(Sublayer::Attention),
            ffn: of(Sublayer::Ffn),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar_multipliers::residual_add;

    /// `(layer, site, 1 / sqrt(n), sqrt((n - 1) / n))`, the scales as bits.
    const QUARK_SCALES: [(usize, Sublayer, u32, u32); 6] = [
        (2, Sublayer::Attention, 0x3ed105eb, 0x3f69b1e9),
        (2, Sublayer::Ffn, 0x3ec18490, 0x3f6d028c),
        (4, Sublayer::Attention, 0x3ea1e89b, 0x3f72dce8),
        (5, Sublayer::Attention, 0x3e93cd3a, 0x3f7519f2),
        (7, Sublayer::Ffn, 0x3e785b43, 0x3f785b42),
        (11, Sublayer::Attention, 0x3e5105eb, 0x3f7a9c24),
    ];

    /// The scales are `beam.cpp:110-111`'s, at the first adds.
    #[test]
    fn the_depth_scales_are_beams() {
        let f = ResidualForm::DepthScaled(ScaleSteps::Double);
        let a = f.add(None, 0, Sublayer::Attention, None);
        assert_eq!(a.branch_scale, Some((1.0 / 2f64.sqrt()) as f32));
        assert_eq!(a.stream_scale, Some(0.5f64.sqrt() as f32));
        let b = f.add(None, 0, Sublayer::Ffn, None);
        assert_eq!(b.branch_scale, Some((1.0 / 3f64.sqrt()) as f32));
        assert_eq!(b.stream_scale, Some((2.0f64 / 3.0).sqrt() as f32));
        let c = f.add(None, 3, Sublayer::Ffn, None);
        assert_eq!(c.branch_scale, Some((1.0 / 9f64.sqrt()) as f32));
        assert_eq!(c.stream_scale, Some((8.0f64 / 9.0).sqrt() as f32));
    }

    /// `quark.cpp:178-179,223,239` keeps every step in f32. The values are
    /// the C expressions' bits, compiled apart from this crate, at the first
    /// positions where Beam's double steps give another last bit.
    #[test]
    fn quarks_scales_are_rounded_at_every_step() {
        for (layer, site, branch, stream) in QUARK_SCALES {
            let single = ResidualForm::DepthScaled(ScaleSteps::Single).add(None, layer, site, None);
            assert_eq!(
                single.branch_scale.map(f32::to_bits),
                Some(branch),
                "{layer}"
            );
            assert_eq!(
                single.stream_scale.map(f32::to_bits),
                Some(stream),
                "{layer}"
            );
            let double = ResidualForm::DepthScaled(ScaleSteps::Double).add(None, layer, site, None);
            assert_ne!(single, double, "layer {layer} tells the two apart");
        }
    }

    /// The add is `branch * hs + stream * rs` element by element, and
    /// the plain form is the old `+=`.
    #[test]
    fn residual_add_mixes_both_sides() {
        let add =
            ResidualForm::DepthScaled(ScaleSteps::Double).add(None, 1, Sublayer::Attention, None);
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
            ResidualForm::Sum.add(None, 5, Sublayer::Ffn, None),
        );
        assert_eq!(h, vec![11.0, 22.0]);
        let mut h = vec![1.0f32, 2.0];
        residual_add(
            &mut h,
            &[10.0, 20.0],
            ResidualForm::Sum.add(Some(0.5), 0, Sublayer::Ffn, None),
        );
        assert_eq!(h, vec![6.0, 12.0]);
    }

    /// The plain sum everywhere, and Quark's steps on the stacks that take a
    /// factor for each side.
    #[test]
    fn a_device_serves_the_sum_and_quarks_steps_where_both_sides_have_a_factor() {
        let quark = ResidualForm::DepthScaled(ScaleSteps::Single);
        assert!(quark.device_refusal(false).is_some());
        assert_eq!(quark.device_refusal(true), None);
        assert_eq!(ResidualForm::Sum.device_refusal(false), None);
        assert!(ResidualForm::DepthScaled(ScaleSteps::Double)
            .device_refusal(true)
            .is_some_and(|r| r.contains("beam.cpp:109-113")));
        assert!(ResidualForm::PerChannel
            .device_refusal(true)
            .is_some_and(|r| r.contains("muse-spark.cpp")));
        assert!(ResidualForm::StreamScaled(ScaleWidth::Channel)
            .device_refusal(true)
            .is_some_and(|r| r.contains("ergo.cpp")));
    }

    /// `muse-spark.cpp:153-155,195-197`: `x * alpha + branch * beta`,
    /// the vectors of the add's own site, repeated over every row.
    #[test]
    fn the_per_channel_add_takes_each_sites_vectors_on_every_row() {
        let g = ResidualGates {
            attn_alpha: vec![0.5, 2.0],
            attn_beta: Some(vec![3.0, -1.0]),
            ffn_alpha: vec![1.0, 0.25],
            ffn_beta: Some(vec![0.0, 4.0]),
        };
        let f = ResidualForm::PerChannel;
        // Two rows of two channels.
        let mut h = vec![1.0f32, 2.0, -1.0, 4.0];
        residual_add(
            &mut h,
            &[10.0, 20.0, 30.0, 40.0],
            f.add(None, 0, Sublayer::Attention, Some(&g)),
        );
        assert_eq!(h, vec![0.5 + 30.0, 4.0 - 20.0, -0.5 + 90.0, 8.0 - 40.0]);
        let mut h = vec![1.0f32, 2.0];
        residual_add(
            &mut h,
            &[10.0, 20.0],
            f.add(None, 7, Sublayer::Ffn, Some(&g)),
        );
        assert_eq!(h, vec![1.0, 0.5 + 80.0]);
    }

    /// The loader reads all four, REQUIRED and one per channel, and
    /// reads none for any other form.
    #[test]
    fn the_gates_load_required_and_one_per_channel() {
        use crate::test_source::StubSource;
        let full = |n: u64| {
            let mut s = StubSource::default();
            for t in [
                "attn_resid_alpha",
                "attn_resid_beta",
                "ffn_resid_alpha",
                "ffn_resid_beta",
            ] {
                s = s.with_f32_tensor(&format!("blk.0.{t}.weight"), &[n], &vec![0.5; n as usize]);
            }
            s
        };
        let got = ResidualGates::load(ResidualForm::PerChannel, &full(4), "muse-spark", 0, 4)
            .expect("loads")
            .expect("read");
        assert_eq!(got.ffn_beta, Some(vec![0.5; 4]));
        assert_eq!(
            ResidualGates::load(ResidualForm::Sum, &full(4), "llama", 0, 4).expect("loads"),
            None
        );
        let err = ResidualGates::load(ResidualForm::PerChannel, &full(3), "muse-spark", 0, 4)
            .expect_err("refused");
        assert!(format!("{err}").contains("one per channel (4)"), "{err}");
        let err = ResidualGates::load(
            ResidualForm::PerChannel,
            &StubSource::default(),
            "muse-spark",
            0,
            4,
        )
        .expect_err("refused");
        assert!(
            format!("{err}").contains("blk.0.attn_resid_alpha.weight` is absent"),
            "{err}"
        );
    }

    /// `limite.cpp:62-63,224,240`: the `{1}` scale of each site,
    /// broadcast over the row, and a per-channel tensor refused where the
    /// graph creates `{1}`.
    #[test]
    fn the_scalar_stream_scale_broadcasts_one_value_per_site() {
        use crate::test_source::StubSource;
        let s = StubSource::default()
            .with_f32_tensor("blk.1.attn_resid_scale.weight", &[1], &[0.5])
            .with_f32_tensor("blk.1.ffn_resid_scale.weight", &[1], &[-2.0]);
        let f = ResidualForm::StreamScaled(ScaleWidth::Scalar);
        let g = ResidualGates::load(f, &s, "limite", 1, 3)
            .expect("loads")
            .expect("read");
        let mut h = vec![1.0f32, 2.0, -4.0];
        residual_add(
            &mut h,
            &[10.0, 20.0, 30.0],
            f.add(None, 1, Sublayer::Attention, Some(&g)),
        );
        assert_eq!(h, vec![0.5 + 10.0, 1.0 + 20.0, -2.0 + 30.0]);
        let mut h = vec![1.0f32, 2.0, -4.0];
        residual_add(&mut h, &[0.0; 3], f.add(None, 1, Sublayer::Ffn, Some(&g)));
        assert_eq!(h, vec![-2.0, -4.0, 8.0]);
        let wide = StubSource::default()
            .with_f32_tensor("blk.0.attn_resid_scale.weight", &[3], &[1.0; 3])
            .with_f32_tensor("blk.0.ffn_resid_scale.weight", &[1], &[1.0]);
        let err = ResidualGates::load(f, &wide, "limite", 0, 3).expect_err("refused");
        assert!(format!("{err}").contains("creates it as {1}"), "{err}");
    }

    /// `ergo.cpp:133,180`: `branch + x * scale`, the stream's vector of
    /// the add's own site and the branch added as it is; loaded from the
    /// two `_resid_scale` tensors, with the `alpha`/`beta` names unread.
    #[test]
    fn the_stream_scaled_add_scales_the_stream_alone() {
        use crate::test_source::StubSource;
        let mut s = StubSource::default();
        s = s.with_f32_tensor("blk.0.attn_resid_scale.weight", &[2], &[0.5, 2.0]);
        s = s.with_f32_tensor("blk.0.ffn_resid_scale.weight", &[2], &[-1.0, 0.25]);
        let f = ResidualForm::StreamScaled(ScaleWidth::Channel);
        let g = ResidualGates::load(f, &s, "ergo", 0, 2)
            .expect("loads")
            .expect("read");
        assert_eq!((g.attn_beta.as_ref(), g.ffn_beta.as_ref()), (None, None));
        let mut h = vec![1.0f32, 2.0, -1.0, 4.0];
        residual_add(
            &mut h,
            &[10.0, 20.0, 30.0, 40.0],
            f.add(None, 0, Sublayer::Attention, Some(&g)),
        );
        assert_eq!(h, vec![0.5 + 10.0, 4.0 + 20.0, -0.5 + 30.0, 8.0 + 40.0]);
        let mut h = vec![1.0f32, 2.0];
        residual_add(
            &mut h,
            &[10.0, 20.0],
            f.add(None, 3, Sublayer::Ffn, Some(&g)),
        );
        assert_eq!(h, vec![-1.0 + 10.0, 0.5 + 20.0]);
        let err =
            ResidualGates::load(f, &StubSource::default(), "ergo", 0, 2).expect_err("refused");
        assert!(
            format!("{err}").contains("blk.0.attn_resid_scale.weight` is absent; ergo.cpp"),
            "{err}"
        );
    }
}
