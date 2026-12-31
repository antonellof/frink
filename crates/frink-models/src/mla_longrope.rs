//! **LONGROPE ON THE MLA ENGINE** -- the two factor vectors a graph hands
//! `ggml_rope_ext`, and which one a run takes.
//!
//! One MLA graph creates them: `minicpm3.cpp:54-55`,
//! `rope_factors_long.weight` and `rope_factors_short.weight`
//! `{n_rot / 2}`, both optional
//! (`crate::models::minicpm3`, `crate::rope_factors`). llama.cpp picks by
//! the run's context against the file's original one
//! (`llama_model::get_rope_factors`), whatever `rope.scaling.type` says;
//! the rule is the generic decoder's, `crate::config::longrope_factors`.
//! The factors divide the bands and do nothing else: the magnitude stays
//! 1 and the softmax scale `1 / sqrt(qk_nope + qk_rope)`.

use frink_gguf::TensorSource;

use crate::config::MlaConfig;
use crate::loader::{load_f32_vec, rope_scaling::n_ctx_orig_yarn, LoadError};
use crate::mla_yarn::{kq_scale, PeScaling};
use crate::rope_factors::{rope_factors, RopeFactors, LONGROPE_PAIR};

/// The file's two sets, either of which may be absent: a run that picks
/// an absent one rotates by no factors, as upstream.
#[derive(Debug, Clone, PartialEq)]
pub struct MlaLongRope {
    long: Option<Vec<f32>>,
    short: Option<Vec<f32>>,
    /// llama.cpp's `n_ctx_orig_yarn`.
    orig_ctx: usize,
}

impl MlaLongRope {
    /// `None` where the graph applies no factors or the file has neither
    /// tensor. A tensor the graph does not create is refused before this
    /// (`crate::rope_factors::uncreated_factor_refusal`).
    pub fn read(
        file: &impl TensorSource,
        arch: &str,
        qk_rope_head_dim: usize,
    ) -> Result<Option<Self>, LoadError> {
        if !matches!(rope_factors(arch), RopeFactors::Applied(..)) {
            return Ok(None);
        }
        let set = |name: &str| -> Result<Option<Vec<f32>>, LoadError> {
            if file.find_tensor(name).is_none() {
                return Ok(None);
            }
            let factors = load_f32_vec(file, name)?;
            if factors.len() != qk_rope_head_dim / 2 {
                return Err(LoadError::UnsupportedFeature(
                    arch.to_string(),
                    format!(
                        "{name} has {} entries for {} rotation bands \
                         (rope.dimension_count / 2)",
                        factors.len(),
                        qk_rope_head_dim / 2
                    ),
                ));
            }
            Ok(Some(factors))
        };
        let (long, short) = (set(LONGROPE_PAIR[0])?, set(LONGROPE_PAIR[1])?);
        if long.is_none() && short.is_none() {
            return Ok(None);
        }
        let orig_ctx = n_ctx_orig_yarn(file, arch)
            .ok_or_else(|| LoadError::MissingHparam(format!("{arch}.context_length")))?;
        Ok(Some(Self {
            long,
            short,
            orig_ctx,
        }))
    }

    /// What a run at context `ctx` rotates by.
    pub fn scaling(&self, ctx: usize, cfg: &MlaConfig) -> Option<PeScaling> {
        crate::config::longrope_factors(ctx, self.orig_ctx, self.long.as_ref(), self.short.as_ref())
            .map(|factors| PeScaling {
                freq_factors: factors.clone(),
                mixed: None,
                pe_magnitude: 1.0,
                kq_scale: kq_scale(None, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    fn file(sets: &[(&str, &[f32])]) -> StubSource {
        sets.iter().fold(
            StubSource::with_tensors(&[]).with_key("minicpm3.context_length", GgufValue::U32(512)),
            |f, (name, v)| f.with_f32_tensor(name, &[v.len() as u64], v),
        )
    }

    const LONG: &str = LONGROPE_PAIR[0];
    const SHORT: &str = LONGROPE_PAIR[1];

    /// `create_tensor`'s `{n_rot / 2}` (`minicpm3.cpp:54-55`), and the
    /// architectures whose graph creates neither tensor read neither.
    #[test]
    fn the_sets_are_one_factor_a_band_and_only_where_the_graph_has_them() {
        let both = file(&[(LONG, &[3.0, 7.0]), (SHORT, &[1.25, 0.4])]);
        let read = MlaLongRope::read(&both, "minicpm3", 4).unwrap().unwrap();
        assert_eq!(read.long.as_deref(), Some(&[3.0, 7.0][..]));
        assert_eq!(read.short.as_deref(), Some(&[1.25, 0.4][..]));
        assert_eq!(read.orig_ctx, 512);
        assert_eq!(MlaLongRope::read(&both, "deepseek2", 4).unwrap(), None);
        assert_eq!(MlaLongRope::read(&file(&[]), "minicpm3", 4).unwrap(), None);
        let err = MlaLongRope::read(&both, "minicpm3", 6).unwrap_err();
        assert!(err.to_string().contains("3 rotation bands"), "{err}");
    }
}
