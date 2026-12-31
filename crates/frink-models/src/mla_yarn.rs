//! **YaRN ON THE MLA ENGINE** -- the frequency rewrite of the `pe`
//! slices, the magnitude on them, and the `mscale^2` folded into the
//! softmax scale, as `src/models/deepseek2.cpp:312-328,438-448` compute
//! them, so that a real DeepSeek-V2 / V3 export (every one declares
//! YaRN) runs at its declared factor instead of being refused.
//!
//! # What llama.cpp does, in order
//!
//! Three places, and all three matter:
//!
//! 1. `deepseek2.cpp:34-37` read `rope.scaling.yarn_log_multiplier`
//!    and DIVIDE it by 0.1, because `conversion/deepseek.py:363-368`
//!    writes `0.1 * mscale_all_dim` ("for legacy reasons"); so
//!    `hparams.rope_yarn_log_mul` is `mscale_all_dim` itself. Only
//!    this loader (which `mistral4` shares) reads the key; `plm`'s does
//!    not, and the generic path's one reader is `mistral3`
//!    (`crate::yarn_magnitude::YARN_LOG_MUL_READERS`).
//! 2. `llama-context.cpp:194-231` compute the `attn_factor` handed to
//!    `ggml_rope_ext`: with `L = rope_yarn_log_mul != 0`,
//!    `get_mscale(F, m) / get_mscale(F, L)` where `m = L` for
//!    `LLM_ARCH_DEEPSEEK2` when `L != 1` and `1` otherwise (`:202-215`,
//!    the DeepSeek-V2 special case: its config has `mscale ==
//!    mscale_all_dim == 0.707`); with `L == 0`, `get_mscale(F, 1)`;
//!    then `/= (1 + 0.1 ln F)` to cancel the term ggml's `rope_yarn`
//!    multiplies back in (`:223-228`); then `*= rope.scaling.attn_factor`
//!    (`:231`).
//! 3. `deepseek2.cpp:438-448` undo the cancel to get `attn_factor_org`
//!    (what the `pe` slices are really scaled by after `ggml_rope_ext`),
//!    take `mscale = attn_factor_org * (1 + 0.1 L ln F)`, and set
//!    `kq_scale = mscale^2 / sqrt(n_embd_head_k_mla)`.
//!
//! So the observable pieces are: per-band divisors on the `qk_rope`
//! bands (`frink_core::attention::yarn_freq_factors`, the same
//! function the generic path's goldens hold to 1e-14), ONE magnitude
//! on `q_pe` and `k_pe` -- `attn_factor_org` -- and ONE softmax scale.
//! [`PeScaling`] is exactly those three, resolved once at load from the
//! keys, and [`crate::mla::mla_forward_token`] takes it as an argument
//! so no rotation site and no attention body can be reached without
//! it answered. For the real files the magnitude comes out as
//! `rope.scaling.attn_factor` (1.0): with `m == L` the ratio in step 2
//! is 1, and DeepSeek-V3 has `L == 1`, so `get_mscale(F,1)/get_mscale(F,1)`
//! is 1 too; what is NOT 1 is `kq_scale`, `(1 + 0.1 L ln F)^2 / sqrt(d)`,
//! which is what every real DeepSeek was missing here.
//!
//! # What is refused
//!
//! A `rope.scaling.type` that is neither absent, `none` nor `yarn`
//! (`linear` on an MLA graph has no caller), and a `yarn` without
//! `rope.scaling.original_context_length` -- llama.cpp would floor its
//! ramp on `context_length` (the EXTENDED length, `llama-model.cpp:
//! 1164-1165`), which every converter avoids by writing the key
//! (`conversion/base.py:1235`). The generic path follows llama.cpp
//! there (`loader::rope_scaling::n_ctx_orig_yarn`, #712, evidenced by
//! `qwen3_yarn_noorig_tiny`); this engine still refuses the file, which
//! no MLA converter writes, until a golden evidences that arm here.

use frink_core::attention::{yarn_freq_factors, YarnMix};
use frink_gguf::TensorSource;

use crate::LoadError;

/// The three RoPE scaling quantities an MLA layer's attention needs:
/// YaRN's, or LongRoPE's factors alone (`crate::mla_longrope`).
#[derive(Debug, Clone, PartialEq)]
pub struct PeScaling {
    /// One divisor per rotation band of the `qk_rope` slice
    /// (`qk_rope / 2` entries): ggml's `rope_yarn` ramp between the
    /// interpolated and extrapolated angle, in the per-band form the
    /// generic path uses.
    pub freq_factors: Vec<f32>,
    /// The same rotation as ggml-metal computes it, whose angles have other
    /// last bits. `None` where `freq_factors` are not YaRN's.
    pub mixed: Option<MixedYarn>,
    /// `attn_factor_org`: what `q_pe` and `k_pe` are multiplied by
    /// after rotation (`deepseek2.cpp:440-444`).
    pub pe_magnitude: f32,
    /// `mscale^2 / sqrt(qk_nope + qk_rope)` (`deepseek2.cpp:446-448`).
    pub kq_scale: f32,
}

/// YaRN mixed per angle, after the angle's own divisor.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedYarn {
    pub mix: YarnMix,
    /// `rope_freqs`, or ones: [`PeScaling::freq_factors`] without YaRN.
    pub divisors: Vec<f32>,
}

/// Whether an architecture's loader reads `yarn_log_multiplier`, and
/// whether it takes llama.cpp's DeepSeek-V2 `mscale == mscale_all_dim`
/// rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YarnLogMul {
    /// Not read: `rope_yarn_log_mul` stays 0 (`plm`).
    NotRead,
    /// `deepseek2.cpp:34-37`, with `llama-context.cpp:210-213`'s
    /// special case when `deepseek2_mscale_rule` is set (`deepseek2`
    /// itself; `mistral4` reads the key through the same loader but
    /// is not `LLM_ARCH_DEEPSEEK2`).
    Read { deepseek2_mscale_rule: bool },
    /// Read as it is written, and YaRN's magnitude stays out of the softmax
    /// scale (`mistral-large4.cpp:51,223-224`).
    Unscaled,
}

/// `llama-context.cpp:195-197`, in `f32` as it is there.
fn get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// The three quantities for a file, or `None` when it declares no
/// scaling. `log_mul` is the row's (`MlaArch::yarn`), `None` where YaRN
/// is refused. `rope_attn_factor` is `rope.scaling.attn_factor` (1.0 when
/// absent); `log_mul_key` is the raw `rope.scaling.yarn_log_multiplier`
/// as written.
pub fn resolve_mla_yarn(
    file: &impl TensorSource,
    arch: &str,
    log_mul: Option<YarnLogMul>,
    qk_rope_head_dim: usize,
    qk_head_dim: usize,
    rope_theta: f32,
) -> Result<Option<PeScaling>, LoadError> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let refuse = |reason: String| LoadError::UnsupportedFeature(arch.to_string(), reason);
    // The generic loader reads `yarn_ext_factor` / `yarn_attn_factor`
    // for every architecture (`llama-model.cpp:1737-1738` at
    // `ee467158`, #699). This engine builds the YaRN arithmetic for
    // `ext_factor != 0` only; at 0, `get_yarn_attn_factor` returns the
    // `yarn_attn_factor` key and the graph's `attn_factor_org` /
    // `kq_scale` follow it (`deepseek2.cpp:433-438`), which is not
    // written here.
    // The dedicated engines take no RoPE override: `frink run` and
    // `frink parity` refuse one before they load (`crate::rope_overrides`).
    const NONE: &crate::rope_overrides::RopeOverrides = &crate::rope_overrides::RopeOverrides::NONE;
    let ext_factor =
        crate::loader::rope_scaling::yarn_ext_factor(file, arch, NONE).map_err(refuse)?;
    let yarn_attn_key =
        crate::loader::rope_scaling::yarn_attn_factor_key(file, arch, NONE).map_err(refuse)?;
    if ext_factor == 0.0 && yarn_attn_key != 1.0 {
        return Err(refuse(format!(
            "`{arch}.rope.scaling.yarn_attn_factor` = {yarn_attn_key} with an ext_factor of 0: \
             llama.cpp scales the `pe` slices and kq_scale by it (llama-model.cpp:2973-2975, \
             deepseek2.cpp:433-438) and the MLA engine does not"
        )));
    }
    let Some(kind) = file
        .metadata_str(&key("rope.scaling.type"))
        .filter(|k| !k.eq_ignore_ascii_case("none"))
    else {
        // No type is `linear` upstream, so a factor still rescales the
        // rotation, and `attn_factor` its magnitude.
        return match crate::loader::rope_scaling::unscaled_engine_refusal(
            file,
            arch,
            "the MLA engine outside YaRN",
        ) {
            None => Ok(None),
            Some(why) => Err(refuse(why)),
        };
    };
    if !kind.eq_ignore_ascii_case("yarn") {
        return Err(LoadError::UnsupportedFeature(
            arch.to_string(),
            format!(
                "`{arch}.rope.scaling.type = \"{kind}\"`: the MLA engine implements YaRN \
                 (`crate::mla_yarn`) and no other scaling; no MLA converter writes one"
            ),
        ));
    }
    let Some(log_mul) = log_mul else {
        return Err(refuse(format!(
            "`{arch}.rope.scaling.type = yarn`: this graph folds no YaRN magnitude into its \
             softmax scale and its converter writes no scaling type, so there is no reference \
             run to match"
        )));
    };
    let orig_ctx = file
        .metadata_u64(&key("rope.scaling.original_context_length"))
        .map(|v| v as usize);
    if orig_ctx.is_none() {
        return Err(LoadError::UnsupportedFeature(
            arch.to_string(),
            format!(
                "`{arch}.rope.scaling.type = yarn` without \
                 `rope.scaling.original_context_length`: llama.cpp would floor the YaRN ramp \
                 on `context_length`, the EXTENDED length (llama-model.cpp:1164-1165); every \
                 converter writes the key (conversion/base.py:1235) and frink does not guess it"
            ),
        ));
    }
    if ext_factor == 0.0 {
        return Err(refuse(format!(
            "`{arch}.rope.scaling.yarn_ext_factor` = 0 under YaRN: llama.cpp then rotates by \
             plain interpolation with the `yarn_attn_factor` key as the magnitude \
             (llama-model.cpp:2973-2975), and the MLA engine builds only the YaRN form"
        )));
    }
    let Some(scaling) =
        crate::loader::yarn_scaling_from_gguf(file, arch, orig_ctx, NONE).map_err(refuse)?
    else {
        // `yarn` with a factor at or below 1: llama.cpp's `get_mscale`
        // floors at 1 and its ramp is the identity, so the file is a
        // plain one.
        return Ok(None);
    };
    if qk_rope_head_dim == 0 || !qk_rope_head_dim.is_multiple_of(2) {
        return Err(LoadError::UnsupportedFeature(
            arch.to_string(),
            format!("YaRN on a `pe` slice of width {qk_rope_head_dim}, which has no whole bands"),
        ));
    }
    let f = scaling.factor;
    // Step 1: `hparams.rope_yarn_log_mul`.
    let l = match log_mul {
        YarnLogMul::NotRead => 0.0,
        YarnLogMul::Read { .. } => file
            .metadata_f32(&key("rope.scaling.yarn_log_multiplier"))
            .map(|v| v / 0.1)
            .unwrap_or(0.0),
        YarnLogMul::Unscaled => file
            .metadata_f32(&key("rope.scaling.yarn_log_multiplier"))
            .unwrap_or(0.0),
    };
    // Step 2: `cparams.yarn_attn_factor`, before the cancel.
    let rope_attn_factor = file
        .metadata_f32(&key("rope.scaling.attn_factor"))
        .unwrap_or(1.0);
    let pre_cancel = if l != 0.0 {
        let m = match log_mul {
            YarnLogMul::Read {
                deepseek2_mscale_rule: true,
            } if l != 1.0 => l,
            _ => 1.0,
        };
        get_mscale(f, m) / get_mscale(f, l)
    } else {
        get_mscale(f, 1.0)
    };
    // Step 3: the cancel and its undo are `* 1/(1 + 0.1 ln F)` then
    // `* (1 + 0.1 ln F)` in `f32`, and they do not cancel bit-exactly;
    // both are kept so the magnitude is llama.cpp's to the last bit.
    let cancel = 1.0 / (1.0 + 0.1 * f.ln());
    let attn_factor = pre_cancel * cancel * rope_attn_factor;
    let attn_factor_org = attn_factor * (1.0 + 0.1 * (1.0 / (1.0 / f)).ln());
    let mscale = attn_factor_org * (1.0 + 0.1 * l * (1.0 / (1.0 / f)).ln());
    let kq_scale = match log_mul {
        YarnLogMul::Unscaled => kq_scale(None, qk_head_dim),
        _ => 1.0 * mscale * mscale / (qk_head_dim as f32).sqrt(),
    };
    Ok(Some(PeScaling {
        freq_factors: yarn_freq_factors(scaling, qk_rope_head_dim, rope_theta),
        mixed: Some(MixedYarn {
            mix: YarnMix::new(scaling, qk_rope_head_dim, rope_theta),
            divisors: vec![1.0; qk_rope_head_dim / 2],
        }),
        pe_magnitude: attn_factor_org,
        kq_scale,
    }))
}

/// The softmax scale for a layer with or without scaling: `kq_scale`
/// when scaled, `1/sqrt(qk_nope + qk_rope)` otherwise
/// (`deepseek2.cpp:446-448`; every `mscale` term is 1 without it).
pub fn kq_scale(scaling: Option<&PeScaling>, qk_head_dim: usize) -> f32 {
    match scaling {
        Some(s) => s.kq_scale,
        None => 1.0 / (qk_head_dim as f32).sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DeepSeek-V2 shape (`mscale == mscale_all_dim == 0.707`):
    /// step 2's ratio is exactly 1, so the `pe` magnitude is
    /// `rope.scaling.attn_factor` and the whole effect is in
    /// `kq_scale = (1 + 0.1 * 0.707 * ln F)^2 / sqrt(d)`.
    #[test]
    fn the_v2_shape_puts_everything_in_kq_scale() {
        let f = 40.0f32;
        let l = 0.707f32;
        let m = l; // the DEEPSEEK2 rule
        let pre = get_mscale(f, m) / get_mscale(f, l);
        assert_eq!(pre, 1.0);
        let attn_factor_org = pre * (1.0 / (1.0 + 0.1 * f.ln())) * (1.0 + 0.1 * f.ln());
        assert!((attn_factor_org - 1.0).abs() < 1e-6);
        let mscale = attn_factor_org * (1.0 + 0.1 * l * f.ln());
        let expect = (1.0 + 0.1 * 0.707 * 40f32.ln()).powi(2) / (192f32).sqrt();
        assert!((mscale * mscale / 192f32.sqrt() - expect).abs() < 1e-6);
    }

    /// `mistral4` reads the key but is not `LLM_ARCH_DEEPSEEK2`, so with
    /// `L != 1` its step-2 ratio is NOT 1: the `pe` magnitude differs
    /// from `deepseek2`'s on the same file. The table column exists
    /// because of this line.
    #[test]
    fn the_mscale_rule_is_deepseek2s_alone() {
        let (f, l) = (4.0f32, 0.5f32);
        let ds2 = get_mscale(f, l) / get_mscale(f, l);
        let m4 = get_mscale(f, 1.0) / get_mscale(f, l);
        assert_eq!(ds2, 1.0);
        assert!((m4 - 1.0).abs() > 1e-3, "{m4}");
    }

    #[test]
    fn no_scaling_is_the_plain_scale() {
        assert_eq!(kq_scale(None, 16), 0.25);
        let y = PeScaling {
            freq_factors: vec![1.0; 2],
            mixed: None,
            pe_magnitude: 1.0,
            kq_scale: 0.3,
        };
        assert_eq!(kq_scale(Some(&y), 16), 0.3);
    }

    /// An absent `rope.scaling.type` is `linear` upstream, so its factor
    /// rescales the rotation. This returned "no scaling" and dropped it.
    /// A factor of 1 is no scaling, and a row without YaRN refuses it.
    #[test]
    fn a_factor_with_no_type_and_yarn_on_a_row_without_it_are_refused() {
        use frink_gguf::GgufValue as V;
        let file = |factor| {
            crate::test_source::StubSource::with_tensors(&[])
                .with_key("minicpm3.rope.scaling.factor", V::F32(factor))
        };
        let resolve = |f: &crate::test_source::StubSource| {
            resolve_mla_yarn(f, "minicpm3", None, 4, 8, 10_000.0)
        };
        assert!(resolve(&file(1.0)).unwrap().is_none());
        let err = resolve(&file(4.0)).unwrap_err().to_string();
        assert!(err.contains("factor 4"), "{err}");
        let yarn = file(4.0).with_key("minicpm3.rope.scaling.type", V::String("yarn".into()));
        let err = resolve(&yarn).unwrap_err().to_string();
        assert!(err.contains("folds no YaRN magnitude"), "{err}");
    }

    /// The MLA engine builds YaRN for `ext_factor != 0` only: a declared
    /// `yarn_ext_factor = 0` under YaRN, and a `yarn_attn_factor` that
    /// reaches the rotation because the effective ext factor is 0, are
    /// refused by name; the same keys at values that change nothing
    /// load.
    ///
    /// Sabotage to confirm: drop either `ext_factor == 0.0` refusal.
    #[test]
    fn ext_factor_zero_and_a_live_yarn_attn_factor_are_refused() {
        use frink_gguf::GgufValue as V;
        let yarn = || {
            crate::test_source::StubSource::with_tensors(&[])
                .with_key("deepseek2.rope.scaling.type", V::String("yarn".into()))
                .with_key("deepseek2.rope.scaling.factor", V::F32(4.0))
                .with_key("deepseek2.rope.scaling.original_context_length", V::U32(16))
        };
        let resolve = |f: &crate::test_source::StubSource| {
            resolve_mla_yarn(f, "deepseek2", Some(YarnLogMul::NotRead), 4, 8, 10_000.0)
        };
        let err = resolve(&yarn().with_key("deepseek2.rope.scaling.yarn_ext_factor", V::F32(0.0)))
            .unwrap_err()
            .to_string();
        assert!(err.contains("yarn_ext_factor"), "{err}");
        assert!(
            resolve(&yarn().with_key("deepseek2.rope.scaling.yarn_attn_factor", V::F32(0.7)))
                .unwrap()
                .is_some()
        );
        let plain = crate::test_source::StubSource::with_tensors(&[])
            .with_key("deepseek2.rope.scaling.yarn_attn_factor", V::F32(0.7));
        let err = resolve(&plain).unwrap_err().to_string();
        assert!(err.contains("yarn_attn_factor"), "{err}");
        let plain_one = crate::test_source::StubSource::with_tensors(&[])
            .with_key("deepseek2.rope.scaling.yarn_attn_factor", V::F32(1.0));
        assert!(resolve(&plain_one).unwrap().is_none());
    }
}
