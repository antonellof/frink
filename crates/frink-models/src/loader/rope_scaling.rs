//! The two RoPE scalings read from a GGUF's metadata: `linear` and
//! YaRN.

use frink_gguf::TensorSource;

use super::model_config::metadata_f32_any;
use crate::rope_overrides::RopeOverrides;

/// `{arch}.rope.scaling.type` as llama.cpp reads it: `"linear"` when
/// the key is absent (`llama-model.cpp:1714-1715` at `ee467158`).
pub(crate) fn scaling_type<'a>(file: &'a impl TensorSource, arch: &str) -> &'a str {
    file.metadata_str(&format!("{arch}.rope.scaling.type"))
        .unwrap_or("linear")
}

/// The declared scaling factor as llama.cpp reads it
/// (`llama-model.cpp:1728-1733`): `rope.scaling.factor`, else the
/// legacy `rope.scale_linear`, with `0` meaning "not declared"
/// (`rope_freq_scale_train = 1`). `None` when neither key holds a
/// non-zero value.
pub(crate) fn declared_factor(file: &impl TensorSource, arch: &str) -> Option<f32> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    metadata_f32_any(file, &[key("rope.scaling.factor")])
        .or_else(|| metadata_f32_any(file, &[key("rope.scale_linear")]))
        .filter(|f| *f != 0.0)
}

/// The scaling type the context runs: `--rope-scaling` when given,
/// else the file's ([`scaling_type`]), as `llama-context.cpp:221,259-
/// 261` resolve `cparams.rope_scaling_type`.
pub(crate) fn effective_type<'a>(
    file: &'a impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
) -> &'a str {
    match ov.scaling_type {
        Some(t) => t.name(),
        None => scaling_type(file, arch),
    }
}

/// The scaling factor the context runs, `1 / cparams.rope_freq_scale`:
/// `--rope-freq-scale` (or `1 / --rope-scale`) when given, else
/// [`declared_factor`] (`llama-context.cpp:226`), and `None` under the
/// `none` type, which forces a scale of 1 (`:263-265`).
pub(crate) fn effective_factor(
    file: &impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
) -> Option<f32> {
    if effective_type(file, arch, ov).eq_ignore_ascii_case("none") {
        return None;
    }
    ov.freq_scale
        .map(|s| 1.0 / s)
        .or_else(|| declared_factor(file, arch))
}

/// Where a factor came from, for a refusal to name.
fn factor_source(arch: &str, ov: &RopeOverrides) -> String {
    match ov.freq_scale {
        Some(s) => format!("--rope-freq-scale {s}"),
        None => format!("`{arch}.rope.scaling.factor`"),
    }
}

/// The `linear` RoPE scaling factor, if this file declares one.
///
/// Deliberately separate from [`yarn_scaling_from_gguf`]: YaRN needs an
/// original context length and per-band betas, and linear needs neither.
/// An absent `rope.scaling.type` is linear ([`scaling_type`]), and the
/// legacy `rope.scale_linear` key counts ([`declared_factor`]). A factor
/// of exactly one is no correction. Any other factor at or below one
/// (llama.cpp would rotate at `p / f`, i.e. FASTER) or a non-finite one
/// is refused: no converter writes it and frink does not build it.
pub(super) fn linear_scaling_from_gguf(
    file: &impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
) -> Result<Option<f32>, String> {
    if !effective_type(file, arch, ov).eq_ignore_ascii_case("linear") {
        return Ok(None);
    }
    match effective_factor(file, arch, ov) {
        None => Ok(None),
        Some(1.0) => Ok(None),
        Some(f) if f.is_finite() && f > 1.0 => Ok(Some(f)),
        Some(f) => Err(format!(
            "linear RoPE scaling factor {f} ({}): llama.cpp rotates position p at p / {f}, a \
             compression frink does not build",
            factor_source(arch, ov)
        )),
    }
}

/// A non-zero `yarn_ext_factor` under a scaling type that is not YaRN
/// but does scale (`linear`, `longrope` with a factor) makes ggml's
/// `rope_yarn` ramp between the interpolated and extrapolated angle of
/// THAT scaling (`ggml-cpu/ops.cpp:6324-6330`): a combination no
/// converter writes and frink does not build. Read on the values the
/// context runs, so `--rope-scaling linear --yarn-ext-factor 1` is
/// refused as the same file would be.
pub(crate) fn ext_factor_refusal(
    file: &impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
    ext_factor: f32,
) -> Option<String> {
    if ext_factor == 0.0 {
        return None;
    }
    let kind = effective_type(file, arch, ov);
    let scales = effective_factor(file, arch, ov).is_some_and(|f| f.is_finite() && f > 1.0);
    (scales && !kind.eq_ignore_ascii_case("yarn")).then(|| {
        format!(
            "`{arch}.rope.scaling.yarn_ext_factor` = {ext_factor} with rope.scaling.type = \
             \"{kind}\": llama.cpp mixes YaRN's ramp into a {kind} scaling (ggml rope_yarn), \
             which frink does not implement"
        )
    })
}

/// Why an engine that implements no RoPE scaling (`engine`) cannot
/// serve `file`: the first `rope.scaling.*` declaration that moves
/// llama.cpp's rotation for it. The generic loader reads these keys for
/// EVERY architecture (`llama-model.cpp:1707-1740`) and `build_rope`
/// hands them to `ggml_rope_ext` (`llama-model.cpp:2940-2951`), so an
/// engine that ignores them must refuse what they declare (#712,
/// ADR 0002):
///
/// * a factor other than 1 under any type but `none`
///   (`llama-context.cpp:259-265` forces `freq_scale = 1` for `none`):
///   the positions, or YaRN's bands, are rescaled;
/// * a rotated-channel magnitude other than 1
///   (`crate::yarn_magnitude::rope_magnitude` at factor 1):
///   `rope.scaling.attn_factor`, or `yarn_attn_factor` where the
///   effective `yarn_ext_factor` is 0.
///
/// What is NOT refused moves nothing at factor 1: the betas, an
/// `ext_factor` (the ramp mixes two equal angles), and
/// `original_context_length`.
pub(crate) fn unscaled_engine_refusal(
    file: &impl TensorSource,
    arch: &str,
    engine: &str,
) -> Option<String> {
    let kind = scaling_type(file, arch);
    let factor = declared_factor(file, arch).filter(|_| !kind.eq_ignore_ascii_case("none"));
    if let Some(f) = factor.filter(|f| *f != 1.0) {
        return Some(format!(
            "`{arch}.rope.scaling.type` = \"{kind}\" with factor {f}: llama.cpp rescales the \
             rotation by it (llama-model.cpp:1728-1733,2946), and {engine} implements no RoPE \
             scaling"
        ));
    }
    let magnitude = (|| -> Result<f32, String> {
        let attn = metadata_f32_any(file, &[format!("{arch}.rope.scaling.attn_factor")]);
        Ok(crate::yarn_magnitude::rope_magnitude(
            arch,
            yarn_ext_factor(file, arch, &RopeOverrides::NONE)?,
            None,
            yarn_attn_factor_key(file, arch, &RopeOverrides::NONE)?,
            0.0,
            attn.unwrap_or(1.0),
        ))
    })();
    match magnitude {
        Ok(1.0) => None,
        Ok(m) => Some(format!(
            "`{arch}.rope.scaling.attn_factor` / `yarn_attn_factor` give a RoPE magnitude of \
             {m}: llama.cpp multiplies the rotated channels of q and k by it \
             (llama-context.cpp:271-278), and {engine} implements no RoPE scaling"
        )),
        Err(why) => Some(why),
    }
}

/// `rope.scaling.yarn_ext_factor` as llama.cpp resolves it: the
/// declared value when it is not negative, else `1.0` under a `yarn`
/// scaling type and `0.0` under any other.
///
/// The generic loader reads it for EVERY architecture
/// (`llama-model.cpp:1737` at `ee467158`); `llama-hparams.h:179` seeds
/// `-1` ("not set") and `llama-context.cpp:203,267-269` replace a
/// negative value with the scaling type's default. `conversion/base.py:
/// 2055-2056` writes it from an HF YaRN block's `extrapolation_factor`.
/// A non-finite value is refused: nothing upstream says what it rotates
/// to.
///
/// `--yarn-ext-factor` replaces the key, and `--rope-scaling` the type
/// the default follows (`llama-context.cpp:203,267-269`).
pub(crate) fn yarn_ext_factor(
    file: &impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
) -> Result<f32, String> {
    if let Some(v) = ov.yarn_ext_factor {
        return Ok(v);
    }
    let key = format!("{arch}.rope.scaling.yarn_ext_factor");
    let is_yarn = effective_type(file, arch, ov).eq_ignore_ascii_case("yarn");
    match metadata_f32_any(file, std::slice::from_ref(&key)) {
        Some(v) if !v.is_finite() => Err(format!("`{key}` = {v} is not a finite number")),
        Some(v) if v >= 0.0 => Ok(v),
        _ => Ok(if is_yarn { 1.0 } else { 0.0 }),
    }
}

/// `rope.scaling.yarn_attn_factor`, read for every architecture
/// (`llama-model.cpp:1738`), `1.0` when absent (`llama-hparams.h:180`).
///
/// It reaches the rotation only where the effective
/// [`yarn_ext_factor`] is `0`: `llama_model::get_yarn_attn_factor`
/// (`llama-model.cpp:2968-2996`) returns it unchanged there and
/// recomputes the YaRN magnitude from the factor everywhere else
/// (`crate::yarn_magnitude::rope_magnitude`).
///
/// `--yarn-attn-factor` replaces it (`llama-context.cpp:204`).
pub(crate) fn yarn_attn_factor_key(
    file: &impl TensorSource,
    arch: &str,
    ov: &RopeOverrides,
) -> Result<f32, String> {
    if let Some(v) = ov.yarn_attn_factor {
        return Ok(v);
    }
    let key = format!("{arch}.rope.scaling.yarn_attn_factor");
    match metadata_f32_any(file, std::slice::from_ref(&key)) {
        Some(v) if !v.is_finite() => Err(format!("`{key}` = {v} is not a finite number")),
        Some(v) => Ok(v),
        None => Ok(1.0),
    }
}

/// `{arch}.context_length`, llama.cpp's `hparams.n_ctx_train`.
fn context_length(file: &impl TensorSource, arch: &str) -> Option<usize> {
    file.metadata_u64(&format!("{arch}.context_length"))
        .map(|v| v as usize)
}

/// llama.cpp's `hparams.n_ctx_orig_yarn` (`llama-model.cpp:1707-1708`):
/// `rope.scaling.original_context_length`, seeded from
/// `context_length` when the file does not declare it, for EVERY
/// architecture. Two readers: the YaRN ramp
/// ([`yarn_scaling_from_gguf`]) and the LongRoPE pick
/// (`llama_model::get_rope_factors`, `:3014`, against
/// `ModelConfig::rope_orig_ctx`). Before #712 frink read the key alone,
/// so a YaRN file without it ran unscaled and a LongRoPE file without
/// it applied no factors, where llama.cpp scales both.
///
/// `None` only for a file with neither key, which libllama refuses
/// (`context_length` is REQUIRED); the readers refuse it where it
/// matters.
pub(crate) fn n_ctx_orig_yarn(file: &impl TensorSource, arch: &str) -> Option<usize> {
    file.metadata_u64(&format!("{arch}.rope.scaling.original_context_length"))
        .map(|v| v as usize)
        .or_else(|| context_length(file, arch))
}

/// The YaRN RoPE scaling a GGUF declares, or `None` when this file
/// declares none that changes the rotation.
///
/// llama.cpp's key names (`llama-arch.cpp`
/// `LLM_KV_ROPE_SCALING_TYPE` / `_FACTOR`): `<arch>.rope.scaling.type`
/// is a string (`"none"`, `"linear"`, `"yarn"`, `"longrope"`) and
/// `<arch>.rope.scaling.factor` the ratio of served to trained context.
/// `beta_fast` / `beta_slow` are read for EVERY architecture under the
/// `rope.scaling.yarn_beta_fast` / `_slow` spelling, the only one
/// llama.cpp names (`llama-arch.cpp:416-417`, read at
/// `llama-model.cpp:1739-1740` since `ee467158`), and otherwise keep
/// the reference's seeds (32.0 / 1.0, or Grok's 8.0). At the earlier
/// `604cc430` pin only four graphs read them; that census is gone
/// upstream and here (#699). `ext_factor` is [`yarn_ext_factor`].
///
/// `Err` names a declared value llama.cpp would turn into a meaningless
/// correction range: a non-finite or non-positive beta (the band index
/// is a log of `orig_ctx / (beta * 2 pi)`), or a non-finite ext factor.
///
/// `None` is returned for the two cases where applying YaRN would be
/// a no-op or another scaling's job:
///
/// * a scaling type other than `yarn` (`linear` divides positions,
///   `longrope` rides the `rope_factors_long`/`_short` tensors this
///   loader already reads -- neither is this rewrite, and treating them
///   as YaRN would rope them wrong in a *new* way instead of leaving
///   them as they are),
/// * a missing, non-finite or `<= 1.0` factor (the reference's own
///   `get_mscale` treats `scale <= 1` as unscaled, and a factor of 1.0
///   makes every band's divisor exactly 1.0 anyway).
///
/// `orig_ctx` is [`n_ctx_orig_yarn`]. The ramp is measured against
/// `cparams.n_ctx_orig_yarn` (`llama-context.cpp:228-230`): that value
/// when it is not 0, else `context_length`. A file with neither key
/// (which libllama refuses, `context_length` being a REQUIRED key) is
/// refused by name rather than rotated unscaled (#712).
///
/// The overrides ([`RopeOverrides`]) replace the type, the factor, the
/// betas, the ext factor and `orig_ctx` where llama.cpp's context does
/// (`--yarn-orig-ctx` reaches only this ramp, `llama-model.cpp:2944`).
/// A factor below 1 that an override produces (a `--rope-freq-scale`
/// above 1, or `--rope-scaling yarn` over such a declaration) is
/// refused: llama.cpp compresses the positions, which frink does not
/// build.
pub(crate) fn yarn_scaling_from_gguf(
    file: &impl TensorSource,
    arch: &str,
    orig_ctx: Option<usize>,
    ov: &RopeOverrides,
) -> Result<Option<frink_core::attention::YarnScaling>, String> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    if !effective_type(file, arch, ov).eq_ignore_ascii_case("yarn") {
        return Ok(None);
    }
    let factor = effective_factor(file, arch, ov);
    let overridden = ov.freq_scale.is_some() || ov.scaling_type.is_some();
    if let Some(f) = factor.filter(|f| overridden && !(f.is_finite() && *f >= 1.0)) {
        return Err(format!(
            "YaRN factor {f} ({}): llama.cpp rotates the interpolated bands at p / {f}, a \
             compression frink does not build",
            factor_source(arch, ov)
        ));
    }
    let Some(factor) = factor.filter(|f| f.is_finite() && *f > 1.0) else {
        return Ok(None);
    };
    let Some(orig_max_pos) = ov
        .yarn_orig_ctx
        .or(orig_ctx)
        .filter(|n| *n > 0)
        .or_else(|| context_length(file, arch))
    else {
        return Err(format!(
            "rope.scaling.type = yarn with factor {factor} and neither \
             `{arch}.rope.scaling.original_context_length` nor `{arch}.context_length`: \
             llama.cpp measures the YaRN ramp against the first, falling back to the second \
             (llama-model.cpp:1707-1708, llama-context.cpp:228-230), and requires the second"
        ));
    };
    let beta = |suffix: &str, given: Option<f32>, default: f32| -> Result<f32, String> {
        if let Some(v) = given {
            return Ok(v);
        }
        let name = key(&format!("rope.scaling.yarn_{suffix}"));
        match metadata_f32_any(file, std::slice::from_ref(&name)) {
            None => Ok(default),
            Some(v) if v.is_finite() && v > 0.0 => Ok(v),
            Some(v) => Err(format!(
                "`{name}` = {v}: llama.cpp takes the YaRN correction band from \
                 ln(original_context / ({suffix} * 2 pi)), which has no value for it"
            )),
        }
    };
    // `llama-hparams.h:181` seeds `yarn_beta_fast = 32.0f` for every
    // architecture and `grok.cpp:5` reseeds it to 8.0 before the key is
    // read again (`:24`); the table that holds Grok's other defaults
    // holds that one too, so it is not a second literal here.
    let beta_fast_default = crate::scalar_multipliers::multiplier_support(arch)
        .defaults
        .yarn_beta_fast()
        .unwrap_or(32.0);
    Ok(Some(frink_core::attention::YarnScaling {
        factor,
        beta_fast: beta("beta_fast", ov.yarn_beta_fast, beta_fast_default)?,
        beta_slow: beta("beta_slow", ov.yarn_beta_slow, 1.0)?,
        orig_max_pos,
        // No GGUF key carries the reference's `truncate` flag, and its
        // default is `true`; a file that wanted the fractional range
        // would have no way to say so here.
        truncate: true,
        ext_factor: yarn_ext_factor(file, arch, ov)?,
    }))
}

#[cfg(test)]
#[path = "rope_scaling_tests.rs"]
mod tests;
