//! The two RoPE scalings read from a GGUF's metadata: `linear` and
//! YaRN.

use frink_gguf::TensorSource;

use super::model_config::metadata_f32_any;

/// The `linear` RoPE scaling factor, if this file declares one.
///
/// Deliberately separate from [`yarn_scaling_from_gguf`]: YaRN needs an
/// original context length and per-band betas, and linear needs neither.
/// Any factor at or below one is not a correction, and is treated as
/// absent rather than applied as a no-op.
pub(super) fn linear_scaling_from_gguf(file: &impl TensorSource, arch: &str) -> Option<f32> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let scaling_type = file.metadata_str(&key("rope.scaling.type"))?;
    if !scaling_type.eq_ignore_ascii_case("linear") {
        return None;
    }
    metadata_f32_any(file, &[key("rope.scaling.factor")]).filter(|f| f.is_finite() && *f > 1.0)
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
pub(crate) fn yarn_ext_factor(file: &impl TensorSource, arch: &str) -> Result<f32, String> {
    let key = format!("{arch}.rope.scaling.yarn_ext_factor");
    let is_yarn = file
        .metadata_str(&format!("{arch}.rope.scaling.type"))
        .is_some_and(|t| t.eq_ignore_ascii_case("yarn"));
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
pub(crate) fn yarn_attn_factor_key(file: &impl TensorSource, arch: &str) -> Result<f32, String> {
    let key = format!("{arch}.rope.scaling.yarn_attn_factor");
    match metadata_f32_any(file, std::slice::from_ref(&key)) {
        Some(v) if !v.is_finite() => Err(format!("`{key}` = {v} is not a finite number")),
        Some(v) => Ok(v),
        None => Ok(1.0),
    }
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
/// `None` is returned for every case where applying YaRN would be a
/// guess or a no-op rather than a correction, so that no checkpoint's
/// rotation moves without the file having asked for it:
///
/// * a scaling type other than `yarn` (`linear` divides positions,
///   `longrope` rides the `rope_factors_long`/`_short` tensors this
///   loader already reads -- neither is this rewrite, and treating them
///   as YaRN would rope them wrong in a *new* way instead of leaving
///   them as they are),
/// * a missing, non-finite or `<= 1.0` factor (the reference's own
///   `get_mscale` treats `scale <= 1` as unscaled, and a factor of 1.0
///   makes every band's divisor exactly 1.0 anyway),
/// * a missing `rope.scaling.original_context_length` -- the trained
///   context is what the correction range is measured against, and
///   inventing one (say, from `context_length`, which on a YaRN file is
///   the *extended* length) would put the ramp in the wrong place and
///   quietly rope the checkpoint at frequencies nobody trained.
pub(crate) fn yarn_scaling_from_gguf(
    file: &impl TensorSource,
    arch: &str,
    orig_ctx: Option<usize>,
) -> Result<Option<frink_core::attention::YarnScaling>, String> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let Some(scaling_type) = file.metadata_str(&key("rope.scaling.type")) else {
        return Ok(None);
    };
    if !scaling_type.eq_ignore_ascii_case("yarn") {
        return Ok(None);
    }
    let Some(factor) =
        metadata_f32_any(file, &[key("rope.scaling.factor")]).filter(|f| f.is_finite() && *f > 1.0)
    else {
        return Ok(None);
    };
    let Some(orig_max_pos) = orig_ctx else {
        return Ok(None);
    };
    let beta = |suffix: &str, default: f32| -> Result<f32, String> {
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
        beta_fast: beta("beta_fast", beta_fast_default)?,
        beta_slow: beta("beta_slow", 1.0)?,
        orig_max_pos,
        // No GGUF key carries the reference's `truncate` flag, and its
        // default is `true`; a file that wanted the fractional range
        // would have no way to say so here.
        truncate: true,
        ext_factor: yarn_ext_factor(file, arch)?,
    }))
}
