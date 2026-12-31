//! YaRN and proportional RoPE: the per-band divisors a checkpoint
//! declares.

/// YaRN RoPE scaling exactly as a checkpoint declares it, in the shape
/// the reference reads out of `rope_scaling` (FreeToken
/// `python/freetoken/layers/rotary.py:139`, the `"yarn"` arm of
/// `_get_rope`). `beta_fast` / `beta_slow` / `truncate` carry that arm's
/// own defaults, because a real YaRN checkpoint usually declares only
/// `factor` and `original_max_position_embeddings`.
///
/// This type is only the declaration. The frequency rewrite it implies
/// is [`yarn_freq_factors`], whose output feeds
/// [`apply_rope_with_freq_factors`] /
/// [`apply_rope_interleaved_with_freq_factors`] like any other per-band
/// correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnScaling {
    /// `rope_scaling["factor"]`: how much longer the served context is
    /// than the context the checkpoint was trained at. `1.0` makes the
    /// whole rewrite a no-op (every band's divisor is `1.0`).
    pub factor: f32,
    /// `rope_scaling["beta_fast"]`, the number of full rotations that
    /// marks the *high*-frequency end of the correction ramp -- bands
    /// faster than this are left extrapolated. Reference default `32.0`.
    pub beta_fast: f32,
    /// `rope_scaling["beta_slow"]`, the rotation count marking the
    /// *low*-frequency end -- bands slower than this are fully
    /// interpolated. Reference default `1.0`.
    pub beta_slow: f32,
    /// `rope_scaling["original_max_position_embeddings"]`: the context
    /// the checkpoint was actually trained at, which is the length the
    /// rotation counts above are counted against.
    pub orig_max_pos: usize,
    /// `rope_scaling["truncate"]`, reference default `true`: floor the
    /// low end and ceil the high end of the correction range to whole
    /// band indices. `false` keeps the fractional range, which is the
    /// case the `low == high` nudge in [`yarn_correction_range`] exists
    /// for.
    pub truncate: bool,
    /// `rope.scaling.yarn_ext_factor`, ggml `rope_yarn`'s `ext_factor`:
    /// how much of the extrapolation side of the ramp is mixed back in.
    /// `1.0` (llama.cpp's default under YaRN, `llama-context.cpp:267-269`)
    /// is the plain YaRN ramp; `0.0` interpolates every band by the whole
    /// factor (linear scaling); values between scale the ramp toward that.
    pub ext_factor: f32,
}

impl YarnScaling {
    /// The reference's defaults for everything a checkpoint may omit
    /// (`rope_scaling.get("beta_fast", 32.0)`,
    /// `.get("beta_slow", 1.0)`, `.get("truncate", True)`). Using
    /// anything else here silently moves the correction range and
    /// therefore which dims extrapolate.
    pub fn new(factor: f32, orig_max_pos: usize) -> Self {
        YarnScaling {
            factor,
            beta_fast: 32.0,
            beta_slow: 1.0,
            orig_max_pos,
            truncate: true,
            ext_factor: 1.0,
        }
    }
}

/// The (fractional) band index at which a frequency completes exactly
/// `num_rotations` full rotations over the checkpoint's *original*
/// trained context -- the reference's `_find_correction_dim`
/// (`rotary.py:161`):
/// `rotary_dim * ln(orig_max_pos / (num_rotations * 2π)) / (2 * ln(base))`.
///
/// Computed in `f64`: `ln` of a 128k context over `2 * ln(base)` is a
/// ratio of two large logs, and doing it in `f32` moves the floored /
/// ceiled band index by a whole band often enough to matter.
pub(super) fn yarn_correction_dim(
    num_rotations: f64,
    rotary_dim: usize,
    base: f64,
    orig_max_pos: usize,
) -> f64 {
    rotary_dim as f64 * (orig_max_pos as f64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln()
        / (2.0 * base.ln())
}

/// The `[low, high]` band range the YaRN ramp interpolates across, as
/// the reference computes it (`rotary.py:167-179`): both ends from
/// [`yarn_correction_dim`], floored / ceiled when `truncate`, `low`
/// clamped up to `0`, and -- the load-bearing detail, called out in the
/// reference's own comment at `rotary.py:176` -- `high` clamped to
/// **`rotary_dim - 1`, not `rotary_dim / 2 - 1`**.
///
/// The ramp only has `rotary_dim / 2` entries, so a `high` above
/// `rotary_dim / 2 - 1` means the ramp never reaches `1.0`: the
/// longest-wavelength dims stay *partly* extrapolated. Clamping to the
/// ramp's own last index instead (the naive reading) forces the ramp to
/// hit `1.0` at the last band and fully interpolates dims the reference
/// deliberately leaves partly extrapolated -- a checkpoint-wide change
/// to the lowest frequencies, i.e. exactly the dims long-context
/// behaviour rides on. Pinned by
/// `yarn_high_is_clamped_to_rotary_dim_minus_one_not_half_minus_one`.
///
/// Returned as `f64` because `high` may be fractional: when the range
/// collapses (`low == high`, which is what `truncate: false` with
/// `beta_fast == beta_slow` produces) the reference nudges `high` by
/// `+0.001` rather than flooring the gap at `1`, and that nudge is what
/// makes the ramp a step at `low` instead of a division by zero.
pub fn yarn_correction_range(scaling: YarnScaling, rotary_dim: usize, base: f32) -> (f64, f64) {
    let base = base as f64;
    let mut low = yarn_correction_dim(
        scaling.beta_fast as f64,
        rotary_dim,
        base,
        scaling.orig_max_pos,
    );
    let mut high = yarn_correction_dim(
        scaling.beta_slow as f64,
        rotary_dim,
        base,
        scaling.orig_max_pos,
    );
    if scaling.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min(rotary_dim as f64 - 1.0);
    if low == high {
        high += 0.001;
    }
    (low, high)
}

/// What ggml's `rope_yarn` reads to mix an angle itself, for a backend
/// that does so where [`yarn_freq_factors`] folds it into divisors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnMix {
    /// `1 / factor`.
    pub freq_scale: f32,
    pub ext_factor: f32,
    /// The ramp's first and last band.
    pub low: f32,
    pub high: f32,
}

impl YarnMix {
    pub fn new(scaling: YarnScaling, rotary_dim: usize, base: f32) -> Self {
        let (low, high) = yarn_correction_range(scaling, rotary_dim, base);
        Self {
            freq_scale: 1.0 / scaling.factor,
            ext_factor: scaling.ext_factor,
            low: low as f32,
            high: high as f32,
        }
    }
}

/// YaRN's frequency rewrite, expressed as the per-band **divisors**
/// [`apply_rope_with_freq_factors`] already consumes: one entry per
/// rotation band (`rotary_dim / 2`), each the number the band's RoPE
/// angle is divided by.
///
/// The reference rewrites the frequencies themselves
/// (`rotary.py:181-187`):
/// `inv_freq_new = (inv_freq / factor) * ramp + inv_freq * (1 - ramp)`
/// with `ramp = clamp((band - low) / (high - low), 0, 1)` over
/// `rotary_dim / 2` bands. Dividing an angle by `d` is scaling its
/// frequency by `1/d`, so the identical rewrite in divisor form is
/// `d = 1 / (ramp / factor + (1 - ramp))` -- exactly `1.0` on the
/// extrapolated (fast) bands and exactly `factor` on any fully
/// interpolated one. Keeping it in this form is what lets a YaRN
/// checkpoint ride the *existing* CPU and Metal RoPE paths (llama.cpp's
/// `rope_freqs` semantics: `theta / freq_factors[i]`) instead of needing
/// a second rotation kernel; it also composes with a checkpoint's own
/// per-band factors by multiplication.
///
/// Skipping this rewrite entirely -- what frink did before this
/// existed, since it read neither `rope.scaling.type` nor
/// `rope.scaling.factor` -- ropes a long-context YaRN checkpoint as if
/// it declared no scaling at all: correct near position 0 and
/// progressively wrong with position, which is the failure that looks
/// like quality "degrading over long prompts" rather than like a bug.
///
/// # Panics
/// If `rotary_dim` is odd or zero (a band would have no partner
/// channel), or `factor` is not positive (the divisor would be
/// non-finite and every angle with it).
pub fn yarn_freq_factors(scaling: YarnScaling, rotary_dim: usize, base: f32) -> Vec<f32> {
    assert!(
        rotary_dim > 0 && rotary_dim.is_multiple_of(2),
        "rotary_dim must be a positive even number of channels, got {rotary_dim}"
    );
    assert!(
        scaling.factor > 0.0,
        "YaRN factor must be positive, got {}",
        scaling.factor
    );
    let (low, high) = yarn_correction_range(scaling, rotary_dim, base);
    let factor = scaling.factor as f64;
    let ext = scaling.ext_factor as f64;
    (0..rotary_dim / 2)
        .map(|band| {
            // ggml's `rope_yarn_ramp` divides by `max(0.001, high - low)`
            // (`ggml-cpu/ops.cpp:6311-6313`), so a declared beta pair
            // that puts `high` below `low` is a step, not a negative
            // slope.
            let ramp = ((band as f64 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            // ggml mixes `(1 - ramp) * ext_factor` of the extrapolated
            // angle back in (`rope_yarn`, :6325-6326); at `ext = 1` this
            // is the reference form inv_freq * (ramp / factor + 1 - ramp).
            let interp = 1.0 - (1.0 - ramp) * ext;
            let freq_scale = interp / factor + (1.0 - interp);
            (1.0 / freq_scale) as f32
        })
        .collect()
}

/// The reference's `"proportional"` arm (`rotary.py:103`), in the same
/// per-band divisor form as [`yarn_freq_factors`].
///
/// Partial rope normally spaces its frequencies over the *rotated*
/// width (`base^(2i / rotary_dim)`, what [`apply_rope`] and friends
/// compute from the slice they are handed). The proportional arm spaces
/// them over the **full head** instead (`base^(2i / head_size)`) and
/// zeroes every band past `rotary_dim / 2` -- i.e. the untouched tail of
/// the head is exactly the tail this crate already leaves unrotated, so
/// only the spacing differs. The returned divisor,
/// `base^(2i/head_size - 2i/rotary_dim)`, converts one spacing into the
/// other and is all-`1.0` when `rotary_dim == head_size` (full rope,
/// where the two spacings coincide).
///
/// Using the wrong spacing for a checkpoint that declares this is not a
/// long-context-only error: every rotated band below the last is turned
/// at the wrong rate from position 1 onward.
///
/// # Panics
/// If `rotary_dim` is odd, zero, or wider than `head_size`.
pub fn proportional_freq_factors(head_size: usize, rotary_dim: usize, base: f32) -> Vec<f32> {
    assert!(
        rotary_dim > 0 && rotary_dim.is_multiple_of(2) && rotary_dim <= head_size,
        "rotary_dim {rotary_dim} must be positive, even, and no wider than head_size {head_size}"
    );
    let base = base as f64;
    (0..rotary_dim / 2)
        .map(|band| {
            let exponent =
                (2 * band) as f64 / head_size as f64 - (2 * band) as f64 / rotary_dim as f64;
            base.powf(exponent) as f32
        })
        .collect()
}
