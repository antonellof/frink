use super::*;

#[test]
fn rope_preserves_vector_norm() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    apply_rope(&mut v, 5, 10000.0);
    let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm_before - norm_after).abs() < 1e-4,
        "RoPE is a rotation and must preserve norm"
    );
}

#[test]
fn rope_interleaved_back_inverts_interleaved() {
    let original = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut v = original.clone();
    apply_rope_interleaved(&mut v, 11, 10000.0);
    apply_rope_interleaved_back(&mut v, 11, 10000.0);
    for (a, b) in v.iter().zip(original.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn rope_at_position_zero_is_identity() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let original = v.clone();
    apply_rope(&mut v, 0, 10000.0);
    for (a, b) in v.iter().zip(original.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn rope_with_all_ones_freq_factors_matches_plain_rope() {
    let mut with_factors = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut plain = with_factors.clone();
    let ones = vec![1.0; 3];
    apply_rope_with_freq_factors(&mut with_factors, 7, 10000.0, &ones);
    apply_rope(&mut plain, 7, 10000.0);
    for (a, b) in with_factors.iter().zip(plain.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn rope_with_freq_factors_diverges_from_plain_rope_when_factors_are_not_one() {
    let mut with_factors = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut plain = with_factors.clone();
    let factors = vec![0.5, 2.0, 1.0];
    apply_rope_with_freq_factors(&mut with_factors, 7, 10000.0, &factors);
    apply_rope(&mut plain, 7, 10000.0);
    let differs = with_factors
        .iter()
        .zip(plain.iter())
        .any(|(a, b)| (a - b).abs() > 1e-4);
    assert!(differs, "non-1.0 freq_factors must change the rotation");
}

#[test]
fn rope_with_freq_factors_preserves_vector_norm() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    apply_rope_with_freq_factors(&mut v, 5, 10000.0, &[0.8, 1.3]);
    let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_before - norm_after).abs() < 1e-4);
}

/// The correction range's high end is clamped to `rotary_dim - 1`,
/// which is *above* the ramp's own last index (`rotary_dim/2 - 1`),
/// so the ramp never reaches `1.0` and the longest-wavelength bands
/// stay partly extrapolated.
///
/// **This test fails if `high` is clamped the naive way** (to
/// `rotary_dim / 2 - 1`): that makes `ramp == 1.0` at the last band,
/// whose divisor then becomes the full scaling factor `8.0` instead
/// of the reference's `2.5366`. Numbers below are computed by hand
/// from `_find_correction_dim` (`rotary.py:161`), not from this
/// implementation: for `rotary_dim` 64, base 10000, original context
/// 131072, `low = floor(22.5134) = 22` and
/// `high = ceil(34.5546) = 35`.
#[test]
fn yarn_high_is_clamped_to_rotary_dim_minus_one_not_half_minus_one() {
    let scaling = YarnScaling::new(8.0, 131_072);
    let (low, high) = yarn_correction_range(scaling, 64, 10_000.0);
    assert!((low - 22.0).abs() < 1e-9, "low was {low}");
    assert!((high - 35.0).abs() < 1e-9, "high was {high}");

    let factors = yarn_freq_factors(scaling, 64, 10_000.0);
    let last = factors[31];
    let ramp = (31.0 - 22.0) / (35.0 - 22.0);
    let want = 1.0 / (ramp / 8.0 + (1.0 - ramp));
    assert!(
        (last - want).abs() < 1e-4,
        "last band divisor {last} must be the reference's {want}"
    );
    assert!(
        (last - 8.0).abs() > 1.0,
        "clamping high to rotary_dim/2 - 1 would fully interpolate this band \
         (divisor 8.0, the whole factor); got {last}"
    );
}

/// Band-by-band against the reference ramp
/// (`rotary.py:181-187`), with `low`/`high` computed by hand as in
/// the test above: bands at or below `low` are pure extrapolation
/// (divisor exactly 1.0) and each band past it interpolates by
/// `1 / (ramp/factor + 1 - ramp)`.
#[test]
fn yarn_freq_factors_match_the_reference_ramp_formula_band_by_band() {
    let scaling = YarnScaling::new(8.0, 131_072);
    let factors = yarn_freq_factors(scaling, 64, 10_000.0);
    assert_eq!(factors.len(), 32, "one divisor per rotation band");
    for band in [0usize, 10, 22] {
        assert!(
            (factors[band] - 1.0).abs() < 1e-6,
            "band {band} is at or below low=22 and must be left extrapolated, \
             got {}",
            factors[band]
        );
    }
    for band in [23usize, 27, 31] {
        let ramp = (band as f32 - 22.0) / (35.0 - 22.0);
        let want = 1.0 / (ramp / 8.0 + (1.0 - ramp));
        assert!(
            (factors[band] - want).abs() < 1e-4,
            "band {band}: got {}, reference {want}",
            factors[band]
        );
    }
}

/// A collapsed correction range (`low == high`, which
/// `truncate: false` with `beta_fast == beta_slow` produces) is
/// nudged by `+0.001`, making the ramp a step at `low`: the band
/// below stays fully extrapolated and the band above is fully
/// interpolated at the whole factor.
///
/// **This test fails if the collapse is handled by flooring the gap
/// at 1** (`high = low + 1`), the other obvious repair: band 23 is
/// then only `0.4866` of the way up the ramp and its divisor is
/// `1.7414`, not `8.0`.
#[test]
fn yarn_nudges_a_collapsed_correction_range_instead_of_flooring_the_gap_at_one() {
    let scaling = YarnScaling {
        beta_slow: 32.0,
        truncate: false,
        ..YarnScaling::new(8.0, 131_072)
    };
    let (low, high) = yarn_correction_range(scaling, 64, 10_000.0);
    // Hand-computed: _find_correction_dim(32) = 22.513440...
    assert!((low - 22.513_44).abs() < 1e-4, "low was {low}");
    assert!(
        (high - low - 0.001).abs() < 1e-9,
        "high must be low + 0.001, got {high}"
    );

    let factors = yarn_freq_factors(scaling, 64, 10_000.0);
    assert!(
        (factors[22] - 1.0).abs() < 1e-6,
        "band below the step must be untouched, got {}",
        factors[22]
    );
    assert!(
        (factors[23] - 8.0).abs() < 1e-4,
        "band above the step must take the whole factor (a gap of 1 would \
         give 1.7414); got {}",
        factors[23]
    );
}

/// `ext_factor` scales the extrapolated share of each band the way
/// ggml's `rope_yarn` does (`ramp_mix = (1 - ramp) * ext_factor`,
/// `ggml-cpu/ops.cpp:6325-6326`): `0` interpolates every band by
/// the whole factor, `0.5` lands each partly ramped band halfway
/// between that and the plain YaRN divisor's frequency. Expected
/// values are the ggml formula evaluated here, with `low = 22`,
/// `high = 35` from the hand computation above.
///
/// Sabotage to confirm: drop `* ext` from `yarn_freq_factors` and
/// both arms fail.
#[test]
fn yarn_ext_factor_mixes_the_extrapolated_angle_as_ggml_does() {
    let linear = yarn_freq_factors(
        YarnScaling {
            ext_factor: 0.0,
            ..YarnScaling::new(8.0, 131_072)
        },
        64,
        10_000.0,
    );
    for (band, d) in linear.iter().enumerate() {
        assert!((d - 8.0).abs() < 1e-5, "band {band}: {d}, ext 0 is linear");
    }
    let half = yarn_freq_factors(
        YarnScaling {
            ext_factor: 0.5,
            ..YarnScaling::new(8.0, 131_072)
        },
        64,
        10_000.0,
    );
    for band in [0usize, 22, 27, 31] {
        let ramp = ((band as f64 - 22.0) / 13.0).clamp(0.0, 1.0);
        let mix = (1.0 - ramp) * 0.5;
        let want = 1.0 / ((1.0 - mix) / 8.0 + mix);
        assert!(
            (half[band] as f64 - want).abs() < 1e-4,
            "band {band}: {} vs ggml {want}",
            half[band]
        );
    }
}

/// A declared beta pair can put the slow end BELOW the fast end;
/// ggml then divides by `max(0.001, high - low)` and the ramp is a
/// step at `low`, where a raw `high - low` would be negative and
/// invert the ramp.
///
/// Sabotage to confirm: drop the `.max(0.001)`.
#[test]
fn yarn_with_high_below_low_is_a_step_as_in_ggml() {
    let scaling = YarnScaling {
        beta_fast: 1.0,
        beta_slow: 32.0,
        ..YarnScaling::new(8.0, 4096)
    };
    let (low, high) = yarn_correction_range(scaling, 64, 10_000.0);
    // Hand-computed: floor(corr_dim(1)) = 22, ceil(corr_dim(32)) = 11.
    assert_eq!((low, high), (22.0, 11.0));
    let f = yarn_freq_factors(scaling, 64, 10_000.0);
    let step = low as usize;
    assert!((f[step] - 1.0).abs() < 1e-6, "band {step}: {}", f[step]);
    assert!(
        (f[step + 1] - 8.0).abs() < 1e-4,
        "band {}: {}",
        step + 1,
        f[step + 1]
    );
    assert!((f[0] - 1.0).abs() < 1e-6, "band 0: {}", f[0]);
}

/// `factor = 1.0` means "the served context is the trained context":
/// every band's divisor must be exactly 1.0, i.e. mathematically the
/// same rotation as no scaling at all. A checkpoint that declares
/// YaRN with a no-op factor must not have its RoPE moved.
#[test]
fn yarn_with_a_factor_of_one_leaves_every_band_untouched() {
    let factors = yarn_freq_factors(YarnScaling::new(1.0, 4096), 32, 10_000.0);
    for (band, f) in factors.iter().enumerate() {
        assert!((f - 1.0).abs() < 1e-6, "band {band} moved to {f}");
    }
}

/// The divisors are only a re-expression of the reference's
/// rewritten `inv_freq`, so rotating through
/// [`apply_rope_with_freq_factors`] must land on exactly the angle
/// the reference's `inv_freq_new` implies. Checked against the
/// reference formula (`inv_freq * (ramp/factor + 1 - ramp)`)
/// evaluated here, not against this module's own divisor.
#[test]
fn yarn_divisors_reproduce_the_references_rewritten_frequencies() {
    let scaling = YarnScaling::new(8.0, 131_072);
    let factors = yarn_freq_factors(scaling, 64, 10_000.0);

    let band = 31usize;
    let pos = 1024usize;
    let mut v = vec![0.0f32; 64];
    v[band] = 1.0;
    apply_rope_with_freq_factors(&mut v, pos, 10_000.0, &factors);

    let ramp = (band as f64 - 22.0) / (35.0 - 22.0);
    let inv_freq = 1.0 / 10_000f64.powf((2 * band) as f64 / 64.0);
    let inv_freq_new = inv_freq * (ramp / 8.0 + (1.0 - ramp));
    let angle = pos as f64 * inv_freq_new;
    assert!(
        (v[band] as f64 - angle.cos()).abs() < 1e-5,
        "cos: {} vs {}",
        v[band],
        angle.cos()
    );
    assert!(
        (v[band + 32] as f64 - angle.sin()).abs() < 1e-5,
        "sin: {} vs {}",
        v[band + 32],
        angle.sin()
    );
}

/// The proportional arm spaces frequencies over the *full* head
/// while only the first `rotary_dim` channels rotate. Values are
/// hand-computed from `rotary.py:103`'s
/// `base ** (arange(0, head_size, 2) / head_size)` against this
/// crate's own `base ** (2i / rotary_dim)` spacing: the divisor is
/// their ratio.
#[test]
fn proportional_freq_factors_respace_frequencies_over_the_full_head() {
    let factors = proportional_freq_factors(128, 96, 10_000.0);
    assert_eq!(factors.len(), 48, "one divisor per rotated band");
    assert!((factors[0] - 1.0).abs() < 1e-6, "band 0 is 1/1");
    // 10000^(2/128 - 2/96) = 0.95316188...
    assert!(
        (factors[1] - 0.953_161_9).abs() < 1e-5,
        "band 1 was {}",
        factors[1]
    );
    // 10000^(94/128 - 94/96) = 0.10491397...
    assert!(
        (factors[47] - 0.104_913_97).abs() < 1e-5,
        "last band was {}",
        factors[47]
    );
}

/// Full-width rope is the case where both spacings coincide, so the
/// arm must be a no-op there rather than quietly re-scaling every
/// band of an ordinary checkpoint.
#[test]
fn proportional_freq_factors_are_all_ones_when_the_whole_head_rotates() {
    for f in proportional_freq_factors(128, 128, 500_000.0) {
        assert!((f - 1.0).abs() < 1e-6, "full-width band moved to {f}");
    }
}

#[test]
fn rope_interleaved_preserves_vector_norm() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    apply_rope_interleaved(&mut v, 5, 10000.0);
    let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        (norm_before - norm_after).abs() < 1e-4,
        "RoPE is a rotation and must preserve norm"
    );
}

#[test]
fn rope_interleaved_at_position_zero_is_identity() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let original = v.clone();
    apply_rope_interleaved(&mut v, 0, 10000.0);
    for (a, b) in v.iter().zip(original.iter()) {
        assert!((a - b).abs() < 1e-5);
    }
}

#[test]
fn rope_interleaved_rotates_adjacent_pairs_not_split_halves() {
    // With a single frequency band (dim=2), interleaved and split-half
    // RoPE are mathematically identical (both rotate the one (v[0],
    // v[1]) pair). The two conventions only diverge once dim > 2 and
    // there's more than one frequency band to route pairs into --
    // that's the real bug class this test guards against: mixing up
    // which components get paired together.
    let mut interleaved = vec![1.0, 0.0, 0.0, 1.0];
    let mut split_half = interleaved.clone();
    apply_rope_interleaved(&mut interleaved, 3, 10000.0);
    apply_rope(&mut split_half, 3, 10000.0);
    // Different frequency assigned to each pair in the two
    // conventions (interleaved pairs (0,1)+(2,3), split-half pairs
    // (0,2)+(1,3)) so with two distinct frequency bands the outputs
    // must differ.
    let differs = interleaved
        .iter()
        .zip(split_half.iter())
        .any(|(a, b)| (a - b).abs() > 1e-4);
    assert!(differs, "the two RoPE conventions must not coincide here");
}

#[test]
fn rope_interleaved_with_all_ones_freq_factors_matches_plain_interleaved() {
    let mut with_factors = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut plain = with_factors.clone();
    let ones = vec![1.0; 3];
    apply_rope_interleaved_with_freq_factors(&mut with_factors, 7, 10000.0, &ones);
    apply_rope_interleaved(&mut plain, 7, 10000.0);
    for (a, b) in with_factors.iter().zip(plain.iter()) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
}

#[test]
fn rope_interleaved_with_freq_factors_diverges_when_factors_are_not_one() {
    let mut with_factors = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut plain = with_factors.clone();
    let factors = vec![0.5, 2.0, 1.0];
    apply_rope_interleaved_with_freq_factors(&mut with_factors, 7, 10000.0, &factors);
    apply_rope_interleaved(&mut plain, 7, 10000.0);
    let differs = with_factors
        .iter()
        .zip(plain.iter())
        .any(|(a, b)| (a - b).abs() > 1e-4);
    assert!(differs, "non-1.0 freq_factors must change the rotation");
}

#[test]
fn rope_interleaved_with_freq_factors_preserves_vector_norm() {
    let mut v = vec![1.0, 2.0, 3.0, 4.0];
    let norm_before: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    apply_rope_interleaved_with_freq_factors(&mut v, 5, 10000.0, &[0.8, 1.3]);
    let norm_after: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm_before - norm_after).abs() < 1e-4);
}
