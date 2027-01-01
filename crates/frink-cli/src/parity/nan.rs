//! An answer that is not a number has no distribution, so it is an error
//! that says whose it is and where, not a verdict.

/// `Err` if a logit of `side` at `place` is NaN or +inf, which leaves no
/// softmax. -inf is a token ruled out, and stays.
pub(super) fn refuse(side: &str, logits: &[f32], place: &str) -> anyhow::Result<()> {
    let bad = |v: &f32| v.is_nan() || *v == f32::INFINITY;
    let Some(first) = logits.iter().position(bad) else {
        return Ok(());
    };
    anyhow::bail!(
        "{side} answers NaN or infinity at {place}: {} of {} logits, the first of them token \
         {first}. There is no distribution to compare",
        logits.iter().filter(|v| bad(v)).count(),
        logits.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_side_and_the_place_are_named() {
        for bad in [f32::NAN, f32::INFINITY] {
            let why = refuse("frink", &[0.0, 1.0, bad, bad], "position 11")
                .unwrap_err()
                .to_string();
            assert!(why.starts_with("frink answers NaN"), "{why}");
            assert!(why.contains("at position 11: 2 of 4 logits"), "{why}");
            assert!(why.contains("token 2"), "{why}");
        }
        assert!(refuse("frink", &[0.0, f32::NEG_INFINITY], "position 0").is_ok());
    }
}
