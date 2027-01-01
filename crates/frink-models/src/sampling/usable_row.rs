//! Whether a row of scores can be drawn from at all.
//!
//! A NaN or +infinity in a row means the model's numbers left their range,
//! and what a sampler makes of such a row is not an answer: the greedy
//! choice was token 0 and every other chain drew evenly from the
//! vocabulary, reported as a success (#1205). llama.cpp carries on; Frink
//! refuses the row by name (ADR 0009).
//!
//! -infinity is a score like any other: a model or a padded head forbids a
//! token with it. A row of nothing else has no token to give.
//!
//! [`super::Sampler`] asks this of every row before the bias, the penalties
//! and the masks touch it, so no caller can leave it out, and the drafters
//! ask it of theirs.

use frink_core::kernel_registry::Backend;

/// What is wrong with a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RowFault {
    #[error("the score of token {token} is not a number")]
    Nan { token: usize },
    #[error("the score of token {token} is +infinity")]
    Infinite { token: usize },
    #[error("no token has a finite score")]
    NothingFinite,
    /// The device chose the token and keeps the scores.
    #[error("the scores the device chose from hold a NaN or +infinity, or nothing finite")]
    OnDevice,
}

/// A step that gave no usable scores, so the generation ends there.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "the {} output cannot be used after position {position}: {fault}. Its numbers left their \
     range on this backend ({backend}){}",
    if *.drafter { "draft model's" } else { "model's" },
    if *.drafter {
        ". They are the draft model's and not the model's own: run without the drafter"
    } else {
        ", so there is no next token to give"
    }
)]
pub struct UnusableRow {
    /// The position, from 0, of the token the row was computed from.
    pub position: usize,
    pub fault: RowFault,
    pub backend: Backend,
    /// The row is a drafter's, not the model's that answers.
    pub drafter: bool,
}

/// A token the device chose, as the one-element row [`super::Sampler::sample`]
/// takes for it. `None`, where the device found the scores unusable, is a
/// NaN, which is no id and which the sampler refuses.
pub fn folded(chosen: Option<usize>) -> Vec<f32> {
    vec![chosen.map_or(f32::NAN, |id| id as f32)]
}

/// `Err` unless `scores` holds a finite score and neither NaN nor +infinity.
pub fn check_row(scores: &[f32]) -> Result<(), RowFault> {
    // Without a branch in the loop: this reads every row of every decode.
    let (mut bad, mut finite) = (false, false);
    for &s in scores {
        // False for a NaN as well as for +infinity.
        let below = s < f32::INFINITY;
        bad |= !below;
        finite |= below & (s > f32::NEG_INFINITY);
    }
    if !bad && finite {
        return Ok(());
    }
    if scores.len() == 1 && scores[0].is_nan() {
        return Err(RowFault::OnDevice);
    }
    let first = |is: fn(f32) -> bool| scores.iter().position(|&s| is(s));
    Err(match (first(f32::is_nan), first(|s| s == f32::INFINITY)) {
        (Some(token), _) => RowFault::Nan { token },
        (None, Some(token)) => RowFault::Infinite { token },
        (None, None) => RowFault::NothingFinite,
    })
}

impl UnusableRow {
    /// [`check_row`] for the row the token at `position` gave.
    pub fn check(scores: &[f32], position: usize, drafter: bool) -> Result<(), Self> {
        check_row(scores).map_err(|fault| UnusableRow {
            position,
            fault,
            backend: frink_core::weight_matrix::active_backend(),
            drafter,
        })
    }
}

/// A vector or a score for a text, which has no use for an infinity of
/// either sign. JSON has no spelling for one either: it went out as `null`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "the model's output for this text holds a value that is not finite. Its numbers left \
     their range on this backend ({backend}), so there is no embedding or score to give"
)]
pub struct UnusableVector {
    pub backend: Backend,
}

impl UnusableVector {
    pub fn check(values: &[f32]) -> Result<(), Self> {
        if values.iter().all(|v| v.is_finite()) {
            return Ok(());
        }
        let backend = frink_core::weight_matrix::active_backend();
        Err(UnusableVector { backend })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::penalty_window::PenaltyWindow;
    use crate::sampling::logit_bias_arg::BiasEntry;
    use crate::sampling::{Sampler, SamplingParams};

    const INF: f32 = f32::INFINITY;

    /// Every way to draw refuses the row the model gave, whatever the
    /// request does to it afterwards, and takes no random number for it.
    ///
    /// Sabotage: drop the check from `Sampler::sample_inner`; red. Make it
    /// after `chain_input_into`; the banned token hides its NaN, red.
    #[test]
    fn no_draw_gets_past_an_unusable_row() {
        let window = PenaltyWindow::new(&[3, 1], &[2]);
        let bad = [0.5, f32::NAN, 1.0, 0.0];
        let good = [0.5, 0.2, 1.0, 0.0];
        let of = |temperature, logit_bias| SamplingParams {
            temperature,
            logit_bias,
            ..SamplingParams::default()
        };
        for temperature in [0.0, 1.0] {
            // The bias bans the very token whose score is a NaN.
            let ban = BiasEntry {
                token: 1,
                bias: -INF,
            };
            for bias in [vec![], vec![ban]] {
                let p = of(temperature, bias);
                let mut s = Sampler::new(9);
                let want = Err(RowFault::Nan { token: 1 });
                let fault = |r: Result<(), UnusableRow>| r.map_err(|e| (e.position, e.fault));
                let want = want.map_err(|f| (2, f));
                assert_eq!(fault(s.sample(&bad, &p, window).map(drop)), want);
                let mut mask = |scores: &mut [f32]| scores[1] = -INF;
                let masked = s.sample_with_mask(&bad, &p, window, Some(&mut mask));
                assert_eq!(fault(masked.map(drop)), want);
                let told = s.sample_reporting(&bad, &p, window, None, true);
                assert_eq!(fault(told.map(drop)), want);
                let mut fresh = Sampler::new(9);
                let after = s.sample(&good, &p, window);
                assert_eq!(after, fresh.sample(&good, &p, window));
            }
        }
        let greedy = of(0.0, vec![]);
        let chosen = |id| Sampler::new(1).sample(&folded(id), &greedy, window);
        assert_eq!(chosen(Some(70_000)), Ok(70_000));
        assert_eq!(chosen(None).unwrap_err().fault, RowFault::OnDevice);
    }

    #[test]
    fn a_row_needs_one_finite_score_and_no_nan_or_plus_infinity() {
        assert_eq!(check_row(&[-INF, 1.0, -f32::MAX]), Ok(()));
        assert_eq!(check_row(&folded(Some(7))), Ok(()));
        // At the end as well as the start, and a NaN named before an infinity.
        for (row, fault) in [
            (vec![f32::NAN, 1.0], RowFault::Nan { token: 0 }),
            (vec![1.0, INF, f32::NAN], RowFault::Nan { token: 2 }),
            (vec![1.0, -f32::NAN], RowFault::Nan { token: 1 }),
            (vec![1.0, 2.0, INF], RowFault::Infinite { token: 2 }),
            (vec![-INF, -INF], RowFault::NothingFinite),
            (vec![], RowFault::NothingFinite),
            (folded(None), RowFault::OnDevice),
        ] {
            assert_eq!(check_row(&row), Err(fault), "{row:?}");
        }
    }

    #[test]
    fn a_vector_is_finite_throughout() {
        assert!(UnusableVector::check(&[0.0, -f32::MAX]).is_ok());
        for bad in [f32::NAN, INF, -INF] {
            assert!(UnusableVector::check(&[1.0, bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_error_names_the_position_the_token_and_whose_row_it_is() {
        let of = |drafter| UnusableRow {
            position: 39,
            fault: RowFault::Nan { token: 4 },
            backend: Backend::Cpu,
            drafter,
        };
        let text = of(false).to_string();
        for part in ["the model's output", "position 39", "token 4", "(cpu)"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert!(!text.contains("drafter"), "{text}");
        let text = of(true).to_string();
        for part in ["the draft model's output", "run without the drafter"] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }
}
