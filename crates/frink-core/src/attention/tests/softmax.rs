use super::super::softmax::softmax_row_exp_sum_scalar;

/// The blocked kernel and its query-outer reference share
/// `softmax_row_exp_sum`, so their bit-equality test cannot see a
/// wrong exponential -- it would be equally wrong on both sides.
/// This is the test that can: the vectorised routine against
/// `f32::exp`, i.e. against libm, which is what the kernel called
/// before.
///
/// Swept: every length from 0 through twice the widest vector so all
/// four NEON and all eight AVX2 tail positions are hit; rows whose
/// spread is far past the `-87` clamp, where the vector form floors
/// at `~1.6e-38` and libm returns a true zero; a constant row, where
/// every term is `exp(0)` and the sum must come out at exactly the
/// row length; and a row of one.
#[test]
fn vectorised_softmax_row_matches_the_scalar_libm_form() {
    fn libm_reference(x: &[f32]) -> (Vec<f32>, f32) {
        let m = x.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s));
        let out: Vec<f32> = x.iter().map(|s| (s - m).exp()).collect();
        let mut l = 0f32;
        for &e in out.iter() {
            l += e;
        }
        (out, l)
    }

    // `spread` scales the score range: 200.0 pushes the low tail
    // past the clamp, 0.0 makes every score identical.
    for spread in [1.0f32, 8.0, 200.0, 0.0] {
        for n in (0..=17).chain([31, 32, 33, 64, 127, 512]) {
            let row: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.37 - 1.1).sin() * spread)
                .collect();
            let (want, want_l) = libm_reference(&row);

            let mut got = row.clone();
            let got_l = super::softmax_row_exp_sum(&mut got);

            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-6 * w + 1e-30,
                    "spread {spread} n {n} slot {i}: vector {g} vs libm {w}"
                );
            }
            assert!(
                (got_l - want_l).abs() <= 1e-5 * want_l.max(1.0),
                "spread {spread} n {n}: sum {got_l} vs libm {want_l}"
            );
            if n == 0 {
                assert_eq!(got_l, 0.0, "an empty visible range normalises to nothing");
            }
            if spread == 0.0 && n > 0 {
                // Every score equal means every term is `exp(0)`, and
                // the routine has to return that as *exactly* 1.0 --
                // an approximation that drifts at zero would bias
                // every uniform attention row.
                for (i, g) in got.iter().enumerate() {
                    assert_eq!(*g, 1.0, "n {n} slot {i}: exp(0) must be exact");
                }
            }
        }
    }
}

/// Replacing libm's `expf` and a sequential `f32` sum changes the
/// last bits of every attention probability, and across a 26-layer
/// prefill that is enough to move a greedy argmax on a near-tie. So
/// "different from what the scalar form produced" is not the
/// question worth asking, because the answer is yes and will stay
/// yes. "Further from the true softmax" is the question, and this
/// answers it against an `f64` ground truth.
///
/// Measured on this sweep: the probabilities come out at the same
/// accuracy as the scalar form (both within a factor of two of each
/// other, both growing together with the spread of the row, because
/// the shared error term is rounding `score - max` into `f32`, not
/// the exponential); the normaliser comes out **better**, by 3x to
/// 10x, because four partial sums is a pairwise reduction and
/// `l += *s` down the row is not.
#[test]
fn the_vectorised_softmax_is_no_less_accurate_than_the_scalar_one() {
    for spread in [1.0f64, 6.0, 20.0] {
        for n in [64usize, 253, 512] {
            let row: Vec<f64> = (0..n)
                .map(|i| ((i as f64) * 0.37 - 1.1).sin() * spread)
                .collect();

            // Ground truth: the same reduction in `f64`.
            let m64 = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let truth: Vec<f64> = row.iter().map(|s| (s - m64).exp()).collect();
            let truth_l: f64 = truth.iter().sum();

            let f32_row: Vec<f32> = row.iter().map(|&s| s as f32).collect();

            let mut vector = f32_row.clone();
            let vector_l = super::softmax_row_exp_sum(&mut vector);
            let mut scalar = f32_row.clone();
            let scalar_l = softmax_row_exp_sum_scalar(&mut scalar);

            let worst = |got: &[f32]| -> f64 {
                got.iter()
                    .zip(truth.iter())
                    .map(|(&g, &t)| ((g as f64) - t).abs() / t)
                    .fold(0.0, f64::max)
            };
            let (ev, es) = (worst(&vector), worst(&scalar));
            let lv = ((vector_l as f64) - truth_l).abs() / truth_l;
            let ls = ((scalar_l as f64) - truth_l).abs() / truth_l;
            let eps = f64::from(f32::EPSILON);

            // Probabilities: the same accuracy, within a factor of
            // two either way. Neither form is the error term here --
            // rounding `score - max` into `f32` is, which is why the
            // error grows with the spread of the row and why both
            // forms grow with it together.
            assert!(
                ev <= 2.0 * es.max(eps) && ev <= 64.0 * eps,
                "spread {spread} n {n}: vector probabilities err {ev:e} \
                 against scalar {es:e}"
            );

            // The normaliser: the vector form is the better one,
            // every time. Four (or eight) partial sums is a pairwise
            // reduction; `l += *s` down a 512-wide row is not.
            assert!(
                lv <= ls.max(eps),
                "spread {spread} n {n}: vector normaliser err {lv:e} \
                 against scalar {ls:e}"
            );
        }
    }
}

/// The row max must be the true max whichever lane it lands in, and
/// the largest term must come back as exactly `1.0`, because the
/// caller divides by the sum rather than tracking a running maximum.
#[test]
fn softmax_row_finds_its_maximum_in_every_lane_position() {
    for n in 1usize..=20 {
        for peak in 0..n {
            let mut row: Vec<f32> = (0..n).map(|i| -(i as f32) - 3.0).collect();
            row[peak] = 12.5;
            let l = super::softmax_row_exp_sum(&mut row);
            assert_eq!(row[peak], 1.0, "n {n} peak {peak}: the max term is exp(0)");
            for (i, &p) in row.iter().enumerate() {
                assert!(p <= 1.0, "n {n} peak {peak} slot {i}: {p} exceeds the max");
            }
            assert!(l >= 1.0, "n {n} peak {peak}: sum {l} must include the max");
        }
    }
}
