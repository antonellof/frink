//! For the kernels' scalar references: a value in `f64` with the error that
//! single precision may add on the way to it.

use crate::bind::testing::{within, EPS};

/// A value, and how far single precision may be off it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct V(pub(crate) f64, pub(crate) f64);

pub(crate) fn v(x: f32) -> V {
    V(f64::from(x), 0.0)
}

/// A sum in whatever order: a rounding a term, of at most all of them.
pub(crate) fn sum(terms: &[V]) -> V {
    let most: f64 = terms.iter().map(|t| t.0.abs() + t.1).sum();
    let carried: f64 = terms.iter().map(|t| t.1).sum();
    let value = terms.iter().map(|t| t.0).sum();
    V(value, carried + 1.01 * EPS * terms.len() as f64 * most)
}

pub(crate) fn mul(a: V, b: V) -> V {
    let value = a.0 * b.0;
    let carried = a.0.abs() * b.1 + b.0.abs() * a.1 + a.1 * b.1;
    V(value, carried + 1.01 * EPS * (value.abs() + carried))
}

/// `f` at `x`, no steeper than `slope` near it, itself off by `ulps` units
/// in the last place (Metal's table of fast-math accuracies).
pub(crate) fn apply(x: V, f: impl Fn(f64) -> f64, slope: f64, ulps: f64) -> V {
    let value = f(x.0);
    let carried = slope * x.1;
    V(value, carried + 2.02 * EPS * ulps * (value.abs() + carried))
}

pub(crate) fn close(got: &[f32], want: &[V], what: &str) {
    assert!(got.iter().any(|g| *g != 0.0), "{what}: all zero");
    let want: Vec<(f64, f64)> = want.iter().map(|w| (w.0, w.1)).collect();
    within(got, &want, what);
}

/// `softmax(x)` by way of the largest term.
pub(crate) fn softmax(x: &[V]) -> Vec<V> {
    let most = x.iter().copied().max_by(|a, b| a.0.total_cmp(&b.0));
    let most = most.expect("a term");
    let exps = x.iter().map(|x| {
        let x = sum(&[*x, V(-most.0, most.1)]);
        apply(x, f64::exp, x.0.exp() * 1.01, 2.0)
    });
    let exps: Vec<V> = exps.collect();
    let all = sum(&exps);
    let part = apply(all, |a| 1.0 / a, 1.01 / (all.0 * all.0), 2.5);
    exps.iter().map(|e| mul(*e, part)).collect()
}
