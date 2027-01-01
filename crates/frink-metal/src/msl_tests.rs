//! The pieces of MSL that kernels share, held to the bit on inputs that tell
//! the right order or rounding from the others. Hardware tests, `#[ignore]`d:
//! `cargo test -p frink-metal --features metal -- --ignored msl_tests`.

use crate::bind::testing::{launch, noise};
use crate::bind::{f, u};
use crate::error_bound::{apply, close, mul, sum, v, V};

const SRC: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    rounded_msl!(),
    row_order_msl!(),
    r#"
kernel void msl_tests_apart(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    out[i] = rounded(a[i], b[i]) + c[i];
    out[n + i] = a[i] + added(b[i], c[i]);
}

// A row's terms, `exp` of the exponents given, and both sums.
kernel void msl_tests_ordered(
    device const float* x [[buffer(0)]],
    device const float* exponents [[buffer(1)]],
    device const float* row [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    constant float& most [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (lane < n) {
        out[lane] = softmax_term(x[lane], scale, most, n);
        out[n + lane] = exp(exponents[lane]);
    }
    const float shares = softmax_sum(x, n, scale, most, lane);
    const float all = row_sum(row, n, lane);
    if (lane == 0u) {
        out[2u * n] = shares;
        out[2u * n + 1u] = all;
    }
}
"#
);

/// A MUL and an ADD of their own, as `kernel_bin_fuse` (binbcast.metal) has them:
/// fast math contracts the one and moves the brackets of the other.
#[test]
#[ignore = "needs Metal"]
fn a_product_and_a_sum_are_rounded_by_themselves() {
    let n = 64;
    let [a, b, c] = [1, 2, 3].map(|seed| noise(n, seed, 1.5));
    let got = launch((SRC, "msl_tests_apart"), 2, &[&a, &b, &c], 2 * n, &[u(n)]);
    let of =
        |f: fn(f32, f32, f32) -> f32| -> Vec<f32> { (0..n).map(|i| f(a[i], b[i], c[i])).collect() };
    let product = of(|a, b, c| a * b + c);
    assert_ne!(product, of(|a, b, c| a.mul_add(b, c)));
    assert_eq!(&got[..n], product, "rounded");
    let sum = of(|a, b, c| a + (b + c));
    assert_ne!(sum, of(|a, b, c| a + b + c));
    assert_eq!(&got[n..], sum, "added");
}

/// Up to 8 a row is taken one by one, and the softmax rounds `x * scale`
/// (kernel_soft_max_short); from there by fours where it can be
/// (kernel_soft_max_4, kernel_sum_rows_f32_f32_4). All but one four are nothing
/// there, since the order in which a simdgroup adds its lanes is the device's.
///
/// What is wider than 8 upstream leaves to fast math, whose choice is the
/// compiler's. To the bit it is known for the GPUs that ggml-metal multiplies
/// on; on GitHub's virtual one a sum was the next float (#1247), so there it is
/// within what any order and any contraction may give.
#[test]
#[ignore = "needs Metal"]
fn a_row_is_summed_in_the_order_of_its_width() {
    for (n, seed) in [7usize, 8, 12, 32]
        .iter()
        .flat_map(|n| (0..8).map(move |s| (*n, s)))
    {
        let (scale, most) = (0.37f32, 0.21f32);
        let some = if n <= 8 { n } else { 4 };
        let (mut x, mut row) = (noise(n, 2 * seed + 1, 2.0), noise(n, 2 * seed + 2, 2.0));
        x[some..].fill(-1e4);
        row[some..].fill(0.0);
        let rounded: Vec<f32> = x.iter().map(|x| x * scale - most).collect();
        let got = launch(
            (SRC, "msl_tests_ordered"),
            1,
            &[&x, &rounded, &row],
            2 * n + 2,
            &[u(n), f(scale), f(most)],
        );
        if n <= 8 {
            let fused = x.iter().map(|x| x.mul_add(scale, -most));
            assert_ne!(rounded, fused.collect::<Vec<f32>>(), "{n}: tells nothing");
            assert_eq!(got[..n], got[n..2 * n], "{n}: the terms");
        }
        let in_order = |v: &[f32]| v.iter().fold(0.0f32, |s, x| s + x);
        if n > 8 && !crate::ggml_multiplies_here() {
            let terms = x[..some].iter().map(|x| {
                let exponent = sum(&[mul(v(*x), v(scale)), v(-most)]);
                let slope = (exponent.0 + exponent.1).exp();
                apply(exponent, f64::exp, slope, 4.0)
            });
            let shares = sum(&terms.collect::<Vec<V>>());
            let all = sum(&row[..some].iter().copied().map(v).collect::<Vec<V>>());
            close(&got[2 * n..], &[shares, all], &format!("{n}: the sums"));
            continue;
        }
        assert_eq!(got[2 * n], in_order(&got[..some]), "{n}: the shares");
        assert_eq!(got[2 * n + 1], in_order(&row[..some]), "{n}: the sum");
    }
}
