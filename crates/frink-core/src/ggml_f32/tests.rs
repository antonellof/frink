//! The portable forms against the C they transcribe.

use super::*;

/// Values whose products and sums round differently fused and
/// unfused, so each order below is told apart from the others.
fn rows(n: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
    let x = (0..n)
        .map(|i| ((i as u32 * 7 + seed) as f32 * 0.37).sin() * 1.7)
        .collect();
    let y = (0..n)
        .map(|i| ((i as u32 * 3 + seed) as f32 * 0.11).cos() * 0.9)
        .collect();
    (x, y)
}

/// The SSE3 body accumulates unfused, in the registers and in the
/// leftovers: `-1` then `(1 + 2^-12)^2` into one lane is `2^-11`
/// with the product rounded first, `2^-11 + 2^-24` fused (the NEON
/// form). Element 32 is register 0, lane 0 of the second step; of
/// 33 elements it is the one leftover.
#[test]
fn the_sse3_body_and_its_leftovers_are_unfused() {
    let a = 1.0 + 2f32.powi(-12);
    for n in [64, 33] {
        let mut x = vec![0f32; n];
        let mut y = vec![0f32; n];
        (x[0], y[0]) = (1.0, -1.0);
        (x[32], y[32]) = (a, a);
        assert_eq!(vec_dot_sse3(&x, &y), 2f32.powi(-11), "n = {n}");
        assert_eq!(
            vec_dot_neon(&x, &y),
            2f32.powi(-11) + 2f32.powi(-24),
            "n = {n}"
        );
    }
}

/// The leftover loop: the products of every whole group of
/// four (on x86 too: GCC, #759) added unfused in order, the rest fused
/// where the build has FMA (unfused without, #811). Measured: a
/// 4-wide `attn_rel_bias` row and an 8-wide head are unfused, a
/// 2-state depth mix fused (libllama `ee467158`, Apple silicon). The
/// SSE3 body, without FMA, adds them all unfused (#801).
#[test]
fn the_leftover_loop_is_unfused_by_groups_and_fused_after() {
    for n in [1, 2, 3, 4, 6, 8, 12] {
        let (x, y) = rows(n, n as u32);
        let split = n - n % 4;
        let mut want = 0f32;
        for i in 0..split {
            want += x[i] * y[i];
        }
        for i in split..n {
            want = x[i].mul_add(y[i], want);
        }
        // A build without FMA contracts nothing (#811), and the SSE3
        // body (x86 without AVX) adds every leftover unfused
        // ([`vec_dot_sse3`], #801).
        let unfused = x.iter().zip(&y).fold(0f32, |s, (a, b)| s + a * b);
        let want_loop = if loop_contracts() { want } else { unfused };
        let want_dot = if F32Body::host() == F32Body::Sse3 {
            unfused
        } else {
            want_loop
        };
        assert_eq!(vec_dot(&x, &y).to_bits(), want_dot.to_bits(), "n = {n}");
        assert_eq!(
            scalar_loop_dot(&x, &y).to_bits(),
            want_loop.to_bits(),
            "n = {n}"
        );
    }
    // The two halves must disagree somewhere, or this pins nothing.
    let differs = (1..64u32).any(|s| {
        let (x, y) = rows(4, s);
        let fused = x.iter().zip(&y).fold(0f32, |a, (p, q)| p.mul_add(*q, a));
        fused.to_bits() != scalar_loop_dot(&x, &y).to_bits()
    });
    assert!(differs);
}

/// The vector body on NEON: four registers of four fused lanes per
/// 16 elements, `x0 += x2; x1 += x3; x0 += x1`, then `vaddvq`.
#[cfg(target_arch = "aarch64")]
#[test]
fn the_neon_body_reduces_as_ggml_f32x4_reduce() {
    let (x, y) = rows(32, 5);
    let mut s = [[0f32; 4]; 4];
    for i in (0..32).step_by(16) {
        for (j, reg) in s.iter_mut().enumerate() {
            for (l, lane) in reg.iter_mut().enumerate() {
                let e = i + 4 * j + l;
                *lane = x[e].mul_add(y[e], *lane);
            }
        }
    }
    let r: [f32; 4] = std::array::from_fn(|l| (s[0][l] + s[2][l]) + (s[1][l] + s[3][l]));
    let want = (r[0] + r[1]) + (r[2] + r[3]);
    assert_eq!(vec_dot(&x, &y).to_bits(), want.to_bits());
}

/// `tinyBLAS` on NEON: one register of fused lanes, then `vaddvq`.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_tinyblas_cell_is_one_register_of_fused_lanes() {
    let (x, y) = rows(32, 9);
    let mut c = [0f32; 4];
    for i in (0..32).step_by(4) {
        for (l, lane) in c.iter_mut().enumerate() {
            *lane = x[i + l].mul_add(y[i + l], *lane);
        }
    }
    assert_eq!(
        sgemm_dot(&x, &y).to_bits(),
        ((c[0] + c[1]) + (c[2] + c[3])).to_bits()
    );
    let differs = (0..64u32).any(|s| {
        let (x, y) = rows(32, s);
        vec_dot(&x, &y) != sgemm_dot(&x, &y)
    });
    assert!(differs, "the two kernels must round differently somewhere");
}

/// `llamafile_sgemm` takes two columns or more (four on NEON), whole
/// `KN` steps on NEON, and rows in fours.
#[test]
fn tinyblas_takes_the_shapes_llamafile_accepts() {
    assert!(
        !takes_sgemm(128, 1, 2304),
        "a decode token is ggml_vec_dot_f32"
    );
    if cfg!(target_arch = "aarch64") {
        assert!(fits_sgemm(128, 5, 2304), "a 5-token prompt is tinyBLAS");
        assert!(
            !fits_sgemm(1025, 24, 16),
            "m % 4 refused (the relative bias)"
        );
        assert!(!fits_sgemm(1, 32, 2), "k % 4 refused (the depth mix)");
        assert!(!fits_sgemm(128, 3, 2304), "fewer than four columns refused");
    }
    assert_eq!(takes_sgemm(128, 8, 2304), has_sgemm());
}

/// `ggml_sum_rows` follows the host's ggml: `vDSP_sve` on macOS (at
/// eight elements lane `i % 4`, then `vaddvq`), an f64 loop elsewhere,
/// which is what CI's Linux oracle runs. The other lengths are sums
/// of every element once.
#[test]
fn vec_sum_follows_the_target_os() {
    // Weights whose two sums round apart, so the test can tell them.
    let (x, f64_sum, vdsp) = (0..256u32)
        .map(|seed| {
            let x: Vec<f32> = (0..8)
                .map(|i| 0.1 + ((i * 13 + seed) as f32 * 1.3).sin() * 0.07)
                .collect();
            let f64_sum = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
            let l: [f32; 4] = std::array::from_fn(|i| x[i] + x[i + 4]);
            (x, f64_sum, (l[0] + l[1]) + (l[2] + l[3]))
        })
        .find(|(_, a, b)| a != b)
        .expect("some eight weights sum differently in the two orders");
    let want = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        vdsp
    } else {
        f64_sum
    };
    assert_eq!(vec_sum(&x).to_bits(), want.to_bits());
    for n in [0, 1, 3, 6, 128, 131] {
        let x: Vec<f32> = (0..n).map(|i| ((i * 37 + 5) as f32 * 0.7).sin()).collect();
        let exact = x.iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        assert!((vec_sum(&x) - exact).abs() < 1e-5, "{n} elements");
    }
}

/// `ggml_mul_mat`'s kernel follows the shape: a prompt ubatch of five
/// tokens through a `[32, 4]` router takes `tinyBLAS` where the host's
/// build has it, a decode token `ggml_vec_dot_f32`.
#[test]
fn mul_mat_col_takes_the_kernel_the_shape_selects() {
    let (a, x) = (0..256u32)
        .map(|seed| {
            let (a, _) = rows(4 * 32, seed);
            let (x, _) = rows(32, seed + 1);
            (a, x)
        })
        .find(|(a, x)| {
            a.as_chunks::<32>()
                .0
                .iter()
                .any(|r| vec_dot(r, x) != sgemm_dot(r, x))
        })
        .expect("the two kernels round apart somewhere");
    let decode = mul_mat_col(&a, 32, &x, 1);
    let prompt = mul_mat_col(&a, 32, &x, 5);
    for (r, row) in a.as_chunks::<32>().0.iter().enumerate() {
        assert_eq!(decode[r].to_bits(), vec_dot(row, &x).to_bits());
        let want = if takes_sgemm(4, 5, 32) {
            sgemm_dot(row, &x)
        } else {
            vec_dot(row, &x)
        };
        assert_eq!(prompt[r].to_bits(), want.to_bits());
    }
    assert_eq!(decode != prompt, has_sgemm());
}

#[test]
fn v_expf_is_expf_to_within_an_ulp() {
    for i in -200..=0 {
        let x = i as f32 * 0.37;
        let (a, b) = (v_expf(x), x.exp());
        assert!((a - b).abs() <= b * 2.0 * f32::EPSILON, "{x}: {a} vs {b}");
    }
}

/// Past the normal range `ggml_v_expf` takes its scaled path: a
/// masked cell's `-inf` is exactly 0 (not the NaN the fast path
/// makes of it), and an argument between `-126 ln 2` and `-192 ln 2`
/// is still close to `expf`.
#[test]
fn v_expf_takes_the_scaled_path_past_the_normal_range() {
    assert_eq!(v_expf(f32::NEG_INFINITY).to_bits(), 0);
    assert_eq!(v_expf(-200.0).to_bits(), 0);
    for i in 0..40 {
        let x = -88.0 - i as f32 * 0.37;
        let (a, b) = (v_expf(x), x.exp());
        assert!((a - b).abs() <= b * 1e-5 + 1e-44, "{x}: {a} vs {b}");
    }
}

/// The two row updates differ where the reference's compilers do: a
/// `ggml_vec_mad_f32` is contracted on every host, and a running sum
/// is fused by clang on arm64 and rounded product first by GCC.
#[test]
fn a_mad_is_contracted_and_a_running_sum_follows_the_compiler() {
    let x: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
    let y0: Vec<f32> = (0..37).map(|i| (i as f32 * 0.91).cos()).collect();
    let (mut mad, mut sum) = (y0.clone(), y0.clone());
    vec_mad(&mut mad, &x, 0.333);
    add_scaled(&mut sum, &x, 0.333);
    let mut apart = 0;
    for i in 0..37 {
        let (fused, rounded) = (x[i].mul_add(0.333, y0[i]), y0[i] + x[i] * 0.333);
        apart += usize::from(fused != rounded);
        assert_eq!(mad[i].to_bits(), contracted(x[i], 0.333, y0[i]).to_bits());
        let want = if cfg!(target_arch = "aarch64") {
            fused
        } else {
            rounded
        };
        assert_eq!(sum[i].to_bits(), want.to_bits());
    }
    assert!(apart > 0, "the two roundings never differed");
}

/// `soft_max_ext` with a mask and a sink: the mask cell added after
/// the scale, a masked cell weighing exactly 0, the sink raising the
/// max and joining the sum through `expf`.
#[test]
fn soft_max_ext_masks_and_takes_the_sink_into_max_and_sum() {
    let n = 21;
    let x0: Vec<f32> = (0..n).map(|i| (i as f32 * 0.71).sin() * 3.0).collect();
    let mask: Vec<f32> = (0..n)
        .map(|i| {
            if i % 5 == 3 {
                f32::NEG_INFINITY
            } else {
                (i as f32 * 0.3).cos()
            }
        })
        .collect();
    let (scale, sink) = (0.37f32, 4.5f32);
    let mut w: Vec<f32> = x0.iter().zip(&mask).map(|(v, m)| v * scale + m).collect();
    let max = w.iter().copied().fold(sink, f32::max);
    assert_eq!(max, sink, "the sink must be the max, or this pins nothing");
    // Held to libggml's answers in `libggml_tests`.
    let mut sum = vec_soft_max(&mut w, max);
    sum += f64::from((sink - max).exp());
    let inv = (1.0 / sum) as f32;
    let want: Vec<f32> = w.iter().map(|v| v * inv).collect();
    let mut got = x0.clone();
    soft_max_ext(&mut got, scale, Some((&mask, 1.0)), Some(sink));
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "cell {i}");
        if i % 5 == 3 {
            assert_eq!(a.to_bits(), 0, "a masked cell weighs exactly 0");
        }
    }
}

/// Both eight-lane kernels round the product first on x86 with AVX but
/// no FMA: `-1` then `(1 + 2^-12)^2` into lane 0 is `2^-11` there and
/// `2^-11 + 2^-24` fused. The host's own form is the one its ggml has.
#[test]
fn the_eight_lane_kernels_fuse_only_with_fma() {
    let a = 1.0 + 2f32.powi(-12);
    let (rounded, fused) = (2f32.powi(-11), 2f32.powi(-11) + 2f32.powi(-24));
    // Lane 0 of the second step: element 8 of a cell, 32 of a dot.
    let one = |n: usize, at: usize| {
        let (mut x, mut y) = (vec![0f32; n], vec![0f32; n]);
        (x[0], y[0]) = (1.0, -1.0);
        (x[at], y[at]) = (a, a);
        (x, y)
    };
    let (x, y) = one(16, 8);
    assert_eq!(sgemm_cell8(&x, &y, f32::mul_add), fused);
    assert_eq!(sgemm_cell8(&x, &y, unfused), rounded);
    let (u, v) = one(64, 32);
    let dot = |madd: fn(f32, f32, f32) -> f32| {
        vec_dot_lanes::<8>(&u, &v, madd, hadd8_any, LOOP_VF, false)
    };
    assert_eq!(dot(f32::mul_add), fused);
    assert_eq!(dot(unfused), rounded);
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") {
        let want = if std::is_x86_feature_detected!("fma") {
            fused
        } else {
            rounded
        };
        assert_eq!(sgemm_dot(&x, &y), want);
        assert_eq!(vec_dot(&u, &v), want);
    }
}
