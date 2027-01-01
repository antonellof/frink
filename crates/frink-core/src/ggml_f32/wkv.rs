//! `ggml_rwkv_wkv7`, RWKV-7's recurrence over a matrix a head.

use super::{loop_contracts, scalar_loop_dot, unfused, vec_dot, F32Body};

/// What a head's width must be a multiple of: the longest step ggml's kernel
/// is built with (`GGML_F32_STEP`, AVX-512's). It goes over a head in such
/// steps and has no loop for what is left, so it reads and writes past a
/// head of any other width.
pub const WKV_STEP: usize = 64;

/// Consecutive tokens of one sequence, each `[n_head][head_size]` wide.
#[derive(Debug, Clone, Copy)]
pub struct WkvRows<'a> {
    pub r: &'a [f32],
    pub w: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub a: &'a [f32],
    pub b: &'a [f32],
}

/// `ggml_compute_forward_rwkv_wkv7_f32`, in place on `state`
/// (`[n_head][head_size][head_size]`). For every token, head and row `i` of
/// the head's matrix `s`:
///
/// ```text
/// sa     = a . s[i]
/// s[i]   = v[i] * k + s[i] * w + sa * b
/// out[i] = s[i] . r
/// ```
///
/// Heads share nothing, so one parallel region runs every token of a head, as
/// ggml divides the heads between its threads; the split rounds nothing.
pub fn wkv7(head_size: usize, rows: WkvRows<'_>, state: &mut [f32], out: &mut [f32]) {
    assert!(
        head_size > 0 && head_size.is_multiple_of(WKV_STEP),
        "a head of {head_size}"
    );
    let WkvRows { r, w, k, v, a, b } = rows;
    for x in [r, w, k, v, a, b] {
        assert_eq!(x.len(), out.len(), "one row a token each");
    }
    let host = F32Body::host();
    let dot = match host {
        F32Body::Scalar => scalar_loop_dot,
        _ => vec_dot,
    };
    by_heads(head_size, state, out, |at, _, s, out| {
        let head = at..at + head_size;
        let (r, w, k) = (&r[head.clone()], &w[head.clone()], &k[head.clone()]);
        let (v, a, b) = (&v[head.clone()], &a[head.clone()], &b[head]);
        for ((s, v), out) in s.chunks_exact_mut(head_size).zip(v).zip(out) {
            let sa = dot(a, s);
            step_row(s, *v, k, w, sa, b);
            *out = dot(s, r);
        }
    });
}

/// Runs `body` for every head over the tokens of `out` in order, heads in
/// parallel: `(at, channel, matrix, out)`, the head's first value in the
/// tokens' rows and in one row, its matrix, and its zeroed part of the token's
/// output.
pub(super) fn by_heads(
    head_size: usize,
    state: &mut [f32],
    out: &mut [f32],
    body: impl Fn(usize, usize, &mut [f32], &mut [f32]) + Sync,
) {
    assert!(head_size > 0);
    let width = state.len() / head_size;
    assert_eq!(state.len(), width * head_size);
    assert!(width > 0 && width.is_multiple_of(head_size));
    assert!(out.len().is_multiple_of(width));
    let n = out.len() / width;
    if n == 0 {
        return;
    }
    // Each head's outputs as `[n_head][n][head_size]`, so that a task owns
    // one run of them.
    let mut by_head = vec![0f32; out.len()];
    crate::par::chunks_mut2_by(
        state,
        &mut by_head,
        head_size * head_size,
        n * head_size,
        1,
        |h, s, out| {
            let channel = h * head_size;
            for (t, out) in out.chunks_exact_mut(head_size).enumerate() {
                body(t * width + channel, channel, s, out);
            }
        },
    );
    for (t, out) in out.chunks_exact_mut(width).enumerate() {
        for (h, out) in out.chunks_exact_mut(head_size).enumerate() {
            let src = (h * n + t) * head_size;
            out.copy_from_slice(&by_head[src..src + head_size]);
        }
    }
}

/// `s = v*k + s*w + sa*b`: the first product rounded, the other two fused
/// where the host's `GGML_F32_VEC_FMA` is.
fn step_row(s: &mut [f32], v: f32, k: &[f32], w: &[f32], sa: f32, b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        // Without the target feature every `mul_add` is a libm call.
        #[target_feature(enable = "fma,avx")]
        fn fused(s: &mut [f32], v: f32, k: &[f32], w: &[f32], sa: f32, b: &[f32]) {
            step_row_by(s, v, k, w, sa, b, f32::mul_add);
        }
        if loop_contracts() && std::is_x86_feature_detected!("avx") {
            // SAFETY: `loop_contracts` is the FMA probe on x86 and AVX was
            // just detected, the two features `fused` needs. Its scalar twin
            // is the same body called on any host
            // (`a_row_is_stepped_element_by_element`).
            unsafe { fused(s, v, k, w, sa, b) };
            return;
        }
    }
    if loop_contracts() {
        step_row_by(s, v, k, w, sa, b, f32::mul_add);
    } else {
        step_row_by(s, v, k, w, sa, b, unfused);
    }
}

#[inline(always)] // into a caller's target features
fn step_row_by(
    s: &mut [f32],
    v: f32,
    k: &[f32],
    w: &[f32],
    sa: f32,
    b: &[f32],
    madd: impl Fn(f32, f32, f32) -> f32,
) {
    for (((s, k), w), b) in s.iter_mut().zip(k).zip(w).zip(b) {
        *s = madd(sa, *b, madd(*s, *w, v * k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
            (x >> 8) as f32 / 4_194_304.0 - 1.0
        };
        (0..n).map(|_| next()).collect()
    }

    /// Against the recurrence written out in f64, three heads over four
    /// tokens from a state that is not zero.
    ///
    /// Sabotage: read `k` for `w` in `step_row_by`, take `sa` after the
    /// update, or take the next head's `v`.
    #[test]
    fn the_recurrence_is_the_one_written_out() {
        const S: usize = WKV_STEP;
        let (heads, n) = (3, 4);
        let width = heads * S;
        let x: Vec<Vec<f32>> = (1..7).map(|i| noise(n * width, i)).collect();
        let mut state = noise(width * S, 9);
        let mut want: Vec<f64> = state.iter().map(|&v| f64::from(v)).collect();
        let mut out = vec![0f32; n * width];
        let rows = WkvRows {
            r: &x[0],
            w: &x[1],
            k: &x[2],
            v: &x[3],
            a: &x[4],
            b: &x[5],
        };
        wkv7(S, rows, &mut state, &mut out);
        let of = |i: usize, e: usize| f64::from(x[i][e]);
        for (i, got) in out.iter().enumerate() {
            let (first, row) = (i - i % S, i % width);
            let s = &mut want[row * S..(row + 1) * S];
            let sa: f64 = (0..S).map(|j| of(4, first + j) * s[j]).sum();
            for (j, s) in s.iter_mut().enumerate() {
                let e = first + j;
                *s = of(3, i) * of(2, e) + *s * of(1, e) + sa * of(5, e);
            }
            let y: f64 = (0..S).map(|j| s[j] * of(0, first + j)).sum();
            assert!((y - f64::from(*got)).abs() < 1e-3 * y.abs().max(1.0), "{i}");
        }
        let far = state
            .iter()
            .zip(&want)
            .map(|(a, b)| (f64::from(*a) - b).abs());
        assert!(far.fold(0.0, f64::max) < 1e-3);
    }

    /// The vectorised row is the plain one, bit for bit, in the form this
    /// host's ggml is built with.
    #[test]
    fn a_row_is_stepped_element_by_element() {
        let (s, k, w, b) = (noise(128, 1), noise(128, 2), noise(128, 3), noise(128, 4));
        let (v, sa) = (0.37, -1.9);
        let mut got = s.clone();
        step_row(&mut got, v, &k, &w, sa, &b);
        for i in 0..s.len() {
            let want = if loop_contracts() {
                sa.mul_add(b[i], s[i].mul_add(w[i], v * k[i]))
            } else {
                v * k[i] + s[i] * w[i] + sa * b[i]
            };
            assert_eq!(got[i].to_bits(), want.to_bits(), "{i}");
        }
    }
}
