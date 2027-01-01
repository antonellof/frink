//! `ggml_rwkv_wkv6` and `ggml_gated_linear_attn`, RWKV-6's recurrence over a
//! matrix a head and the one `rwkv6qwen2` has in its place.

use super::loop_contracts;
use super::wkv::by_heads;

/// Consecutive tokens of one sequence, each `[n_head][head_size]` wide.
#[derive(Debug, Clone, Copy)]
pub struct Wkv6Rows<'a> {
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub r: &'a [f32],
    /// What of the matrix is left after the token.
    pub w: &'a [f32],
    /// `time_mix_first`, `[n_head][head_size]`: how much of its own key a
    /// token reads beside the matrix before it. `None` is the gated linear
    /// attention, where a token reads the matrix after it, and the receptance
    /// is scaled by `head_size^-0.5`.
    pub first: Option<&'a [f32]>,
}

/// `ggml_compute_forward_rwkv_wkv6_f32` and `ggml_compute_forward_gla_f32`, in
/// place on `state` (`[n_head][head_size][head_size]`). For every token, head
/// and row `i` of the head's matrix `s`, `kv = v * k[i]` and:
///
/// ```text
/// out += (first[i] * kv + s[i]) * r[i]
/// s[i] = s[i] * w[i] + kv
/// ```
///
/// Without `first`, `s[i]` is stepped before it is read.
pub fn wkv6(head_size: usize, rows: Wkv6Rows<'_>, state: &mut [f32], out: &mut [f32]) {
    let Wkv6Rows { k, v, r, w, first } = rows;
    for x in [k, v, r, w] {
        assert_eq!(x.len(), out.len(), "one row a token each");
    }
    if let Some(first) = first {
        assert_eq!(first.len() * head_size, state.len(), "one a channel");
    }
    // `pow(head_size, -0.5f)`, which C++ computes in double precision.
    let scale = match first {
        Some(_) => 1.0,
        None => (head_size as f64).powf(-0.5) as f32,
    };
    by_heads(head_size, state, out, |at, channel, s, out| {
        for (i, s) in s.chunks_exact_mut(head_size).enumerate() {
            let step = Step {
                k: k[at + i],
                r: r[at + i] * scale,
                w: w[at + i],
                first: first.map(|f| f[channel + i]),
            };
            step_row(s, out, &v[at..at + head_size], step);
        }
    });
}

#[derive(Clone, Copy)]
struct Step {
    k: f32,
    r: f32,
    w: f32,
    first: Option<f32>,
}

/// The product of key and value rounded, every other fused with its sum where
/// the host's `GGML_F32_VEC_FMA` is.
fn step_row(s: &mut [f32], out: &mut [f32], v: &[f32], x: Step) {
    #[cfg(target_arch = "x86_64")]
    {
        // Without the target feature every `mul_add` is a libm call.
        #[target_feature(enable = "fma,avx")]
        fn fused(s: &mut [f32], out: &mut [f32], v: &[f32], x: Step) {
            step_row_by(s, out, v, x, f32::mul_add);
        }
        if loop_contracts() && std::is_x86_feature_detected!("avx") {
            // SAFETY: `loop_contracts` is the FMA probe on x86 and AVX was
            // just detected, the two features `fused` needs. Its scalar twin
            // is the same body called on any host
            // (`a_row_is_stepped_element_by_element`).
            unsafe { fused(s, out, v, x) };
            return;
        }
    }
    if loop_contracts() {
        step_row_by(s, out, v, x, f32::mul_add);
    } else {
        step_row_by(s, out, v, x, super::unfused);
    }
}

#[inline(always)] // into a caller's target features
fn step_row_by(
    s: &mut [f32],
    out: &mut [f32],
    v: &[f32],
    x: Step,
    madd: impl Fn(f32, f32, f32) -> f32,
) {
    for ((s, out), v) in s.iter_mut().zip(out).zip(v) {
        let kv = v * x.k;
        let next = madd(*s, x.w, kv);
        let seen = match x.first {
            Some(first) => madd(kv, first, *s),
            None => next,
        };
        *out = madd(seen, x.r, *out);
        *s = next;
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

    /// Both recurrences against themselves written out in f64, three heads
    /// over four tokens from a state that is not zero, in one run and in two.
    ///
    /// Sabotage: read the matrix after its step where `first` is given, leave
    /// out the scale, or take the first head's `first` for all.
    #[test]
    fn both_recurrences_are_the_ones_written_out() {
        const S: usize = 48;
        let (heads, n) = (3, 4);
        let width = heads * S;
        let x: Vec<Vec<f32>> = (1..5).map(|i| noise(n * width, i)).collect();
        let first = noise(width, 7);
        for first in [Some(&first[..]), None] {
            let rows = |from: usize, to: usize| {
                let of = |i: usize| &x[i][from * width..to * width];
                Wkv6Rows {
                    k: of(0),
                    v: of(1),
                    r: of(2),
                    w: of(3),
                    first,
                }
            };
            let start = noise(width * S, 9);
            let (mut state, mut out) = (start.clone(), vec![7f32; n * width]);
            wkv6(S, rows(0, n), &mut state, &mut out);
            let (mut again, mut pieces) = (start.clone(), vec![7f32; n * width]);
            let (a, b) = pieces.split_at_mut(3 * width);
            wkv6(S, rows(0, 3), &mut again, a);
            wkv6(S, rows(3, n), &mut again, b);
            assert_eq!((&state, &out), (&again, &pieces));

            let mut want: Vec<f64> = start.iter().map(|&v| f64::from(v)).collect();
            let of = |i: usize, e: usize| f64::from(x[i][e]);
            let scale = first.map_or((S as f64).powf(-0.5), |_| 1.0);
            for (t, got) in out.chunks_exact(width).enumerate() {
                let mut y = vec![0f64; width];
                for c in 0..width {
                    let (e, from) = (t * width + c, c - c % S);
                    for j in 0..S {
                        let s = &mut want[c * S + j];
                        let kv = of(0, e) * of(1, t * width + from + j);
                        let next = *s * of(3, e) + kv;
                        let seen = first.map_or(next, |f| f64::from(f[c]) * kv + *s);
                        y[from + j] += seen * of(2, e) * scale;
                        *s = next;
                    }
                }
                for (got, y) in got.iter().zip(y) {
                    assert!((y - f64::from(*got)).abs() < 1e-5, "{t}: {got} {y}");
                }
            }
            let far = state.iter().zip(&want);
            assert!(far
                .into_iter()
                .all(|(a, b)| (f64::from(*a) - b).abs() < 1e-5));
        }
    }

    /// The body a host runs is its scalar twin to the bit.
    ///
    /// Sabotage: fuse `v * x.k` into the step.
    #[test]
    fn a_row_is_stepped_element_by_element() {
        for first in [Some(0.37), None] {
            let (v, start, x) = (noise(48, 3), noise(48, 4), noise(3, 5));
            let step = Step {
                k: x[0],
                r: x[1],
                w: x[2],
                first,
            };
            let (mut s, mut out) = (start.clone(), noise(48, 6));
            let mut want = out.clone();
            step_row(&mut s, &mut out, &v, step);
            let madd = match loop_contracts() {
                true => f32::mul_add,
                false => super::super::unfused,
            };
            for (i, want) in want.iter_mut().enumerate() {
                let kv = v[i] * step.k;
                let next = madd(start[i], step.w, kv);
                let seen = first.map_or(next, |f| madd(kv, f, start[i]));
                *want = madd(seen, step.r, *want);
                assert_eq!((s[i], out[i]), (next, *want), "{i}");
            }
        }
    }
}
