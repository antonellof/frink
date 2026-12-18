//! **ggml's CPU flash attention for a vision encoder**: every query sees
//! every key (`build_attn` in libmtmd's `mtmd-graph.cpp` with a null
//! mask), or only the keys of its window (Qwen2.5-VL's windowed layers:
//! an f16 mask of 0 inside the window and `-inf` outside). libmtmd runs
//! it through `ggml_flash_attn_ext` on the CPU by default (flash
//! attention AUTO resolves to enabled there), with K and V cast to f16
//! first.
//!
//! The same two kernels the causal prefill takes, picked by the same
//! rule on the TOTAL query count (the mask does not change ggml's
//! choice): fewer than [`super::GGML_FA_TILE_Q`] query rows run the
//! one-chunk kernel ([`super::F16Head`]), which skips a `-inf` key
//! before touching it, so it folds the window's keys in order; more run
//! the tiled one ([`super::tiled`]) with [`super::tiled::Visible::All`]
//! or [`super::tiled::Visible::Blocks`], whose key tiles stay aligned
//! to row 0 as ggml's do whatever the window. Neither is copied: a mask
//! of 0 is what ggml adds for a null mask.

use half::f16;

use super::tiled::{self, Visible};
use super::{F16Head, F16Ops, VRow};

/// Bidirectional multi-head attention over `n` tokens, as ggml's CPU
/// `ggml_flash_attn_ext(q, cast_f16(k), cast_f16(v), mask, scale)`
/// computes it. `q`, `k` and `v` are `[n, n_heads, head_dim]` in f32;
/// K and V are rounded to f16 here, as the graph's cast rounds them.
/// Returns `[n, n_heads, head_dim]`.
///
/// `windows` is the mask: `None` for a null one, or the ends of
/// consecutive windows (strictly increasing, the last `n`), each token
/// seeing the tokens of its own window only.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    head_dim: usize,
    n: usize,
    scale: f32,
    windows: Option<&[usize]>,
) -> Vec<f32> {
    let width = n_heads * head_dim;
    assert_eq!(q.len(), n * width, "bidirectional_attention: Q shape");
    assert_eq!(k.len(), n * width, "bidirectional_attention: K shape");
    assert_eq!(v.len(), n * width, "bidirectional_attention: V shape");
    let visible = match windows {
        None => Visible::All { n_kv: n },
        Some(ends) => {
            assert!(
                ends.last() == Some(&n)
                    && ends.first().is_some_and(|&e| e > 0)
                    && ends.windows(2).all(|w| w[0] < w[1]),
                "bidirectional_attention: window ends must rise to {n}"
            );
            Visible::Blocks { ends }
        }
    };
    let k16: Vec<f16> = k.iter().map(|&x| f16::from_f32(x)).collect();
    let v16: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    if tiled::takes_tiled(n, head_dim) {
        let kw: Vec<f32> = k16.iter().map(|x| x.to_f32()).collect();
        let vw: Vec<f32> = v16.iter().map(|x| x.to_f32()).collect();
        // The tiled kernel derives the scale from `head_dim`; a vision
        // tower's `kq_scale` is the same `1/sqrt(d_head)`.
        assert_eq!(
            scale.to_bits(),
            (1.0 / (head_dim as f32).sqrt()).to_bits(),
            "the tiled kernel scales by 1/sqrt(head_dim)"
        );
        return tiled::tiled(
            q, &kw, &vw, n_heads, n_heads, head_dim, head_dim, n, visible, None, None,
        );
    }
    let ops = F16Ops::host();
    let mut out = vec![0f32; n * width];
    for b in 0..n {
        for h in 0..n_heads {
            let off = |t: usize| t * width + h * head_dim;
            let qh = &q[off(b)..off(b) + head_dim];
            let mut head = F16Head::new(head_dim);
            // ggml's `mv == -INFINITY` skip: only the window's keys.
            let (lo, hi) = visible.range(b);
            for t in lo..hi {
                let kt = &k16[off(t)..off(t) + head_dim];
                let vt = &v16[off(t)..off(t) + head_dim];
                head.fold(ops, ops.dot(kt, qh), scale, None, VRow::F16(vt), 0.0);
            }
            head.finish(ops, &mut out[off(b)..off(b) + head_dim], None);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain softmax attention in f64 over the same f16-rounded K and
    /// V: both kernels must land on it, and a kernel that kept the
    /// causal mask (a query blind to the keys after it) must not.
    fn reference(q: &[f32], k: &[f32], v: &[f32], nh: usize, hd: usize, n: usize) -> Vec<f64> {
        reference_windowed(q, k, v, nh, hd, n, &[n])
    }

    /// [`reference`] with each query seeing its own window's keys only.
    fn reference_windowed(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        nh: usize,
        hd: usize,
        n: usize,
        ends: &[usize],
    ) -> Vec<f64> {
        let r = |x: f32| f64::from(f16::from_f32(x).to_f32());
        let w = nh * hd;
        let mut out = vec![0f64; n * w];
        for b in 0..n {
            let i = ends.iter().position(|&e| e > b).unwrap();
            let lo = if i == 0 { 0 } else { ends[i - 1] };
            let keys = lo..ends[i];
            for h in 0..nh {
                let qh = &q[b * w + h * hd..][..hd];
                let s: Vec<f64> = keys
                    .clone()
                    .map(|t| {
                        let kt = &k[t * w + h * hd..][..hd];
                        qh.iter()
                            .zip(kt)
                            .map(|(a, c)| f64::from(*a) * r(*c))
                            .sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    out[b * w + h * hd + d] = keys
                        .clone()
                        .zip(&e)
                        .map(|(t, e)| e * r(v[t * w + h * hd + d]))
                        .sum::<f64>()
                        / z;
                }
            }
        }
        out
    }

    fn inputs(n: usize, w: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let g = |i: usize, s: f32| (i as f32 * 0.731 + s).sin() * 1.3;
        let q = (0..n * w).map(|i| g(i, 0.1)).collect();
        let k = (0..n * w).map(|i| g(i, 2.3)).collect();
        let v = (0..n * w).map(|i| g(i, 4.7)).collect();
        (q, k, v)
    }

    /// Both kernels (48 rows: one-chunk; 140: tiled) see every key. The
    /// first query of a causal kernel sees one key only, which puts it
    /// orders of magnitude off this reference.
    #[test]
    fn every_query_sees_every_key_on_both_kernels() {
        let (nh, hd) = (2, 16);
        for n in [48, 140] {
            let (q, k, v) = inputs(n, nh * hd);
            let got =
                bidirectional_attention(&q, &k, &v, nh, hd, n, 1.0 / (hd as f32).sqrt(), None);
            let want = reference(&q, &k, &v, nh, hd, n);
            assert!(
                worst(&got, &want) < 1e-5,
                "n={n}: worst {}",
                worst(&got, &want)
            );
        }
    }

    fn worst(got: &[f32], want: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0f64, f64::max)
    }

    /// Qwen2.5-VL's window mask on both kernels: each query sees the
    /// keys of its own window and no other. The windows are uneven
    /// (as a window clipped by the image edge is) and, on the tiled
    /// kernel, cross its 64-key tiles, so a kernel that let a query see
    /// every key, or cut its keys at a tile edge, misses the reference
    /// by orders of magnitude more than the rounding allowed here.
    #[test]
    fn each_query_sees_only_its_window_on_both_kernels() {
        let (nh, hd) = (2, 16);
        for (n, ends) in [
            (48usize, vec![32usize, 40, 48]),
            (140, vec![64, 96, 100, 132, 140]),
            (140, vec![20, 120, 140]),
        ] {
            let (q, k, v) = inputs(n, nh * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let got = bidirectional_attention(&q, &k, &v, nh, hd, n, scale, Some(&ends));
            let want = reference_windowed(&q, &k, &v, nh, hd, n, &ends);
            assert!(
                worst(&got, &want) < 1e-5,
                "n={n}: worst {}",
                worst(&got, &want)
            );
            let all = reference(&q, &k, &v, nh, hd, n);
            assert!(worst(&got, &all) > 1e-2, "n={n}: the mask changed nothing");
        }
    }

    /// One window covering every token is no mask at all, bit for bit:
    /// the mask adds 0 where it lets a key through.
    #[test]
    fn a_single_window_is_the_null_mask() {
        let (nh, hd) = (2, 16);
        for n in [48, 140] {
            let (q, k, v) = inputs(n, nh * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let none = bidirectional_attention(&q, &k, &v, nh, hd, n, scale, None);
            let one = bidirectional_attention(&q, &k, &v, nh, hd, n, scale, Some(&[n]));
            assert_eq!(none, one, "n={n}");
        }
    }
}
