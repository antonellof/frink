//! **ggml's CPU flash attention with no mask**: every query sees every
//! key. A vision encoder's attention (`build_attn` in libmtmd's
//! `mtmd-graph.cpp` with a null mask), which libmtmd runs through
//! `ggml_flash_attn_ext` on the CPU by default (flash attention AUTO
//! resolves to enabled there), with K and V cast to f16 first.
//!
//! The same two kernels the causal prefill takes, picked by the same
//! rule: fewer than [`super::GGML_FA_TILE_Q`] query rows run the
//! one-chunk kernel ([`super::F16Head`]) over every key in order, more
//! run the tiled one ([`super::tiled`]) with [`super::tiled::Visible::All`].
//! Neither is copied: a mask of 0 is what ggml adds for a null mask.

use half::f16;

use super::tiled::{self, Visible};
use super::{F16Head, F16Ops, VRow};

/// Bidirectional multi-head attention over `n` tokens, as ggml's CPU
/// `ggml_flash_attn_ext(q, cast_f16(k), cast_f16(v), NULL, scale)`
/// computes it. `q`, `k` and `v` are `[n, n_heads, head_dim]` in f32;
/// K and V are rounded to f16 here, as the graph's cast rounds them.
/// Returns `[n, n_heads, head_dim]`.
pub fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    head_dim: usize,
    n: usize,
    scale: f32,
) -> Vec<f32> {
    let width = n_heads * head_dim;
    assert_eq!(q.len(), n * width, "bidirectional_attention: Q shape");
    assert_eq!(k.len(), n * width, "bidirectional_attention: K shape");
    assert_eq!(v.len(), n * width, "bidirectional_attention: V shape");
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
            q,
            &kw,
            &vw,
            n_heads,
            n_heads,
            head_dim,
            head_dim,
            n,
            Visible::All { n_kv: n },
            None,
            None,
        );
    }
    let ops = F16Ops::host();
    let mut out = vec![0f32; n * width];
    for b in 0..n {
        for h in 0..n_heads {
            let off = |t: usize| t * width + h * head_dim;
            let qh = &q[off(b)..off(b) + head_dim];
            let mut head = F16Head::new(head_dim);
            for t in 0..n {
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
        let r = |x: f32| f64::from(f16::from_f32(x).to_f32());
        let w = nh * hd;
        let mut out = vec![0f64; n * w];
        for b in 0..n {
            for h in 0..nh {
                let qh = &q[b * w + h * hd..][..hd];
                let s: Vec<f64> = (0..n)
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
                    out[b * w + h * hd + d] =
                        (0..n).map(|t| e[t] * r(v[t * w + h * hd + d])).sum::<f64>() / z;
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
            let got = bidirectional_attention(&q, &k, &v, nh, hd, n, 1.0 / (hd as f32).sqrt());
            let want = reference(&q, &k, &v, nh, hd, n);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (f64::from(*a) - b).abs())
                .fold(0f64, f64::max);
            assert!(worst < 1e-5, "n={n}: worst {worst}");
        }
    }
}
