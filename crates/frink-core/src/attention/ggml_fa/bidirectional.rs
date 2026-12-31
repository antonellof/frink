//! **ggml's CPU flash attention for an encoder**, a vision tower or a
//! BERT-family text encoder: every query sees every key (`build_attn` in
//! libmtmd's `mtmd-graph.cpp` with a null mask), only the keys of its
//! window (Qwen2.5-VL's windowed layers: an f16 mask of 0 inside the
//! window and `-inf` outside), or every key under ALiBi's `-|i - j|`
//! (`jina-bert-v2`), or the keys near it (`modern-bert`'s sliding
//! layers). [`EncoderMask`] names the four. Both libraries run
//! it through `ggml_flash_attn_ext` on the CPU by default (flash
//! attention AUTO resolves to enabled there), with K and V cast to f16
//! first.
//!
//! libllama's cache-less graph (`build_attn_inp_no_cache`) also pads K, V
//! and the mask to a multiple of 256 keys. The padding is masked `-inf`:
//! the one-chunk kernel skips it, and the tiled one already fills its last
//! tile with `-inf`, so it changes no bit and is not built here.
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
use crate::attention::Score;

/// What an encoder adds to its scores before the softmax.
#[derive(Clone, Copy, Debug)]
pub enum EncoderMask<'a> {
    /// A null mask, or one of zeros.
    None,
    /// The ends of consecutive windows (strictly increasing, the last the
    /// key count, which is then the query count too), each token seeing
    /// the tokens of its own window only.
    Windows(&'a [usize]),
    /// A window that slides with the token and reaches this far to either
    /// side of it: `LLAMA_SWA_TYPE_SYMMETRIC` (`llama-hparams.h:601-610`),
    /// where a window of `n` reaches `n / 2`. Self-attention only.
    Near(usize),
    /// `-|i - j|` times the head's slope, one per query head: what
    /// `llm_graph_input_attn_no_cache::set_input` fills for a non-causal
    /// model with `use_alibi`. Self-attention only.
    Alibi(&'a [f32]),
}

/// Bidirectional multi-head attention of `n_q` queries over `n_kv` keys,
/// as ggml's CPU
/// `ggml_flash_attn_ext(q, cast_f16(k), cast_f16(v), mask, scale)`
/// computes it. `q` is `[n_q, n_heads, head_dim]` in f32, `k` and `v`
/// `[n_kv, n_kv_heads, head_dim]`; K and V are rounded to f16 here, as the
/// graph's cast rounds them. Returns `[n_q, n_heads, head_dim]`. The two
/// counts are one for self-attention; a resampler's learned queries
/// (MiniCPM-V) are their own count, and ggml picks the kernel by it.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (n_heads, n_kv_heads): (usize, usize),
    head_dim: usize,
    (n_q, n_kv): (usize, usize),
    scale: f32,
    mask: EncoderMask<'_>,
) -> Vec<f32> {
    assert!(
        n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads),
        "bidirectional_attention: {n_kv_heads} KV heads do not divide {n_heads}"
    );
    let (width, kv_width) = (n_heads * head_dim, n_kv_heads * head_dim);
    let group = n_heads / n_kv_heads;
    assert_eq!(q.len(), n_q * width, "bidirectional_attention: Q shape");
    assert_eq!(k.len(), n_kv * kv_width, "bidirectional_attention: K shape");
    assert_eq!(v.len(), n_kv * kv_width, "bidirectional_attention: V shape");
    let (visible, slopes) = match mask {
        EncoderMask::None => (Visible::All { n_kv }, None),
        EncoderMask::Alibi(slopes) => {
            assert_eq!(n_q, n_kv, "bidirectional_attention: ALiBi is over one row");
            assert_eq!(slopes.len(), n_heads, "ALiBi slopes are per query head");
            (Visible::All { n_kv }, Some(slopes))
        }
        EncoderMask::Near(half) => {
            assert_eq!(
                n_q, n_kv,
                "bidirectional_attention: a window is over one row"
            );
            (Visible::Near { n_kv, half }, None)
        }
        EncoderMask::Windows(ends) => {
            assert!(
                n_q == n_kv
                    && ends.last() == Some(&n_kv)
                    && ends.first().is_some_and(|&e| e > 0)
                    && ends.windows(2).all(|w| w[0] < w[1]),
                "bidirectional_attention: window ends must rise to {n_kv}, of {n_q} queries"
            );
            (Visible::Blocks { ends }, None)
        }
    };
    let k16: Vec<f16> = k.iter().map(|&x| f16::from_f32(x)).collect();
    let v16: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
    if tiled::takes_tiled(n_q, head_dim) {
        let kw: Vec<f32> = k16.iter().map(|x| x.to_f32()).collect();
        let vw: Vec<f32> = v16.iter().map(|x| x.to_f32()).collect();
        return tiled::tiled(
            q,
            &kw,
            &vw,
            n_heads,
            n_kv_heads,
            head_dim,
            (head_dim, head_dim),
            n_q,
            visible,
            Score::scaled(scale, None),
            slopes,
            None,
        );
    }
    let ops = F16Ops::host();
    let mut out = vec![0f32; n_q * width];
    for b in 0..n_q {
        for h in 0..n_heads {
            let off = |t: usize| t * kv_width + (h / group) * head_dim;
            let qh = &q[b * width + h * head_dim..][..head_dim];
            let mut head = F16Head::new(head_dim);
            // ggml's `mv == -INFINITY` skip: only the window's keys.
            let (lo, hi) = visible.range(b);
            for t in lo..hi {
                let kt = &k16[off(t)..off(t) + head_dim];
                let vt = &v16[off(t)..off(t) + head_dim];
                let bias = slopes.map_or(0.0, |s| super::alibi_mask(s[h], visible.distance(b, t)));
                head.fold(ops, ops.dot(kt, qh), scale, None, VRow::F16(vt), bias);
            }
            let at = b * width + h * head_dim;
            head.finish(ops, &mut out[at..at + head_dim], None);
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
            let got = bidirectional_attention(
                &q,
                &k,
                &v,
                (nh, nh),
                hd,
                (n, n),
                1.0 / (hd as f32).sqrt(),
                EncoderMask::None,
            );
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
            let got = bidirectional_attention(
                &q,
                &k,
                &v,
                (nh, nh),
                hd,
                (n, n),
                scale,
                EncoderMask::Windows(&ends),
            );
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

    /// A resampler's queries are not its keys: on both kernels (6 and 96
    /// queries) over more keys and fewer than there are queries, each
    /// query sees every key, which is the same rows as that query alone
    /// among as many as there are keys.
    ///
    /// Sabotage: `n_kv: n_q` in `Visible::All`.
    #[test]
    fn the_queries_may_be_more_or_fewer_than_the_keys() {
        let (nh, hd) = (2, 16);
        let w = nh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        for (n_q, n_kv) in [(6usize, 130usize), (96, 130), (96, 20), (6, 3)] {
            let n = n_q.max(n_kv);
            let (q, k, v) = inputs(n, w);
            let (q, k, v) = (&q[..n_q * w], &k[..n_kv * w], &v[..n_kv * w]);
            let got = bidirectional_attention(
                q,
                k,
                v,
                (nh, nh),
                hd,
                (n_q, n_kv),
                scale,
                EncoderMask::None,
            );
            assert_eq!(got.len(), n_q * w);
            for b in 0..n_q {
                // Query `b` repeated once per key: the square reference.
                let row = &q[b * w..(b + 1) * w];
                let want = reference(&row.repeat(n_kv), k, v, nh, hd, n_kv);
                let off = worst(&got[b * w..(b + 1) * w], &want[..w]);
                assert!(off < 1e-5, "{n_q} over {n_kv}, query {b}: {off}");
            }
        }
    }

    /// A sliding window is, for each query, the block of the keys it
    /// reaches: on both kernels, across a key tile's edge, and cut at both
    /// ends of the text.
    ///
    /// Sabotage: `b + half` for the end in `Visible::range`.
    #[test]
    fn a_sliding_window_is_each_querys_own_block() {
        let (nh, hd, half) = (2, 16, 9);
        let w = nh * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        for n in [24usize, 140] {
            let (q, k, v) = inputs(n, w);
            let run = |mask| bidirectional_attention(&q, &k, &v, (nh, nh), hd, (n, n), scale, mask);
            let got = run(EncoderMask::Near(half));
            for b in 0..n {
                let (lo, hi) = (b.saturating_sub(half), n.min(b + half + 1));
                let mut ends = vec![lo, hi, n];
                ends.dedup();
                ends.retain(|&e| e > 0);
                let want = bidirectional_attention(
                    &q,
                    &k,
                    &v,
                    (nh, nh),
                    hd,
                    (n, n),
                    scale,
                    EncoderMask::Windows(&ends),
                );
                assert_eq!(got[b * w..][..w], want[b * w..][..w], "{n} rows, query {b}");
            }
            assert_eq!(run(EncoderMask::Near(n)), run(EncoderMask::None));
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
            let none =
                bidirectional_attention(&q, &k, &v, (nh, nh), hd, (n, n), scale, EncoderMask::None);
            let one = bidirectional_attention(
                &q,
                &k,
                &v,
                (nh, nh),
                hd,
                (n, n),
                scale,
                EncoderMask::Windows(&[n]),
            );
            assert_eq!(none, one, "n={n}");
        }
    }

    /// ALiBi over grouped KV heads, on both kernels: every key is
    /// weighed with `-slope * |i - j|`, on both sides of the query, and
    /// query head `h` reads KV head `h / 2`.
    ///
    /// Sabotage: the causal distance (`t - (hi - 1)`) in
    /// `Visible::distance`, or `h` for `h / group`.
    #[test]
    fn alibi_is_symmetric_and_kv_heads_are_shared_on_both_kernels() {
        let (nh, nkv, hd) = (4, 2, 8);
        let slopes = [0.5f32, 0.25, 0.125, 0.0625];
        let scale = 1.0 / (hd as f32).sqrt();
        let r = |x: f32| f64::from(f16::from_f32(x).to_f32());
        for n in [12usize, 140] {
            let (q, _, _) = inputs(n, nh * hd);
            let (_, k, v) = inputs(n, nkv * hd);
            let mask = EncoderMask::Alibi(&slopes);
            let got = bidirectional_attention(&q, &k, &v, (nh, nkv), hd, (n, n), scale, mask);
            let mut want = vec![0f64; n * nh * hd];
            for b in 0..n {
                for h in 0..nh {
                    let at = |t: usize| (t * nkv + h / 2) * hd;
                    let qh = &q[(b * nh + h) * hd..][..hd];
                    let e: Vec<f64> = (0..n)
                        .map(|t| {
                            let dot = qh.iter().zip(&k[at(t)..]);
                            let dot: f64 = dot.map(|(a, c)| f64::from(*a) * r(*c)).sum();
                            let away = b.abs_diff(t) as f64;
                            (dot * f64::from(scale) - f64::from(slopes[h]) * away).exp()
                        })
                        .collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..hd {
                        let sum: f64 = e.iter().enumerate().map(|(t, e)| e * r(v[at(t) + d])).sum();
                        want[(b * nh + h) * hd + d] = sum / z;
                    }
                }
            }
            assert!(worst(&got, &want) < 1e-5, "n={n}: {}", worst(&got, &want));
        }
    }
}
