//! ggml's attention with flash attention off, over an f32 K/V cache:
//! the arithmetic llama.cpp's CPU runs for `build_attn_mha`'s non-flash
//! branch (`llama-graph.cpp:3286-3350` at the pin), one query at a time.
//!
//! ```text
//! kq   = ggml_mul_mat(k, q)                 [n_kv, n_tokens, n_head]
//! kq   = ggml_soft_max_ext(kq, mask + bias, scale, 0), with sinks
//! kqv  = ggml_mul_mat(v^T, kq)              [head_dim, n_tokens, n_head]
//! ```
//!
//! Three things make the bits, each followed here:
//!
//! - **The key count is the cache's `n_kv`, not the sequence length.**
//!   `llama_kv_cache::get_n_kv` pads the cells a graph sees to a
//!   multiple of 256 ([`N_KV_PAD`]); the cells past the sequence hold
//!   zeros (the buffer is cleared) and are masked to `-inf`. Their
//!   softmax weight is exactly 0 and their products add exact zeros,
//!   but they move where `ggml_vec_dot_f32`'s vector body ends: with
//!   the padding every real term is in a fused lane, without it the
//!   last `n % 16` (NEON) or `n % 32` (AVX2) are the unfused tail. Any
//!   `n_kv` that is a multiple of 256 gives the same bits, so the
//!   reference's context size does not enter.
//! - **The kernel of each product follows its shape**
//!   ([`ggml_f32::takes_sgemm`]). `q` reaches `mul_mat(k, q)`
//!   permuted, so for a ubatch of more than one token it is not
//!   contiguous and `llamafile_sgemm` is never tried; for one token
//!   `n < 2` refuses it. `kq` is `ggml_vec_dot_f32` either way. The
//!   softmaxed `kq` is contiguous, so `mul_mat(v, kq)` is `tinyBLAS`
//!   when the ubatch is wide enough, else `ggml_vec_dot_f32`.
//! - **The softmax is `ggml_soft_max_ext`'s** ([`ggml_f32::soft_max_ext`]):
//!   the score scaled, then the mask cell (the bias) added, the max
//!   raised to the sink, groups of lanes through `ggml_v_expf`.
//!
//! [`super::causal_gqa_attention_biased`] takes this path when both
//! halves of the store are f32 (Inkling 2's host body in the oracle's
//! configuration, #759). An f16 store is the flash path
//! ([`super::ggml_fa`]), llama.cpp's default.

use crate::ggml_f32;

/// `llama_kv_cache::get_n_kv`'s padding (`n_pad`, 256 at the pin).
pub const N_KV_PAD: usize = 256;

/// The cells a graph over `seq_len` keys sees: `seq_len` rounded up to
/// [`N_KV_PAD`], at least one pad.
pub fn n_kv(seq_len: usize) -> usize {
    seq_len.div_ceil(N_KV_PAD).max(1) * N_KV_PAD
}

/// One query's attention, every head: `q` is `[n_heads, head_dim]`,
/// `k` and `v` are `[seq_len, n_kv_heads, head_dim]`, `bias` is
/// `[n_heads, seq_len]` (the mask cell of each visible key), and the
/// keys in `visible` are the ones the query sees. `n_tokens` is the
/// width of the ubatch the query is part of, which picks the kernel of
/// `mul_mat(v, kq)`. Returns `[n_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    visible: std::ops::Range<usize>,
    bias: &[f32],
    scale: f32,
    sinks: Option<&[f32]>,
    n_tokens: usize,
) -> Vec<f32> {
    let hd = head_dim;
    assert_eq!(q.len(), n_heads * hd);
    assert_eq!(k.len(), seq_len * n_kv_heads * hd);
    assert_eq!(v.len(), seq_len * n_kv_heads * hd);
    assert_eq!(
        bias.len(),
        n_heads * seq_len,
        "the bias is [n_heads, seq_len]"
    );
    assert!(visible.end <= seq_len, "a visible key past the sequence");
    let n_kv = n_kv(seq_len);
    let group = (n_heads / n_kv_heads.max(1)).max(1);
    let sgemm = ggml_f32::takes_sgemm(hd, n_tokens, n_kv);
    // `v^T` of each KV head, `[head_dim, n_kv]`: the transposed cache
    // llama.cpp keeps without flash attention, zero past the sequence.
    let v_t: Vec<Vec<f32>> = (0..n_kv_heads)
        .map(|g| {
            let mut t = vec![0f32; hd * n_kv];
            for s in 0..seq_len {
                let row = &v[(s * n_kv_heads + g) * hd..][..hd];
                for (d, &x) in row.iter().enumerate() {
                    t[d * n_kv + s] = x;
                }
            }
            t
        })
        .collect();
    let mut out = vec![0f32; n_heads * hd];
    crate::par::chunks_mut(&mut out, hd, 1, |h, out_h| {
        let g = h / group;
        let q_h = &q[h * hd..(h + 1) * hd];
        let zero = vec![0f32; hd];
        // `kq`: one `ggml_vec_dot_f32` per cell, the empty cells' K zero.
        let mut kq: Vec<f32> = (0..n_kv)
            .map(|s| {
                let k_s = if s < seq_len {
                    &k[(s * n_kv_heads + g) * hd..][..hd]
                } else {
                    &zero[..]
                };
                ggml_f32::vec_dot(k_s, q_h)
            })
            .collect();
        let mut mask = vec![f32::NEG_INFINITY; n_kv];
        for s in visible.clone() {
            mask[s] = bias[h * seq_len + s];
        }
        ggml_f32::soft_max_ext(&mut kq, scale, Some(&mask), sinks.map(|s| s[h]));
        for (d, o) in out_h.iter_mut().enumerate() {
            let v_row = &v_t[g][d * n_kv..(d + 1) * n_kv];
            *o = if sgemm {
                ggml_f32::sgemm_dot(v_row, &kq)
            } else {
                ggml_f32::vec_dot(v_row, &kq)
            };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u64, n: usize) -> Vec<f32> {
        let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// The graph written out: every cell of the padded cache scored by
    /// `ggml_vec_dot_f32`, `soft_max_ext` with the mask, and `v^T` times
    /// the weights by the kernel the ubatch selects.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        hd: usize,
        seq_len: usize,
        visible: std::ops::Range<usize>,
        bias: &[f32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let n_kv = n_kv(seq_len);
        let mut kc = vec![0f32; n_kv * hd];
        kc[..k.len()].copy_from_slice(k);
        let mut kq: Vec<f32> = kc
            .chunks_exact(hd)
            .map(|r| ggml_f32::vec_dot(r, q))
            .collect();
        let mut mask = vec![f32::NEG_INFINITY; n_kv];
        for s in visible {
            mask[s] = bias[s];
        }
        ggml_f32::soft_max_ext(&mut kq, 0.125, Some(&mask), Some(0.0));
        (0..hd)
            .map(|d| {
                let mut col = vec![0f32; n_kv];
                for s in 0..seq_len {
                    col[s] = v[s * hd + d];
                }
                if ggml_f32::takes_sgemm(hd, n_tokens, n_kv) {
                    ggml_f32::sgemm_dot(&col, &kq)
                } else {
                    ggml_f32::vec_dot(&col, &kq)
                }
            })
            .collect()
    }

    /// The padded cache is the answer: scoring only the `seq_len` real
    /// keys moves the tail of `ggml_vec_dot_f32` and misses the bits.
    #[test]
    fn the_cache_is_padded_to_n_kv_and_the_kernel_follows_the_ubatch() {
        let (hd, seq_len) = (64, 37);
        let q = lcg(1, hd);
        let k = lcg(2, seq_len * hd);
        let v = lcg(3, seq_len * hd);
        let bias = lcg(4, seq_len);
        let visible = 5..seq_len;
        for n_tokens in [1, 6] {
            let got = attend(
                &q,
                &k,
                &v,
                1,
                1,
                hd,
                seq_len,
                visible.clone(),
                &bias,
                0.125,
                Some(&[0.0]),
                n_tokens,
            );
            let want = reference(&q, &k, &v, hd, seq_len, visible.clone(), &bias, n_tokens);
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(a.to_bits(), b.to_bits(), "n_tokens {n_tokens}");
            }
        }
        // Unpadded, the products of the last keys fall in the unfused
        // tail: some output must round apart, or the padding pins nothing.
        let unpadded: Vec<f32> = (0..hd)
            .map(|d| {
                let mut kq: Vec<f32> = k
                    .chunks_exact(hd)
                    .map(|r| ggml_f32::vec_dot(r, &q))
                    .collect();
                let mut mask = vec![f32::NEG_INFINITY; seq_len];
                mask[5..].copy_from_slice(&bias[5..]);
                ggml_f32::soft_max_ext(&mut kq, 0.125, Some(&mask), Some(0.0));
                let col: Vec<f32> = (0..seq_len).map(|s| v[s * hd + d]).collect();
                ggml_f32::vec_dot(&col, &kq)
            })
            .collect();
        let padded = reference(&q, &k, &v, hd, seq_len, visible, &bias, 1);
        if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            assert_ne!(unpadded, padded);
        }
    }

    #[test]
    fn n_kv_rounds_up_to_whole_pads() {
        assert_eq!(n_kv(1), 256);
        assert_eq!(n_kv(256), 256);
        assert_eq!(n_kv(257), 512);
    }
}
