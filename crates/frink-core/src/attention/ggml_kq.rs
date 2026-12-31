//! ggml's attention with flash attention off, over an f32 K/V cache:
//! the arithmetic llama.cpp's CPU runs for `build_attn_mha`'s non-flash
//! branch (`llama-graph.cpp:3286-3350` at the pin), one query at a time.
//!
//! ```text
//! kq   = ggml_mul_mat(k, q)                 [n_kv, n_tokens, n_head]
//! kq   = cap * tanh(kq * scale / cap)        (softcapped graphs)
//! kq   = ggml_soft_max_ext(kq, mask + bias, scale, max_bias), with sinks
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
//!   `n < 2` refuses it. `kq` is `ggml_vec_dot_f32` either way, but for
//!   a graph that hands over an already permuted `q` (`packed_q`). The
//!   softmaxed `kq` is contiguous, so `mul_mat(v, kq)` is `tinyBLAS`
//!   when the ubatch is wide enough, else `ggml_vec_dot_f32`.
//! - **The softmax is `ggml_soft_max_ext`'s** ([`ggml_f32::soft_max_ext`]):
//!   the score scaled, then the mask cell (the bias, or ALiBi's distance
//!   times the head's slope) added, the max raised to the sink, groups
//!   of lanes through `ggml_v_expf`.
//!
//! `-fa off` over an f32 cache runs this, for a decode step and a batch
//! alike ([`super::AttnGraph::MulMat`]).

use super::{HeadTerms, KvRowSource, Spread};
use crate::ggml_f32;

/// `llama_kv_cache::get_n_kv`'s padding (`n_pad`, 256 at the pin).
pub const N_KV_PAD: usize = 256;

/// The cells a graph over `seq_len` keys sees: `seq_len` rounded up to
/// [`N_KV_PAD`], at least one pad.
pub fn n_kv(seq_len: usize) -> usize {
    seq_len.div_ceil(N_KV_PAD).max(1) * N_KV_PAD
}

/// One query's attention over `keys`, every head into its
/// `v_head_dim`-wide slice of `out`; `group_size` query heads share a KV
/// head. `rows` are f32. `n_tokens` is the width of the ubatch the query
/// is part of, which picks the kernel of `mul_mat(v, kq)`. Row `t` sits in
/// cell `first_cell + t`.
///
/// `v^T` is never written: [`ggml_f32::ColumnSums`] takes the rows of V
/// as the cache holds them and gives the same bits.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend(
    rows: &impl KvRowSource,
    head: &HeadTerms<'_>,
    out: &mut [f32],
    group_size: usize,
    v_head_dim: usize,
    keys: std::ops::Range<usize>,
    (n_tokens, first_cell): (usize, usize),
    packed_q: bool,
    spread: Spread,
) {
    super::note_host();
    let hd = head.head_dim;
    // Whole pads before the first row change no lane and weigh nothing.
    let first = first_cell % N_KV_PAD;
    let n_kv = n_kv(first + keys.end);
    let score = if packed_q {
        ggml_f32::mul_mat_dot(n_kv, n_tokens, hd)
    } else {
        ggml_f32::vec_dot
    };
    let softcap = head.attn_softcap.filter(|&c| c > 0.0);
    let attend_head = |h: usize, out_h: &mut [f32]| {
        let kv_h = h / group_size;
        let q_h = &head.q[h * hd..(h + 1) * hd];
        let (mut k_scratch, mut v_scratch) = (Vec::new(), Vec::new());
        // A cell the query does not see weighs exactly 0 whatever its
        // score, so only the visible ones are scored.
        let mut kq = vec![0f32; n_kv];
        let mut mask = vec![f32::NEG_INFINITY; n_kv];
        for t in keys.clone().filter(|&t| !head.excludes(h, t)) {
            let (k_t, _) = rows.rows(t, kv_h, &mut k_scratch, &mut v_scratch);
            kq[first + t] = score(k_t, q_h);
            let distance = head.alibi.map_or(0.0, |_| t as f32 - head.q_pos);
            mask[first + t] = distance + head.bias(h, t);
        }
        let mut scale = head.scale;
        if let Some(cap) = softcap {
            // The scale goes in under the `tanh`, where Gemma-2 scales Q
            // and Grok its scores; both then pass `kq_scale = 1`.
            let inner = scale / cap;
            for s in kq[first + keys.start..first + keys.end].iter_mut() {
                *s = (*s * inner).tanh() * cap;
            }
            scale = 1.0;
        }
        let slope = head.alibi.map_or(1.0, |s| s[h]);
        let sink = head.sinks.map(|s| s[h]);
        ggml_f32::soft_max_ext(&mut kq, scale, Some((&mask, slope)), sink);
        let mut sums = ggml_f32::ColumnSums::new(v_head_dim, n_tokens, n_kv);
        for t in keys.clone().filter(|&t| !head.excludes(h, t)) {
            let (_, v_t) = rows.rows(t, kv_h, &mut k_scratch, &mut v_scratch);
            sums.add(first + t, v_t, kq[first + t]);
        }
        sums.finish(out_h);
    };
    match spread {
        Spread::Workers => crate::par::chunks_mut(out, v_head_dim, 1, attend_head),
        Spread::ThisThread => {
            for (h, out_h) in out.chunks_mut(v_head_dim).enumerate() {
                attend_head(h, out_h);
            }
        }
    }
}

#[cfg(test)]
mod tests;
