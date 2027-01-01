//! **ggml's tiled f32 flash attention**, the kernel llama.cpp's CPU runs
//! over an f16 cache from [`super::GGML_FA_TILE_Q`] query rows up
//! (`ggml_compute_forward_flash_attn_ext_tiled`, `ggml-cpu/ops.cpp`).
//!
//! # Why it exists (#584)
//!
//! With the one-chunk kernel ([`super::F16Head`]) a short prefill and
//! every decode step of a pure Q2_K Llama-3.2-1B match libllama bit for
//! bit, but an 80-token prompt still read WRONG (decode KL 1.4e-2): the
//! blocked f32 kernel that served it reduces in its own order, and this
//! file amplifies a last-bit difference past the line. This is ggml's
//! order instead.
//!
//! # What it computes
//!
//! Per query row, the keys in tiles of [`GGML_FA_TILE_KV`] starting at
//! row 0, and per tile:
//!
//! ```text
//! KQ[t]  = sum_d K[t][d] * Q[d]       one fused multiply-add chain in d (simd_gemm)
//! KQ    *= scale;  softcap: KQ = softcap * tanhf(KQ)
//! KQ    += slope * f16(mask)           -inf outside the row's window
//! Mnew   = max(M, max(KQ));  if Mnew > M { VKQ *= expf(M - Mnew); S *= that }
//! P      = ggml_v_expf(KQ - Mnew);  S = f32(f64(S) + sum P)  (per ISA's lanes)
//! VKQ[d] = VKQ[d] + sum_t P[t] * V[t][d]   one fused chain in t (simd_gemm)
//! ```
//!
//! then `VKQ / S`. Every output element is one chain of fused
//! multiply-adds in a fixed order, so the result does not depend on how
//! the rows are grouped into tiles or tasks, and neither does ggml's.
//! The tile's softmax is `ggml_vec_soft_max_f32`
//! ([`crate::ggml_f32::vec_soft_max`]): `ggml_v_expf` lane by lane, the
//! sum closed four lanes at a time on NEON and eight on AVX2, as each
//! build of ggml closes it (until #407 the NEON form ran on x86 too).
//!
//! An attention sink is one more key with no value, weighed in after the
//! last tile ([`Row::finish`]).
//!
//! [`tiled`] takes contiguous rows; [`attend_cells`] one query whose keys
//! lie anywhere in the cache, with sinks (DeepSeek-V4's window and chosen
//! blocks). Both are the same tile steps.

use std::sync::OnceLock;

use crate::attention::Score;
use crate::ggml_f32::{contracted, vec_soft_max};

/// `GGML_FA_TILE_KV` (`ggml-cpu/common.h`).
pub const GGML_FA_TILE_KV: usize = 64;

/// Whether ggml takes this kernel for a batch: `GGML_FA_TILE_Q` rows or
/// more, and a V width its f32 lanes divide (`DV % GGML_F32_EPR`, 4).
pub fn takes_tiled(n_q_rows: usize, v_head_dim: usize) -> bool {
    !super::takes_f16_one_chunk(n_q_rows) && v_head_dim.is_multiple_of(4)
}

/// Prefill attention over an f16 store as ggml's tiled kernel computes
/// it. `k_cache` / `v_cache` are that store widened to f32 (exact), in
/// `[rows, n_kv_heads, width]`; query `b` of the `n_q` in `q` sits at
/// cache row `kv_prefix + b` and attends the rows its `window` leaves
/// it. Same layout and arguments as
/// [`crate::attention::causal_gqa_attention_prefill_shared_kv_split`].
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_tiled(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    v_head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    score: Score,
    window: Option<usize>,
    alibi: Option<&[f32]>,
) -> Vec<f32> {
    tiled(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        (v_head_dim, v_head_dim),
        n_q,
        Visible::Causal { kv_prefix, window },
        score,
        alibi,
        None,
    )
}

/// [`causal_gqa_attention_prefill_tiled`] with a top-k mask on the causal
/// one: query `b` keeps row `r` when `held[b * (kv_prefix + n_q) + r]`.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_tiled_chosen(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    score: Score,
    held: &[bool],
) -> Vec<f32> {
    tiled(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        (head_dim, head_dim),
        n_q,
        Visible::Chosen { kv_prefix, held },
        score,
        None,
        None,
    )
}

/// [`causal_gqa_attention_prefill_tiled_chosen`] where the query heads of
/// each KV head keep rows of their own: query `b` keeps row `r` under KV
/// head `g` when `held[(g * n_q + b) * (kv_prefix + n_q) + r]`.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_prefill_tiled_chosen_by_group(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix: usize,
    score: Score,
    held: &[bool],
) -> Vec<f32> {
    assert_eq!(held.len(), n_kv_heads * n_q * (kv_prefix + n_q));
    tiled(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        (head_dim, head_dim),
        n_q,
        Visible::ChosenByGroup { kv_prefix, held },
        score,
        None,
        None,
    )
}

/// [`causal_gqa_attention_prefill_tiled`] for a batch whose every query
/// sees all `n_kv` rows of the store: a non-causal text or image.
#[allow(clippy::too_many_arguments)]
pub fn non_causal_gqa_attention_tiled(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    v_head_dim: usize,
    n_q: usize,
    n_kv: usize,
    score: Score,
) -> Vec<f32> {
    tiled(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        (v_head_dim, v_head_dim),
        n_q,
        Visible::All { n_kv },
        score,
        None,
        None,
    )
}

/// Which keys a query row sees: the causal prefix (and its window),
/// every key with no mask at all (a vision encoder's attention,
/// `ggml_flash_attn_ext` with a null mask, [`super::bidirectional`]),
/// or the block of consecutive rows the query is in (a mask of 0 on its
/// block and `-inf` elsewhere: Qwen2.5-VL's window attention).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Visible<'a> {
    /// Query `b` sits at row `kv_prefix + b` and sees the rows up to it,
    /// the last `window` of them when windowed.
    Causal {
        kv_prefix: usize,
        window: Option<usize>,
    },
    /// Every query sees all `n_kv` rows.
    All { n_kv: usize },
    /// Query `b` sees the rows of its block: blocks end at `ends`
    /// (strictly increasing, the last one the row count), and query `b`
    /// is in the first block that ends after it.
    Blocks { ends: &'a [usize] },
    /// Query `b` sits at row `b` of `n_kv` and sees the rows at most
    /// `half` away on either side.
    Near { n_kv: usize, half: usize },
    /// Query `b` sits at row `kv_prefix + b` and sees the rows up to it
    /// that `held[b * (kv_prefix + n_q) + row]` keeps: a causal mask with
    /// a top-k mask on it (`build_top_k_mask`).
    Chosen { kv_prefix: usize, held: &'a [bool] },
    /// [`Self::Chosen`] with a mask row a query for each KV head in turn.
    ChosenByGroup { kv_prefix: usize, held: &'a [bool] },
    /// Query `b` sees the rows that `held[b * n_kv + row]` keeps, wherever
    /// they are.
    Cells { n_kv: usize, held: &'a [bool] },
}

impl<'a> Visible<'a> {
    /// The rows the store must hold.
    fn kv_len(self, n_q: usize) -> usize {
        match self {
            Self::Causal { kv_prefix, .. } | Self::ChosenByGroup { kv_prefix, .. } => {
                kv_prefix + n_q
            }
            Self::Chosen { kv_prefix, held } => {
                assert_eq!(held.len(), n_q * (kv_prefix + n_q), "one mask row a query");
                kv_prefix + n_q
            }
            Self::Cells { n_kv, held } => {
                assert_eq!(held.len(), n_q * n_kv, "one mask row a query");
                n_kv
            }
            Self::All { n_kv } | Self::Near { n_kv, .. } => n_kv,
            Self::Blocks { ends } => ends.last().copied().unwrap_or(0),
        }
    }

    /// Query `b`'s visible rows, `[lo, hi)`.
    pub(crate) fn range(self, b: usize) -> (usize, usize) {
        match self {
            Self::Causal { kv_prefix, window } => {
                let hi = kv_prefix + b + 1;
                (window.map_or(0, |w| hi.saturating_sub(w)), hi)
            }
            Self::Chosen { kv_prefix, .. } | Self::ChosenByGroup { kv_prefix, .. } => {
                (0, kv_prefix + b + 1)
            }
            Self::All { n_kv } | Self::Cells { n_kv, .. } => (0, n_kv),
            Self::Near { n_kv, half } => (b.saturating_sub(half), n_kv.min(b + half + 1)),
            Self::Blocks { ends } => {
                let i = ends.partition_point(|&e| e <= b);
                (if i == 0 { 0 } else { ends[i - 1] }, ends[i])
            }
        }
    }

    /// The ALiBi mask cell of query `b` at `row`, before its f16: key
    /// minus query under a causal mask, `-|row - b|` for an encoder
    /// (`llm_graph_input_attn_no_cache::set_input`).
    pub(crate) fn distance(self, b: usize, row: usize) -> f32 {
        match self {
            Self::Causal { .. } | Self::Chosen { .. } | Self::ChosenByGroup { .. } => {
                row as f32 - (self.range(b).1 - 1) as f32
            }
            Self::All { .. } | Self::Cells { .. } | Self::Blocks { .. } | Self::Near { .. } => {
                -(row.abs_diff(b) as f32)
            }
        }
    }

    /// The rows of [`Self::range`] that query `b` of `n_q` keeps under KV
    /// head `kv_h`, as a mask row indexed by cache row; `None` when it keeps
    /// them all.
    fn held(self, (b, n_q): (usize, usize), kv_h: usize, kv_len: usize) -> Option<&'a [bool]> {
        match self {
            Self::ChosenByGroup { held, .. } => Some(&held[(kv_h * n_q + b) * kv_len..][..kv_len]),
            Self::Chosen { held, .. } | Self::Cells { held, .. } => {
                Some(&held[b * kv_len..(b + 1) * kv_len])
            }
            Self::Causal { .. } | Self::All { .. } | Self::Blocks { .. } | Self::Near { .. } => {
                None
            }
        }
    }
}

/// One query row's scores against a tile: `K` transposed, `[d][t]`.
fn tile_scores(
    kq: &mut [f32; GGML_FA_TILE_KV],
    q: &[f32],
    k_t: &[f32],
    scale: f32,
    softcap: Option<f32>,
) {
    kq.fill(0.0);
    for (&qd, kd) in q.iter().zip(k_t.as_chunks::<GGML_FA_TILE_KV>().0) {
        for (acc, &kv) in kq.iter_mut().zip(kd) {
            *acc = kv.mul_add(qd, *acc);
        }
    }
    for x in kq.iter_mut() {
        *x *= scale;
    }
    if let Some(c) = softcap {
        for x in kq.iter_mut() {
            *x = x.tanh() * c;
        }
    }
}

/// One query row's online softmax between tiles: the maximum so far and
/// the sum of its weights.
#[derive(Clone, Copy)]
struct Row {
    m: f32,
    s: f32,
}

impl Row {
    const EMPTY: Self = Self {
        m: f32::NEG_INFINITY,
        s: 0.0,
    };

    /// Takes in a tile's masked scores, left as weights, and adds its
    /// values (`v_t`, rows padded with zeros) to `out`.
    fn add_tile(&mut self, kq: &mut [f32; GGML_FA_TILE_KV], v_t: &[f32], out: &mut [f32]) {
        let tile_max = kq.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        if tile_max == f32::NEG_INFINITY {
            return;
        }
        let m_new = self.m.max(tile_max);
        if m_new > self.m {
            let ms = (self.m - m_new).exp();
            for o in out.iter_mut() {
                *o *= ms;
            }
            self.s *= ms;
        }
        self.m = m_new;
        self.s = (self.s as f64 + vec_soft_max(kq, m_new)) as f32;
        for (&p, vt) in kq.iter().zip(v_t.chunks_exact(out.len())) {
            for (o, &v) in out.iter_mut().zip(vt) {
                *o = v.mul_add(p, *o);
            }
        }
    }

    /// Weighs the sink in and divides by the sum.
    fn finish(mut self, sink: Option<f32>, out: &mut [f32]) {
        if let Some(sink) = sink {
            if sink > self.m {
                let ms = (self.m - sink).exp();
                for o in out.iter_mut() {
                    *o *= ms;
                }
                self.s = contracted(self.s, ms, 1.0);
            } else {
                self.s += (sink - self.m).exp();
            }
        }
        let inv = if self.s == 0.0 { 0.0 } else { 1.0 / self.s };
        for o in out.iter_mut() {
            *o *= inv;
        }
    }
}

/// One query over keys that are also its values, one KV head, `keys[i]`
/// in cell `cells[i]` of the cache (ascending). Everything in a cell not
/// named is masked.
///
/// A key's tile and its lane in it follow from its cell, and a tile with
/// nothing visible is skipped, so the cells between cost nothing.
pub fn attend_cells(
    q: &[f32],
    keys: &[f32],
    cells: &[usize],
    n_heads: usize,
    sinks: &[f32],
) -> Vec<f32> {
    const TK: usize = GGML_FA_TILE_KV;
    let hd = q.len() / n_heads;
    assert_eq!(q.len(), n_heads * hd);
    assert_eq!(keys.len(), cells.len() * hd);
    assert_eq!(sinks.len(), n_heads, "attention sinks are per query head");
    assert!(cells.is_sorted_by(|a, b| a < b), "cells ascend");
    /// A tile's keys transposed, its values as rows, and what it holds.
    struct Tile {
        k_t: Vec<f32>,
        v_t: Vec<f32>,
        held: [bool; TK],
    }
    let mut tiles = Vec::new();
    let mut row = 0;
    for run in cells.chunk_by(|a, b| a / TK == b / TK) {
        let mut tile = Tile {
            k_t: vec![0.0; hd * TK],
            v_t: vec![0.0; hd * TK],
            held: [false; TK],
        };
        for cell in run {
            let (t, key) = (cell % TK, &keys[row * hd..(row + 1) * hd]);
            for (d, &x) in key.iter().enumerate() {
                tile.k_t[d * TK + t] = x;
            }
            tile.v_t[t * hd..(t + 1) * hd].copy_from_slice(key);
            tile.held[t] = true;
            row += 1;
        }
        tiles.push(tile);
    }
    crate::attention::note_host();
    let (scale, _) = super::kq_scale(1.0 / (hd as f32).sqrt(), None);
    let mut out = vec![0f32; q.len()];
    crate::par::chunks_mut(&mut out, hd, 1, |h, out| {
        let mut state = Row::EMPTY;
        let mut kq = [0f32; TK];
        for tile in &tiles {
            tile_scores(&mut kq, &q[h * hd..(h + 1) * hd], &tile.k_t, scale, None);
            for (x, held) in kq.iter_mut().zip(tile.held) {
                *x = if held { *x + 0.0 } else { f32::NEG_INFINITY };
            }
            state.add_tile(&mut kq, &tile.v_t, out);
        }
        state.finish(Some(sinks[h]), out);
    });
    out
}

/// The tiled kernel over the rows [`Visible`] names. One body for the
/// causal decoder prefill and the bidirectional vision encoder. V is the
/// first `vd` of each `v_width` floats of `v_cache`. `sinks` is one a query
/// head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tiled(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    (vd, v_width): (usize, usize),
    n_q: usize,
    visible_rows: Visible<'_>,
    score: Score,
    alibi: Option<&[f32]>,
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    const TQ: usize = super::GGML_FA_TILE_Q;
    const TK: usize = GGML_FA_TILE_KV;
    let hd = head_dim;
    let q_stride = n_heads * hd;
    let (kv_stride, v_stride) = (n_kv_heads * hd, n_kv_heads * v_width);
    assert_eq!(q.len(), n_q * q_stride);
    crate::attention::note_host();
    let kv_len = visible_rows.kv_len(n_q);
    assert!(k_cache.len() >= kv_len * kv_stride);
    assert!(v_cache.len() >= kv_len * v_stride);
    if let Some(slopes) = alibi {
        assert_eq!(slopes.len(), n_heads, "ALiBi slopes are per query head");
    }
    if let Some(sinks) = sinks {
        assert_eq!(sinks.len(), n_heads, "attention sinks are per query head");
    }
    let group = (n_heads / n_kv_heads.max(1)).max(1);
    let (scale, softcap) = super::kq_scale(score.kq_scale(hd), score.softcap);
    let n_tiles = n_q.div_ceil(TQ);
    let parts: Vec<OnceLock<Vec<f32>>> = (0..n_tiles * n_heads).map(|_| OnceLock::new()).collect();

    crate::par::indices_init(
        n_tiles * n_heads,
        1,
        || (vec![0f32; hd * TK], vec![0f32; TK * vd]),
        |(k_t, v_t), task| {
            let (tile, h) = (task / n_heads, task % n_heads);
            let kv_h = h / group;
            let b0 = tile * TQ;
            let rows = TQ.min(n_q - b0);
            // The row's visible keys: `[lo, hi)`.
            let visible = |r: usize| visible_rows.range(b0 + r);
            let slope = alibi.map_or(1.0, |s| s[h]);
            let mut state = [Row::EMPTY; TQ];
            let mut vkq = vec![0f32; rows * vd];
            let mut kq = vec![[0f32; TK]; rows];
            // One past the last row any query of the tile sees.
            let tile_end = (0..rows).map(|r| visible(r).1).max().unwrap_or(0);
            for ic in (0..tile_end).step_by(TK) {
                let kv_tile = TK.min(tile_end - ic);
                if (0..rows).all(|r| {
                    let (lo, hi) = visible(r);
                    hi <= ic || lo >= ic + kv_tile
                }) {
                    continue;
                }
                // K transposed, `[d][t]`, and V as rows, zero-padded.
                k_t.fill(0.0);
                v_t.fill(0.0);
                for t in 0..kv_tile {
                    let kr = &k_cache[(ic + t) * kv_stride + kv_h * hd..][..hd];
                    for (d, &x) in kr.iter().enumerate() {
                        k_t[d * TK + t] = x;
                    }
                    v_t[t * vd..(t + 1) * vd]
                        .copy_from_slice(&v_cache[(ic + t) * v_stride + kv_h * v_width..][..vd]);
                }
                for (r, kq_r) in kq.iter_mut().enumerate() {
                    let qr = &q[(b0 + r) * q_stride + h * hd..][..hd];
                    tile_scores(kq_r, qr, k_t, scale, softcap);
                    let (lo, hi) = visible(r);
                    let held = visible_rows.held((b0 + r, n_q), kv_h, kv_len);
                    for (t, x) in kq_r.iter_mut().enumerate() {
                        let pos = ic + t;
                        let masked =
                            t >= kv_tile || pos < lo || pos >= hi || held.is_some_and(|m| !m[pos]);
                        *x = if masked {
                            f32::NEG_INFINITY
                        } else if alibi.is_some() {
                            *x + super::alibi_mask(slope, visible_rows.distance(b0 + r, pos))
                        } else {
                            *x + 0.0
                        };
                    }
                    state[r].add_tile(kq_r, v_t, &mut vkq[r * vd..(r + 1) * vd]);
                }
            }
            for (state, out) in state.iter().zip(vkq.chunks_mut(vd)) {
                state.finish(sinks.map(|s| s[h]), out);
            }
            let _ = parts[task].set(vkq);
        },
    );

    let mut out = vec![0f32; n_q * n_heads * vd];
    for (task, part) in parts.into_iter().enumerate() {
        let (tile, h) = (task / n_heads, task % n_heads);
        let part = part.into_inner().expect("every task ran");
        for (r, row) in part.chunks(vd).enumerate() {
            let b = tile * TQ + r;
            out[b * n_heads * vd + h * vd..][..vd].copy_from_slice(row);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_f32::v_expf;
    #[cfg(target_arch = "aarch64")]
    use half::f16;

    /// One head of libllama's layer 0 over an 80-token prompt, cached
    /// from the oracle like `llama32_1b_q2k_layer0_head11.f32` (the pin's
    /// arm64 CPU `libllama`, pure Q2_K Llama-3.2-1B-Instruct, `frink
    /// parity --prompt-tokens 80 --dump-tensors`), query head 11 over KV
    /// head 2: Q after RoPE (f32), K after RoPE and V as the f16 cache
    /// holds them, then `kqv_out-0` (f32), 80 rows of 64 each.
    #[cfg(target_vendor = "apple")]
    const LLAMA32_80: &[u8] = include_bytes!("llama32_1b_q2k_layer0_head11_80tok.bin");
    #[cfg(target_vendor = "apple")]
    const T: usize = 80;
    #[cfg(target_vendor = "apple")]
    const HD: usize = 64;

    #[cfg(target_vendor = "apple")]
    fn f32s(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[cfg(target_vendor = "apple")]
    fn f16s_wide(b: &[u8]) -> Vec<f32> {
        b.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()
    }

    /// llama.cpp's tiled CPU flash attention, bit for bit, over two Q
    /// tiles and two KV tiles. The blocked f32 kernel this replaced for
    /// an f16 store reduced in its own order, and an 80-token pure Q2_K
    /// prompt read WRONG on it (#584). The rescale between KV tiles is
    /// libm's `expf`, so the bits are promised against the libm the
    /// reference was built on.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn the_tiled_kernel_reproduces_libllamas_kqv_out_bit_for_bit() {
        let n = T * HD;
        let (q, rest) = LLAMA32_80.split_at(4 * n);
        let (k, rest) = rest.split_at(2 * n);
        let (v, want) = rest.split_at(2 * n);
        let (q, k, v, want) = (f32s(q), f16s_wide(k), f16s_wide(v), f32s(want));
        let got = causal_gqa_attention_prefill_tiled(
            &q,
            &k,
            &v,
            1,
            1,
            HD,
            HD,
            T,
            0,
            Score::per_head_width(None),
            None,
            None,
        );
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for r in 0..T {
            assert_eq!(
                bits(&got[r * HD..(r + 1) * HD]),
                bits(&want[r * HD..(r + 1) * HD]),
                "query {r}"
            );
        }
    }

    /// `v_expf` is `ggml_v_expf`: the fast path is the routine
    /// `expf_neon` already vectorises for the blocked softmax, so on the
    /// arguments both take (`[-87, 0]`) the two agree bit for bit; below
    /// that the slow path takes over, and a masked key (`-inf`) is 0.
    #[test]
    fn v_expf_is_ggmls_expf() {
        let mut x = -87.0f32;
        while x <= 0.0 {
            let want = x.exp();
            let got = v_expf(x);
            assert!(
                (got - want).abs() <= 2.0 * f32::EPSILON * want,
                "{x}: {got} vs {want}"
            );
            x += 0.013;
        }
        assert_eq!(v_expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(v_expf(-200.0), 0.0);
        assert!(v_expf(-100.0) > 0.0 && v_expf(-100.0) < 1e-43);
        #[cfg(target_arch = "aarch64")]
        {
            let xs: Vec<f32> = (0..4096).map(|i| -87.0 * i as f32 / 4095.0).collect();
            let mut row = xs.clone();
            // SAFETY: NEON is baseline on aarch64.
            unsafe { crate::attention::expf_neon_lanes(&mut row) };
            for (x, n) in xs.iter().zip(&row) {
                assert_eq!(v_expf(*x).to_bits(), n.to_bits(), "{x}");
            }
        }
    }

    /// A mask that keeps every row is the causal kernel; one that drops
    /// a row answers as if that row were not there, whole tiles of
    /// dropped rows included.
    #[test]
    fn a_dropped_row_is_absent_and_a_full_mask_is_causal() {
        let (nh, hd, prefix, n_q) = (2, 8, 130, 70);
        let n = prefix + n_q;
        let wave = |len: usize, f: f32| (0..len).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
        let (q, k) = (wave(n_q * nh * hd, 0.37), wave(n * hd, 0.71));
        let mut v = wave(n * hd, 0.53);
        let run = |v: &[f32], held: &[bool]| {
            let score = Score::per_head_width(None);
            causal_gqa_attention_prefill_tiled_chosen(
                &q, &k, v, nh, 1, hd, n_q, prefix, score, held,
            )
        };
        let all = vec![true; n_q * n];
        let causal = causal_gqa_attention_prefill_tiled(
            &q,
            &k,
            &v,
            nh,
            1,
            hd,
            hd,
            n_q,
            prefix,
            Score::per_head_width(None),
            None,
            None,
        );
        assert_eq!(run(&v, &all), causal);
        // Drop the second tile and one row of the first.
        let dropped = |r: usize| r == 5 || (64..128).contains(&r);
        let held: Vec<bool> = (0..n_q * n).map(|i| !dropped(i % n)).collect();
        let want = run(&v, &held);
        assert_ne!(want, causal);
        for r in (0..n).filter(|&r| dropped(r)) {
            v[r * hd..(r + 1) * hd].fill(1e6);
        }
        assert_eq!(run(&v, &held), want);
    }

    /// Naming every cell of the causal prefix is the contiguous kernel,
    /// bit for bit; a sink is one more key of value zero.
    #[test]
    fn attending_by_cell_is_the_contiguous_kernel_and_a_sink_is_a_key_of_zeros() {
        let (hd, heads, n) = (8, 2, 150);
        let wave = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
        let (q, k) = (wave(n * heads * hd, 0.37), wave(n * hd, 0.73));
        let window = Some(90);
        let want = causal_gqa_attention_prefill_tiled(
            &q,
            &k,
            &k,
            heads,
            1,
            hd,
            hd,
            n,
            0,
            Score::per_head_width(None),
            window,
            None,
        );
        let never = [f32::NEG_INFINITY; 2];
        for b in [0, 63, 64, 149] {
            let q = &q[b * heads * hd..(b + 1) * heads * hd];
            let cells: Vec<usize> = ((b + 1usize).saturating_sub(90)..=b).collect();
            let keys = &k[cells[0] * hd..(b + 1) * hd];
            let got = attend_cells(q, keys, &cells, heads, &never);
            assert_eq!(got, want[b * heads * hd..(b + 1) * heads * hd], "query {b}");
            for sink in [-3.0f32, 5.0] {
                let sunk = attend_cells(q, keys, &cells, heads, &[sink; 2]);
                for h in 0..heads {
                    let q = &q[h * hd..(h + 1) * hd];
                    let scores: Vec<f32> = keys
                        .chunks_exact(hd)
                        .map(|k| k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>())
                        .map(|s| (s / (hd as f32).sqrt()).exp())
                        .collect();
                    let sum: f32 = scores.iter().sum();
                    let share = sum / (sum + sink.exp());
                    for d in h * hd..(h + 1) * hd {
                        assert!((sunk[d] - got[d] * share).abs() < 1e-5, "{sink} {d}");
                    }
                }
            }
        }
    }

    /// Where a key's cell puts it decides its lane and its tile, not what
    /// it is worth: cells far apart give the packed answer to rounding.
    #[test]
    fn empty_cells_weigh_nothing() {
        let (hd, n) = (8, 70);
        let wave = |n: usize, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
        let (q, k) = (wave(hd, 0.37), wave(n * hd, 0.73));
        let packed: Vec<usize> = (0..n).collect();
        let spread: Vec<usize> = (0..n).map(|i| i * 13 + 5).collect();
        let a = attend_cells(&q, &k, &packed, 1, &[0.5]);
        let b = attend_cells(&q, &k, &spread, 1, &[0.5]);
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn the_tiled_kernel_starts_at_ggmls_tile() {
        assert!(!takes_tiled(63, 64));
        assert!(takes_tiled(64, 64));
        assert!(!takes_tiled(128, 66));
    }
}
