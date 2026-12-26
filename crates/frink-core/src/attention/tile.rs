//! The register-tiled `Q·Kᵀ` and `P·V` products of the blocked prefill.

#[cfg(target_arch = "x86_64")]
use super::vec_ops::hsum256_ps;
use super::vec_ops::{axpy, dot_f32};

/// `span` rows of `width` values, `stride` apart from `off`, lie in `m`.
/// Head counts that do not divide put the last KV head past the end.
#[inline]
pub(super) fn assert_tile_in_bounds(
    m: &[f32],
    off: usize,
    stride: usize,
    span: usize,
    width: usize,
) {
    if span > 0 {
        let end = off + (span - 1) * stride + width;
        assert!(
            end <= m.len(),
            "KV rows end at {end}, past a cache of {}",
            m.len()
        );
    }
}

/// `scores[b][t] = scale · Σ_d q_tile[b][d]·k[t][d]` for one query block
/// against one head's K rows: the `KQ` matmul that llama.cpp expresses as
/// a plain `ggml_mul_mat` and dispatches into tinyBLAS.
///
/// `q_tile` is packed contiguous `[n_b, head_dim]`; K row `t` lives at
/// `k[k_off + t*k_stride ..][..head_dim]`, so the caller's
/// `[pos, kv_head, dim]` cache needs no repack.
///
/// The port is of tinyBLAS's `gemm_bloc_<RM>x<RN>`
/// (`ggml/src/ggml-cpu/llamafile/sgemm.cpp`): hold an `RM × RN` register
/// tile of vector accumulators, load `RM` A-vectors and `RN` B-vectors per
/// step along `k`, and horizontally sum once at the end. What it replaces
/// was a `dot_f32` per `(query, KV position)`, i.e. a whole K row re-read
/// per query -- two loads for every FMA. The 4×4 NEON tile issues eight
/// loads for sixteen FMAs, and each K row is read once per query block
/// rather than once per query.
///
/// The reduction order is deliberately the same as [`dot_f32`]'s on each
/// backend (4-wide + `vaddvq` under NEON, 8-wide + the same horizontal sum
/// under AVX2, scalar tail after the horizontal sum), so this is
/// bit-identical to the row-at-a-time loop rather than merely close.
// Kept out of line: one call per `(query-block, head)` costs nothing
// against a 512x64x64 tile of FMAs, and it keeps this kernel a named
// symbol in a `sample` profile instead of vanishing into the Rayon
// closure -- which is how its cost was found in the first place.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_tile(
    q_tile: &[f32],
    n_b: usize,
    head_dim: usize,
    k: &[f32],
    k_off: usize,
    k_stride: usize,
    span: usize,
    scale: f32,
    scores: &mut [f32],
) {
    // The SIMD arms read through raw pointers, so these hold in release.
    assert!(q_tile.len() >= n_b * head_dim);
    assert!(scores.len() >= n_b * span);
    assert_tile_in_bounds(k, k_off, k_stride, span, head_dim);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature is present and the asserts above hold.
            unsafe {
                qk_tile_neon(
                    q_tile, n_b, head_dim, k, k_off, k_stride, span, scale, scores,
                )
            };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are present and the asserts above hold.
            unsafe {
                qk_tile_avx2(
                    q_tile, n_b, head_dim, k, k_off, k_stride, span, scale, scores,
                )
            };
            return;
        }
    }
    qk_rows(
        q_tile,
        head_dim,
        k,
        k_off,
        k_stride,
        span,
        scale,
        scores,
        0..n_b,
        0..span,
    );
}

/// Row-at-a-time `Q·Kᵀ` over a sub-rectangle of the score tile: the
/// edges the register tile does not cover, and the whole tile on hosts
/// with neither NEON nor AVX2.
#[allow(clippy::too_many_arguments)]
pub(super) fn qk_rows(
    q_tile: &[f32],
    head_dim: usize,
    k: &[f32],
    k_off: usize,
    k_stride: usize,
    span: usize,
    scale: f32,
    scores: &mut [f32],
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
) {
    for b in rows {
        let q_b = &q_tile[b * head_dim..][..head_dim];
        for t in cols.clone() {
            let k_t = &k[k_off + t * k_stride..][..head_dim];
            scores[b * span + t] = dot_f32(q_b, k_t) * scale;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn qk_tile_neon(
    q_tile: &[f32],
    n_b: usize,
    head_dim: usize,
    k: &[f32],
    k_off: usize,
    k_stride: usize,
    span: usize,
    scale: f32,
    scores: &mut [f32],
) {
    use std::arch::aarch64::*;
    let qp = q_tile.as_ptr();
    let kp = k.as_ptr().add(k_off);
    let sp = scores.as_mut_ptr();
    // Rows/columns the 4×4 tile covers, and the 4-wide part of `head_dim`
    // -- the same boundary `dot_f32_neon` uses, which is what keeps the
    // scalar leftovers bit-identical.
    let bt = n_b & !3;
    let tt = span & !3;
    let dv = head_dim & !3;

    // KV position outer, query block inner: the four K rows of a tile are
    // loaded once and reused by every query tile, so one pass over this
    // head's K slab serves the whole query block.
    let mut t0 = 0;
    while t0 < tt {
        let k0 = kp.add(t0 * k_stride);
        let k1 = k0.add(k_stride);
        let k2 = k1.add(k_stride);
        let k3 = k2.add(k_stride);
        let mut b0 = 0;
        while b0 < bt {
            let a0 = qp.add(b0 * head_dim);
            let a1 = a0.add(head_dim);
            let a2 = a1.add(head_dim);
            let a3 = a2.add(head_dim);
            let z = vdupq_n_f32(0.0);
            // `cIJ` accumulates query `b0+I` against key `t0+J`.
            let (mut c00, mut c01, mut c02, mut c03) = (z, z, z, z);
            let (mut c10, mut c11, mut c12, mut c13) = (z, z, z, z);
            let (mut c20, mut c21, mut c22, mut c23) = (z, z, z, z);
            let (mut c30, mut c31, mut c32, mut c33) = (z, z, z, z);
            let mut d = 0;
            while d < dv {
                let av0 = vld1q_f32(a0.add(d));
                let av1 = vld1q_f32(a1.add(d));
                let av2 = vld1q_f32(a2.add(d));
                let av3 = vld1q_f32(a3.add(d));
                let kv0 = vld1q_f32(k0.add(d));
                c00 = vfmaq_f32(c00, av0, kv0);
                c10 = vfmaq_f32(c10, av1, kv0);
                c20 = vfmaq_f32(c20, av2, kv0);
                c30 = vfmaq_f32(c30, av3, kv0);
                let kv1 = vld1q_f32(k1.add(d));
                c01 = vfmaq_f32(c01, av0, kv1);
                c11 = vfmaq_f32(c11, av1, kv1);
                c21 = vfmaq_f32(c21, av2, kv1);
                c31 = vfmaq_f32(c31, av3, kv1);
                let kv2 = vld1q_f32(k2.add(d));
                c02 = vfmaq_f32(c02, av0, kv2);
                c12 = vfmaq_f32(c12, av1, kv2);
                c22 = vfmaq_f32(c22, av2, kv2);
                c32 = vfmaq_f32(c32, av3, kv2);
                let kv3 = vld1q_f32(k3.add(d));
                c03 = vfmaq_f32(c03, av0, kv3);
                c13 = vfmaq_f32(c13, av1, kv3);
                c23 = vfmaq_f32(c23, av2, kv3);
                c33 = vfmaq_f32(c33, av3, kv3);
                d += 4;
            }
            let mut r = [
                [
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                ],
                [
                    vaddvq_f32(c10),
                    vaddvq_f32(c11),
                    vaddvq_f32(c12),
                    vaddvq_f32(c13),
                ],
                [
                    vaddvq_f32(c20),
                    vaddvq_f32(c21),
                    vaddvq_f32(c22),
                    vaddvq_f32(c23),
                ],
                [
                    vaddvq_f32(c30),
                    vaddvq_f32(c31),
                    vaddvq_f32(c32),
                    vaddvq_f32(c33),
                ],
            ];
            // Leftover dims after the horizontal sum, exactly where
            // `dot_f32_neon` adds them.
            let arow = [a0, a1, a2, a3];
            let krow = [k0, k1, k2, k3];
            for d in dv..head_dim {
                for (i, ai) in arow.iter().enumerate() {
                    let av = *ai.add(d);
                    for (j, kj) in krow.iter().enumerate() {
                        r[i][j] += av * *kj.add(d);
                    }
                }
            }
            for (i, ri) in r.iter().enumerate() {
                for (j, v) in ri.iter().enumerate() {
                    *sp.add((b0 + i) * span + t0 + j) = v * scale;
                }
            }
            b0 += 4;
        }
        t0 += 4;
    }
    qk_rows(
        q_tile,
        head_dim,
        k,
        k_off,
        k_stride,
        span,
        scale,
        scores,
        0..bt,
        tt..span,
    );
    qk_rows(
        q_tile,
        head_dim,
        k,
        k_off,
        k_stride,
        span,
        scale,
        scores,
        bt..n_b,
        0..span,
    );
}

/// AVX2 sibling of [`qk_tile_neon`]. The register file is half as wide
/// (16 YMM), so the tile is 4 queries × 2 keys -- 8 accumulators plus 4
/// A-vectors and a B-vector -- instead of 4×4.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn qk_tile_avx2(
    q_tile: &[f32],
    n_b: usize,
    head_dim: usize,
    k: &[f32],
    k_off: usize,
    k_stride: usize,
    span: usize,
    scale: f32,
    scores: &mut [f32],
) {
    use std::arch::x86_64::*;
    let qp = q_tile.as_ptr();
    let kp = k.as_ptr().add(k_off);
    let sp = scores.as_mut_ptr();
    let bt = n_b & !3;
    let tt = span & !1;
    let dv = head_dim & !7;

    let mut t0 = 0;
    while t0 < tt {
        let k0 = kp.add(t0 * k_stride);
        let k1 = k0.add(k_stride);
        let mut b0 = 0;
        while b0 < bt {
            let a0 = qp.add(b0 * head_dim);
            let a1 = a0.add(head_dim);
            let a2 = a1.add(head_dim);
            let a3 = a2.add(head_dim);
            let z = _mm256_setzero_ps();
            let (mut c00, mut c01) = (z, z);
            let (mut c10, mut c11) = (z, z);
            let (mut c20, mut c21) = (z, z);
            let (mut c30, mut c31) = (z, z);
            let mut d = 0;
            while d < dv {
                let av0 = _mm256_loadu_ps(a0.add(d));
                let av1 = _mm256_loadu_ps(a1.add(d));
                let av2 = _mm256_loadu_ps(a2.add(d));
                let av3 = _mm256_loadu_ps(a3.add(d));
                let kv0 = _mm256_loadu_ps(k0.add(d));
                c00 = _mm256_fmadd_ps(av0, kv0, c00);
                c10 = _mm256_fmadd_ps(av1, kv0, c10);
                c20 = _mm256_fmadd_ps(av2, kv0, c20);
                c30 = _mm256_fmadd_ps(av3, kv0, c30);
                let kv1 = _mm256_loadu_ps(k1.add(d));
                c01 = _mm256_fmadd_ps(av0, kv1, c01);
                c11 = _mm256_fmadd_ps(av1, kv1, c11);
                c21 = _mm256_fmadd_ps(av2, kv1, c21);
                c31 = _mm256_fmadd_ps(av3, kv1, c31);
                d += 8;
            }
            let mut r = [
                [hsum256_ps(c00), hsum256_ps(c01)],
                [hsum256_ps(c10), hsum256_ps(c11)],
                [hsum256_ps(c20), hsum256_ps(c21)],
                [hsum256_ps(c30), hsum256_ps(c31)],
            ];
            let arow = [a0, a1, a2, a3];
            let krow = [k0, k1];
            for d in dv..head_dim {
                for (i, ai) in arow.iter().enumerate() {
                    let av = *ai.add(d);
                    for (j, kj) in krow.iter().enumerate() {
                        r[i][j] += av * *kj.add(d);
                    }
                }
            }
            for (i, ri) in r.iter().enumerate() {
                for (j, v) in ri.iter().enumerate() {
                    *sp.add((b0 + i) * span + t0 + j) = v * scale;
                }
            }
            b0 += 4;
        }
        t0 += 2;
    }
    qk_rows(
        q_tile,
        head_dim,
        k,
        k_off,
        k_stride,
        span,
        scale,
        scores,
        0..bt,
        tt..span,
    );
    qk_rows(
        q_tile,
        head_dim,
        k,
        k_off,
        k_stride,
        span,
        scale,
        scores,
        bt..n_b,
        0..span,
    );
}

/// `acc[b][d] += Σ_t p[b][t]·v[t][d]` for one query block against one
/// head's V rows: the `KQV` matmul, the second of llama.cpp's two
/// attention `ggml_mul_mat`s.
///
/// V row `t` lives at `v[v_off + t*v_stride ..][..head_dim]`. `p` is the
/// `[n_b, span]` probability tile pass 2 produced, already zeroed outside
/// each query's visible range, so no mask is needed here.
///
/// Register-tiled the other way round from [`qk_tile`]: the output tile
/// (8 queries × 8 dims) lives in the accumulators and `t` is the
/// reduction axis, so a V row is loaded once and feeds all eight
/// queries. What it replaces was an `axpy` per `(KV position, query)`,
/// which re-loaded and re-stored the whole `head_dim`-wide accumulator
/// row for every position -- three L1 accesses per FMA against this
/// version's ten loads per sixteen vector FMAs.
///
/// Accumulation order along `t` is unchanged (ascending, one `fma` per
/// position), and the vector/scalar boundary matches [`axpy`]'s on each
/// backend, so this is bit-identical to the row-at-a-time loop.
// Out of line for the same reason as [`qk_tile`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pv_tile(
    p: &[f32],
    n_b: usize,
    span: usize,
    v: &[f32],
    v_off: usize,
    v_stride: usize,
    head_dim: usize,
    acc: &mut [f32],
) {
    // As in [`qk_tile`].
    assert!(p.len() >= n_b * span);
    assert!(acc.len() >= n_b * head_dim);
    assert_tile_in_bounds(v, v_off, v_stride, span, head_dim);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: the feature is present and the asserts above hold.
            unsafe { pv_tile_neon(p, n_b, span, v, v_off, v_stride, head_dim, acc) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the features are present and the asserts above hold.
            unsafe { pv_tile_avx2(p, n_b, span, v, v_off, v_stride, head_dim, acc) };
            return;
        }
    }
    pv_rows(p, span, v, v_off, v_stride, head_dim, acc, 0..n_b);
}

/// Row-at-a-time `P·V` for the query rows the register tile does not
/// cover, and for hosts with neither NEON nor AVX2. Zero probabilities
/// are skipped rather than accumulated -- `acc + v*0` is exactly `acc`
/// for finite `v`, so this is a pure work saving on the masked padding.
#[allow(clippy::too_many_arguments)]
pub(super) fn pv_rows(
    p: &[f32],
    span: usize,
    v: &[f32],
    v_off: usize,
    v_stride: usize,
    head_dim: usize,
    acc: &mut [f32],
    rows: std::ops::Range<usize>,
) {
    for b in rows {
        let out_b = &mut acc[b * head_dim..][..head_dim];
        for t in 0..span {
            let w = p[b * span + t];
            if w == 0.0 {
                continue;
            }
            axpy(out_b, &v[v_off + t * v_stride..][..head_dim], w);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn pv_tile_neon(
    p: &[f32],
    n_b: usize,
    span: usize,
    v: &[f32],
    v_off: usize,
    v_stride: usize,
    head_dim: usize,
    acc: &mut [f32],
) {
    use std::arch::aarch64::*;
    let vp = v.as_ptr().add(v_off);
    let pp = p.as_ptr();
    let ap = acc.as_mut_ptr();
    let bt = n_b & !7;
    let dv = head_dim & !7;
    // `axpy_neon` vectorizes up to `head_dim & !3` and goes scalar after;
    // matching both boundaries is what makes the leftovers bit-identical.
    let dv4 = head_dim & !3;

    let mut b0 = 0;
    while b0 < bt {
        let mut d0 = 0;
        while d0 < dv {
            let mut c0l = vld1q_f32(ap.add(b0 * head_dim + d0));
            let mut c0h = vld1q_f32(ap.add(b0 * head_dim + d0 + 4));
            let mut c1l = vld1q_f32(ap.add((b0 + 1) * head_dim + d0));
            let mut c1h = vld1q_f32(ap.add((b0 + 1) * head_dim + d0 + 4));
            let mut c2l = vld1q_f32(ap.add((b0 + 2) * head_dim + d0));
            let mut c2h = vld1q_f32(ap.add((b0 + 2) * head_dim + d0 + 4));
            let mut c3l = vld1q_f32(ap.add((b0 + 3) * head_dim + d0));
            let mut c3h = vld1q_f32(ap.add((b0 + 3) * head_dim + d0 + 4));
            let mut c4l = vld1q_f32(ap.add((b0 + 4) * head_dim + d0));
            let mut c4h = vld1q_f32(ap.add((b0 + 4) * head_dim + d0 + 4));
            let mut c5l = vld1q_f32(ap.add((b0 + 5) * head_dim + d0));
            let mut c5h = vld1q_f32(ap.add((b0 + 5) * head_dim + d0 + 4));
            let mut c6l = vld1q_f32(ap.add((b0 + 6) * head_dim + d0));
            let mut c6h = vld1q_f32(ap.add((b0 + 6) * head_dim + d0 + 4));
            let mut c7l = vld1q_f32(ap.add((b0 + 7) * head_dim + d0));
            let mut c7h = vld1q_f32(ap.add((b0 + 7) * head_dim + d0 + 4));
            for t in 0..span {
                let vr = vp.add(t * v_stride + d0);
                let v0 = vld1q_f32(vr);
                let v1 = vld1q_f32(vr.add(4));
                let s0 = vdupq_n_f32(*pp.add(b0 * span + t));
                c0l = vfmaq_f32(c0l, v0, s0);
                c0h = vfmaq_f32(c0h, v1, s0);
                let s1 = vdupq_n_f32(*pp.add((b0 + 1) * span + t));
                c1l = vfmaq_f32(c1l, v0, s1);
                c1h = vfmaq_f32(c1h, v1, s1);
                let s2 = vdupq_n_f32(*pp.add((b0 + 2) * span + t));
                c2l = vfmaq_f32(c2l, v0, s2);
                c2h = vfmaq_f32(c2h, v1, s2);
                let s3 = vdupq_n_f32(*pp.add((b0 + 3) * span + t));
                c3l = vfmaq_f32(c3l, v0, s3);
                c3h = vfmaq_f32(c3h, v1, s3);
                let s4 = vdupq_n_f32(*pp.add((b0 + 4) * span + t));
                c4l = vfmaq_f32(c4l, v0, s4);
                c4h = vfmaq_f32(c4h, v1, s4);
                let s5 = vdupq_n_f32(*pp.add((b0 + 5) * span + t));
                c5l = vfmaq_f32(c5l, v0, s5);
                c5h = vfmaq_f32(c5h, v1, s5);
                let s6 = vdupq_n_f32(*pp.add((b0 + 6) * span + t));
                c6l = vfmaq_f32(c6l, v0, s6);
                c6h = vfmaq_f32(c6h, v1, s6);
                let s7 = vdupq_n_f32(*pp.add((b0 + 7) * span + t));
                c7l = vfmaq_f32(c7l, v0, s7);
                c7h = vfmaq_f32(c7h, v1, s7);
            }
            vst1q_f32(ap.add(b0 * head_dim + d0), c0l);
            vst1q_f32(ap.add(b0 * head_dim + d0 + 4), c0h);
            vst1q_f32(ap.add((b0 + 1) * head_dim + d0), c1l);
            vst1q_f32(ap.add((b0 + 1) * head_dim + d0 + 4), c1h);
            vst1q_f32(ap.add((b0 + 2) * head_dim + d0), c2l);
            vst1q_f32(ap.add((b0 + 2) * head_dim + d0 + 4), c2h);
            vst1q_f32(ap.add((b0 + 3) * head_dim + d0), c3l);
            vst1q_f32(ap.add((b0 + 3) * head_dim + d0 + 4), c3h);
            vst1q_f32(ap.add((b0 + 4) * head_dim + d0), c4l);
            vst1q_f32(ap.add((b0 + 4) * head_dim + d0 + 4), c4h);
            vst1q_f32(ap.add((b0 + 5) * head_dim + d0), c5l);
            vst1q_f32(ap.add((b0 + 5) * head_dim + d0 + 4), c5h);
            vst1q_f32(ap.add((b0 + 6) * head_dim + d0), c6l);
            vst1q_f32(ap.add((b0 + 6) * head_dim + d0 + 4), c6h);
            vst1q_f32(ap.add((b0 + 7) * head_dim + d0), c7l);
            vst1q_f32(ap.add((b0 + 7) * head_dim + d0 + 4), c7h);
            d0 += 8;
        }
        // Leftover dims, still `t`-ascending per `(query, dim)`: fused
        // below `head_dim & !3` and plain below `head_dim`, which is
        // where `axpy_neon`'s own vector/scalar split falls.
        if dv < head_dim {
            for t in 0..span {
                for i in 0..8 {
                    let w = *pp.add((b0 + i) * span + t);
                    if w == 0.0 {
                        continue;
                    }
                    let row = ap.add((b0 + i) * head_dim);
                    for d in dv..dv4 {
                        *row.add(d) = f32::mul_add(w, *vp.add(t * v_stride + d), *row.add(d));
                    }
                    for d in dv4..head_dim {
                        *row.add(d) += w * *vp.add(t * v_stride + d);
                    }
                }
            }
        }
        b0 += 8;
    }
    pv_rows(p, span, v, v_off, v_stride, head_dim, acc, bt..n_b);
}

/// AVX2 sibling of [`pv_tile_neon`]: same 8-query × 8-dim output tile,
/// but one YMM accumulator per query instead of two NEON quads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn pv_tile_avx2(
    p: &[f32],
    n_b: usize,
    span: usize,
    v: &[f32],
    v_off: usize,
    v_stride: usize,
    head_dim: usize,
    acc: &mut [f32],
) {
    use std::arch::x86_64::*;
    let vp = v.as_ptr().add(v_off);
    let pp = p.as_ptr();
    let ap = acc.as_mut_ptr();
    let bt = n_b & !7;
    // `axpy_avx2` vectorizes up to `head_dim & !7`, so its scalar tail
    // and this kernel's are the same elements.
    let dv = head_dim & !7;

    let mut b0 = 0;
    while b0 < bt {
        let mut d0 = 0;
        while d0 < dv {
            let mut c0 = _mm256_loadu_ps(ap.add(b0 * head_dim + d0));
            let mut c1 = _mm256_loadu_ps(ap.add((b0 + 1) * head_dim + d0));
            let mut c2 = _mm256_loadu_ps(ap.add((b0 + 2) * head_dim + d0));
            let mut c3 = _mm256_loadu_ps(ap.add((b0 + 3) * head_dim + d0));
            let mut c4 = _mm256_loadu_ps(ap.add((b0 + 4) * head_dim + d0));
            let mut c5 = _mm256_loadu_ps(ap.add((b0 + 5) * head_dim + d0));
            let mut c6 = _mm256_loadu_ps(ap.add((b0 + 6) * head_dim + d0));
            let mut c7 = _mm256_loadu_ps(ap.add((b0 + 7) * head_dim + d0));
            for t in 0..span {
                let vv = _mm256_loadu_ps(vp.add(t * v_stride + d0));
                c0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add(b0 * span + t)), c0);
                c1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 1) * span + t)), c1);
                c2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 2) * span + t)), c2);
                c3 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 3) * span + t)), c3);
                c4 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 4) * span + t)), c4);
                c5 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 5) * span + t)), c5);
                c6 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 6) * span + t)), c6);
                c7 = _mm256_fmadd_ps(vv, _mm256_set1_ps(*pp.add((b0 + 7) * span + t)), c7);
            }
            _mm256_storeu_ps(ap.add(b0 * head_dim + d0), c0);
            _mm256_storeu_ps(ap.add((b0 + 1) * head_dim + d0), c1);
            _mm256_storeu_ps(ap.add((b0 + 2) * head_dim + d0), c2);
            _mm256_storeu_ps(ap.add((b0 + 3) * head_dim + d0), c3);
            _mm256_storeu_ps(ap.add((b0 + 4) * head_dim + d0), c4);
            _mm256_storeu_ps(ap.add((b0 + 5) * head_dim + d0), c5);
            _mm256_storeu_ps(ap.add((b0 + 6) * head_dim + d0), c6);
            _mm256_storeu_ps(ap.add((b0 + 7) * head_dim + d0), c7);
            d0 += 8;
        }
        if dv < head_dim {
            for t in 0..span {
                for i in 0..8 {
                    let w = *pp.add((b0 + i) * span + t);
                    if w == 0.0 {
                        continue;
                    }
                    let row = ap.add((b0 + i) * head_dim);
                    for d in dv..head_dim {
                        *row.add(d) += w * *vp.add(t * v_stride + d);
                    }
                }
            }
        }
        b0 += 8;
    }
    pv_rows(p, span, v, v_off, v_stride, head_dim, acc, bt..n_b);
}
