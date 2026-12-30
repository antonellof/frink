use super::vec_ops::dot_f32;
use super::*;

mod mla;
mod paged;
mod prefill;
mod rope;
mod softmax;

/// 5 query heads over 2 KV heads give the last query head a KV head
/// that does not exist. The slices are the front of larger buffers,
/// so the read this used to make was of memory the test owns.
#[test]
fn head_counts_that_do_not_divide_panic_instead_of_reading_past_the_cache() {
    let (heads, kv, hd, n_q) = (5, 2, 64, 8);
    let q = vec![0.01f32; n_q * heads * hd];
    let roomy = vec![0.01f32; n_q * kv * hd * 2];
    let cache = &roomy[..n_q * kv * hd];
    let run = |heads: usize, q: &[f32]| {
        std::panic::catch_unwind(|| {
            causal_gqa_attention_prefill_shared_kv_windowed(
                q, cache, cache, heads, kv, hd, n_q, 0, None, None,
            )
        })
    };
    assert!(run(4, &q[..n_q * 4 * hd]).is_ok());
    assert!(run(heads, &q).is_err());
}

/// The table bias of [`super::causal_gqa_attention_biased`] joins the
/// score UNSCALED (`s*scale + bias`, as ggml adds the mask cell after
/// the scale), per head and key, on the f32 and the f16 store alike,
/// and a key outside the window is skipped whatever its bias.
#[test]
fn the_table_bias_is_added_after_the_scale_and_the_window_still_binds() {
    use crate::kv_store::KvRows;
    let (hd, n) = (4, 2);
    // Zero keys: every score is 0, so the weights are the bias's.
    let k = vec![0f32; n * hd];
    let v: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let q = vec![1f32; hd];
    // ln 3 on key 0: weights 3/4 and 1/4. Scaled by 1/sqrt(4) it
    // would be sqrt(3)/(1 + sqrt(3)).
    let bias = vec![3f32.ln(), 0.0];
    let k16: Vec<half::f16> = k.iter().map(|&x| half::f16::from_f32(x)).collect();
    let v16: Vec<half::f16> = v.iter().map(|&x| half::f16::from_f32(x)).collect();
    let f32_rows = (KvRows::F32(&k), KvRows::F32(&v));
    let f16_rows = (KvRows::F16(&k16), KvRows::F16(&v16));
    for ((kr, vr), graph) in [
        (
            f32_rows,
            AttnGraph::MulMat {
                n_tokens: 1,
                first_cell: 0,
                packed_q: false,
            },
        ),
        (f32_rows, AttnGraph::Flash),
        (f16_rows, AttnGraph::Flash),
    ] {
        let out = super::causal_gqa_attention_biased(
            q.as_slice(),
            kr,
            vr,
            1,
            1,
            hd,
            n,
            None,
            super::Score::per_head_width(None),
            &bias,
            None,
            graph,
        );
        assert!(
            (out[0] - 0.75).abs() < 1e-3 && (out[1] - 0.25).abs() < 1e-3,
            "{out:?}"
        );
        let out = super::causal_gqa_attention_biased(
            q.as_slice(),
            kr,
            vr,
            1,
            1,
            hd,
            n,
            Some(1),
            super::Score::per_head_width(None),
            &bias,
            None,
            graph,
        );
        assert!(
            (out[1] - 1.0).abs() < 1e-3 && out[0].abs() < 1e-6,
            "{out:?}"
        );
    }
}

/// `x` as f16 values, which flash attention reads an f32 store at: a
/// kernel that takes f32 rows then sees the same ones.
fn at_f16(x: Vec<f32>) -> Vec<f32> {
    let round = |x| half::f16::from_f32(x).to_f32();
    x.into_iter().map(round).collect()
}

/// Deterministic pseudo-random data for the split-width tests.
fn lcg_vec(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// A V head width that differs from the K width (MiMo-V2's
/// `192 / 128`): the row kernel agrees with the MLA kernel, which
/// has always taken the two widths separately, on the MHA shape the
/// two share -- and with itself on the GQA shape the MLA kernel
/// cannot express, through the paged twin over the same rows.
#[test]
fn split_kv_head_widths_agree_across_the_row_paged_and_mla_kernels() {
    let (n_heads, n_kv_heads, hd, vd, seq) = (4usize, 2usize, 6usize, 4usize, 7usize);
    let q = lcg_vec(1, n_heads * hd);
    let k = lcg_vec(2, seq * n_kv_heads * hd);
    let v = lcg_vec(3, seq * n_kv_heads * vd);
    let sinks = lcg_vec(4, n_heads);
    for (window, sink, cap) in [
        (None, None, None),
        (Some(3), None, None),
        (None, Some(sinks.as_slice()), None),
        (Some(4), Some(sinks.as_slice()), None),
        (None, None, Some(5.0)),
    ] {
        let row = super::causal_gqa_attention_row(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            hd,
            vd,
            seq,
            window,
            sink,
            Score::per_head_width(cap),
            None,
            AttnGraph::Flash,
        );
        assert_eq!(row.len(), n_heads * vd);
        // Paged twin over the same rows.
        let mut store = crate::cache::PagedKvStore::new_split(2, 8, n_kv_heads, hd, vd);
        let mut paged = crate::cache::PagedKvCache::new();
        for t in 0..seq {
            paged
                .push(
                    &mut store,
                    &k[t * n_kv_heads * hd..(t + 1) * n_kv_heads * hd],
                    &v[t * n_kv_heads * vd..(t + 1) * n_kv_heads * vd],
                )
                .unwrap();
        }
        let via_pages = super::causal_gqa_attention_paged_sinks(
            &q,
            &store,
            paged.block_table(),
            n_heads,
            n_kv_heads,
            hd,
            seq,
            window,
            sink,
            Score::per_head_width(cap),
            None,
            AttnGraph::Flash,
        );
        for (a, b) in row.iter().zip(via_pages.iter()) {
            assert!((a - b).abs() < 1e-6, "row {a} vs paged {b} ({window:?})");
        }
    }
    // MHA shape: the MLA kernel is the independent reference.
    let q1 = lcg_vec(5, n_heads * hd);
    let k1 = at_f16(lcg_vec(6, seq * n_heads * hd));
    let v1 = at_f16(lcg_vec(7, seq * n_heads * vd));
    let row = super::causal_gqa_attention_row(
        &q1,
        &k1,
        &v1,
        n_heads,
        n_heads,
        hd,
        vd,
        seq,
        None,
        None,
        Score::per_head_width(None),
        None,
        AttnGraph::Flash,
    );
    let mla = super::causal_mla_attention(&q1, &k1, &v1, n_heads, hd, vd, seq);
    for (a, b) in row.iter().zip(mla.iter()) {
        assert!((a - b).abs() < 1e-6, "row {a} vs mla {b}");
    }
    // And the width is not merely tolerated: a V width read as the
    // K width would be a different vector.
    assert_ne!(row.len(), n_heads * hd);
}

/// The batched prefill kernel at split widths equals the row kernel
/// applied position by position, windowed and not, softcapped and
/// not -- the same equivalence the one-width tests below pin, at
/// the shape that used to be a refusal.
#[test]
fn split_kv_head_width_prefill_matches_the_row_kernel_per_position() {
    let (n_heads, n_kv_heads, hd, vd, prefix, n_q) =
        (4usize, 2usize, 6usize, 4usize, 3usize, 11usize);
    let kv_len = prefix + n_q;
    let q = lcg_vec(11, n_q * n_heads * hd);
    let k = at_f16(lcg_vec(12, kv_len * n_kv_heads * hd));
    let v = at_f16(lcg_vec(13, kv_len * n_kv_heads * vd));
    for (window, cap) in [
        (None, None),
        (Some(4), None),
        (None, Some(6.0)),
        (Some(5), Some(6.0)),
    ] {
        let got = super::causal_gqa_attention_prefill_shared_kv_split(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            hd,
            vd,
            n_q,
            prefix,
            Score::per_head_width(cap),
            window,
            None,
        );
        assert_eq!(got.len(), n_q * n_heads * vd);
        for b in 0..n_q {
            let t = prefix + b + 1;
            let want = super::causal_gqa_attention_row(
                &q[b * n_heads * hd..(b + 1) * n_heads * hd],
                &k[..t * n_kv_heads * hd],
                &v[..t * n_kv_heads * vd],
                n_heads,
                n_kv_heads,
                hd,
                vd,
                t,
                window,
                None,
                Score::per_head_width(cap),
                None,
                AttnGraph::Flash,
            );
            let row = &got[b * n_heads * vd..(b + 1) * n_heads * vd];
            for (a, w) in row.iter().zip(want.iter()) {
                assert!(
                    (a - w).abs() < 1e-5,
                    "b={b} {a} vs {w} ({window:?}, {cap:?})"
                );
            }
        }
    }
}

#[test]
fn simd_dot_f32_matches_scalar_across_lengths() {
    // Cover exact-multiple and tail lengths around the SIMD width.
    for n in [1usize, 3, 4, 7, 8, 15, 16, 63, 128, 129] {
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31 - 2.0).sin()).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17 + 1.0).cos()).collect();
        let simd = dot_f32(&a, &b);
        let scalar: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!(
            (simd - scalar).abs() <= 1e-4 * scalar.abs().max(1.0),
            "n={n} simd={simd} scalar={scalar}"
        );
    }
}

#[test]
fn attention_with_single_position_returns_that_value() {
    // With one cached position, attention weight is trivially 1.0,
    // so output must equal that single V vector regardless of Q/K.
    let q = vec![1.0, 0.0]; // 1 head, head_dim=2
    let k_cache = vec![0.5, 0.5]; // seq_len=1, 1 kv head
    let v_cache = vec![9.0, -3.0];
    let out = causal_gqa_attention(&q, &k_cache, &v_cache, 1, 1, 2, 1);
    assert!((out[0] - 9.0).abs() < 1e-4);
    assert!((out[1] - (-3.0)).abs() < 1e-4);
}

#[test]
fn gqa_group_mapping_shares_kv_heads_correctly() {
    // 4 query heads, 2 kv heads -> heads 0,1 use kv head 0; heads 2,3 use kv head 1.
    let head_dim = 2;
    let q = vec![
        1.0, 0.0, // head 0
        1.0, 0.0, // head 1
        1.0, 0.0, // head 2
        1.0, 0.0, // head 3
    ];
    // seq_len = 1, 2 kv heads
    let k_cache = vec![1.0, 0.0, 1.0, 0.0];
    let v_cache = vec![100.0, 100.0, 200.0, 200.0];
    let out = causal_gqa_attention(&q, &k_cache, &v_cache, 4, 2, head_dim, 1);
    // heads 0,1 -> kv head 0 -> v = [100,100]; heads 2,3 -> kv head 1 -> v=[200,200]
    assert_eq!(&out[0..2], &[100.0, 100.0][..]);
    assert_eq!(&out[2..4], &[100.0, 100.0][..]);
    assert_eq!(&out[4..6], &[200.0, 200.0][..]);
    assert_eq!(&out[6..8], &[200.0, 200.0][..]);
}

#[test]
fn prefill_gqa_matches_per_token_causal() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 4;
    let seq_len = 5;
    let q: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| (i as f32 * 0.13).sin())
        .collect();
    let k: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.19).cos())
        .collect();
    let v: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let batched = causal_gqa_attention_prefill(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len);
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    for t in 0..seq_len {
        let expect = causal_gqa_attention(
            &q[t * q_stride..(t + 1) * q_stride],
            &k[..(t + 1) * kv_stride],
            &v[..(t + 1) * kv_stride],
            n_heads,
            n_kv_heads,
            head_dim,
            t + 1,
        );
        let got = &batched[t * q_stride..(t + 1) * q_stride];
        for (a, b) in got.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-5, "t={t}: {a} vs {b}");
        }
    }
}

#[test]
fn windowed_attention_with_window_covering_full_history_matches_full_causal() {
    let n_heads = 2;
    let n_kv_heads = 1;
    let head_dim = 3;
    let seq_len = 4;

    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| (i as f32 * 0.3).sin())
        .collect();
    let k_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.17).cos())
        .collect();
    let v_cache: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();

    let full = causal_gqa_attention(
        &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, seq_len,
    );
    let windowed = causal_gqa_attention_windowed(
        &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, seq_len, seq_len,
    );
    assert_eq!(full.len(), windowed.len());
    for (a, b) in full.iter().zip(windowed.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "window >= seq_len must be bit-identical to full causal"
        );
    }
}

#[test]
fn windowed_attention_ignores_positions_outside_the_window() {
    // 1 head, seq_len=3, window=1: only the current position (t=2)
    // should ever be attended to, so the output must equal exactly
    // that position's V vector regardless of Q/K -- masking every
    // earlier position out means there is exactly one candidate
    // left, and softmax over one candidate is trivially 1.0.
    let head_dim = 2;
    let q = vec![1.0, 0.0];
    let k_cache = vec![9.0, -9.0, 0.5, 0.5, -3.0, 7.0]; // seq_len=3, 1 kv head
    let v_cache = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    let out = causal_gqa_attention_windowed(&q, &k_cache, &v_cache, 1, 1, head_dim, 3, 1);
    assert!((out[0] - 50.0).abs() < 1e-4);
    assert!((out[1] - 60.0).abs() < 1e-4);
}

#[test]
fn attn_logit_softcap_changes_output_vs_uncapped() {
    // Softcap must change the attended output relative to the uncapped
    // path (and must not be a no-op identity for large scores).
    let n_heads = 2;
    let n_kv_heads = 1;
    let head_dim = 4;
    let seq_len = 3;
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| (i as f32 + 1.0) * 2.5)
        .collect();
    let k: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.7).sin() * 3.0)
        .collect();
    let v: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.3).cos())
        .collect();
    let plain = causal_gqa_attention(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len);
    let capped = causal_gqa_attention_softcap(
        &q,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        Some(30.0),
    );
    assert_eq!(plain.len(), capped.len());
    let differs = plain
        .iter()
        .zip(capped.iter())
        .any(|(a, b)| (a - b).abs() > 1e-5);
    assert!(differs, "softcap must change attention output");
    // Softcap None / <=0 must match the uncapped path.
    let none =
        causal_gqa_attention_softcap(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len, None);
    for (a, b) in plain.iter().zip(none.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}
