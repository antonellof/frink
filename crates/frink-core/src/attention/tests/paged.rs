use super::super::paged::paged_sinks_in_runs;
use super::*;

/// ALiBi (`crate::alibi`): the three kernels agree with each other
/// and with a naive softmax reference that adds `slope_h * (p_key -
/// p_query)` to every scaled score, windowed and not; and the bias
/// really moves the output (a slope of zero on every head is the
/// plain kernel).
#[test]
fn alibi_is_one_bias_across_the_row_paged_and_prefill_kernels() {
    let (n_heads, n_kv_heads, hd, prefix, n_q) = (6usize, 3usize, 8usize, 5usize, 9usize);
    let kv_len = prefix + n_q;
    let q = lcg_vec(21, n_q * n_heads * hd);
    let k = at_f16(lcg_vec(22, kv_len * n_kv_heads * hd));
    let v = at_f16(lcg_vec(23, kv_len * n_kv_heads * hd));
    let slopes = crate::alibi::slopes(n_heads, 8.0).unwrap();
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    // The naive reference for query row `b` (position `prefix + b`).
    let naive = |b: usize, window: Option<usize>| -> Vec<f32> {
        let q_pos = prefix + b;
        let t_start = window.map_or(0, |w| (q_pos + 1).saturating_sub(w));
        let mut out = vec![0f32; n_heads * hd];
        for h in 0..n_heads {
            let kv_h = h / group;
            let q_h = &q[(b * n_heads + h) * hd..(b * n_heads + h + 1) * hd];
            let scores: Vec<f32> = (t_start..=q_pos)
                .map(|t| {
                    let k_t = &k[(t * n_kv_heads + kv_h) * hd..(t * n_kv_heads + kv_h + 1) * hd];
                    let dot: f32 = q_h.iter().zip(k_t).map(|(a, b)| a * b).sum();
                    dot * scale + slopes[h] * (t as f32 - q_pos as f32)
                })
                .collect();
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f32 = e.iter().sum();
            for (j, t) in (t_start..=q_pos).enumerate() {
                let v_t = &v[(t * n_kv_heads + kv_h) * hd..(t * n_kv_heads + kv_h + 1) * hd];
                for d in 0..hd {
                    out[h * hd + d] += e[j] / l * v_t[d];
                }
            }
        }
        out
    };

    for window in [None, Some(4)] {
        let prefill = super::causal_gqa_attention_prefill_shared_kv_split(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            hd,
            hd,
            n_q,
            prefix,
            Score::per_head_width(None),
            window,
            Some(&slopes),
        );
        let plain = super::causal_gqa_attention_prefill_shared_kv_split(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            hd,
            hd,
            n_q,
            prefix,
            Score::per_head_width(None),
            window,
            None,
        );
        let mut moved = false;
        for b in 0..n_q {
            let t = prefix + b + 1;
            let want = naive(b, window);
            let row = super::causal_gqa_attention_row(
                &q[b * n_heads * hd..(b + 1) * n_heads * hd],
                &k[..t * n_kv_heads * hd],
                &v[..t * n_kv_heads * hd],
                n_heads,
                n_kv_heads,
                hd,
                hd,
                t,
                window,
                None,
                Score::per_head_width(None),
                Some(&slopes),
                AttnGraph::Flash,
            );
            let got = &prefill[b * n_heads * hd..(b + 1) * n_heads * hd];
            for ((g, r), w) in got.iter().zip(&row).zip(&want) {
                assert!(
                    (g - w).abs() < 1e-5,
                    "prefill {g} vs naive {w} ({window:?})"
                );
                assert!((r - w).abs() < 1e-5, "row {r} vs naive {w} ({window:?})");
            }
            let unbiased = &plain[b * n_heads * hd..(b + 1) * n_heads * hd];
            moved |= got.iter().zip(unbiased).any(|(a, b)| (a - b).abs() > 1e-3);
        }
        assert!(moved, "the bias must change the output ({window:?})");
    }

    // The paged kernel reads the same slopes.
    let seq = kv_len;
    let mut store = crate::cache::PagedKvStore::new_split(2, 8, n_kv_heads, hd, hd);
    let mut paged = crate::cache::PagedKvCache::new();
    for t in 0..seq {
        paged
            .push(
                &mut store,
                &k[t * n_kv_heads * hd..(t + 1) * n_kv_heads * hd],
                &v[t * n_kv_heads * hd..(t + 1) * n_kv_heads * hd],
            )
            .unwrap();
    }
    let qn = &q[(n_q - 1) * n_heads * hd..];
    let row = super::causal_gqa_attention_row(
        qn,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        hd,
        hd,
        seq,
        None,
        None,
        Score::per_head_width(None),
        Some(&slopes),
        AttnGraph::Flash,
    );
    let via_pages = super::causal_gqa_attention_paged_sinks(
        qn,
        &store,
        paged.block_table(),
        n_heads,
        n_kv_heads,
        hd,
        seq,
        None,
        None,
        Score::per_head_width(None),
        Some(&slopes),
        AttnGraph::Flash,
    );
    for (a, b) in row.iter().zip(via_pages.iter()) {
        assert!((a - b).abs() < 1e-6, "row {a} vs paged {b}");
    }
}

#[test]
fn paged_attention_matches_contiguous_attention_bit_identical() {
    use crate::cache::{PagedKvCache, PagedKvStore};

    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 3;
    let block_size = 2;
    let seq_len = 5;

    // Deterministic pseudo-random-ish K/V/Q values, no RNG needed.
    let k_flat: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i * 7 + 1) % 13) as f32 * 0.1)
        .collect();
    let v_flat: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i * 5 + 3) % 11) as f32 * 0.1)
        .collect();
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 3 + 2) % 9) as f32 * 0.1)
        .collect();

    let contiguous =
        causal_gqa_attention(&q, &k_flat, &v_flat, n_heads, n_kv_heads, head_dim, seq_len);

    let mut store = PagedKvStore::new(block_size, seq_len, n_kv_heads, head_dim);
    let mut cache = PagedKvCache::new();
    for t in 0..seq_len {
        let start = t * n_kv_heads * head_dim;
        let end = start + n_kv_heads * head_dim;
        cache
            .push(&mut store, &k_flat[start..end], &v_flat[start..end])
            .expect("store sized for seq_len blocks, must not exhaust");
    }

    let paged = causal_gqa_attention_paged(
        &q,
        &store,
        cache.block_table(),
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
    );

    assert_eq!(contiguous.len(), paged.len());
    for (a, b) in contiguous.iter().zip(paged.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "paged path must be bit-identical");
    }
}

/// A helper for the paged/contiguous comparisons below: the same
/// K/V pushed into a paged store, so only the ADDRESSING differs
/// between the two kernels under test.
fn paged_fixture(
    seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
) -> (Vec<f32>, Vec<f32>, crate::cache::PagedKvStore, Vec<usize>) {
    use crate::cache::{PagedKvCache, PagedKvStore};
    let k_flat: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i * 7 + 1) % 13) as f32 * 0.1)
        .collect();
    let v_flat: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| ((i * 5 + 3) % 11) as f32 * 0.1)
        .collect();
    let mut store = PagedKvStore::new(block_size, seq_len, n_kv_heads, head_dim);
    let mut cache = PagedKvCache::new();
    for t in 0..seq_len {
        let start = t * n_kv_heads * head_dim;
        let end = start + n_kv_heads * head_dim;
        cache
            .push(&mut store, &k_flat[start..end], &v_flat[start..end])
            .expect("store sized for seq_len blocks, must not exhaust");
    }
    let table = cache.block_table().to_vec();
    (k_flat, v_flat, store, table)
}

/// The loop both GQA row kernels used to run: one head at a time,
/// each widening its own copy of every K/V row. Kept as the reference
/// [`super::attend_in_head_runs`] must match bit for bit.
#[allow(clippy::too_many_arguments)]
fn one_head_at_a_time(
    q: &[f32],
    k: KvRows<'_>,
    v: KvRows<'_>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    sinks: Option<&[f32]>,
    softcap: Option<f32>,
    alibi: Option<&[f32]>,
) -> Vec<f32> {
    let group_size = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let start = window.map_or(0, |w| seq_len.saturating_sub(w));
    let q_pos = seq_len as f32 - 1.0;
    let mut out = vec![0f32; n_heads * head_dim];
    // ggml's one-chunk kernel (`ggml_fa`), one head at a time over the
    // same keys. An f32 store is cast to f16 first.
    use super::ggml_fa::{alibi_mask, kq_scale, F16Head, F16Ops};
    let halves = |rows: KvRows<'_>| -> Vec<half::f16> {
        let wide = rows.to_f32_cow();
        wide.iter().map(|&x| half::f16::from_f32(x)).collect()
    };
    let (k, v) = (halves(k), halves(v));
    let ops = F16Ops::host();
    let (kscale, cap) = kq_scale(scale, softcap);
    for (h, out_h) in out.chunks_mut(head_dim).enumerate() {
        let kv_h = h / group_size;
        let mut head = F16Head::new(head_dim);
        for t in start..seq_len {
            let r = (t * n_kv_heads + kv_h) * head_dim;
            let mask = alibi.map_or(0.0, |s| alibi_mask(s[h], t as f32 - q_pos));
            head.visit(
                ops,
                &q[h * head_dim..(h + 1) * head_dim],
                kscale,
                cap,
                &k[r..r + head_dim],
                &v[r..r + head_dim],
                mask,
            );
        }
        head.finish(ops, out_h, sinks.map(|s| s[h]));
    }
    out
}

fn assert_bits_eq(want: &[f32], got: &[f32], what: &str) {
    assert_eq!(want.len(), got.len(), "{what}");
    for (i, (a, b)) in want.iter().zip(got).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{what}, element {i}: {a} vs {b}");
    }
}

/// Both GQA row kernels now read each K/V row once for a run of
/// query heads sharing a KV head, and run those tasks in parallel.
/// Neither may change a bit: every run length, with every term the
/// kernels carry (window, sinks, softcap, ALiBi), over an f32 and an
/// f16 store, must equal the old one-head-at-a-time loop.
#[test]
fn every_head_run_length_is_bit_identical_to_one_head_at_a_time() {
    let (n_heads, n_kv_heads, head_dim, seq_len, block_size) = (8, 2, 4, 9, 4);
    let (k_flat, v_flat, store, table) = paged_fixture(seq_len, n_kv_heads, head_dim, block_size);
    let k_half: Vec<half::f16> = k_flat.iter().map(|&x| half::f16::from_f32(x)).collect();
    let v_half: Vec<half::f16> = v_flat.iter().map(|&x| half::f16::from_f32(x)).collect();
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 3 + 2) % 7) as f32 * 0.2 - 0.5)
        .collect();
    let sinks: Vec<f32> = (0..n_heads).map(|h| h as f32 * 0.7 - 2.0).collect();
    let slopes: Vec<f32> = (0..n_heads).map(|h| 0.5f32.powi(h as i32 + 1)).collect();
    for window in [None, Some(6)] {
        for sinks in [None, Some(&sinks[..])] {
            for softcap in [None, Some(5.0f32)] {
                for alibi in [None, Some(&slopes[..])] {
                    let case = format!(
                        "window {window:?}, sinks {}, softcap {softcap:?}, alibi {}",
                        sinks.is_some(),
                        alibi.is_some()
                    );
                    let stores: [(KvRows<'_>, KvRows<'_>, &str); 2] = [
                        ((&k_flat[..]).into(), (&v_flat[..]).into(), "f32"),
                        ((&k_half[..]).into(), (&v_half[..]).into(), "f16"),
                    ];
                    for (k, v, dtype) in stores {
                        let want = one_head_at_a_time(
                            &q, k, v, n_heads, n_kv_heads, head_dim, seq_len, window, sinks,
                            softcap, alibi,
                        );
                        let rows = super::ContiguousRows {
                            k,
                            v,
                            n_kv_heads,
                            head_dim,
                            v_head_dim: head_dim,
                            v_stride: head_dim,
                        };
                        let head = super::HeadTerms {
                            q: &q,
                            head_dim,
                            scale: 1.0 / (head_dim as f32).sqrt(),
                            attn_softcap: softcap,
                            sinks,
                            alibi,
                            q_pos: seq_len as f32 - 1.0,
                            bias: None,
                        };
                        let start = window.map_or(0, |w| seq_len.saturating_sub(w));
                        for per_task in [1, 2, 4] {
                            let mut got = vec![0f32; n_heads * head_dim];
                            super::attend_in_head_runs(
                                &rows,
                                &head,
                                &mut got,
                                n_heads / n_kv_heads,
                                head_dim,
                                start..seq_len,
                                per_task,
                                super::Spread::Workers,
                                AttnGraph::Flash,
                            );
                            assert_bits_eq(
                                &want,
                                &got,
                                &format!("contiguous {dtype}, {per_task} heads/task, {case}"),
                            );
                        }
                        // The public entry, at whatever run this host picks.
                        let public = causal_gqa_attention_row(
                            &q,
                            k,
                            v,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            head_dim,
                            seq_len,
                            window,
                            sinks,
                            Score::per_head_width(softcap),
                            alibi,
                            AttnGraph::Flash,
                        );
                        assert_bits_eq(&want, &public, &format!("row kernel {dtype}, {case}"));
                        if dtype == "f32" {
                            for per_task in [1, 2, 4] {
                                let paged = paged_sinks_in_runs(
                                    &q,
                                    &store,
                                    &table,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    seq_len,
                                    window,
                                    sinks,
                                    Score::per_head_width(softcap),
                                    alibi,
                                    per_task,
                                    AttnGraph::Flash,
                                );
                                assert_bits_eq(
                                    &want,
                                    &paged,
                                    &format!("paged, {per_task} heads/task, {case}"),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A task never spans two KV heads, and the run shrinks only until
/// there are about two tasks per thread.
#[test]
fn head_runs_split_a_group_only_to_fill_the_threads() {
    // Qwen3-8B on 6 cores: 8 groups of 4 is under 12 tasks, so halve.
    assert_eq!(super::heads_per_task(4, 8, 6), 2);
    // Enough KV heads already: keep the whole group.
    assert_eq!(super::heads_per_task(4, 8, 4), 4);
    // Down to one head when the groups are few.
    assert_eq!(super::heads_per_task(4, 1, 16), 1);
    // An odd group cannot be split without straddling: kept whole.
    assert_eq!(super::heads_per_task(3, 2, 16), 3);
    // MHA (group of one) is one head per task.
    assert_eq!(super::heads_per_task(1, 32, 6), 1);
}

/// The paged kernel's sink term must be BIT-identical to the
/// contiguous one, not merely close.
///
/// This is what let `forward_token_paged` stop refusing gpt-oss.
/// The whole premise of moving a model onto paged KV is that its
/// distribution does not change, so "within tolerance" is not the
/// bar -- a distribution that differs in the last bit is still a
/// different distribution, and it would show up as a model that
/// answers differently depending on which cache it happened to be
/// served from.
#[test]
fn the_paged_sink_term_is_bit_identical_to_the_contiguous_one() {
    let (n_heads, n_kv_heads, head_dim, seq_len, block_size) = (4, 2, 3, 5, 2);
    let (k_flat, v_flat, store, table) = paged_fixture(seq_len, n_kv_heads, head_dim, block_size);
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 3 + 2) % 9) as f32 * 0.1)
        .collect();

    // A spread of sinks, including one that dominates and one that
    // is negligible, so the comparison covers both ends of the
    // online-softmax rescale rather than a single middling value.
    let sinks = vec![-30.0f32, 0.0, 1.5, 30.0];
    let contiguous = causal_gqa_attention_sinks(
        &q, &k_flat, &v_flat, n_heads, n_kv_heads, head_dim, seq_len, None, &sinks,
    );
    let paged = causal_gqa_attention_paged_sinks(
        &q,
        &store,
        &table,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        None,
        Some(&sinks),
        Score::per_head_width(None),
        None,
        AttnGraph::Flash,
    );
    assert_eq!(contiguous.len(), paged.len());
    for (i, (a, b)) in contiguous.iter().zip(paged.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}: {a} vs {b}");
    }
}

/// The window arm too, at a width that really drops positions --
/// and at one that covers the whole history, which must degenerate
/// to full causal rather than to an off-by-one.
#[test]
fn the_paged_window_arm_is_bit_identical_to_the_contiguous_one() {
    let (n_heads, n_kv_heads, head_dim, seq_len, block_size) = (4, 2, 3, 7, 2);
    let (k_flat, v_flat, store, table) = paged_fixture(seq_len, n_kv_heads, head_dim, block_size);
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 3 + 2) % 9) as f32 * 0.1)
        .collect();
    let sinks = vec![0.5f32; n_heads];

    for window in [1usize, 2, 3, 6, 7, 99] {
        let contiguous = causal_gqa_attention_sinks(
            &q,
            &k_flat,
            &v_flat,
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len,
            Some(window),
            &sinks,
        );
        let paged = causal_gqa_attention_paged_sinks(
            &q,
            &store,
            &table,
            n_heads,
            n_kv_heads,
            head_dim,
            seq_len,
            Some(window),
            Some(&sinks),
            Score::per_head_width(None),
            None,
            AttnGraph::Flash,
        );
        for (i, (a, b)) in contiguous.iter().zip(paged.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "window {window} element {i}: {a} vs {b}"
            );
        }
    }
}

/// With no sinks and no window it must reproduce the plain paged
/// kernel exactly, so the new entry point is a strict superset
/// rather than a second implementation that drifts from it.
#[test]
fn the_paged_sink_kernel_without_sinks_or_window_is_the_plain_paged_kernel() {
    let (n_heads, n_kv_heads, head_dim, seq_len, block_size) = (4, 2, 3, 5, 2);
    let (_k, _v, store, table) = paged_fixture(seq_len, n_kv_heads, head_dim, block_size);
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| ((i * 3 + 2) % 9) as f32 * 0.1)
        .collect();

    let plain =
        causal_gqa_attention_paged(&q, &store, &table, n_heads, n_kv_heads, head_dim, seq_len);
    let via_sinks = causal_gqa_attention_paged_sinks(
        &q,
        &store,
        &table,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        None,
        None,
        Score::per_head_width(None),
        None,
        AttnGraph::Flash,
    );
    for (i, (a, b)) in plain.iter().zip(via_sinks.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}
