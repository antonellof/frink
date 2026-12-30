use super::*;
use crate::attention::Score;
use crate::attention::{
    causal_gqa_attention_biased, causal_gqa_attention_paged_sinks, causal_gqa_attention_row,
    AttnGraph,
};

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

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// One head's terms for [`reference`].
#[derive(Clone)]
struct Terms<'a> {
    scale: f32,
    softcap: Option<f32>,
    mask: &'a [f32],
    slope: f32,
    sink: Option<f32>,
    packed_q: bool,
}

/// The graph written out for one head: every cell of the padded cache
/// scored by `ggml_vec_dot_f32` (by `mul_mat`'s kernel when `q` is
/// packed), the softcap's scale and `tanh`,
/// `soft_max_ext` with the mask, and `v^T`, transposed, times the
/// weights by the kernel the ubatch selects.
fn reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    vd: usize,
    t: Terms<'_>,
    n_tokens: usize,
) -> Vec<f32> {
    let hd = q.len();
    let seq_len = k.len() / hd;
    let n_kv = n_kv(seq_len);
    let mut kc = vec![0f32; n_kv * hd];
    kc[..k.len()].copy_from_slice(k);
    let score = if t.packed_q {
        ggml_f32::mul_mat_dot(n_kv, n_tokens, hd)
    } else {
        ggml_f32::vec_dot
    };
    let mut kq: Vec<f32> = kc.chunks_exact(hd).map(|r| score(r, q)).collect();
    let mut scale = t.scale;
    if let Some(cap) = t.softcap {
        for s in &mut kq {
            *s = (*s * (scale / cap)).tanh() * cap;
        }
        scale = 1.0;
    }
    let mut mask = vec![f32::NEG_INFINITY; n_kv];
    mask[..t.mask.len()].copy_from_slice(t.mask);
    ggml_f32::soft_max_ext(&mut kq, scale, Some((&mask, t.slope)), t.sink);
    (0..vd)
        .map(|d| {
            let mut col = vec![0f32; n_kv];
            for s in 0..seq_len {
                col[s] = v[s * vd + d];
            }
            ggml_f32::mul_mat_dot(vd, n_tokens, n_kv)(&col, &kq)
        })
        .collect()
}

/// The padded cache is the answer: scoring only the `seq_len` real keys
/// moves the tail of `ggml_vec_dot_f32` and misses the bits.
#[test]
fn the_cache_is_padded_to_n_kv_and_the_kernel_follows_the_ubatch() {
    let (hd, seq_len) = (64, 37);
    let q = lcg(1, hd);
    let k = lcg(2, seq_len * hd);
    let v = lcg(3, seq_len * hd);
    let bias = lcg(4, seq_len);
    let mut mask = bias.clone();
    mask[..5].fill(f32::NEG_INFINITY);
    let terms = Terms {
        scale: 0.125,
        softcap: None,
        mask: &mask,
        slope: 1.0,
        sink: Some(0.0),
        packed_q: false,
    };
    for n_tokens in [1, 6] {
        let got = causal_gqa_attention_biased(
            &q,
            &k[..],
            &v[..],
            1,
            1,
            hd,
            seq_len,
            Some(seq_len - 5),
            Score::per_head_width(None),
            &bias,
            Some(&[0.0]),
            AttnGraph::MulMat {
                n_tokens,
                first_cell: 0,
                packed_q: false,
            },
        );
        let want = reference(&q, &k, &v, hd, terms.clone(), n_tokens);
        assert_eq!(bits(&got), bits(&want), "n_tokens {n_tokens}");
    }
    // The first five rows dropped, as a windowed cache drops them: the
    // same bits once the graph knows the cell of the first row left, and
    // other ones without it.
    let at = |first_cell| {
        let graph = AttnGraph::MulMat {
            n_tokens: 1,
            first_cell,
            packed_q: false,
        };
        let (k, v) = (&k[5 * hd..], &v[5 * hd..]);
        let (n, bias) = (seq_len - 5, &bias[5..]);
        bits(&causal_gqa_attention_biased(
            &q,
            k,
            v,
            1,
            1,
            hd,
            n,
            None,
            Score::per_head_width(None),
            bias,
            Some(&[0.0]),
            graph,
        ))
    };
    let whole = bits(&reference(&q, &k, &v, hd, terms.clone(), 1));
    assert_eq!(at(5), whole);
    assert_ne!(at(0), whole);
    // Unpadded, the products of the last keys fall in the unfused tail:
    // some output must round apart, or the padding pins nothing.
    let unpadded: Vec<f32> = (0..hd)
        .map(|d| {
            let mut kq: Vec<f32> = k
                .chunks_exact(hd)
                .map(|r| ggml_f32::vec_dot(r, &q))
                .collect();
            ggml_f32::soft_max_ext(&mut kq, 0.125, Some((&mask, 1.0)), Some(0.0));
            let col: Vec<f32> = (0..seq_len).map(|s| v[s * hd + d]).collect();
            ggml_f32::vec_dot(&col, &kq)
        })
        .collect();
    if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        assert_ne!(unpadded, reference(&q, &k, &v, hd, terms, 1));
    }
}

/// A Q that is contiguous where ggml meets it is scored by the kernel
/// `mul_mat` picks for the ubatch, which rounds apart from `vec_dot`'s.
#[test]
fn a_packed_q_is_scored_by_the_ubatchs_kernel() {
    let (hd, seq_len) = (64, 32);
    let (q, k, v) = (lcg(8, hd), lcg(9, seq_len * hd), lcg(10, seq_len * hd));
    let bias = vec![0f32; seq_len];
    for n_tokens in [1, 6] {
        let plain = AttnGraph::MulMat {
            n_tokens,
            first_cell: 0,
            packed_q: false,
        };
        let run = |graph| {
            causal_gqa_attention_biased(
                &q,
                &k[..],
                &v[..],
                1,
                1,
                hd,
                seq_len,
                None,
                Score::scaled(0.5, None),
                &bias,
                None,
                graph,
            )
        };
        let want = |packed_q| {
            let terms = Terms {
                scale: 0.5,
                softcap: None,
                mask: &bias,
                slope: 1.0,
                sink: None,
                packed_q,
            };
            reference(&q, &k, &v, hd, terms, n_tokens)
        };
        assert_eq!(bits(&run(plain)), bits(&want(false)));
        assert_eq!(bits(&run(plain.with_packed_q())), bits(&want(true)));
        let sgemm = ggml_f32::takes_sgemm(seq_len, n_tokens, hd);
        assert_eq!(want(true) != want(false), sgemm, "{n_tokens} tokens");
    }
}

/// Every term a model can add, against the graph written out: a softcap,
/// ALiBi, a sink, a window, K and V heads of different widths, and two
/// query heads to a KV head. The paged store gives the same bits.
#[test]
fn every_term_follows_the_graph_contiguous_and_paged() {
    let (heads, kv_heads, hd, vd, seq) = (4usize, 2usize, 16usize, 8usize, 21usize);
    let q = lcg(5, heads * hd);
    let k: Vec<f32> = lcg(6, seq * kv_heads * hd)
        .iter()
        .map(|x| x * 4.0)
        .collect();
    let v = lcg(7, seq * kv_heads * vd);
    let slopes = [0.5f32, 0.25, 0.125, 0.0625];
    let sink = [0.3f32, -0.2, 1.5, 0.0];

    let block = 8;
    let mut store = crate::cache::PagedKvStore::new_split(block, 4, kv_heads, hd, vd);
    let mut table = crate::cache::PagedKvCache::new();
    for (k, v) in k
        .chunks_exact(kv_heads * hd)
        .zip(v.chunks_exact(kv_heads * vd))
    {
        table.push(&mut store, k, v).expect("four blocks hold it");
    }

    for (softcap, alibi, sinks, window) in [
        (None, None, None, None),
        (Some(0.7f32), None, None, Some(9usize)),
        (None, Some(&slopes[..]), None, None),
        (None, None, Some(&sink[..]), Some(5)),
    ] {
        for n_tokens in [1, 6] {
            let graph = AttnGraph::MulMat {
                n_tokens,
                first_cell: 0,
                packed_q: false,
            };
            let got = causal_gqa_attention_row(
                &q,
                &k[..],
                &v[..],
                heads,
                kv_heads,
                hd,
                vd,
                seq,
                window,
                sinks,
                Score::per_head_width(softcap),
                alibi,
                graph,
            );
            let paged = causal_gqa_attention_paged_sinks(
                &q,
                &store,
                table.block_table(),
                heads,
                kv_heads,
                hd,
                seq,
                window,
                sinks,
                Score::per_head_width(softcap),
                alibi,
                graph,
            );
            assert_eq!(bits(&got), bits(&paged), "the paged store");
            for h in 0..heads {
                let g = h / (heads / kv_heads);
                let of = |x: &[f32], w: usize| -> Vec<f32> {
                    x.chunks_exact(w)
                        .skip(g)
                        .step_by(kv_heads)
                        .flatten()
                        .copied()
                        .collect()
                };
                let first = window.map_or(0, |w| seq - w);
                let mask: Vec<f32> = (0..seq)
                    .map(|t| match (t < first, alibi) {
                        (true, _) => f32::NEG_INFINITY,
                        (false, Some(_)) => t as f32 - (seq as f32 - 1.0),
                        (false, None) => 0.0,
                    })
                    .collect();
                let want = reference(
                    &q[h * hd..(h + 1) * hd],
                    &of(&k, hd),
                    &of(&v, vd),
                    vd,
                    Terms {
                        scale: 0.25,
                        softcap,
                        mask: &mask,
                        slope: alibi.map_or(1.0, |s| s[h]),
                        sink: sinks.map(|s| s[h]),
                        packed_q: false,
                    },
                    n_tokens,
                );
                assert_eq!(
                    bits(&got[h * vd..(h + 1) * vd]),
                    bits(&want),
                    "head {h}, softcap {softcap:?}, window {window:?}, n_tokens {n_tokens}"
                );
            }
        }
    }
}

#[test]
fn n_kv_rounds_up_to_whole_pads() {
    assert_eq!(n_kv(1), 256);
    assert_eq!(n_kv(256), 256);
    assert_eq!(n_kv(257), 512);
}
