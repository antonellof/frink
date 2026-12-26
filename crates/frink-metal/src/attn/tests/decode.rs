use super::*;

/// A Gemma 3 image batch of three after five resident rows: every
/// query sees through the batch's last row (ahead of itself too);
/// a window of 4 hides the keys 4 or more positions behind each
/// query, counting its own row, and never a key ahead of it.
#[test]
fn a_non_causal_query_sees_the_whole_batch_within_its_window() {
    assert_eq!(non_causal_ranges(5, 3, None), [(0, 8), (0, 8), (0, 8)]);
    assert_eq!(non_causal_ranges(5, 3, Some(4)), [(2, 8), (3, 8), (4, 8)]);
    assert_eq!(non_causal_ranges(0, 2, Some(4)), [(0, 2), (0, 2)]);
}

#[test]
fn prefill_cb_cache_tracks_keys_and_hot_pipelines() {
    let mut cache = PrefillCbCache::default();
    let key = PrefillCbKey {
        layer: 3,
        batch: 8,
        hidden: 4096,
        ffn: 14336,
        q_rows: 4096,
    };
    assert!(cache.note(key));
    assert!(!cache.note(key));
    assert!(cache.contains(&key));
    assert_eq!(cache.len(), 1);
    let stack = PrefillStackCbKey {
        start_layer: 0,
        depth: 32,
        batch: 8,
        hidden: 4096,
    };
    assert!(cache.note_stack(stack));
    assert!(!cache.note_stack(stack));
    assert!(cache.contains_stack(&stack));
    cache.mark_pipeline_hot("q4_k_mul_mm_sg");
    cache.mark_pipeline_hot("rms_norm_f32");
    assert!(cache.is_pipeline_hot("q4_k_mul_mm_sg"));
    assert!(!cache.is_pipeline_hot("gqa_prefill"));
    assert_eq!(cache.hot_pipeline_count(), 2);
}

#[test]
fn metal_mm_timing_env_is_optional() {
    // Documented hook for [`launch_prefill_dense_layer`]: when set, setup/gpu/readback
    // microseconds accumulate via [`crate::timing::mm_timing_add`].
    let enabled = std::env::var_os("FRINK_METAL_MM_TIMING").is_some();
    let _ = enabled;
}

#[test]
fn parse_metal_kv_dtype_f16_default_and_aliases() {
    assert_eq!(parse_metal_kv_dtype(None), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(Some("")), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(Some("f16")), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(Some("FP16")), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(Some("half")), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(Some("bogus")), MetalKvDtype::F16);
}

#[test]
fn parse_metal_kv_dtype_q8_0() {
    assert_eq!(parse_metal_kv_dtype(Some("q8_0")), MetalKvDtype::Q8_0);
    assert_eq!(parse_metal_kv_dtype(Some("Q8_0")), MetalKvDtype::Q8_0);
    assert_eq!(parse_metal_kv_dtype(Some("q8")), MetalKvDtype::Q8_0);
}

/// Every spelling this layer resolves, and the rule that an
/// unknown one is f16 rather than a guess.
///
/// The spellings are llama.cpp's (`q4_0`, not a name of frink's
/// own), so a copied command line resolves to the same store. The
/// CLI refuses what is outside the set before reaching here
/// (`frink_models::ctk`); this fallback is the last resort for the
/// environment variable, which has no parser in front of it.
#[test]
fn parse_metal_kv_dtype_covers_every_spelling() {
    assert_eq!(parse_metal_kv_dtype(Some("fp8")), MetalKvDtype::Fp8);
    assert_eq!(parse_metal_kv_dtype(Some("e4m3")), MetalKvDtype::Fp8);
    assert_eq!(parse_metal_kv_dtype(Some("q4_0")), MetalKvDtype::Q4_0);
    assert_eq!(parse_metal_kv_dtype(Some("Q4_0")), MetalKvDtype::Q4_0);
    assert_eq!(parse_metal_kv_dtype(Some("nonsense")), MetalKvDtype::F16);
    assert_eq!(parse_metal_kv_dtype(None), MetalKvDtype::F16);
    assert!(MetalKvDtype::Q4_0.is_implemented());
    assert!(MetalKvDtype::Fp8.is_implemented());
    assert!(MetalKvDtype::F16.is_implemented());
    assert!(MetalKvDtype::Q8_0.is_implemented());
    assert!(metal_kv_q8_0_viable(4, 64));
    assert!(!metal_kv_q8_0_viable(2, 8));
    assert!(metal_kv_q4_viable(4, 64));
}

pub(super) fn cpu_gqa(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    cpu_gqa_ex(
        q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, seq_len, 0, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_gqa_ex(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_start: usize,
    softcap: Option<f32>,
) -> Vec<f32> {
    let group_size = n_heads / n_kv_heads.max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; n_heads * head_dim];
    for h in 0..n_heads {
        let kv_h = h / group_size.max(1);
        let q_h = &q[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![f32::NEG_INFINITY; seq_len];
        for t in kv_start..seq_len {
            let k_t = &k_cache
                [(t * n_kv_heads + kv_h) * head_dim..(t * n_kv_heads + kv_h + 1) * head_dim];
            let mut dot = 0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_t[d];
            }
            let mut score = dot * scale;
            if let Some(c) = softcap.filter(|&c| c > 0.0) {
                score = c * (score / c).tanh();
            }
            scores[t] = score;
        }
        let max = scores[kv_start..]
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for s in scores[kv_start..].iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        for s in scores[kv_start..].iter_mut() {
            *s /= sum.max(f32::MIN_POSITIVE);
        }
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        for t in kv_start..seq_len {
            let v_t = &v_cache
                [(t * n_kv_heads + kv_h) * head_dim..(t * n_kv_heads + kv_h + 1) * head_dim];
            let w = scores[t];
            for d in 0..head_dim {
                out_h[d] += w * v_t[d];
            }
        }
    }
    out
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_decode_matches_cpu() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 8;
    let seq_len = 5;
    let q: Vec<f32> = (0..n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.03).cos())
        .collect();
    let v: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let cpu = cpu_gqa(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len);
    let gpu = launch_gqa_decode_host(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len)
        .expect("metal gqa");
    assert_eq!(cpu.len(), gpu.len());
    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        // Device KV is f16; allow round-trip vs f32 CPU reference.
        let tol = 2e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "elem {i}: cpu={a} gpu={b} tol={tol}");
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_fa_vec_matches_cpu() {
    // FA-vec dedicated kernels: d=128 (Llama-3.x), d=64 (TinyLlama /
    // Llama-3.2-1B), d=96 (Phi-3), d=256 (Gemma-3), d=512 (Gemma-4's
    // full-attention layers).
    let test_cases = vec![
        (4, 2, 128, 17),
        (8, 2, 128, 33),
        (8, 4, 128, 65),
        (8, 4, 128, 128),
        (4, 2, 64, 17),
        (8, 2, 64, 33),
        (8, 4, 64, 65),
        (32, 4, 64, 128),
        (8, 4, 64, 1),
        (4, 4, 96, 17),
        (8, 8, 96, 33),
        (32, 32, 96, 65),
        (4, 1, 256, 17),
        (8, 4, 256, 33),
        (4, 1, 256, 65),
        (8, 1, 512, 17),
        (4, 2, 512, 70),
    ];
    for (n_heads, n_kv_heads, head_dim, seq_len) in test_cases {
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let cpu = cpu_gqa(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len);

        // FA is default-on for d=128; force-on for clarity.
        std::env::set_var("FRINK_METAL_FA_VEC", "1");
        let gpu = launch_gqa_decode_host(&q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len)
            .expect("metal gqa fa-vec");

        assert_eq!(
            cpu.len(),
            gpu.len(),
            "nh={n_heads} nkv={n_kv_heads} hd={head_dim} seq={seq_len}"
        );
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            let tol = 2e-3 * a.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "nh={n_heads} nkv={n_kv_heads} hd={head_dim} seq={seq_len} elem {i}: cpu={a} gpu={b} tol={tol}"
            );
        }
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_fa_vec_window_softcap_matches_cpu() {
    // Windowed (kv_start>0) + softcap paths through FA-vec kernels.
    let cases = [
        // (n_heads, n_kv, head_dim, seq, kv_start, softcap)
        (4, 2, 128, 65, 17, None),
        (8, 4, 128, 65, 33, Some(50.0f32)),
        (4, 2, 64, 48, 16, None),
        (8, 4, 64, 48, 8, Some(30.0)),
        (4, 4, 96, 40, 8, Some(50.0)),
        (4, 1, 256, 40, 12, Some(50.0)),
        (8, 1, 512, 45, 13, None),
        (8, 4, 128, 33, 0, Some(50.0)), // softcap only
    ];
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    for (n_heads, n_kv_heads, head_dim, seq_len, kv_start, softcap) in cases {
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let cpu = cpu_gqa_ex(
            &q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len, kv_start, softcap,
        );
        let gpu = launch_gqa_decode_host_ex(
            &q, &k, &v, n_heads, n_kv_heads, head_dim, seq_len, kv_start, softcap,
        )
        .expect("metal fa-vec window/softcap");
        assert_eq!(cpu.len(), gpu.len());
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            let tol = 3e-3 * a.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "hd={head_dim} seq={seq_len} ks={kv_start} sc={softcap:?} elem {i}: cpu={a} gpu={b}"
            );
        }
    }
}

/// The biased decode (Inkling 2's relative attention) against a
/// scalar softmax over `q·k * scale + bias[h][t]`, the window and the
/// sinks applied as ggml applies them: the bias is NOT scaled, a key
/// before `kv_start` is skipped whatever its bias, a sink is one more
/// logit with no value.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_fa_vec_bias_matches_cpu() {
    let cases = [
        // (n_heads, n_kv, head_dim, seq, kv_start, sinks, extent):
        // extents under the sequence, so keys past them read the
        // last row, and one over it.
        (24, 8, 128, 40, 0, true, 16),
        (24, 8, 128, 70, 30, true, 9),
        (4, 2, 256, 33, 5, false, 40),
        (8, 1, 512, 20, 0, true, 3),
    ];
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    for (n_heads, n_kv, hd, seq, kv_start, with_sinks, extent) in cases {
        let q: Vec<f32> = (0..n_heads * hd).map(|i| (i as f32 * 0.07).sin()).collect();
        let k: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let table: Vec<f32> = (0..n_heads * (extent + 1))
            .map(|i| (i as f32 * 0.31).sin() * 3.0)
            .collect();
        // The bias of key `t` for head `h`: its distance's row.
        let bias = |h: usize, t: usize| table[h * (extent + 1) + (seq - 1 - t).min(extent)];
        let sinks: Vec<f32> = (0..n_heads).map(|h| h as f32 * 0.1 - 1.0).collect();
        let k16: Vec<half::f16> = k.iter().map(|&x| half::f16::from_f32(x)).collect();
        let v16: Vec<half::f16> = v.iter().map(|&x| half::f16::from_f32(x)).collect();
        let sinks_opt = with_sinks.then_some(&sinks[..]);
        let gpu = launch_gqa_decode_host_biased(
            &q, &k16, &v16, n_heads, n_kv, hd, seq, kv_start, &table, extent, sinks_opt,
        )
        .expect("metal biased fa-vec");
        let scale = 1.0 / (hd as f32).sqrt();
        let group = n_heads / n_kv;
        for h in 0..n_heads {
            let kv_h = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let scores: Vec<f32> = (kv_start..seq)
                .map(|t| {
                    let kt = &k16[(t * n_kv + kv_h) * hd..(t * n_kv + kv_h + 1) * hd];
                    let dot: f32 = qh.iter().zip(kt).map(|(a, b)| a * b.to_f32()).sum();
                    dot * scale + bias(h, t)
                })
                .collect();
            let mut m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if with_sinks {
                m = m.max(sinks[h]);
            }
            let w: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let mut denom: f32 = w.iter().sum();
            if with_sinks {
                denom += (sinks[h] - m).exp();
            }
            for d in 0..hd {
                let num: f32 = (kv_start..seq)
                    .zip(&w)
                    .map(|(t, wt)| wt * v16[(t * n_kv + kv_h) * hd + d].to_f32())
                    .sum();
                let want = num / denom;
                let got = gpu[h * hd + d];
                assert!(
                    (want - got).abs() <= 3e-3 * want.abs().max(1.0),
                    "hd={hd} seq={seq} ks={kv_start} h={h} d={d}: cpu {want} gpu {got}"
                );
            }
        }
    }
}
