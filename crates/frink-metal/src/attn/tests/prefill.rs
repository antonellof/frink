use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_gqa_prefill(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix_len: usize,
) -> Vec<f32> {
    let q_width = n_heads * head_dim;
    let mut out = vec![0f32; n_q * q_width];
    for qi in 0..n_q {
        let causal_len = kv_prefix_len + qi + 1;
        let kv_elems = causal_len * n_kv_heads * head_dim;
        let row = cpu_gqa(
            &q[qi * q_width..(qi + 1) * q_width],
            &k_cache[..kv_elems],
            &v_cache[..kv_elems],
            n_heads,
            n_kv_heads,
            head_dim,
            causal_len,
        );
        out[qi * q_width..(qi + 1) * q_width].copy_from_slice(&row);
    }
    out
}

#[test]
fn gqa_threadgroup_sizes_are_well_formed() {
    for seq in [1u32, 7, 32, 100, 512, 2048] {
        for hd in [8u32, 64, 128] {
            let pre = gqa_prefill_threadgroup_size(seq, hd);
            assert!(pre.is_power_of_two(), "prefill tg={pre} seq={seq} hd={hd}");
            assert!(pre >= 1);
            let dec = gqa_decode_threadgroup_size(seq, hd);
            assert_eq!(dec % 32, 0, "decode tg={dec} seq={seq} hd={hd}");
            assert!((dec / 32).is_power_of_two(), "decode nsg not pot: {dec}");
            assert!(dec >= 32);
        }
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_matches_cpu() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 8;
    let n_q = 4;
    let kv_prefix_len = 2;
    let total = kv_prefix_len + n_q;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.03).cos())
        .collect();
    let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let cpu = cpu_gqa_prefill(
        &q,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
    );
    let gpu = launch_gqa_prefill_host(
        &q,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
    )
    .expect("metal gqa prefill");
    assert_eq!(cpu.len(), gpu.len());
    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let tol = 2e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "elem {i}: cpu={a} gpu={b} tol={tol}");
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_vec_d128_matches_cpu() {
    let n_heads = 4;
    let n_kv_heads = 2;
    let head_dim = 128;
    let n_q = 3;
    let kv_prefix_len = 5;
    let total = kv_prefix_len + n_q;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.03).cos())
        .collect();
    let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let cpu = cpu_gqa_prefill(
        &q,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
    );
    let gpu = launch_gqa_prefill_host(
        &q,
        &k,
        &v,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
    )
    .expect("metal gqa prefill fa-vec");
    assert_eq!(cpu.len(), gpu.len());
    for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let tol = 5e-3 * a.abs().max(1.0);
        assert!((a - b).abs() <= tol, "elem {i}: cpu={a} gpu={b} tol={tol}");
    }
}

/// Gemma-2 attends through the **prefill** FA-vec kernel at head_dim
/// 256 with an attention-logit softcap, and nothing covered that: the
/// only prefill parity test was d=128 without softcap, and every
/// d=256 decode case fit inside a single 32-wide KV chunk. The kernel
/// was dropping the upper half of every head and no test noticed.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_vec_softcap_matches_cpu() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    // Every head dim the FA-vec prefill path claims to cover. d=64
    // and d=96 are the ones where fewer than 32 lanes own a float4 of
    // the output, so the lane masking is what these cases pin down --
    // an unmasked lane reads `sq4` past the end of the query and the
    // score is silently wrong for every token.
    // (n_heads, n_kv, head_dim, n_q, kv_prefix, softcap)
    let cases = [
        (8usize, 4usize, 256usize, 3usize, 5usize, Some(50.0f32)),
        (8, 4, 256, 16, 0, Some(50.0)),
        (8, 4, 256, 40, 9, Some(50.0)),
        (8, 4, 256, 3, 5, None),
        (8, 4, 128, 40, 9, Some(50.0)),
        (8, 4, 128, 33, 0, None),
        (9, 3, 64, 40, 9, Some(50.0)),
        (8, 4, 64, 65, 0, None),
        (8, 8, 64, 3, 5, None),
        (4, 2, 96, 40, 9, Some(50.0)),
        (4, 4, 96, 33, 7, None),
    ];
    for (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) in cases {
        let total = kv_prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();

        let q_width = n_heads * head_dim;
        let mut cpu = vec![0f32; n_q * q_width];
        for qi in 0..n_q {
            let causal_len = kv_prefix_len + qi + 1;
            let kv_elems = causal_len * n_kv_heads * head_dim;
            let row = cpu_gqa_ex(
                &q[qi * q_width..(qi + 1) * q_width],
                &k[..kv_elems],
                &v[..kv_elems],
                n_heads,
                n_kv_heads,
                head_dim,
                causal_len,
                0,
                softcap,
            );
            cpu[qi * q_width..(qi + 1) * q_width].copy_from_slice(&row);
        }

        let gpu = launch_gqa_prefill_host_kernel(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            softcap,
            None,
            PrefillAttnKernel::FaVec,
        )
        .expect("metal gqa prefill fa-vec d256");
        assert_eq!(cpu.len(), gpu.len());
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            let tol = 5e-3 * a.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "hd={head_dim} n_q={n_q} pre={kv_prefix_len} sc={softcap:?} elem {i}: cpu={a} gpu={b}"
            );
        }
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_ext_d64_matches_cpu() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    // Shapes chosen around the MMA kernel's 8-row K/V granularity:
    // kv_valid = kv_prefix_len + n_q is 49 / 65 / 49 / 128 / 137 / 8 /
    // 128 / 64, covering both the padded tail (kv_valid % 8 != 0) and the
    // exact fit, at 1, 2 and 3 chunks of C=64 keys. The last two are the
    // prefix-cache shape: a long shared prefix with a short new batch, so
    // whole key blocks sit past `max_causal` and must contribute nothing.
    let cases = [
        (9usize, 3usize, 64usize, 40usize, 9usize, Some(50.0f32)),
        (8usize, 4usize, 64usize, 65usize, 0usize, None),
        (8usize, 4usize, 64usize, 40usize, 9usize, Some(50.0f32)),
        (8usize, 4usize, 64usize, 128usize, 0usize, None),
        (6usize, 2usize, 64usize, 130usize, 7usize, Some(30.0f32)),
        (4usize, 4usize, 64usize, 8usize, 0usize, None),
        (8usize, 4usize, 64usize, 8usize, 120usize, None),
        (8usize, 2usize, 64usize, 9usize, 55usize, Some(20.0f32)),
    ];
    for (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) in cases {
        let total = kv_prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let q_width = n_heads * head_dim;
        let mut cpu = vec![0f32; n_q * q_width];
        for qi in 0..n_q {
            let causal_len = kv_prefix_len + qi + 1;
            let kv_elems = causal_len * n_kv_heads * head_dim;
            let row = cpu_gqa_ex(
                &q[qi * q_width..(qi + 1) * q_width],
                &k[..kv_elems],
                &v[..kv_elems],
                n_heads,
                n_kv_heads,
                head_dim,
                causal_len,
                0,
                softcap,
            );
            cpu[qi * q_width..(qi + 1) * q_width].copy_from_slice(&row);
        }
        let gpu = launch_gqa_prefill_host_ex(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            softcap,
            None,
        )
        .expect("fa_ext prefill");
        let mut max_diff = 0f32;
        let mut worst = (0usize, 0f32, 0f32);
        for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
                worst = (i, *a, *b);
            }
        }
        let tol = 5e-3 * worst.1.abs().max(1.0);
        assert!(
            max_diff <= tol,
            "hd={head_dim} n_q={n_q} pre={kv_prefix_len} sc={softcap:?} max_diff={max_diff} worst={worst:?} tol={tol}"
        );
    }
}

#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_ext_matches_fa_vec_d64() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    let (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) =
        (9usize, 3usize, 64usize, 40usize, 9usize, Some(50.0f32));
    let total = kv_prefix_len + n_q;
    let q: Vec<f32> = (0..n_q * n_heads * head_dim)
        .map(|i| (i as f32 * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.03).cos())
        .collect();
    let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
        .map(|i| (i as f32 * 0.05).sin())
        .collect();
    let run = |kernel| {
        launch_gqa_prefill_host_kernel(
            &q,
            &k,
            &v,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            softcap,
            None,
            kernel,
        )
        .expect("prefill")
    };
    let fa_vec = run(PrefillAttnKernel::FaVec);
    let fa_ext = run(PrefillAttnKernel::FaExt);
    let mut max_diff = 0f32;
    let mut worst = (0usize, 0f32, 0f32);
    for (i, (a, b)) in fa_vec.iter().zip(fa_ext.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
            worst = (i, *a, *b);
        }
    }
    assert!(
        max_diff <= 1e-4,
        "fa_ext vs fa_vec max_diff={max_diff} worst={worst:?}"
    );
}

/// The d=64 MMA kernel against FA-vec over the shape sweep, which is the
/// A/B this used to run against the kernel's own scalar predecessor. That
/// predecessor was only ever reachable through an environment variable
/// nobody would set in production, so it went; FA-vec computes the same
/// attention by a different tiling and is the surviving second opinion.
/// Tolerance is the FA-vec one (1e-3, not the scalar's 1e-4): the two
/// kernels accumulate the softmax in a different order.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_ext_mma_d64_matches_fa_vec() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    // The MMA pipeline must exist: a compile failure here would otherwise
    // surface as a `.expect()` panic that reads like a device problem.
    {
        let shared = shared_metal().expect("metal device");
        ensure_pipeline(
            &shared.device,
            GQA_PREFILL_FA_EXT_MMA_D64_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d64",
        )
        .expect("fa_ext MMA pipeline compiles");
    }
    let cases = [
        (9usize, 3usize, 64usize, 40usize, 9usize, Some(50.0f32)),
        (8usize, 4usize, 64usize, 128usize, 0usize, None),
        (6usize, 2usize, 64usize, 130usize, 7usize, Some(30.0f32)),
        (8usize, 8usize, 64usize, 65usize, 0usize, None),
        (8usize, 4usize, 64usize, 8usize, 120usize, None),
        (8usize, 2usize, 64usize, 9usize, 55usize, Some(20.0f32)),
    ];
    for (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) in cases {
        let total = kv_prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let run = |kernel| {
            launch_gqa_prefill_host_kernel(
                &q,
                &k,
                &v,
                n_heads,
                n_kv_heads,
                head_dim,
                n_q,
                kv_prefix_len,
                softcap,
                None,
                kernel,
            )
            .expect("fa_ext")
        };
        let fa_vec = run(PrefillAttnKernel::FaVec);
        let mma = run(PrefillAttnKernel::FaExt);
        let mut max_diff = 0f32;
        let mut worst = (0usize, 0f32, 0f32);
        for (i, (a, b)) in fa_vec.iter().zip(mma.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
                worst = (i, *a, *b);
            }
        }
        assert!(
            max_diff <= 1e-3,
            "mma vs fa_vec hd={head_dim} n_q={n_q} pre={kv_prefix_len} \
             sc={softcap:?} max_diff={max_diff} worst={worst:?}"
        );
    }
}

/// The d=128 MMA kernel (Qwen3-0.6B / Phi-4-mini / Mistral shape) against
/// the f32 CPU reference **and** against FA-vec, which is the only other
/// kernel at this width and therefore the A/B baseline. Same shape sweep as
/// the d=64 test: padded cache tails, exact 8-row fits, and the long-prefix
/// / short-batch case where whole key blocks sit past `max_causal`.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_ext_mma_d128_matches_cpu_and_fa_vec() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    {
        let shared = shared_metal().expect("metal device");
        ensure_pipeline(
            &shared.device,
            GQA_PREFILL_FA_EXT_MMA_D128_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d128",
        )
        .expect("d128 fa_ext MMA pipeline compiles");
    }
    let cases = [
        (16usize, 8usize, 128usize, 40usize, 9usize, None),
        (16usize, 8usize, 128usize, 65usize, 0usize, None),
        (8usize, 4usize, 128usize, 128usize, 0usize, Some(50.0f32)),
        (6usize, 2usize, 128usize, 130usize, 7usize, Some(30.0f32)),
        (8usize, 4usize, 128usize, 8usize, 120usize, None),
        (8usize, 2usize, 128usize, 9usize, 55usize, Some(20.0f32)),
    ];
    for (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) in cases {
        let total = kv_prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let q_width = n_heads * head_dim;
        let mut cpu = vec![0f32; n_q * q_width];
        for qi in 0..n_q {
            let causal_len = kv_prefix_len + qi + 1;
            let kv_elems = causal_len * n_kv_heads * head_dim;
            let row = cpu_gqa_ex(
                &q[qi * q_width..(qi + 1) * q_width],
                &k[..kv_elems],
                &v[..kv_elems],
                n_heads,
                n_kv_heads,
                head_dim,
                causal_len,
                0,
                softcap,
            );
            cpu[qi * q_width..(qi + 1) * q_width].copy_from_slice(&row);
        }
        let run = |kernel| {
            launch_gqa_prefill_host_kernel(
                &q,
                &k,
                &v,
                n_heads,
                n_kv_heads,
                head_dim,
                n_q,
                kv_prefix_len,
                softcap,
                None,
                kernel,
            )
            .expect("d128 prefill")
        };
        let fa_vec = run(PrefillAttnKernel::FaVec);
        let mma = run(PrefillAttnKernel::FaExt);
        let worst_of = |a: &[f32], b: &[f32]| {
            let mut max_diff = 0f32;
            let mut worst = (0usize, 0f32, 0f32);
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                let d = (x - y).abs();
                if d > max_diff {
                    max_diff = d;
                    worst = (i, *x, *y);
                }
            }
            (max_diff, worst)
        };
        let (d_cpu, w_cpu) = worst_of(&cpu, &mma);
        let tol = 5e-3 * w_cpu.1.abs().max(1.0);
        assert!(
            d_cpu <= tol,
            "mma vs cpu hd={head_dim} n_q={n_q} pre={kv_prefix_len} \
             sc={softcap:?} max_diff={d_cpu} worst={w_cpu:?} tol={tol}"
        );
        let (d_vec, w_vec) = worst_of(&fa_vec, &mma);
        assert!(
            d_vec <= 1e-3,
            "mma vs fa_vec hd={head_dim} n_q={n_q} pre={kv_prefix_len} \
             sc={softcap:?} max_diff={d_vec} worst={w_vec:?}"
        );
    }
}

/// The d=256 MMA kernel (Gemma-2 / Gemma-3 shape) against the f32 CPU
/// reference **and** against FA-vec, the only other kernel at this width.
/// This is the width the old `own = tiisg < D4` epilogue could not reach:
/// `D4 == 64` needs two `float4` columns per lane, so the cases below
/// deliberately include Gemma-3-1B's own 4-head / 1-kv-head / softcap
/// shape alongside padded cache tails, exact 8-row fits, and a long-prefix
/// / short-batch case where whole key blocks sit past `max_causal`.
#[test]
#[ignore = "needs a real Metal GPU"]
fn gqa_prefill_fa_ext_mma_d256_matches_cpu_and_fa_vec() {
    std::env::set_var("FRINK_METAL_FA_VEC", "1");
    {
        let shared = shared_metal().expect("metal device");
        ensure_pipeline(
            &shared.device,
            GQA_PREFILL_FA_EXT_MMA_D256_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d256",
        )
        .expect("d256 fa_ext MMA pipeline compiles");
    }
    let cases = [
        // Gemma-3-1B: 4 heads, 1 kv head, softcap.
        (4usize, 1usize, 256usize, 40usize, 9usize, Some(50.0f32)),
        (4usize, 1usize, 256usize, 64usize, 0usize, None),
        (8usize, 4usize, 256usize, 65usize, 0usize, None),
        (6usize, 2usize, 256usize, 130usize, 7usize, Some(30.0f32)),
        (4usize, 1usize, 256usize, 8usize, 120usize, None),
        (8usize, 2usize, 256usize, 9usize, 55usize, Some(20.0f32)),
    ];
    for (n_heads, n_kv_heads, head_dim, n_q, kv_prefix_len, softcap) in cases {
        let total = kv_prefix_len + n_q;
        let q: Vec<f32> = (0..n_q * n_heads * head_dim)
            .map(|i| (i as f32 * 0.07).sin())
            .collect();
        let k: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let v: Vec<f32> = (0..total * n_kv_heads * head_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let q_width = n_heads * head_dim;
        let mut cpu = vec![0f32; n_q * q_width];
        for qi in 0..n_q {
            let causal_len = kv_prefix_len + qi + 1;
            let kv_elems = causal_len * n_kv_heads * head_dim;
            let row = cpu_gqa_ex(
                &q[qi * q_width..(qi + 1) * q_width],
                &k[..kv_elems],
                &v[..kv_elems],
                n_heads,
                n_kv_heads,
                head_dim,
                causal_len,
                0,
                softcap,
            );
            cpu[qi * q_width..(qi + 1) * q_width].copy_from_slice(&row);
        }
        let run = |kernel| {
            launch_gqa_prefill_host_kernel(
                &q,
                &k,
                &v,
                n_heads,
                n_kv_heads,
                head_dim,
                n_q,
                kv_prefix_len,
                softcap,
                None,
                kernel,
            )
            .expect("d256 prefill")
        };
        let fa_vec = run(PrefillAttnKernel::FaVec);
        let mma = run(PrefillAttnKernel::FaExt);
        let worst_of = |a: &[f32], b: &[f32]| {
            let mut max_diff = 0f32;
            let mut worst = (0usize, 0f32, 0f32);
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                let d = (x - y).abs();
                if d > max_diff {
                    max_diff = d;
                    worst = (i, *x, *y);
                }
            }
            (max_diff, worst)
        };
        let (d_cpu, w_cpu) = worst_of(&cpu, &mma);
        let tol = 5e-3 * w_cpu.1.abs().max(1.0);
        assert!(
            d_cpu <= tol,
            "mma vs cpu hd={head_dim} n_q={n_q} pre={kv_prefix_len} \
             sc={softcap:?} max_diff={d_cpu} worst={w_cpu:?} tol={tol}"
        );
        let (d_vec, w_vec) = worst_of(&fa_vec, &mma);
        assert!(
            d_vec <= 1e-3,
            "mma vs fa_vec hd={head_dim} n_q={n_q} pre={kv_prefix_len} \
             sc={softcap:?} max_diff={d_vec} worst={w_vec:?}"
        );
    }
}
