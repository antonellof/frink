use super::*;

/// The env grammar both enable probes share. `probe` must not be
/// consulted when the environment already decided — a forced-off
/// build must never open a device.
#[test]
fn env_decides_before_the_probe_is_consulted() {
    for forced_off in ["0", "false", "off", "cpu"] {
        assert!(!env_or_probe(Some(forced_off), "metal", || panic!(
            "probed after {forced_off}"
        )));
    }
    for forced_on in ["1", "true", "on"] {
        assert!(env_or_probe(Some(forced_on), "metal", || panic!(
            "probed after {forced_on}"
        )));
    }
}

/// Each backend's own alias forces it on; the *other* backend's
/// alias is not a value it understands, so it falls through to the
/// probe rather than silently forcing.
#[test]
fn the_alias_is_per_backend() {
    assert!(env_or_probe(Some("metal"), "metal", || false));
    assert!(env_or_probe(Some("cuda"), "cuda", || false));
    assert!(!env_or_probe(Some("cuda"), "metal", || false));
    assert!(!env_or_probe(Some("metal"), "cuda", || false));
}

/// Unset, or a value the grammar does not name, defers to the probe.
#[test]
fn an_unrecognised_value_defers_to_the_probe() {
    assert!(env_or_probe(None, "metal", || true));
    assert!(!env_or_probe(None, "metal", || false));
    assert!(env_or_probe(Some("auto"), "metal", || true));
    assert!(!env_or_probe(Some("auto"), "metal", || false));
}

/// A backend cannot be dispatched to under one name and reported
/// under another: dispatch and the registry read the same constant.
///
/// [`Backend`]'s variants are generated from the same table these
/// impls are listed in, so a *missing* variant is now impossible —
/// but `const ID` is still written by hand in each impl, so naming
/// another backend's variant is not. That is what the distinctness
/// check catches, and the count check catches a variant with no
/// backend behind it.
#[test]
fn every_backend_id_is_distinct_and_an_accelerator() {
    let mut ids = Vec::new();
    macro_rules! collect_id {
        ($b:ty) => {
            assert!(
                <$b as BackendCaps>::ID.is_accelerator(),
                "{} is reported as the CPU",
                <$b as BackendCaps>::NAME
            );
            ids.push((<$b as BackendCaps>::ID, <$b as BackendCaps>::NAME));
        };
    }
    with_gpu_backend_caps!(collect_id);

    for (i, (id, name)) in ids.iter().enumerate() {
        for (other_id, other_name) in &ids[i + 1..] {
            assert_ne!(
                id, other_id,
                "{name} and {other_name} both report as {id} -- one of them is \
                     dispatched to under a registry identity that is not its own"
            );
        }
    }
    assert_eq!(
        ids.len() + 1,
        Backend::ALL.len(),
        "the registry has a backend variant no BackendCaps impl claims: {:?} vs {ids:?}",
        Backend::ALL
    );
}

/// Vulkan claims exactly its shaders, and the seam must keep saying so.
///
/// `frink-vulkan` has one matvec shader per row of
/// `frink_vulkan::shaders::MATVEC`. If this table ever grows a kind, either a shader landed with it (and this
/// test is the place to say so) or the table now over-claims — which
/// is how IQ4_XS prefill and Q5_0 decode each silently moved to the
/// CPU while the capability report said "GPU".
///
/// Ungated on purpose, like [`BackendCaps`] itself: this is a
/// property of the kernel set, so it is checked on every build,
/// including the CPU-only one that runs `cargo test --workspace`.
#[test]
fn vulkan_claims_exactly_its_shader_kinds_for_matvec_and_gemm() {
    let claimed: Vec<QuantKind> = QuantKind::ALL
        .iter()
        .copied()
        .filter(|&k| Vulkan::matvec_kernel(k).is_some())
        .collect();
    assert_eq!(
        claimed,
        vec![
            QuantKind::Q8_0,
            QuantKind::Q4_0,
            QuantKind::Q4K,
            QuantKind::Q5K,
            QuantKind::Q6K,
            QuantKind::Q2K,
            QuantKind::Q3K,
            QuantKind::Q4_1,
            QuantKind::Q5_0,
            QuantKind::Q5_1,
            QuantKind::IQ4NL,
            QuantKind::IQ4XS,
            QuantKind::IQ1S,
            QuantKind::IQ2XXS,
            QuantKind::IQ3XXS,
            QuantKind::IQ2XS,
            QuantKind::IQ2S,
            QuantKind::IQ3S,
            QuantKind::IQ1M,
            QuantKind::Mxfp4Gguf,
            QuantKind::Tq1_0,
            QuantKind::Ptq1_0,
        ],
        "frink-vulkan has these shaders (shaders::MATVEC); the capability \
             table claims {claimed:?}"
    );
    for &k in QuantKind::ALL {
        assert_eq!(
            Vulkan::gemm_supported(k),
            claimed.contains(&k),
            "{k:?}: the Vulkan GEMM is the matvec shader over the batch, so a kind \
                 has both or neither"
        );
    }
}

/// The GEMM twin of the test below: `Metal::gemm_supported` must
/// answer exactly what `frink_metal::gpu::mul_mm_sg_meta` has a row
/// for, because `apply_gpu_batch` launches through that table now.
/// It used to launch through a per-kind match, and the match lacked
/// Q5_0 and PTQ1_0 while this table claimed both: prefill for those
/// kinds ran N matvecs with the kernel registry recording a GEMM hit.
#[cfg(feature = "metal")]
#[test]
fn metal_gemm_claims_are_exactly_the_gemm_table() {
    for &kind in QuantKind::ALL {
        let claimed = Metal::gemm_supported(kind);
        let has_row = frink_metal::gpu::mul_mm_sg_meta(kind.name()).is_some();
        assert_eq!(
            claimed, has_row,
            "{kind:?}: gemm_supported {claimed}, mul_mm_sg_meta row {has_row}"
        );
    }
}

/// Every kind a **compiled-in** backend's capability table CLAIMS
/// must have a launch function behind it, for all 23 kinds and
/// without a device.
///
/// `Q5_0` did not, on Metal, from the day it was added. The kernel
/// source and the `matvec_launch_meta` row landed together and both
/// capability tables were widened on the strength of them — but
/// `apply_gpu`'s single-matvec decode path dispatches through a
/// per-kind `launch_*_matvec` FUNCTION, and there was no Q5_0 one.
/// So batched prefill ran on the GPU while single-token decode
/// silently fell to the CPU: exactly the mixed CPU/GPU split that
/// widening was supposed to close.
///
/// The `debug_assert_eq!` in `Metal::launch_matvec` did guard this,
/// but only for kinds a run actually reaches, and only in debug. A
/// release build just ran slower. This checks the whole table up
/// front — and, since it expands over
/// [`with_gpu_backends`] rather than naming Metal, CUDA and Vulkan
/// each get it for free instead of Metal getting it three times.
/// CUDA had no such guard at all before its launch table was split
/// out of `launch_matvec`; Vulkan gets one on its first day.
#[test]
fn every_kind_a_compiled_backend_claims_can_actually_be_launched() {
    #[allow(unused_macros)]
    macro_rules! check_launch_table {
            ($b:ty) => {
                let mut claimed_without_launch = Vec::new();
                let mut launchable_unclaimed = Vec::new();
                for &kind in QuantKind::ALL {
                    let claimed = <$b as BackendCaps>::matvec_kernel(kind).is_some();
                    let launchable = <$b as BackendDispatch>::has_launch(kind);
                    if claimed && !launchable {
                        claimed_without_launch.push(kind);
                    }
                    if launchable && !claimed {
                        launchable_unclaimed.push(kind);
                    }
                }
                assert!(
                    claimed_without_launch.is_empty(),
                    "{} claims a matvec nothing can launch: {claimed_without_launch:?} -- \
                     decode falls to the CPU for these while batched prefill runs on the GPU",
                    <$b as BackendCaps>::NAME
                );
                assert!(
                    launchable_unclaimed.is_empty(),
                    "{} has a launch for {launchable_unclaimed:?} that its capability \
                     table does not claim, so nothing will ever call it",
                    <$b as BackendCaps>::NAME
                );
            };
        }
    with_gpu_backends!(check_launch_table);
}

/// A kind that claims a matvec must name itself the way the
/// backend's launch-meta table is keyed, for every backend and not
/// just Metal. Expanded over the ungated table, so it holds on a
/// CPU-only build and a third backend gets it for free — which it
/// did not when the body hand-listed `[Metal, Cuda]`.
#[test]
fn a_claimed_matvec_kernel_is_named_after_its_kind() {
    macro_rules! check_names {
        ($b:ty) => {
            for &k in QuantKind::ALL {
                if let Some(name) = <$b as BackendCaps>::matvec_kernel(k) {
                    assert_eq!(
                        name,
                        k.name(),
                        "{} names {k:?} {name:?}",
                        <$b as BackendCaps>::NAME
                    );
                }
            }
        };
    }
    with_gpu_backend_caps!(check_names);
}

/// The GPU matvec against the CPU one, on a real device.
///
/// This is the only test here that opens a device, and it is the
/// only one that can catch the seam wiring the right kernel to the
/// wrong arguments — a `row_bytes` that is not `n_blocks * 34`, or
/// an activation length derived from the wrong block size, are both
/// legal calls that produce a wrong number. `frink-vulkan`'s own
/// twin test proves the shader; this proves the *call*.
///
/// Skips, loudly, when no device is reachable, so it is not a test
/// that cannot fail: on a host with Vulkan it asserts, and it was
/// checked by sabotage (feeding `rows + 1`) before being committed.
/// The K-quant shaders through the same seam a model uses, against
/// the CPU matvec of the same bytes: rows written by `frink_quant`'s
/// own Q4_K, Q5_K and Q6_K encoders, two 256-value blocks per row.
/// This is the test that catches a shape check written for Q8_0's
/// 32-value blocks, which refused every K-quant into a silent CPU
/// fallback.
#[cfg(feature = "vulkan")]
#[test]
fn the_vulkan_seam_kquant_matvecs_match_the_cpu_matvecs() {
    use crate::weight_matrix::{WeightBytes, WeightMatrix};
    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped(
            "Vulkan not selected (FRINK_VULKAN=1) or no device; the K-quant seam was NOT checked",
        );
        return;
    }
    let (rows, cols) = (11usize, 512usize);
    let f: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) / 31.0)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) / 7.0).collect();
    type Enc = fn(&[f32]) -> Vec<u8>;
    let kinds: [(QuantKind, Enc); 3] = [
        (QuantKind::Q4K, |r| {
            let mut o = Vec::new();
            frink_quant::encode_row_q4_k(r, None, &mut o).expect("encodes");
            o
        }),
        (QuantKind::Q5K, |r| {
            let mut o = Vec::new();
            frink_quant::encode_row_q5_k(r, None, &mut o).expect("encodes");
            o
        }),
        (QuantKind::Q6K, |r| {
            let mut o = Vec::new();
            frink_quant::encode_row_q6_k(r, None, &mut o).expect("encodes");
            o
        }),
    ];
    for (kind, enc) in kinds {
        let mut data = Vec::new();
        for r in 0..rows {
            data.extend(enc(&f[r * cols..(r + 1) * cols]));
        }
        let row_bytes = data.len() / rows;
        let m = WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind,
        };
        let WeightMatrix::Quantized { data, .. } = &m else {
            unreachable!()
        };
        let got = Vulkan::launch_matvec(kind, data.as_slice(), &x, rows, row_bytes)
            .unwrap_or_else(|| panic!("{kind:?} has a Vulkan kernel"))
            .unwrap_or_else(|e| panic!("{kind:?} launch: {e}"));
        // `apply_cpu`, not `apply`: with FRINK_VULKAN=1 `apply`
        // is the Vulkan path too, and would agree with itself.
        let want = m.apply_cpu(&x);
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                "{kind:?} row {r}: vulkan {g} vs cpu {w}"
            );
        }
    }
}

/// `apply_batch` under `FRINK_VULKAN=1`: a batch of five different
/// activations through a K-quant matrix is ONE submission, and each
/// position's rows are the CPU matvec of that position, so a batch
/// offset that reads another position's activations or writes over
/// another position's rows cannot pass.
#[cfg(feature = "vulkan")]
#[test]
fn the_vulkan_gemm_is_one_submission_and_matches_the_cpu_per_position() {
    use crate::weight_matrix::{WeightBytes, WeightMatrix};
    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped(
            "Vulkan not selected (FRINK_VULKAN=1) or no device; the GEMM seam was NOT checked",
        );
        return;
    }
    let (rows, cols, batch) = (11usize, 512usize, 5usize);
    let f: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) / 31.0)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 13) % 29) as f32 - 14.0) / 9.0)
        .collect();
    type Enc = fn(&[f32], &mut Vec<u8>);
    let kinds: [(QuantKind, Enc); 3] = [
        (QuantKind::Q4K, |r, o| {
            frink_quant::encode_row_q4_k(r, None, o).expect("encodes")
        }),
        (QuantKind::Q5K, |r, o| {
            frink_quant::encode_row_q5_k(r, None, o).expect("encodes")
        }),
        (QuantKind::Q6K, |r, o| {
            frink_quant::encode_row_q6_k(r, None, o).expect("encodes")
        }),
    ];
    let submissions = || vulkan_runtime().unwrap().lock().unwrap().submissions();
    for (kind, enc) in kinds {
        let mut data = Vec::new();
        for r in 0..rows {
            enc(&f[r * cols..(r + 1) * cols], &mut data);
        }
        let m = WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind,
        };
        let before = submissions();
        let got = m.apply_batch(&x, batch);
        assert_eq!(
            submissions() - before,
            1,
            "{kind:?}: one submission a batch"
        );
        assert_eq!(got.len(), batch * rows);
        for b in 0..batch {
            // `apply_cpu`: `apply` is the Vulkan path here too.
            let want = m.apply_cpu(&x[b * cols..(b + 1) * cols]);
            for (r, w) in want.iter().enumerate() {
                let g = got[b * rows + r];
                assert!(
                    (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                    "{kind:?} position {b} row {r}: vulkan {g} vs cpu {w}"
                );
            }
        }
    }
}

/// `apply_three` / `apply_pair` under `FRINK_VULKAN=1`: Q/K/V-shaped
/// matrices of three kinds (row counts 11, 3, 7) through ONE
/// submission, each output against its own matrix's CPU matvec, so
/// outputs swapped or packed over each other cannot pass.
#[cfg(feature = "vulkan")]
#[test]
fn the_vulkan_fused_matvecs_match_the_cpu_matvecs() {
    use crate::weight_matrix::{WeightBytes, WeightMatrix};
    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped(
            "Vulkan not selected (FRINK_VULKAN=1) or no device; the fused seam was NOT checked",
        );
        return;
    }
    let cols = 512usize;
    let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) / 6.0).collect();
    let make = |kind: QuantKind, rows: usize, salt: usize| {
        let mut data = Vec::new();
        for r in 0..rows {
            let row: Vec<f32> = (0..cols)
                .map(|i| ((((r + salt) * cols + i) * 37 % 101) as f32 - 50.0) / 29.0)
                .collect();
            match kind {
                QuantKind::Q4K => frink_quant::encode_row_q4_k(&row, None, &mut data),
                QuantKind::Q6K => frink_quant::encode_row_q6_k(&row, None, &mut data),
                _ => frink_quant::encode_row_q5_k(&row, None, &mut data),
            }
            .expect("encodes");
        }
        WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind,
        }
    };
    let q = make(QuantKind::Q4K, 11, 0);
    let k = make(QuantKind::Q6K, 3, 5);
    let v = make(QuantKind::Q5K, 7, 9);
    let outs = vulkan_matvec_many(&[&q, &k, &v], &x).expect("one Vulkan submission");
    let (a, b, c) = WeightMatrix::apply_three(&q, &k, &v, &x);
    for (name, m, got) in [
        ("q", &q, &outs[0]),
        ("k", &k, &outs[1]),
        ("v", &v, &outs[2]),
    ] {
        let want = m.apply_cpu(&x);
        assert_eq!(got.len(), want.len(), "{name}");
        for (r, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                "{name} row {r}: vulkan {g} vs cpu {w}"
            );
        }
    }
    assert_eq!(
        (&a, &b, &c),
        (&outs[0], &outs[1], &outs[2]),
        "apply_three takes the fused path"
    );
}

/// `WeightMatrix::apply_gpu_dense_ffn_swiglu` under `FRINK_VULKAN=1`:
/// a Q4_K_M layer's FFN (Q4_K gate/up, Q6_K down) in ONE Vulkan
/// submission, against the host's `down(swiglu(gate, up))` on
/// `apply_cpu`. Gate values straddle zero, so SiLU is tested where it
/// is neither the identity nor zero.
#[cfg(feature = "vulkan")]
#[test]
fn the_vulkan_fused_ffn_is_one_submission_and_matches_the_cpu_ffn() {
    use crate::weight_matrix::{WeightBytes, WeightMatrix};
    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped(
            "Vulkan not selected (FRINK_VULKAN=1) or no device; the fused FFN was NOT checked",
        );
        return;
    }
    let make = |kind: QuantKind, rows: usize, cols: usize, salt: usize| {
        let mut data = Vec::new();
        for r in 0..rows {
            let row: Vec<f32> = (0..cols)
                .map(|i| ((((r + salt) * cols + i) * 37 % 101) as f32 - 50.0) / 290.0)
                .collect();
            match kind {
                QuantKind::Q4K => frink_quant::encode_row_q4_k(&row, None, &mut data),
                _ => frink_quant::encode_row_q6_k(&row, None, &mut data),
            }
            .expect("encodes");
        }
        WeightMatrix::Quantized {
            data: WeightBytes::Owned(data),
            rows,
            cols,
            kind,
        }
    };
    let (hidden, units) = (512usize, 768usize);
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 23) as f32 - 11.0) / 9.0)
        .collect();
    let gate = make(QuantKind::Q4K, units, hidden, 0);
    let up = make(QuantKind::Q4K, units, hidden, 3);
    let down = make(QuantKind::Q6K, hidden, units, 7);

    let g = gate.apply_cpu(&x);
    assert!(g.iter().any(|v| *v > 0.5) && g.iter().any(|v| *v < -0.5));
    let want = down.apply_cpu(&crate::matmul::swiglu(&g, &up.apply_cpu(&x)));

    let before = vulkan_runtime().unwrap().lock().unwrap().submissions();
    let got = WeightMatrix::apply_gpu_dense_ffn_swiglu(&gate, &up, &down, &x)
        .expect("the Vulkan fused FFN");
    let after = vulkan_runtime().unwrap().lock().unwrap().submissions();
    // The weights are new, so their uploads may submit too (staging);
    // the compute is one submission whatever the upload path.
    assert_eq!(
        after - before,
        1,
        "gate, up, SwiGLU and down in one submission"
    );
    assert_eq!(got.len(), want.len());
    for (r, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-3 * w.abs().max(1.0),
            "row {r}: vulkan {g} vs cpu {w}"
        );
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn the_vulkan_seam_matvec_matches_the_cpu_matvec() {
    use crate::weight_matrix::{WeightBytes, WeightMatrix};

    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped(
            "Vulkan not selected (FRINK_VULKAN=1) or no device; the seam matvec was NOT checked",
        );
        return;
    }

    // Three blocks per row: 3 * 34 = 102 bytes, deliberately not a
    // multiple of 4, which is the alignment case the shader's byte
    // extraction exists for.
    let (rows, blocks) = (9usize, 3usize);
    let cols = blocks * 32;
    let f32_weights: Vec<f32> = (0..rows * cols)
        .map(|i| ((i % 37) as f32 - 18.0) / 11.0)
        .collect();
    let mut data = Vec::new();
    for r in 0..rows {
        data.extend_from_slice(&frink_quant::quantize_q8_0(
            &f32_weights[r * cols..(r + 1) * cols],
        ));
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 5.0).collect();

    let m = WeightMatrix::Quantized {
        data: WeightBytes::Owned(data),
        rows,
        cols,
        kind: QuantKind::Q8_0,
    };
    let WeightMatrix::Quantized { data, .. } = &m else {
        unreachable!()
    };
    let got = Vulkan::launch_matvec(QuantKind::Q8_0, data.as_slice(), &x, rows, blocks * 34)
        .expect("Q8_0 has a Vulkan kernel")
        .expect("the launch must succeed once a device is open");
    let want = m.apply_cpu(&x); // not `apply`, which is Vulkan here

    assert_eq!(got.len(), want.len());
    for (r, (g, w)) in got.iter().zip(&want).enumerate() {
        // The same 1e-4 relative tolerance frink-cuda's hardware
        // test uses, and for the same reason: a GPU may contract
        // `acc + a * b` into an FMA.
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "row {r}: vulkan {g} vs cpu {w}"
        );
    }
}

/// A shape the kernel cannot honour must come back as an ERROR the
/// caller logs, never as a panic in a rayon worker.
/// `frink_vulkan::dispatch::q8_0_matvec` asserts its invariants,
/// which is right for a beachhead and fatal on a dispatch path, so
/// the seam checks them first. Needs no device: the check runs
/// before the context is used.
#[cfg(feature = "vulkan")]
#[test]
fn a_mismatched_vulkan_shape_is_an_error_not_a_panic() {
    if !Vulkan::dense_enabled() {
        frink_vulkan::skipped("no Vulkan device reachable; the shape guard was NOT checked");
        return;
    }
    // 2 rows of 1 block each, but an activation sized for 2 blocks.
    let weights = vec![0u8; 2 * 34];
    let x = vec![0.0f32; 64];
    let out = Vulkan::launch_matvec(QuantKind::Q8_0, &weights, &x, 2, 34);
    assert!(
        matches!(out, Some(Err(_))),
        "a mismatched shape must be a reported error, got {out:?}"
    );
}
