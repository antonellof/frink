use super::*;
use crate::weight_matrix::gpu_backend::{with_gpu_backend_caps, BackendCaps};
use crate::weight_matrix::quant_kind_for;
use frink_gguf::GgmlType;

/// Host-fallback cells per (backend, op), and the CPU's `f32` cells.
///
/// This is the scoreboard for north-star point 3. Closing a kernel
/// turns this red on purpose: lower the number in the same change and
/// regenerate `docs/KERNELS.md`, so the diff says which cell closed.
const PINNED: &[(Backend, Op, usize)] = &[
    (Backend::Cpu, Op::Matvec, 1),
    (Backend::Cpu, Op::Gemm, 1),
    (Backend::Cpu, Op::GetRows, 0),
    (Backend::Cuda, Op::Matvec, 4),
    (Backend::Cuda, Op::Gemm, 4),
    (Backend::Cuda, Op::GetRows, 4),
    (Backend::Metal, Op::Matvec, 0),
    (Backend::Metal, Op::Gemm, 0),
    (Backend::Metal, Op::GetRows, 0),
    (Backend::Vulkan, Op::Matvec, 4),
    (Backend::Vulkan, Op::Gemm, 4),
    (Backend::Vulkan, Op::GetRows, 4),
];

/// `n/a` is exactly the activation formats' accelerator cells: it can
/// neither hide a real gap (a weight kind marked `n/a`) nor leave an
/// activation format counted as one. The CPU column never says `n/a`.
#[test]
fn not_applicable_is_exactly_the_activation_formats_on_accelerators() {
    let m = KernelMatrix::derive();
    for &b in Backend::ALL {
        for o in Op::ALL {
            for &k in QuantKind::ALL {
                let na = m.cell(b, o, k) == Cell::NotApplicable;
                assert_eq!(
                    na,
                    b.is_accelerator() && k.is_activation_format(),
                    "{b} {} {k:?}",
                    o.name()
                );
            }
        }
    }
    let formats: Vec<_> = QuantKind::ALL
        .iter()
        .filter(|k| k.is_activation_format())
        .collect();
    assert_eq!(formats, [&QuantKind::Q8_1]);
}

/// The gap a host fallback or a CPU `f32` cell stands for.
fn gap(backend: Backend, cell: Cell) -> bool {
    if backend.is_accelerator() {
        cell.is_host()
    } else {
        cell == Cell::F32Dot
    }
}

#[test]
fn host_fallback_counts_are_pinned() {
    let m = KernelMatrix::derive();
    let mut got = Vec::new();
    for &b in Backend::ALL {
        for o in Op::ALL {
            got.push((b, o, m.count(b, o, |c| gap(b, c))));
        }
    }
    assert_eq!(
        got.len(),
        PINNED.len(),
        "a backend or op was added; pin its row"
    );
    for row in &got {
        assert!(
            PINNED.contains(row),
            "kernel coverage changed: {:?} is now {}. Update PINNED and run \
             `frink caps --kernels --write docs/KERNELS.md`.\nfull: {got:?}",
            (row.0, row.1),
            row.2,
        );
    }
}

/// `docs/KERNELS.md` is the rendering of the dispatch, not a copy that
/// can drift from it.
#[test]
fn the_checked_in_doc_is_the_dispatch() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/KERNELS.md");
    let on_disk = std::fs::read_to_string(path).expect("docs/KERNELS.md is checked in");
    let derived = KernelMatrix::derive().markdown();
    assert!(
        on_disk == derived,
        "docs/KERNELS.md disagrees with the dispatch. Regenerate it with \
         `frink caps --kernels --write docs/KERNELS.md`."
    );
}

/// The matrix tells host from device by the fallback's name, so every
/// backend's `GEMM_FALLBACK` must be a registered host path or name its
/// own backend. Without this a new host path spelled any other way
/// would be counted as staying on the GPU.
#[test]
fn every_gemm_fallback_is_a_host_path_or_names_its_backend() {
    macro_rules! check {
        ($b:ty) => {
            let f = <$b as BackendCaps>::GEMM_FALLBACK;
            assert!(
                host_fallback::is_host(f) || f.starts_with(<$b as BackendCaps>::NAME),
                "{}: GEMM_FALLBACK {f:?} is neither in host_fallback::ALL nor on the device",
                <$b as BackendCaps>::NAME
            );
        };
    }
    with_gpu_backend_caps!(check);
}

/// Every accelerator cell agrees with the backend's capability table.
/// The matrix reads the probe; this reads the table the probe reads, so
/// a probe that stopped consulting it fails here.
#[test]
fn accelerator_cells_are_the_capability_tables() {
    let m = KernelMatrix::derive();
    macro_rules! check {
        ($b:ty) => {
            let b = <$b as BackendCaps>::ID;
            for &k in QuantKind::ALL {
                if k.is_activation_format() {
                    // No reference kernel to claim, and none claimed.
                    assert!(<$b as BackendCaps>::matvec_kernel(k).is_none(), "{b} {k:?}");
                    assert!(!<$b as BackendCaps>::gemm_supported(k), "{b} {k:?}");
                    continue;
                }
                let matvec = <$b as BackendCaps>::matvec_kernel(k).is_some();
                let gemm = <$b as BackendCaps>::gemm_supported(k);
                assert_eq!(
                    m.cell(b, Op::Matvec, k) == Cell::Kernel,
                    matvec,
                    "{b} matvec {k:?}"
                );
                assert_eq!(
                    m.cell(b, Op::Gemm, k) == Cell::Kernel,
                    gemm,
                    "{b} gemm {k:?}"
                );
                if !matvec {
                    assert!(m.cell(b, Op::Gemm, k).is_host(), "{b} gemm {k:?}");
                }
            }
        };
    }
    with_gpu_backend_caps!(check);
}

/// A weight of `kind` whose bytes cycle through `0x11..=0x17`.
///
/// Every byte in that range read as the high half of an f16 has an
/// exponent field of 4 or 5, so every scale in every format is finite;
/// every grid index is in range; and the bytes vary, so no format
/// cancels to zero. A constant fill does cancel: Q4_K with `d == dmin`
/// and equal scales and mins dequantizes every weight to exactly 0, and
/// both paths then agree to the bit.
fn filled(kind: QuantKind, rows: usize, cols: usize) -> WeightMatrix {
    let probe = WeightMatrix::Quantized {
        data: WeightBytes::Owned(Vec::new()),
        rows: 1,
        cols,
        kind,
    };
    let row_bytes = probe.block_bytes_per_row(kind, cols);
    WeightMatrix::Quantized {
        data: WeightBytes::Owned(
            (0..rows * row_bytes)
                .map(|i| 0x11 + (i % 7) as u8)
                .collect(),
        ),
        rows,
        cols,
        kind,
    }
}

/// Activations that do not survive Q8 quantization exactly, so the
/// integer path and the f32 path cannot agree to the bit.
fn lossy_acts(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0 + 1e-3
        })
        .collect()
}

fn differs(a: &[f32], b: &[f32]) -> bool {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits())
}

/// [`cpu_int_dot_kind_supported`] is a hand list beside the dispatch
/// arms in `apply_cpu` and `apply_batch`. This runs both for every kind
/// and asks which path they took: the f32 fallthrough is
/// `WeightMatrix::dot` per row, bit for bit, and the integer arms
/// quantize the activation, so they cannot match it.
///
/// It caught IQ4_XS: both entry points have its `iq4_xs_q8` arm and the
/// predicate did not list it.
///
/// The tier is forced on, as every shipped binary has it
/// (`default_cpu_int_dot_on`), and covers decode and prefill on every
/// host (#721), so both entry points are checked everywhere.
#[test]
fn the_cpu_int_dot_table_is_the_dispatch() {
    if crate::weight_matrix::active_backend() != Backend::Cpu {
        return; // a GPU build would answer for the GPU
    }
    let _int_dot = crate::weight_matrix::tests::ForceIntDot::new(true);
    let (rows, cols, batch) = (8usize, PROBE_COLS, 3usize);
    for &kind in QuantKind::ALL {
        let w = filled(kind, rows, cols);
        let row_bytes = w.block_bytes_per_row(kind, cols);
        let WeightMatrix::Quantized { data, .. } = &w else {
            unreachable!()
        };
        let row = |r: usize| &data.as_slice()[r * row_bytes..(r + 1) * row_bytes];
        let claimed = cpu_int_dot_kind_supported(kind, cols);

        let x = lossy_acts(cols, 7);
        let f32_path: Vec<f32> = (0..rows)
            .map(|r| WeightMatrix::dot(kind, row(r), &x))
            .collect();
        let took_int = differs(&w.apply_cpu(&x), &f32_path);
        assert_eq!(
            took_int,
            claimed,
            "{kind:?} matvec: cpu_int_dot_kind_supported says {claimed}, apply_cpu \
             took the {} path",
            if took_int { "integer" } else { "f32" }
        );
        let xb = lossy_acts(batch * cols, 11);
        let mut f32_path = vec![0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                f32_path[b * rows + r] =
                    WeightMatrix::dot(kind, row(r), &xb[b * cols..(b + 1) * cols]);
            }
        }
        let took_int = differs(&w.apply_batch(&xb, batch), &f32_path);
        assert_eq!(
            took_int,
            claimed,
            "{kind:?} batch: cpu_int_dot_kind_supported says {claimed}, apply_batch \
             took the {} path",
            if took_int { "integer" } else { "f32" }
        );
    }
}

/// Weight bytes that vary block to block, so a kernel that sums blocks
/// in another order or rounding gives other bits. Every byte has bit 6
/// clear, so no f16 scale reads as an infinity or a NaN and no E8M0
/// scale overflows the dot.
fn varied(kind: QuantKind, rows: usize, cols: usize) -> WeightMatrix {
    let row_bytes = filled(kind, 1, cols).block_bytes_per_row(kind, cols);
    let mut s = 0x9e37_79b9u32;
    WeightMatrix::Quantized {
        data: WeightBytes::Owned(
            (0..rows * row_bytes)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((s >> 24) as u8) & 0xBF
                })
                .collect(),
        ),
        rows,
        cols,
        kind,
    }
}

/// A decode step and a prefill batch must give one token's projection
/// the same bits, for every kind with an integer dot (#721).
///
/// ggml quantizes a matmul's activations to the weight's `vec_dot_type`
/// whether the batch holds one token or many, and runs one per-block
/// arithmetic for both: the same `vec_dot` for a kind it does not
/// repack, and repacked GEMV and GEMM kernels that close each block with
/// the same multiply-add where it does. x86_64 used to take only the
/// batch half of frink's integer tier, so a decode token met Q8_0 rows
/// as f32 while its prefill twin met them as Q8_0, and a gated delta net
/// read `prefill=MATCH,decode=WRONG` on the x86 oracle. Even with both
/// halves on, a matvec and a GEMM that close a block in different
/// orders would disagree in the last bit, which a recurrent state
/// amplifies the same way.
///
/// 19 rows leave a tail past the interleaved row groups, 512 columns
/// give every kind at least two blocks to accumulate, and a batch of 5
/// fills one activation quad and starts a second. The batch is odd so
/// Q4_1 stays on ggml's one-row `vec_dot`, which its two-row form
/// (an even batch on an i8mm host) does not match.
#[test]
fn a_decode_matvec_equals_its_prefill_gemm_row_bit_for_bit() {
    if crate::weight_matrix::active_backend() != Backend::Cpu {
        return; // a GPU build compares two backends, not one arithmetic
    }
    let _int_dot = crate::weight_matrix::tests::ForceIntDot::new(true);
    let (cols, batch) = (512usize, 5usize);
    let mut checked = Vec::new();
    for &kind in QuantKind::ALL {
        if !cpu_int_dot_kind_supported(kind, cols) {
            continue;
        }
        // ggml on ARM repacks no Q8_0 weight of 19 rows, and its plain
        // product closes a batch's cell and a lone token's apart
        // (`q8_0_rows_tests`), so there the kind has no tail to check.
        let rows = if cfg!(target_arch = "aarch64") && kind == QuantKind::Q8_0 {
            20usize
        } else {
            19
        };
        // ggml's ARM GEMV and GEMM close Q4_K, Q5_K and Q6_K blocks in
        // different orders, so decode and prefill differ in libllama
        // too there, and frink follows both (#838). Only a token in a
        // full quad of a row group takes the GEMM: the tokens past the
        // last full quad run the GEMV, as ggml's
        // `forward_mul_mat_one_chunk` gives them to it, and the rows past
        // the last group run the row dot. Those are still checked.
        let gemm_cells = |b: usize, r: usize| {
            cfg!(target_arch = "aarch64")
                && matches!(kind, QuantKind::Q4K | QuantKind::Q5K | QuantKind::Q6K)
                && b < batch - batch % 4
                && r < rows - rows % 8
        };
        let w = varied(kind, rows, cols);
        let xb = lossy_acts(batch * cols, 23);
        let batched = w.apply_batch(&xb, batch);
        for b in 0..batch {
            let decoded = w.apply(&xb[b * cols..(b + 1) * cols]);
            for r in (0..rows).filter(|&r| !gemm_cells(b, r)) {
                let (d, p) = (decoded[r], batched[b * rows + r]);
                assert!(
                    d.is_finite(),
                    "{kind:?}: the fixture must stay finite, row {r} is {d}"
                );
                assert_eq!(
                    d.to_bits(),
                    p.to_bits(),
                    "{kind:?} token {b} row {r}: decode {d:e} against prefill {p:e}"
                );
            }
        }
        checked.push(kind);
    }
    assert!(
        checked.len() >= 20,
        "every integer-dot kind is checked, got {checked:?}"
    );
}

/// The Metal and CUDA gather columns are their decode paths' tables,
/// and Vulkan's is its matvec shaders, each compiled again as a gather.
#[test]
fn get_rows_is_the_gather_tables_and_host_elsewhere() {
    let m = KernelMatrix::derive();
    for &k in QuantKind::ALL {
        let gathers = frink_metal::embd_kinds::EmbdKind::from_kind_name(k.name()).is_some();
        if k.is_activation_format() {
            assert!(!gathers, "{k:?}");
            for b in [Backend::Metal, Backend::Cuda, Backend::Vulkan] {
                assert_eq!(m.cell(b, Op::GetRows, k), Cell::NotApplicable);
            }
            continue;
        }
        assert_eq!(
            m.cell(Backend::Metal, Op::GetRows, k) == Cell::Kernel,
            gathers
        );
        assert_eq!(m.cell(Backend::Cpu, Op::GetRows, k), Cell::Kernel);
        let cuda_gathers = frink_cuda::get_rows::kind_by_name(k.name()).is_some();
        assert_eq!(
            m.cell(Backend::Cuda, Op::GetRows, k) == Cell::Kernel,
            cuda_gathers,
            "{k:?}"
        );
        assert_eq!(
            m.cell(Backend::Cuda, Op::GetRows, k).is_host(),
            !cuda_gathers,
            "{k:?}"
        );
        assert_eq!(
            m.cell(Backend::Vulkan, Op::GetRows, k) == Cell::Kernel,
            frink_vulkan::shaders::matvec_shader(k.name()).is_some(),
            "{k:?}"
        );
    }
}

/// A file's tensor type reaches its kind. [`quant_kind_for`] ends in a
/// wildcard, so a kind missing from it would be refused at load; the
/// match here has none, so a new kind has to name its type.
#[test]
fn every_kind_is_reached_from_its_tensor_type() {
    for &kind in QuantKind::ALL {
        let dtype = match kind {
            QuantKind::Q8_0 => GgmlType::Q8_0,
            QuantKind::Q4_0 => GgmlType::Q4_0,
            QuantKind::Q4K => GgmlType::Q4K,
            QuantKind::Q5K => GgmlType::Q5K,
            QuantKind::Q6K => GgmlType::Q6K,
            QuantKind::Q2K => GgmlType::Q2K,
            QuantKind::Q3K => GgmlType::Q3K,
            QuantKind::Q4_1 => GgmlType::Q4_1,
            QuantKind::Q5_0 => GgmlType::Q5_0,
            QuantKind::Q5_1 => GgmlType::Q5_1,
            QuantKind::Q8_1 => GgmlType::Q8_1,
            QuantKind::IQ4NL => GgmlType::IQ4NL,
            QuantKind::IQ4XS => GgmlType::IQ4XS,
            QuantKind::IQ1S => GgmlType::IQ1S,
            QuantKind::IQ2XXS => GgmlType::IQ2XXS,
            QuantKind::IQ3XXS => GgmlType::IQ3XXS,
            QuantKind::IQ2XS => GgmlType::IQ2XS,
            QuantKind::IQ2S => GgmlType::IQ2S,
            QuantKind::IQ3S => GgmlType::IQ3S,
            QuantKind::IQ1M => GgmlType::IQ1M,
            QuantKind::Mxfp4Gguf => GgmlType::MXFP4,
            QuantKind::Tq1_0 => GgmlType::TQ1_0,
            QuantKind::Ptq1_0 => GgmlType::PTQ1_0,
            QuantKind::Q1_0 => GgmlType::Q1_0,
            QuantKind::Q2_0 => GgmlType::Q2_0,
            QuantKind::Tq2_0 => GgmlType::TQ2_0,
            QuantKind::Nvfp4 => GgmlType::NVFP4,
        };
        assert_eq!(quant_kind_for(dtype), Some(kind), "{dtype:?}");
        // The file's block layout is the one the kernels walk.
        let (bytes, elems) = dtype.block_layout();
        let w = filled(kind, 1, PROBE_COLS);
        let row = PROBE_COLS / elems * bytes;
        assert_eq!(w.block_bytes_per_row(kind, PROBE_COLS), row, "{kind:?}");
    }
}
