//! Encoding a matvec, and a batch of them.

use super::*;

/// Encodes one quantized matvec into an existing compute encoder (no
/// commit/wait). Used by [`crate::attn`] to fuse QKV→RoPE→GQA→O.
pub(crate) fn encode_matvec(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    launch: &MatvecLaunch<'_>,
    weight: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
) -> Result<(), MetalError> {
    encode_matvec_with_offsets(encoder, device, launch, weight, x_buf, 0, out_buf, 0)
}
/// The threadgroup row count `matvec_launch_meta` declares for the
/// kernel with this entry-point name.
///
/// One source of truth for a number that used to live in two places.
/// Falls back to 1 only when no meta row names this kernel, which is a
/// kernel outside the table entirely rather than a forgotten row.
pub(super) fn rows_per_threadgroup(fn_name: &str) -> usize {
    for kind in MATVEC_KINDS {
        if let Some((_, name, _, _, rows_per_tg)) = matvec_launch_meta(kind) {
            if name == fn_name {
                return rows_per_tg;
            }
        }
    }
    1
}

/// Shared internal launch plumbing for every matvec kernel in this
/// module: the exact device/library/pipeline/buffer/dispatch sequence
/// `launch_q8_0_matvec` used on its own before this helper existed
/// (extracted once a second, third, fourth, and fifth near-identical
/// copy would otherwise have been needed) -- only the compiled kernel
/// source/function name and each format's per-row block byte/element
/// counts differ between formats. The device/command queue, each
/// kernel's compiled pipeline, and quantized weight buffers are
/// process-wide and persistent (see `shared_metal`/`ensure_pipeline`/
/// `resident_weight_buffer` above) -- only the per-call activation
/// upload, command buffer/encoder, and result download remain.
/// Single-matvec callers go through [`launch_matvec_fused`].
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_matvec(
    kernel_src: &'static str,
    fn_name: &'static str,
    block_bytes: usize,
    block_elems: usize,
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    // Looked up in `matvec_launch_meta`, NOT restated here.
    //
    // This was a second hardcoded table keyed on `fn_name`, with a
    // `_ => 1` default — so a kernel added to `matvec_launch_meta` and
    // not to this match silently dispatched one row per threadgroup
    // instead of eight, and every row past the first was never written.
    // Adding `q5_0_matvec` hit exactly that: the kernel was correct and
    // the output was zeros.
    //
    // Two tables that must agree about one number, with nothing
    // enforcing it, is the bug shape this codebase has paid for
    // repeatedly. `matvec_launch_meta` already carries the value as its
    // fifth field; the default is now the honest 1 only for a kernel
    // that has no meta row at all.
    let rows_per_tg = rows_per_threadgroup(fn_name);
    let mut outs = launch_matvec_fused(
        x,
        &[MatvecLaunch {
            kernel_src,
            fn_name,
            block_bytes,
            block_elems,
            weights,
            rows,
            row_bytes,
            rows_per_tg,
            scale: None,
        }],
    )?;
    Ok(outs.pop().unwrap())
}

/// Like [`encode_matvec`], but binds `x` / `out` at byte offsets into
/// shared buffers. Used by [`launch_matvec_batch`] so N activations
/// share one uploaded `x_batch` buffer and one output buffer.
///
/// The one encoder of a [`MatvecLaunch`], so the one place its `scale` is
/// applied on this path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_matvec_with_offsets(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    launch: &MatvecLaunch<'_>,
    weight: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    x_byte_offset: usize,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    out_byte_offset: usize,
) -> Result<(), MetalError> {
    encode_matvec_kernel(
        encoder,
        device,
        launch,
        weight,
        x_buf,
        x_byte_offset,
        out_buf,
        out_byte_offset,
    )?;
    encode_product_scale(
        encoder,
        device,
        launch.scale,
        out_buf,
        out_byte_offset,
        launch.rows,
    )
}

/// `out *= scale` over the `n` values a product just wrote, in a dispatch
/// of its own behind a barrier, as ggml-metal's `kernel_mul_mat_scale`:
/// the product is rounded to f32 first. Nothing where there is no scale.
pub(crate) fn encode_product_scale(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    scale: Option<f32>,
    out: &ProtocolObject<dyn MTLBuffer>,
    out_byte_offset: usize,
    n: usize,
) -> Result<(), MetalError> {
    let Some(scale) = scale else {
        return Ok(());
    };
    memory_barrier_resources(encoder, &[out]);
    crate::elem::encode_scale_at(encoder, device, out, out_byte_offset, scale, n as u32)
}

/// [`encode_matvec_with_offsets`] without the scale.
#[allow(clippy::too_many_arguments)]
fn encode_matvec_kernel(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    launch: &MatvecLaunch<'_>,
    weight: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    x_byte_offset: usize,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    out_byte_offset: usize,
) -> Result<(), MetalError> {
    let cached_pipeline = ensure_pipeline(device, launch.kernel_src, launch.fn_name)?;
    let pipeline = &cached_pipeline.0;

    if matches!(launch.fn_name, "f32_matvec" | "f16_matvec") {
        let cols = launch.row_bytes / launch.block_bytes;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: arguments bound as `crate::host_copy` says.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&weight.buffer), weight.weight_offset, 0);
            encoder.setBuffer_offset_atIndex(Some(x_buf), x_byte_offset, 1);
            encoder.setBuffer_offset_atIndex(Some(out_buf), out_byte_offset, 2);
            let mut cols_u = cols as u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut cols_u as *mut u32 as *mut _).unwrap(),
                4,
                3,
            );
            let mut rows_u = launch.rows as u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut rows_u as *mut u32 as *mut _).unwrap(),
                4,
                4,
            );
        }
        // ggml `get_pipeline_mul_mv` for f32 x f32: NR0=2 rows per
        // threadgroup, NSG = min(4, ceil(ne00/128)) simdgroups sharing the
        // reduction axis. `MAX_NSG` in the kernel is 8.
        let nsg = cols.div_ceil(128).clamp(1, 4);
        dispatch_counted(
            encoder,
            MTLSize {
                width: launch.rows.div_ceil(2),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: nsg,
                depth: 1,
            },
        );
        return Ok(());
    }

    let n_blocks_per_row = launch.row_bytes / launch.block_bytes;
    let rows_per_tg = launch.rows_per_tg.max(1);
    let (tg_threads, tg_mem_bytes) = match launch.fn_name {
        // ggml Q4_0: NSG=2 × NR0=4 → 8 rows / 64 threads; simd_sum only.
        "q4_0_matvec" => (64usize, 0usize),
        // Q5_0: NSG=2 × NR=4 → the same 8 rows / 64 threads, simd_sum
        // only. This entry is REQUIRED, not an optimisation: the
        // `rows_per_tg > 1` default below dispatches 32 threads, i.e.
        // ONE simdgroup, so `sg` is always 0 and the second group of
        // four rows is never written. A correct kernel then returns
        // zeros for half its rows, which is what it did.
        "q5_0_matvec" => (64usize, 0usize),
        // ggml Q4_K / Q5_K / Q6_K: 2 simdgroups × 32 lanes, register packs (no TG mem).
        "q4_k_matvec" | "q5_k_matvec" | "q6_k_matvec" => (64usize, 0usize),
        // ggml Q8_0: NSG=4 simdgroups on nr0=2 rows; 2x4 floats of TG
        // reduce scratch (min 16-byte TG allocation granularity).
        "q8_0_matvec" => (128usize, 32usize),
        // ggml IQ4_XS: 2 simdgroups x 32 lanes; 32 floats of TG memory
        // hold the non-linear codebook (one copy per 16 lanes).
        "iq4_xs_matvec" => (64usize, 128usize),
        // PTQ1_0: the fork's geometry, ONE simdgroup on NR=4 rows
        // (`N_SG_PTQ1_0 1`, `N_R0_PTQ1_0 4`), simd_sum only.
        "ptq1_0_matvec" => (32usize, 0usize), // NR rows per simdgroup
        // Q2_K (NR=4) and Q3_K (NR=2): 2 simdgroups x 32 lanes, simd_sum only.
        "q2_k_matvec" | "q3_k_matvec" => (64usize, 0usize),
        // ggml IQ4_NL / MXFP4: 2 simdgroups x 2 rows, codebook in TG memory.
        "iq4_nl_matvec" | "mxfp4_matvec" => crate::codebook4::CODEBOOK4_MATVEC_TG,
        // The generated kinds (IQ1/IQ2/IQ3, and those of
        // `crate::dq_mv`): 2 simdgroups
        // x 4 rows, nothing staged in threadgroup memory.
        _ if crate::gen_kinds::by_matvec_fn(launch.fn_name).is_some() => {
            crate::gen_kinds::MATVEC_TG
        }
        _ if rows_per_tg > 1 => (32usize, 256 * 4),
        _ => {
            let tg = n_blocks_per_row.next_power_of_two().clamp(32, 256);
            (tg, tg * 4)
        }
    };
    let n_tg = launch.rows.div_ceil(rows_per_tg);
    encoder.setComputePipelineState(pipeline);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&weight.buffer), weight.weight_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(x_buf), x_byte_offset, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf), out_byte_offset, 2);
        let mut row_bytes_u32 = launch.row_bytes as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut row_bytes_u32 as *mut u32 as *mut _).unwrap(),
            4,
            3,
        );
        let mut n_blocks_u32 = n_blocks_per_row as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_blocks_u32 as *mut u32 as *mut _).unwrap(),
            4,
            4,
        );
        if rows_per_tg > 1 {
            let mut n_rows_u32 = launch.rows as u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut n_rows_u32 as *mut u32 as *mut _).unwrap(),
                4,
                5,
            );
        }
        if tg_mem_bytes > 0 {
            encoder.setThreadgroupMemoryLength_atIndex(tg_mem_bytes, 0);
        }
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n_tg,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg_threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// One weight matrix × N activations in a single Metal command buffer
/// (shared resident weights, one `x_batch` upload, one
/// `waitUntilCompleted`).
///
/// Distinct from [`launch_matvec_fused`] (shared **one** `x`, different
/// weight matrices) and from `MatvecLaunch::rows_per_tg` (multiple
/// **weight rows** per threadgroup for a single activation). This is
/// multi-`x`: `x_batch` is layout `[batch, cols]`, returned `y` is
/// `[batch, rows]`.
///
/// For a kind with a simdgroup `mul_mm` kernel, prefer
/// [`launch_mul_mm_sg`], which reuses the weights where ggml does. This
/// path encodes N matvecs.
pub fn launch_matvec_batch(
    launch: &MatvecLaunch<'_>,
    x_batch: &[f32],
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    let n_blocks_per_row = launch.row_bytes / launch.block_bytes;
    let cols = n_blocks_per_row * launch.block_elems;
    assert_eq!(
        launch.weights.len(),
        launch.rows * launch.row_bytes,
        "weights must be exactly rows * row_bytes"
    );
    assert_eq!(
        x_batch.len(),
        batch_size * cols,
        "x_batch must be batch_size * cols"
    );

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let x_buf = crate::host_copy::upload(device, x_batch)?;

    let weight_buf = resident_weight_buffer(device, launch.weights)?;
    let out_elems = batch_size * launch.rows;
    let out_buf = device
        .newBufferWithLength_options(out_elems * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    for b in 0..batch_size {
        encode_matvec_with_offsets(
            &encoder,
            device,
            launch,
            &weight_buf,
            &x_buf,
            b * cols * 4,
            &out_buf,
            b * launch.rows * 4,
        )?;
    }
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let out_slice = crate::host_copy::read::<f32>(&out_buf, out_elems);
    Ok(out_slice.to_vec())
}
