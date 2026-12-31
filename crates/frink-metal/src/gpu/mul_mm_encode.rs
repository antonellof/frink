//! Choosing a `mul_mm_sg` pipeline and encoding its tiles.

use super::*;
use crate::attn::RowsAt;

/// llama's `bc_out`, as a pipeline choice.
///
/// The `mul_mm_sg` epilogue has two arms: a fast one that `simdgroup_store`s
/// straight to `dst`, and a staging arm for the ragged edge tile that goes
/// through a 64x32 f32 threadgroup buffer. That staging buffer is what forces
/// the 8192-byte threadgroup allocation — the GEMM's own `sa`/`sb` tiles only
/// need 4096 + 2048 = 6144.
///
/// When the dst tile grid is exact (`rows % 64 == 0 && batch % 32 == 0`) the
/// staging arm is unreachable, so the `_a` pipeline compiles it out and asks
/// for 6144 bytes. On a 32 KiB per-core threadgroup budget that is 5 resident
/// threadgroups instead of 4. Same split llama makes in
/// `ggml-metal-device.cpp`: `res.smem = bc_out ? 8192 : (4096 + 2048)`.
pub(crate) const MUL_MM_SG_SMEM_BC: usize = 8192;
pub(crate) const MUL_MM_SG_SMEM_ALIGNED: usize = 4096 + 2048;

pub(crate) fn mul_mm_sg_aligned_fn(fn_name: &str) -> Option<&'static str> {
    Some(match fn_name {
        "q4_k_mul_mm_sg" => "q4_k_mul_mm_sg_a",
        "q5_k_mul_mm_sg" => "q5_k_mul_mm_sg_a",
        "q6_k_mul_mm_sg" => "q6_k_mul_mm_sg_a",
        "q8_0_mul_mm_sg" => "q8_0_mul_mm_sg_a",
        "q4_0_mul_mm_sg" => "q4_0_mul_mm_sg_a",
        "q5_0_mul_mm_sg" => "q5_0_mul_mm_sg_a",
        "iq4_xs_mul_mm_sg" => "iq4_xs_mul_mm_sg_a",
        "q4_k_mul_mm_sg_f16" => "q4_k_mul_mm_sg_f16_a",
        "q5_k_mul_mm_sg_f16" => "q5_k_mul_mm_sg_f16_a",
        "q6_k_mul_mm_sg_f16" => "q6_k_mul_mm_sg_f16_a",
        "q8_0_mul_mm_sg_f16" => "q8_0_mul_mm_sg_f16_a",
        "q4_0_mul_mm_sg_f16" => "q4_0_mul_mm_sg_f16_a",
        "f32_mul_mm_sg" => "f32_mul_mm_sg_a",
        "f32_mul_mm_sg_f16" => "f32_mul_mm_sg_f16_a",
        "f16_mul_mm_sg_f16" => "f16_mul_mm_sg_f16_a",
        "bf16_mul_mm_sg" => "bf16_mul_mm_sg_a",
        "f32_bf16_mul_mm_sg" => "f32_bf16_mul_mm_sg_a",
        "q5_0_mul_mm_sg_f16" => "q5_0_mul_mm_sg_f16_a",
        "iq4_xs_mul_mm_sg_f16" => "iq4_xs_mul_mm_sg_f16_a",
        "q2_k_mul_mm_sg" => "q2_k_mul_mm_sg_a",
        "q3_k_mul_mm_sg" => "q3_k_mul_mm_sg_a",
        "q2_k_mul_mm_sg_f16" => "q2_k_mul_mm_sg_f16_a",
        "q3_k_mul_mm_sg_f16" => "q3_k_mul_mm_sg_f16_a",
        "iq4_nl_mul_mm_sg" => "iq4_nl_mul_mm_sg_a",
        "iq4_nl_mul_mm_sg_f16" => "iq4_nl_mul_mm_sg_f16_a",
        "mxfp4_mul_mm_sg" => "mxfp4_mul_mm_sg_a",
        "mxfp4_mul_mm_sg_f16" => "mxfp4_mul_mm_sg_f16_a",
        _ => return crate::gen_kinds::aligned_fn(fn_name),
    })
}

/// The half-activation sibling of a `*_mul_mm_sg` entry point
/// (`MUL_MM_SG_F16_ENTRY`). One table for the fused prefill encode and
/// its pipeline warm-up, which each kept a copy. `None` for BF16, whose
/// tiles are bfloat: half activations would lose what they keep.
pub(crate) fn mul_mm_sg_f16_fn(fn_name: &str) -> Option<&'static str> {
    Some(match fn_name {
        "q4_k_mul_mm_sg" => "q4_k_mul_mm_sg_f16",
        "q5_k_mul_mm_sg" => "q5_k_mul_mm_sg_f16",
        "q6_k_mul_mm_sg" => "q6_k_mul_mm_sg_f16",
        "q8_0_mul_mm_sg" => "q8_0_mul_mm_sg_f16",
        "q4_0_mul_mm_sg" => "q4_0_mul_mm_sg_f16",
        "q5_0_mul_mm_sg" => "q5_0_mul_mm_sg_f16",
        "iq4_xs_mul_mm_sg" => "iq4_xs_mul_mm_sg_f16",
        "iq4_nl_mul_mm_sg" => "iq4_nl_mul_mm_sg_f16",
        "mxfp4_mul_mm_sg" => "mxfp4_mul_mm_sg_f16",
        "q2_k_mul_mm_sg" => "q2_k_mul_mm_sg_f16",
        "q3_k_mul_mm_sg" => "q3_k_mul_mm_sg_f16",
        "f32_mul_mm_sg" => "f32_mul_mm_sg_f16",
        // A half-activation entry only, for the vision GEMM
        // (`crate::vision`): no f32-activation sibling is compiled.
        "f16_mul_mm_sg" => "f16_mul_mm_sg_f16",
        "ptq1_0_mul_mm_sg" => "ptq1_0_mul_mm_sg_f16",
        _ => return crate::gen_kinds::f16_fn(fn_name),
    })
}

/// Pipeline name + threadgroup allocation for one `mul_mm_sg` dispatch.
pub(crate) fn mul_mm_sg_variant(
    fn_name: &'static str,
    rows: usize,
    batch: usize,
) -> (&'static str, usize) {
    mul_mm_sg_variant_for(crate::tensor_mm::has_tensor(), fn_name, rows, batch)
}

/// [`mul_mm_sg_variant`] for a device with (`tensor`) or without the
/// Metal 4 tensor arm, so both answers are testable on any host.
pub(super) fn mul_mm_sg_variant_for(
    tensor: bool,
    fn_name: &'static str,
    rows: usize,
    batch: usize,
) -> (&'static str, usize) {
    if tensor {
        // One body for both pipelines: the tensor store clips the edge
        // tile itself, so there is no staging buffer to size for.
        return (fn_name, crate::tensor_mm::SMEM);
    }
    if rows.is_multiple_of(64) && batch.is_multiple_of(32) {
        if let Some(a) = mul_mm_sg_aligned_fn(fn_name) {
            return (a, MUL_MM_SG_SMEM_ALIGNED);
        }
    }
    (fn_name, MUL_MM_SG_SMEM_BC)
}

/// Encodes `out = x · Wᵀ` for `batch_size` f32 activation rows, through
/// the kernel [`crate::few_row::mat_path`] names.
pub(crate) fn encode_mul_mm_sg(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    batch_size: usize,
) -> Result<(), MetalError> {
    if crate::few_row::encode_unless_gemm(enc, device, l, w, x_buf, out_buf, batch_size)? {
        return Ok(());
    }
    encode_gemm_tiles(enc, device, l, w, x_buf, out_buf, batch_size)
}

/// Like [`encode_mul_mm_sg`] but `x_buf` holds half activations (llama
/// `kernel_mul_mm_*_f16`). Prefill converts f32→f16 once per RMSNorm.
pub(crate) fn encode_mul_mm_sg_f16(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x_h: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    batch_size: usize,
) -> Result<(), MetalError> {
    let fn_f16 = mul_mm_sg_f16_fn(l.fn_name).ok_or(MetalError::CommandFailed)?;
    let (fn_pick, smem) = mul_mm_sg_variant(fn_f16, l.rows, batch_size);
    let pipeline = ensure_pipeline(device, *K_QUANT_MUL_MM_SG_KERNEL_SRC, fn_pick)?;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x_h), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        for (idx, mut v) in [
            (3usize, l.rows as u32),
            (4, l.cols() as u32),
            (5, batch_size as u32),
            (6, l.row_bytes as u32),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex(f32_tiles::smem(smem), 0);
        dispatch_counted(
            enc,
            MTLSize {
                width: batch_size.div_ceil(crate::tensor_mm::mm_tile().0),
                height: l.rows.div_ceil(64),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    encode_product_scale(enc, device, l.scale, out_buf, 0, l.rows * batch_size)
}

/// The half-staged GEMM over f32 activations, whatever the batch.
pub(crate) fn encode_gemm_tiles(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    batch_size: usize,
) -> Result<(), MetalError> {
    encode_gemm_tiles_at(enc, device, l, w, x_buf.into(), out_buf.into(), batch_size)
}

/// [`encode_gemm_tiles`] over rows that start inside their buffers: one
/// head's of a buffer that holds every head's.
pub(crate) fn encode_gemm_tiles_at(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x: RowsAt<'_>,
    out: RowsAt<'_>,
    batch_size: usize,
) -> Result<(), MetalError> {
    let (fn_pick, smem) = mul_mm_sg_variant(l.fn_name, l.rows, batch_size);
    let pipeline = ensure_pipeline(device, *K_QUANT_MUL_MM_SG_KERNEL_SRC, fn_pick)?;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x.buf), x.bytes, 1);
        enc.setBuffer_offset_atIndex(Some(out.buf), out.bytes, 2);
        for (idx, mut v) in [
            (3usize, l.rows as u32),
            (4, l.cols() as u32),
            (5, batch_size as u32),
            (6, l.row_bytes as u32),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex(f32_tiles::smem(smem), 0);
        dispatch_counted(
            enc,
            MTLSize {
                width: batch_size.div_ceil(crate::tensor_mm::mm_tile().0),
                height: l.rows.div_ceil(64),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    encode_product_scale(
        enc,
        device,
        l.scale,
        out.buf,
        out.bytes,
        l.rows * batch_size,
    )
}

/// Whole dense FFN for a batch of positions in **one** command buffer:
/// gate GEMM, up GEMM, the activation, then the down GEMM, with the two
/// intermediates staying in device memory.
///
/// Run as three separate `launch_*_mul_mm_sg` calls instead, the same
/// work costs three command-buffer round trips per layer plus four host
/// copies of tensors that are `batch x ffn_dim` -- 29 MB apiece at batch
/// 512 on an 8B model -- and the activation runs on the CPU. Profiling
/// put ~20-25% of every GEMM call in that copying. llama.cpp never pays
/// it because it submits the whole graph, not one node at a time.
///
/// Prefill evidence: set `FRINK_METAL_MM_TIMING=1` — this path and
/// [`launch_k_quant_mul_mm_sg`] accumulate setup/gpu/readback totals
/// (printed every 224 calls). For a fuller one-CB-per-layer prefill see
/// [`crate::attn::launch_prefill_dense_layer`].
///
/// `x_batch` is `[batch, hidden]`, the result `[batch, down.rows]`.
pub fn launch_dense_ffn_swiglu_batch(
    gate: &MulMmSgLaunch<'_>,
    up: &MulMmSgLaunch<'_>,
    down: &MulMmSgLaunch<'_>,
    x_batch: &[f32],
    batch_size: usize,
    gelu: bool,
) -> Result<Vec<f32>, MetalError> {
    if batch_size == 0 || gate.rows == 0 || down.rows == 0 {
        return Ok(vec![0.0; batch_size * down.rows]);
    }
    let hidden = gate.cols();
    if hidden == 0 || up.cols() != hidden || down.cols() != gate.rows || up.rows != gate.rows {
        return Err(MetalError::CommandFailed);
    }
    if x_batch.len() != batch_size * hidden {
        return Err(MetalError::CommandFailed);
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    let timing = std::env::var_os("FRINK_METAL_MM_TIMING").is_some();
    let t_setup = std::time::Instant::now();

    // Shared scratch + memcpy (no per-call `newBufferWithBytes` alloc).
    let x_elems = batch_size * hidden;
    let x_scratch = borrow_scratch(device, x_elems * 4, MTLResourceOptions::StorageModeShared)?;
    let x_buf = x_scratch.get();
    crate::host_copy::write(x_buf, x_batch);

    let gate_w = resident_weight_buffer(device, gate.weights)?;
    let up_w = resident_weight_buffer(device, up.weights)?;
    let down_w = resident_weight_buffer(device, down.weights)?;

    let ffn_elems = batch_size * gate.rows;
    // Gate / up / activation never leave the GPU, so they can be Private.
    // All four come from the scratch pool: at batch 512 on an 8B these
    // are 28 MiB apiece and allocating them per layer dominated `setup`.
    let mid = |n: usize| borrow_scratch(device, n * 4, MTLResourceOptions::StorageModePrivate);
    let gate_buf = mid(ffn_elems)?;
    let up_buf = mid(ffn_elems)?;
    let act_buf = mid(ffn_elems)?;
    let out_elems = batch_size * down.rows;
    let out_scratch = borrow_scratch(device, out_elems * 4, MTLResourceOptions::StorageModeShared)?;
    let (gate_buf, up_buf, act_buf, out_buf) = (
        gate_buf.get(),
        up_buf.get(),
        act_buf.get(),
        out_scratch.get(),
    );
    let setup_us = t_setup.elapsed().as_micros();

    // Decode-stack pattern: Concurrent encode + barriers around RAW edges
    // so gate∥up can overlap like llama `ggml_metal_op`.
    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let enc = compute_encoder_concurrent(&cmd_buf)?;
    encode_mul_mm_sg(&enc, device, gate, &gate_w, x_buf, gate_buf, batch_size)?;
    encode_mul_mm_sg(&enc, device, up, &up_w, x_buf, up_buf, batch_size)?;
    memory_barrier_buffers(&enc);
    if gelu {
        crate::elem::encode_gelu_mul(&enc, device, gate_buf, up_buf, act_buf, ffn_elems as u32)?;
    } else {
        crate::glu::encode_silu_mul(&enc, device, gate_buf, up_buf, act_buf, ffn_elems as u32)?;
    }
    memory_barrier_buffers(&enc);
    encode_mul_mm_sg(&enc, device, down, &down_w, act_buf, out_buf, batch_size)?;
    enc.endEncoding();
    let t_gpu = std::time::Instant::now();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    let gpu_us = t_gpu.elapsed().as_micros();

    let t_read = std::time::Instant::now();
    let out = crate::host_copy::read::<f32>(out_buf, out_elems);
    if timing {
        mm_timing_add(setup_us, gpu_us, t_read.elapsed().as_micros());
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_k_quant_mul_mm_sg(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
    fn_name: &'static str,
    block_bytes: usize,
    block_elems: usize,
    fold: Option<&crate::hadamard::FoldPlan<'_>>,
) -> Result<Vec<f32>, MetalError> {
    if batch_size == 0 || rows == 0 {
        return Ok(vec![0.0; batch_size * rows]);
    }
    let n_blocks_per_row = row_bytes / block_bytes;
    let cols = n_blocks_per_row * block_elems;
    if cols == 0 {
        return Err(MetalError::CommandFailed);
    }
    assert_eq!(weights.len(), rows * row_bytes);
    assert_eq!(x_batch.len(), batch_size * cols);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    let timing = std::env::var_os("FRINK_METAL_MM_TIMING").is_some();
    let t_setup = std::time::Instant::now();

    // `newBufferWithBytes` copies, so the extra `to_vec` this used to do
    // was a second full copy of the activation batch on every call --
    // 8 MB per FFN matrix at batch 512, ~224 calls per 8B prefill.
    let x_buf = crate::host_copy::upload(device, x_batch)?;

    let weights_buf = resident_weight_buffer(device, weights)?;
    let out_elems = batch_size * rows;
    let out_scratch = borrow_scratch(device, out_elems * 4, MTLResourceOptions::StorageModeShared)?;
    let out_buf = out_scratch.get();

    let launch = MulMmSgLaunch {
        weights,
        rows,
        row_bytes,
        fn_name,
        block_bytes,
        block_elems,
        // A caller of this one has the product on the host to scale.
        scale: None,
    };
    let setup_us = t_setup.elapsed().as_micros();

    let clock = crate::timing::SubmitClock::start();
    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let enc = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;

    // The rotation first, per row, on the batch buffer this GEMM is
    // about to read. `x_buf` is this call's own upload, so rewriting it
    // in place reaches nobody else.
    if let Some(plan) = fold {
        let signs_buf = match plan.signs {
            None => None,
            Some(signs) => {
                let bytes = crate::host_copy::bytes_of(signs);
                Some(resident_weight_buffer(device, bytes)?)
            }
        };
        crate::hadamard::encode_fold_rows(
            &enc,
            device,
            &x_buf,
            cols,
            batch_size,
            plan,
            signs_buf.as_ref().map(|b| &*b.buffer),
        )?;
    }

    encode_mul_mm_sg(
        &enc,
        device,
        &launch,
        &weights_buf,
        &x_buf,
        out_buf,
        batch_size,
    )?;
    enc.endEncoding();
    let t_gpu = std::time::Instant::now();
    // Timed like every other submission: the prefill GEMM is where a
    // batch spends its GPU, and an untimed command buffer reads as
    // host time in the ledger (the confusion issue #149 was about).
    crate::timing::commit_wait_note(&cmd_buf, "gemm-prefill", 32, clock);
    let gpu_us = t_gpu.elapsed().as_micros();

    let t_read = std::time::Instant::now();
    let out = crate::host_copy::read::<f32>(out_buf, out_elems);
    if timing {
        // Where prefill time actually goes, per matrix. Set
        // FRINK_METAL_MM_TIMING=1 and read the totals at the end.
        mm_timing_add(setup_us, gpu_us, t_read.elapsed().as_micros());
    }
    Ok(out)
}

/// Launches Q4_K multi-activation matmul (see [`Q4_K_MUL_MM_KERNEL_SRC`]).
///
/// Dequant matches [`Q4_K_MATVEC_KERNEL_SRC`] /
/// `frink_quant::dot_q4_k_f32`. `x_batch` is `[batch, cols]`; returns
/// `[batch, rows]`. One threadgroup per weight row, 64 threads striding
/// over the row's Q4_K blocks.
pub fn launch_q4_k_mul_mm(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    let n_blocks_per_row = row_bytes / 144;
    let cols = n_blocks_per_row * 256;
    assert_eq!(weights.len(), rows * row_bytes);
    assert_eq!(x_batch.len(), batch_size * cols);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let x_buf = crate::host_copy::upload(device, x_batch)?;

    let weights_buf = resident_weight_buffer(device, weights)?;
    let out_elems = batch_size * rows;
    let out_buf = device
        .newBufferWithLength_options(out_elems * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;

    let pipeline = ensure_pipeline(device, Q4_K_MUL_MM_KERNEL_SRC, "q4_k_mul_mm")?;

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let enc = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;

    let tg = 64u32;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&weights_buf.buffer), weights_buf.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(&out_buf), 0, 2);
        let mut row_bytes_u32 = row_bytes as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut row_bytes_u32 as *mut u32 as *mut _).unwrap(),
            4,
            3,
        );
        let mut n_blocks_u32 = n_blocks_per_row as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut n_blocks_u32 as *mut u32 as *mut _).unwrap(),
            4,
            4,
        );
        let mut n_rows_u32 = rows as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut n_rows_u32 as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut batch_u32 = batch_size as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut batch_u32 as *mut u32 as *mut _).unwrap(),
            4,
            6,
        );
        enc.setThreadgroupMemoryLength_atIndex((tg as usize) * 4, 0);
    }

    dispatch_counted(
        &enc,
        MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    enc.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let out_slice = crate::host_copy::read::<f32>(&out_buf, out_elems);
    Ok(out_slice.to_vec())
}
