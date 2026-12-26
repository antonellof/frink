//! Encoding and launching the experts of one token.

use super::*;

/// Encode llama-style batched Q4_0 MoE (gate+up+SiLU, down, weighted sum)
/// into an existing compute encoder. `experts.len()` must be in `1..=8`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4_0_moe_topk(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    experts: &[MoeExpertLaunch<'_>],
    act_buf: &ProtocolObject<dyn MTLBuffer>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
) -> Result<(), MetalError> {
    debug_assert!(!experts.is_empty() && experts.len() <= 8);
    let hidden = experts[0].down.rows;
    let ffn = experts[0].gate.rows;
    let input_blocks = experts[0].gate.row_bytes / 18;
    let down_blocks = experts[0].down.row_bytes / 18;
    // llama.cpp Q4_0 tuning: N_SG=2, N_R0=4 → 8 rows/TG.
    let tg = 64usize;
    const ROWS_PER_TG: usize = 8;

    let mut gate_w = Vec::with_capacity(experts.len());
    let mut up_w = Vec::with_capacity(experts.len());
    let mut down_w = Vec::with_capacity(experts.len());
    for ex in experts {
        gate_w.push(resident_weight_buffer(device, ex.gate.weights)?);
        up_w.push(resident_weight_buffer(device, ex.up.weights)?);
        down_w.push(resident_weight_buffer(device, ex.down.weights)?);
    }

    let mut route: Vec<f32> = experts.iter().map(|e| e.weight).collect();
    let route_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(route.as_mut_ptr() as *mut _).unwrap(),
            route.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;

    let gate_up = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "q4_0_moe_gate_up")?;
    let down = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "q4_0_moe_down")?;
    let weighted_sum = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "moe_weighted_sum")?;

    encoder.setComputePipelineState(&gate_up.0);
    unsafe {
        // Unused slots bind expert 0; `n_experts` prevents reads.
        for slot in 0..8usize {
            let i = slot.min(experts.len() - 1);
            encoder.setBuffer_offset_atIndex(
                Some(&gate_w[i].buffer),
                gate_w[i].weight_offset,
                slot,
            );
            encoder.setBuffer_offset_atIndex(
                Some(&up_w[i].buffer),
                up_w[i].weight_offset,
                slot + 8,
            );
        }
        encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 16);
        encoder.setBuffer_offset_atIndex(Some(act_buf), 0, 17);
        let mut row_bytes = experts[0].gate.row_bytes as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut row_bytes as *mut u32 as *mut _).unwrap(),
            4,
            18,
        );
        let mut blocks = input_blocks as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut blocks as *mut u32 as *mut _).unwrap(),
            4,
            19,
        );
        let mut ffn_rows = ffn as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut ffn_rows as *mut u32 as *mut _).unwrap(),
            4,
            20,
        );
        let mut n_experts = experts.len() as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_experts as *mut u32 as *mut _).unwrap(),
            4,
            21,
        );
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: experts.len() * ffn.div_ceil(ROWS_PER_TG),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );

    encoder.setComputePipelineState(&down.0);
    unsafe {
        for slot in 0..8usize {
            let i = slot.min(experts.len() - 1);
            encoder.setBuffer_offset_atIndex(
                Some(&down_w[i].buffer),
                down_w[i].weight_offset,
                slot,
            );
        }
        encoder.setBuffer_offset_atIndex(Some(act_buf), 0, 8);
        encoder.setBuffer_offset_atIndex(Some(expert_out_buf), 0, 9);
        let mut row_bytes = experts[0].down.row_bytes as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut row_bytes as *mut u32 as *mut _).unwrap(),
            4,
            10,
        );
        let mut blocks = down_blocks as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut blocks as *mut u32 as *mut _).unwrap(),
            4,
            11,
        );
        let mut hidden_rows = hidden as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut hidden_rows as *mut u32 as *mut _).unwrap(),
            4,
            12,
        );
        let mut ffn_rows = ffn as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut ffn_rows as *mut u32 as *mut _).unwrap(),
            4,
            13,
        );
        let mut n_experts = experts.len() as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_experts as *mut u32 as *mut _).unwrap(),
            4,
            14,
        );
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: experts.len() * hidden.div_ceil(ROWS_PER_TG),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );

    encoder.setComputePipelineState(&weighted_sum.0);
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(expert_out_buf), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(&route_buf), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        let mut hidden_rows = hidden as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut hidden_rows as *mut u32 as *mut _).unwrap(),
            4,
            3,
        );
        let mut n_experts = experts.len() as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_experts as *mut u32 as *mut _).unwrap(),
            4,
            4,
        );
        let mut n_tokens = 1u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_tokens as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
    }
    const SUM_TG: usize = 256;
    dispatch_counted(
        encoder,
        MTLSize {
            width: hidden.div_ceil(SUM_TG),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: SUM_TG,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

fn launch_q4_0_moe_topk_batched(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    experts: &[MoeExpertLaunch<'_>],
) -> Result<Vec<f32>, MetalError> {
    debug_assert!(!experts.is_empty() && experts.len() <= 8);
    let hidden = experts[0].down.rows;
    let ffn = experts[0].gate.rows;

    let act_buf = device
        .newBufferWithLength_options(
            experts.len() * ffn * 4,
            MTLResourceOptions::StorageModeShared,
        )
        .ok_or(MetalError::BufferAllocFailed)?;
    let expert_out_buf = device
        .newBufferWithLength_options(
            experts.len() * hidden * 4,
            MTLResourceOptions::StorageModeShared,
        )
        .ok_or(MetalError::BufferAllocFailed)?;
    let out_buf = device
        .newBufferWithLength_options(hidden * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    encode_q4_0_moe_topk(
        &encoder,
        device,
        x_buf,
        experts,
        &act_buf,
        &expert_out_buf,
        &out_buf,
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let out_ptr = out_buf.contents();
    Ok(unsafe { std::slice::from_raw_parts(out_ptr.as_ptr() as *const f32, hidden).to_vec() })
}

/// Top-k MoE SwiGLU on Metal in **one** command buffer: upload `x` once,
/// run gate+up+SiLU×+down for every routed expert, weighted-accumulate
/// into a single output, one download. Cuts the ~8 serial CB waits/layer
/// (OLMoE) down to one — the main Metal MoE orchestration tax vs llama.
pub fn launch_moe_topk_swiglu(
    x: &[f32],
    experts: &[MoeExpertLaunch<'_>],
) -> Result<Vec<f32>, MetalError> {
    if experts.is_empty() {
        return Ok(Vec::new());
    }
    let hidden = experts[0].down.rows;
    let ffn = experts[0].gate.rows;
    for ex in experts {
        assert_eq!(ex.gate.rows, ffn);
        assert_eq!(ex.up.rows, ffn);
        assert_eq!(ex.down.rows, hidden);
        let n_blocks = ex.gate.row_bytes / ex.gate.block_bytes;
        assert_eq!(x.len(), n_blocks * ex.gate.block_elems);
        assert_eq!(
            ex.down.row_bytes / ex.down.block_bytes * ex.down.block_elems,
            ffn
        );
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let x_buf = crate::resident_act::upload_or_reuse(device, x)?;

    let q4_0_batched = experts.len() <= 8
        && experts.iter().all(|ex| {
            ex.gate.fn_name == "q4_0_matvec"
                && ex.up.fn_name == "q4_0_matvec"
                && ex.down.fn_name == "q4_0_matvec"
                && ex.gate.block_bytes == 18
                && ex.up.block_bytes == 18
                && ex.down.block_bytes == 18
                && ex.gate.block_elems == 32
                && ex.up.block_elems == 32
                && ex.down.block_elems == 32
                && ex.gate.row_bytes == experts[0].gate.row_bytes
                && ex.up.row_bytes == experts[0].up.row_bytes
                && ex.down.row_bytes == experts[0].down.row_bytes
        });
    if q4_0_batched {
        return launch_q4_0_moe_topk_batched(device, queue, &x_buf, experts);
    }

    // Per-expert scratch so dispatches do not false-share one gate/up/act
    // buffer (experts are independent — serial reuse forced full barriers).
    let mut gate_bufs = Vec::with_capacity(experts.len());
    let mut up_bufs = Vec::with_capacity(experts.len());
    let mut act_bufs = Vec::with_capacity(experts.len());
    let mut down_bufs = Vec::with_capacity(experts.len());
    for _ in experts {
        gate_bufs.push(
            device
                .newBufferWithLength_options(ffn * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        );
        up_bufs.push(
            device
                .newBufferWithLength_options(ffn * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        );
        act_bufs.push(
            device
                .newBufferWithLength_options(ffn * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        );
        down_bufs.push(
            device
                .newBufferWithLength_options(hidden * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        );
    }
    // Accumulator must start at zero (newBuffer contents are undefined).
    let mut zeros = vec![0f32; hidden];
    let out_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(zeros.as_mut_ptr() as *mut _).unwrap(),
            hidden * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;

    let mut weight_bufs = Vec::with_capacity(experts.len() * 3);
    for ex in experts {
        weight_bufs.push(resident_weight_buffer(device, ex.gate.weights)?);
        weight_bufs.push(resident_weight_buffer(device, ex.up.weights)?);
        weight_bufs.push(resident_weight_buffer(device, ex.down.weights)?);
    }

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    // Phase all gates, then ups, then silu, then downs, then axpy — same
    // dependency order as sequential, but no buffer reuse hazards between
    // experts so the GPU can overlap independent dispatches.
    for (i, ex) in experts.iter().enumerate() {
        encode_matvec(
            &encoder,
            device,
            &ex.gate,
            &weight_bufs[i * 3],
            &x_buf,
            &gate_bufs[i],
        )?;
    }
    for (i, ex) in experts.iter().enumerate() {
        encode_matvec(
            &encoder,
            device,
            &ex.up,
            &weight_bufs[i * 3 + 1],
            &x_buf,
            &up_bufs[i],
        )?;
    }
    for (i, _) in experts.iter().enumerate() {
        crate::elem::encode_silu_mul(
            &encoder,
            device,
            &gate_bufs[i],
            &up_bufs[i],
            &act_bufs[i],
            ffn as u32,
        )?;
    }
    for (i, ex) in experts.iter().enumerate() {
        encode_matvec(
            &encoder,
            device,
            &ex.down,
            &weight_bufs[i * 3 + 2],
            &act_bufs[i],
            &down_bufs[i],
        )?;
    }
    for (i, ex) in experts.iter().enumerate() {
        crate::elem::encode_axpy(
            &encoder,
            device,
            &out_buf,
            &down_bufs[i],
            ex.weight,
            hidden as u32,
        )?;
    }
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let out_ptr = out_buf.contents();
    Ok(unsafe { std::slice::from_raw_parts(out_ptr.as_ptr() as *const f32, hidden).to_vec() })
}
