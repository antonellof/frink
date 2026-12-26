//! Encoding and launching the experts of a prefill.

use super::*;

/// Encode packed-id Q4_0 MoE: optional gate∥up → silu_mul → down_id → sum.
///
/// Set `gate_up_done=true` when [`encode_q4_0_moe_gate_up_id`] already ran
/// in a prior Concurrent encoder window (MoE stack on Host B).
/// `n_tokens=1` is decode; prefill passes `T`.
/// When `residual_into_out` and `n_tokens==1`, the final sum does
/// `out += weighted` (decode residual fuse); otherwise `out = weighted`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4_0_moe_id(
    encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    spans: &mut crate::kernel_timing::SpanClock,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    packed: &MoePackedQ4<'_>,
    ids: IdsBinding<'_>,
    route: &ProtocolObject<dyn MTLBuffer>,
    gate_buf: &ProtocolObject<dyn MTLBuffer>,
    up_buf: &ProtocolObject<dyn MTLBuffer>,
    act_buf: &ProtocolObject<dyn MTLBuffer>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    top_k: u32,
    n_tokens: u32,
    residual_into_out: bool,
    gate_up_done: bool,
    oai: Option<&crate::moe_oai::MoeOaiResident>,
) -> Result<(), MetalError> {
    assert_eq!(packed.gate_stride, packed.up_stride);
    assert!(n_tokens >= 1);
    assert!(top_k >= 1);
    let bound = moe_packed_resident(device, packed)?;
    let down_w = &bound.down;
    let n_slots = (n_tokens as usize) * (top_k as usize);

    if !gate_up_done {
        encode_q4_0_moe_gate_up_id(
            encoder, device, x_buf, packed, ids, gate_buf, up_buf, top_k, n_tokens,
        )?;
        memory_barrier_resources(encoder, &[gate_buf, up_buf]);
    }
    let act_label = if oai.is_some() {
        "swiglu_oai"
    } else {
        "silu_mul"
    };
    spans.span(cmd_buf, encoder, act_label)?;
    match oai {
        // gpt-oss: the expert gate/up biases and the clamped SwiGLU.
        Some(oai) => crate::moe_oai::encode_swiglu_oai_id(
            encoder,
            device,
            oai,
            gate_buf,
            up_buf,
            ids,
            act_buf,
            packed.ffn_rows,
            n_slots,
            false,
        )?,
        None => crate::elem::encode_silu_mul(
            encoder,
            device,
            gate_buf,
            up_buf,
            act_buf,
            (n_slots * packed.ffn_rows) as u32,
        )?,
    }
    memory_barrier_resources(encoder, &[act_buf]);

    let weighted_sum = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "moe_weighted_sum")?;

    let down_blocks = moe_row_blocks(packed.down_row_bytes, packed.down_kind)?;
    spans.span(cmd_buf, encoder, "down_id")?;
    encode_moe_down_id(
        encoder,
        device,
        packed.down_kind,
        down_w,
        act_buf,
        expert_out_buf,
        ids,
        packed.down_row_bytes as u32,
        down_blocks,
        packed.hidden_rows as u32,
        packed.ffn_rows as u32,
        top_k,
        packed.down_stride as u32,
        n_tokens,
        n_slots,
    )?;
    memory_barrier_resources(encoder, &[expert_out_buf]);
    // One token's sum takes `down`'s expert bias itself; a batch adds it
    // in its own pass first.
    let fused_residual = residual_into_out && n_tokens == 1;
    if let Some(oai) = oai.filter(|_| !fused_residual) {
        // `down`'s expert bias, before the routing weights scale it.
        spans.span(cmd_buf, encoder, "add_id")?;
        crate::moe_oai::encode_add_id(
            encoder,
            device,
            expert_out_buf,
            ids,
            &oai.down_bias.buffer,
            packed.hidden_rows,
            n_slots,
        )?;
        memory_barrier_resources(encoder, &[expert_out_buf]);
    }

    const SUM_TG: usize = 256;
    spans.span(cmd_buf, encoder, "weighted_sum")?;
    if fused_residual {
        encode_moe_weighted_sum_residual(
            encoder,
            device,
            expert_out_buf,
            route,
            out_buf,
            packed.hidden_rows,
            top_k,
            oai.map(|o| (ids, &*o.down_bias.buffer)),
        )?;
    } else {
        encoder.setComputePipelineState(&weighted_sum.0);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(expert_out_buf), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(route), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
            let mut hidden_rows = packed.hidden_rows as u32;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut hidden_rows as *mut u32 as *mut _).unwrap(),
                4,
                3,
            );
            let mut tk = top_k;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut tk as *mut u32 as *mut _).unwrap(),
                4,
                4,
            );
            let mut nt = n_tokens;
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut nt as *mut u32 as *mut _).unwrap(),
                4,
                5,
            );
        }
        let sum_elems = (n_tokens as usize) * packed.hidden_rows;
        dispatch_counted(
            encoder,
            MTLSize {
                width: sum_elems.div_ceil(SUM_TG),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: SUM_TG,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

/// One token's routed combine with the residual fused: `h += Σ_k
/// route[k] · expert_out[k]` over `top_k` slots of `hidden_rows`. With
/// `add_id` (the slots' expert ids and gpt-oss's `down` bias plane,
/// expert-major) each slot's bias is added before its weight scales it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_weighted_sum_residual(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    expert_out: &ProtocolObject<dyn MTLBuffer>,
    route: &ProtocolObject<dyn MTLBuffer>,
    h: &ProtocolObject<dyn MTLBuffer>,
    hidden_rows: usize,
    top_k: u32,
    add_id: Option<(IdsBinding<'_>, &ProtocolObject<dyn MTLBuffer>)>,
) -> Result<(), MetalError> {
    const SUM_TG: usize = 256;
    let name = if add_id.is_some() {
        "moe_weighted_sum_residual_add_id"
    } else {
        "moe_weighted_sum_residual"
    };
    let pipe = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, name)?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: every bound buffer outlives the command buffer (the
    // callers hold them to its wait); `setBytes` copies the locals.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(expert_out), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(route), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(h), 0, 2);
        if let Some((ids, bias)) = add_id {
            encoder.setBuffer_offset_atIndex(Some(ids.buf), ids.offset, 5);
            encoder.setBuffer_offset_atIndex(Some(bias), 0, 6);
        }
        for (idx, mut v) in [(3usize, hidden_rows as u32), (4, top_k)] {
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: hidden_rows.div_ceil(SUM_TG),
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

/// Whether the packed-id MoE matvec path (`mul_mv_id`) supports all
/// three planes. The one predicate the decoder's prefill and decode
/// fences and the decode stack's own check read.
pub fn moe_packed_mul_mv_id_supported(gate_kind: &str, up_kind: &str, down_kind: &str) -> bool {
    moe_matvec_id_dispatch(gate_kind).is_some()
        && moe_matvec_id_dispatch(up_kind).is_some()
        && moe_down_id_dispatch(down_kind).is_some()
}

/// The first of the three planes' kinds with no `mul_mv_id` kernel.
pub(crate) fn moe_packed_mul_mv_id_missing(
    gate_kind: &'static str,
    up_kind: &'static str,
    down_kind: &'static str,
) -> Option<&'static str> {
    if moe_matvec_id_dispatch(gate_kind).is_none() {
        Some(gate_kind)
    } else if moe_matvec_id_dispatch(up_kind).is_none() {
        Some(up_kind)
    } else if moe_down_id_dispatch(down_kind).is_none() {
        Some(down_kind)
    } else {
        None
    }
}

/// Prefill MoE FFN: packed-id experts over `n_tokens` positions in one CB.
/// `x_batch` is `[T, H]`, `ids`/`route` are `[T, top_k]` (host-routed).
///
/// `op` is the whole batch this launch is part of, which is what decides
/// each plane's kernel ([`crate::few_row::id_path`]): a streamed layer
/// runs one batch in several launches, all on the same kernels.
pub fn launch_moe_prefill_q4_0(
    x_batch: &[f32],
    n_tokens: usize,
    packed: &MoePackedQ4<'_>,
    ids: &[i32],
    route: &[f32],
    top_k: usize,
    op: crate::few_row::IdOp,
) -> Result<Vec<f32>, MetalError> {
    assert!(n_tokens > 0);
    assert!(top_k > 0 && top_k <= 8);
    assert_eq!(x_batch.len(), n_tokens * packed.hidden_rows);
    assert_eq!(ids.len(), n_tokens * top_k);
    assert_eq!(route.len(), n_tokens * top_k);
    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    let n_slots = n_tokens * top_k;
    let hidden = packed.hidden_rows;
    let ffn = packed.ffn_rows;
    assert!(op.tokens >= n_tokens, "a launch past its own batch");
    let paths = IdPaths::of(packed, op);

    let x_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(x_batch.as_ptr() as *mut _).unwrap(),
            x_batch.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;
    let mut ids_mut = ids.to_vec();
    let ids_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(ids_mut.as_mut_ptr() as *mut _).unwrap(),
            ids_mut.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;
    let mut route_mut = route.to_vec();
    let route_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(route_mut.as_mut_ptr() as *mut _).unwrap(),
            route_mut.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;
    moe_prefill_scratch(device, n_tokens, n_slots, ffn, hidden, packed.n_experts)?;

    let result = TL_MOE_PREFILL.with(|cell| {
        let scratch = cell.borrow();
        let scratch = scratch.as_ref().ok_or(MetalError::CommandFailed)?;
        let gate_buf = scratch.gate.as_ref();
        let up_buf = scratch.up.as_ref();
        let act_buf = scratch.act.as_ref();
        let expert_out_buf = scratch.expert_out.as_ref();
        let out_buf = scratch.out.as_ref();
        let mm_id_tpe_buf: &ProtocolObject<dyn MTLBuffer> = scratch.mm_id_tpe.as_ref();
        let mm_id_ids_buf: &ProtocolObject<dyn MTLBuffer> = scratch.mm_id_ids.as_ref();

        let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;

        // Resolve weights before opening an encoder: `?` past an open one
        // leaves it without `endEncoding`, which poisons the queue and
        // makes every later layer report a bare `CommandFailed`.
        let bound = moe_packed_resident(device, packed)?;
        if paths.any_gemm() {
            write_mm_id_map0(
                mm_id_tpe_buf,
                mm_id_ids_buf,
                &moe_mm_id_map0(ids, n_tokens, top_k, packed.n_experts),
                n_tokens,
            );
        }
        let slots = IdSlots {
            n_tokens,
            top_k,
            ids: &ids_buf,
            tiles: mm_id_tpe_buf,
            lists: mm_id_ids_buf,
        };
        fn feed(path: IdPath, x: &ProtocolObject<dyn MTLBuffer>) -> Feed<'_> {
            match path {
                IdPath::Gemm => Feed::GemmF32(x),
                IdPath::PerSlot => Feed::PerSlot(x),
            }
        }
        let gate_up = feed(paths.gate_up, &x_buf);

        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?;
        let enc_result = (|| {
            for (plane, out) in [(Plane::Gate, gate_buf), (Plane::Up, up_buf)] {
                encode_id_plane(
                    &encoder, device, packed, &bound, plane, gate_up, out, &slots,
                )?;
            }
            memory_barrier_resources(&encoder, &[gate_buf, up_buf]);
            crate::elem::encode_silu_mul(
                &encoder,
                device,
                gate_buf,
                up_buf,
                act_buf,
                (n_slots * ffn) as u32,
            )?;
            memory_barrier_resources(&encoder, &[act_buf]);
            encode_id_plane(
                &encoder,
                device,
                packed,
                &bound,
                Plane::Down,
                feed(paths.down, act_buf),
                expert_out_buf,
                &slots,
            )?;
            memory_barrier_resources(&encoder, &[expert_out_buf]);
            encode_moe_prefill_weighted_sum(
                &encoder,
                device,
                expert_out_buf,
                &route_buf,
                out_buf,
                hidden as u32,
                top_k as u32,
                n_tokens as u32,
            )
        })();
        encoder.endEncoding();
        enc_result?;
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);

        let ptr = out_buf.contents();
        Ok(unsafe {
            std::slice::from_raw_parts(ptr.as_ptr() as *const f32, n_tokens * hidden).to_vec()
        })
    })?;
    Ok(result)
}
