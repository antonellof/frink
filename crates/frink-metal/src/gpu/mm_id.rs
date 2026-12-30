//! `mul_mm_id`: a batch through the experts its rows were routed to.

use super::*;

/// MoE indexed simdgroup GEMM (`kernel_mul_mm_id_*`).
pub fn mul_mm_id_meta(kind: &str) -> Option<(&'static str, usize, usize)> {
    match kind {
        "F32" => Some(("f32_mul_mm_id", 128, 32)),
        "Q4_K" => Some(("q4_k_mul_mm_id", 144, 256)),
        "Q8_0" => Some(("q8_0_mul_mm_id", 34, 32)),
        "Q4_0" => Some(("q4_0_mul_mm_id", 18, 32)),
        "Q5_0" => Some(("q5_0_mul_mm_id", 22, 32)),
        "Q2_K" => Some(("q2_k_mul_mm_id", 84, 256)),
        "Q3_K" => Some(("q3_k_mul_mm_id", 110, 256)),
        "IQ4_NL" => Some(("iq4_nl_mul_mm_id", 18, 32)),
        "MXFP4" => Some(("mxfp4_mul_mm_id", 17, 32)),
        "Q5_K" => Some(("q5_k_mul_mm_id", 176, 256)),
        "Q6_K" => Some(("q6_k_mul_mm_id", 210, 256)),
        "IQ4_XS" => Some(("iq4_xs_mul_mm_id", 136, 256)),
        _ => crate::gen_kinds::gemm_meta(kind, true),
    }
}

pub fn mul_mm_id_f16_meta(kind: &str) -> Option<(&'static str, usize, usize)> {
    mul_mm_id_meta(kind).map(|(base, bb, be)| {
        (
            match base {
                "f32_mul_mm_id" => "f32_mul_mm_id_f16",
                "q4_k_mul_mm_id" => "q4_k_mul_mm_id_f16",
                "q8_0_mul_mm_id" => "q8_0_mul_mm_id_f16",
                "q4_0_mul_mm_id" => "q4_0_mul_mm_id_f16",
                "q5_0_mul_mm_id" => "q5_0_mul_mm_id_f16",
                "q2_k_mul_mm_id" => "q2_k_mul_mm_id_f16",
                "q3_k_mul_mm_id" => "q3_k_mul_mm_id_f16",
                "iq4_nl_mul_mm_id" => "iq4_nl_mul_mm_id_f16",
                "mxfp4_mul_mm_id" => "mxfp4_mul_mm_id_f16",
                "q5_k_mul_mm_id" => "q5_k_mul_mm_id_f16",
                "q6_k_mul_mm_id" => "q6_k_mul_mm_id_f16",
                "iq4_xs_mul_mm_id" => "iq4_xs_mul_mm_id_f16",
                _ => crate::gen_kinds::f16_fn(base).unwrap_or(base),
            },
            bb,
            be,
        )
    })
}

/// Upper bound on the work tiles of a `mul_mm_id` over `n_slots`
/// (token, expert) entries and `n_experts` experts: the full 32-entry
/// tiles plus at most one partial tile per expert (llama
/// `ggml_metal_op_mul_mat_id_max_tiles`). The grid's width.
pub(crate) fn mm_id_max_tiles(n_slots: usize, n_experts: usize) -> usize {
    let tiles = n_slots.div_ceil(32) + n_experts.min(n_slots).saturating_sub(1);
    n_slots.min(tiles).max(1)
}

/// u32s of a tile-descriptor buffer for [`mm_id_max_tiles`] tiles.
pub(crate) fn mm_id_tpe_words(n_slots: usize, n_experts: usize) -> usize {
    1 + 3 * mm_id_max_tiles(n_slots, n_experts)
}

/// The tile descriptors `moe_mm_id_map0` writes, from each expert's
/// entry count: `[n_tiles, (expert, first entry, entries) per tile]`.
pub(crate) fn mm_id_tiles(counts: &[u32]) -> Vec<u32> {
    let mut out = vec![0u32];
    for (e, &n) in counts.iter().enumerate() {
        for k in (0..n).step_by(32) {
            out.extend_from_slice(&[e as u32, k, (n - k).min(32)]);
            out[0] += 1;
        }
    }
    out
}

pub(super) fn moe_mm_id_map0_fn(top_k: usize) -> Option<&'static str> {
    match top_k {
        2 => Some("moe_mm_id_map0_ne20_2"),
        4 => Some("moe_mm_id_map0_ne20_4"),
        6 => Some("moe_mm_id_map0_ne20_6"),
        8 => Some("moe_mm_id_map0_ne20_8"),
        10 => Some("moe_mm_id_map0_ne20_10"),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_mm_id_map0(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    route_ids: &ProtocolObject<dyn MTLBuffer>,
    tpe_buf: &ProtocolObject<dyn MTLBuffer>,
    mm_ids_buf: &ProtocolObject<dyn MTLBuffer>,
    n_experts: u32,
    n_tokens: u32,
    top_k: usize,
) -> Result<(), MetalError> {
    let fn_name = moe_mm_id_map0_fn(top_k).ok_or(MetalError::CommandFailed)?;
    let pipeline = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, fn_name)?;
    let smem = (n_experts as usize) * top_k * 2;
    enc.setComputePipelineState(&pipeline.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(route_ids), 0, 0);
        enc.setBuffer_offset_atIndex(Some(tpe_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(mm_ids_buf), 0, 2);
        let mut nt = n_tokens;
        enc.setBytes_length_atIndex(NonNull::new(&mut nt as *mut u32 as *mut _).unwrap(), 4, 3);
        enc.setThreadgroupMemoryLength_atIndex(smem, 0);
        enc.setThreadgroupMemoryLength_atIndex((n_experts as usize) * 4, 1);
    }
    dispatch_counted(
        enc,
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: n_experts as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// [`encode_mul_mm_id`] and its half-activation twin.
pub(crate) type EncodeMulMmId = fn(
    &ProtocolObject<dyn MTLComputeCommandEncoder>,
    &Retained<ProtocolObject<dyn MTLDevice>>,
    &'static str,
    &ResidentWeightBuffer,
    u32,
    &ProtocolObject<dyn MTLBuffer>,
    &ProtocolObject<dyn MTLBuffer>,
    &ProtocolObject<dyn MTLBuffer>,
    &ProtocolObject<dyn MTLBuffer>,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
) -> Result<(), MetalError>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mul_mm_id_f16(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    fn_name: &'static str,
    w: &ResidentWeightBuffer,
    expert_stride: u32,
    x_h: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    ids_buf: &ProtocolObject<dyn MTLBuffer>,
    tpe_buf: &ProtocolObject<dyn MTLBuffer>,
    n_experts: u32,
    n_tokens: u32,
    top_k: u32,
    rows: u32,
    cols: u32,
    row_bytes: u32,
    src1_per_slot: u32,
) -> Result<(), MetalError> {
    let pipeline = ensure_pipeline(device, *K_QUANT_MUL_MM_SG_KERNEL_SRC, fn_name)?;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x_h), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        enc.setBuffer_offset_atIndex(Some(ids_buf), 0, 3);
        enc.setBuffer_offset_atIndex(Some(tpe_buf), 0, 4);
        for (idx, mut v) in [
            (5usize, rows),
            (6, cols),
            (7, top_k),
            (8, n_tokens),
            (9, row_bytes),
            (10, expert_stride),
            (11, src1_per_slot),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex(f32_tiles::smem(8192), 0);
        dispatch_counted(
            enc,
            MTLSize {
                width: mm_id_max_tiles(n_tokens as usize * top_k as usize, n_experts as usize),
                height: (rows as usize).div_ceil(64),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}

/// Tokens and experts per simdgroup of the production router kernel
/// (`moe_router_mm_f32`'s `<RT, RE>`).
pub(super) const ROUTER_TILE: (usize, usize) = (4, 8);

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_router_mm_f32(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    router_w: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    logits_buf: &ProtocolObject<dyn MTLBuffer>,
    hidden: u32,
    n_experts: u32,
    n_tokens: u32,
) -> Result<(), MetalError> {
    encode_moe_router_tiled(
        enc,
        device,
        ("moe_router_mm_f32", ROUTER_TILE),
        (&router_w.buffer, router_w.weight_offset),
        x_buf,
        logits_buf,
        hidden,
        n_experts,
        n_tokens,
    )
}

/// The router kernel `name`, whose simdgroup covers `(tokens, experts)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_moe_router_tiled(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    (name, (rt, re)): (&'static str, (usize, usize)),
    (router_w, router_off): (&ProtocolObject<dyn MTLBuffer>, usize),
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    logits_buf: &ProtocolObject<dyn MTLBuffer>,
    hidden: u32,
    n_experts: u32,
    n_tokens: u32,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(router_w), router_off, 0);
        enc.setBuffer_offset_atIndex(Some(x_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(logits_buf), 0, 2);
        for (idx, mut v) in [(3usize, hidden), (4, n_experts), (5, n_tokens)] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
    }
    dispatch_counted(
        enc,
        MTLSize {
            width: (n_experts as usize).div_ceil(re),
            height: (n_tokens as usize).div_ceil(rt),
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Batched softmax top-k routing (`n ≤ 256`, `k ≤ 8`), one simdgroup per
/// token. Writes `ids [n_tokens, k]` and `weights [n_tokens, k]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_topk_softmax_batch(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    logits: &ProtocolObject<dyn MTLBuffer>,
    ids: IdsBinding<'_>,
    weights: &ProtocolObject<dyn MTLBuffer>,
    n: u32,
    k: u32,
    renormalize: bool,
    n_tokens: u32,
    // gpt-oss's router bias, `[n]`, added to every token's logits.
    bias: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    let name = if bias.is_some() {
        "moe_topk_softmax_bias_batch"
    } else {
        "moe_topk_softmax_batch"
    };
    let pipe = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(logits), 0, 0);
        enc.setBuffer_offset_atIndex(Some(ids.buf), ids.offset, 1);
        enc.setBuffer_offset_atIndex(Some(weights), 0, 2);
        if let Some(b) = bias {
            enc.setBuffer_offset_atIndex(Some(b), 0, 7);
        }
        for (idx, mut v) in [
            (3usize, n),
            (4, k),
            (5, u32::from(renormalize)),
            (6, n_tokens),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex((n as usize) * 4, 0);
    }
    dispatch_counted(
        enc,
        MTLSize {
            width: n_tokens as usize,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// [`encode_moe_topk_softmax_batch`] for [`RouteGate::Scored`]:
/// `least_sum` is `Some` where the weights are divided by their sum, and
/// with `given` the experts are in `ids` already.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_topk_score_batch(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    logits: &ProtocolObject<dyn MTLBuffer>,
    ids: &ProtocolObject<dyn MTLBuffer>,
    weights: &ProtocolObject<dyn MTLBuffer>,
    n: usize,
    k: usize,
    n_tokens: usize,
    selection_bias: Option<&Arc<[f32]>>,
    least_sum: Option<f32>,
    scale: f32,
    func: ScoreFunc,
    given: bool,
) -> Result<(), MetalError> {
    use crate::bind::{bind, size, u, At};
    let pipe = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "moe_topk_score_batch")?;
    enc.setComputePipelineState(&pipe.0);
    let bias = match selection_bias {
        Some(b) => Some(resident_f32_shared(device, b)?),
        None => None,
    };
    bind(
        enc,
        &[At::of(logits), At::of(ids), At::of(weights)],
        &[u(n), u(k), u(usize::from(least_sum.is_some())), u(n_tokens)],
    );
    let mut has_bias = u32::from(bias.is_some());
    let mut norm = [least_sum.unwrap_or(0.0), scale];
    let mut how = [func as u32, u32::from(given)];
    // SAFETY: arguments bound as `crate::host_copy` says; with no bias the
    // logits stand in for it, which the kernel then never reads.
    unsafe {
        let b = bias.as_ref().map_or(logits, |b| &*b.buffer);
        enc.setBuffer_offset_atIndex(Some(b), 0, 7);
        enc.setBytes_length_atIndex(NonNull::from(&mut has_bias).cast(), 4, 8);
        enc.setBytes_length_atIndex(NonNull::from(&mut norm).cast(), 8, 9);
        for (i, v) in how.iter_mut().enumerate() {
            enc.setBytes_length_atIndex(NonNull::from(v).cast(), 4, 10 + i);
        }
        enc.setThreadgroupMemoryLength_atIndex((n * 4).next_multiple_of(16), 0);
    }
    dispatch_counted(enc, size(n_tokens, 1), size(32, 1));
    Ok(())
}

/// Routed-expert FFN for one layer of the fused prefill stack: GPU router
/// GEMM → top-k softmax → indexed gate/up matmul → SiLU mul → indexed
/// down matmul → weighted sum, each matmul through the kernel
/// [`crate::few_row::id_path`] names. Everything stays on device, so
/// a MoE layer costs the same *zero* extra command buffers a dense layer
/// does (llama.cpp `build_moe_ffn` shape).
///
/// `x_f32` is the FFN-normed activation `[T, H]` (router input, kept f32
/// because top-k is tie-sensitive, and what the expert matvecs read);
/// `x_half` is scratch of `[T, H]` halves the expert GEMMs' input is
/// staged in. `out` receives `[T, H]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_prefill_ffn(
    encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    spans: &mut crate::kernel_timing::SpanClock,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    mrs: &mut crate::mem_ranges::MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    moe: &PrefillMoeMetal<'_>,
    bound: &MoePackedResident,
    router_w: &ResidentWeightBuffer,
    oai: Option<&crate::moe_oai::MoeOaiResident>,
    x_f32: &ProtocolObject<dyn MTLBuffer>,
    x_half: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_tokens: usize,
) -> Result<(), MetalError> {
    let packed = &moe.packed;
    let top_k = moe.top_k;
    // The router chooses among `n_router` experts; the id GEMMs index a
    // plane of `n_experts` entries. The same number for a resident
    // layer; the slot count of the store's slab for a streamed one.
    let n_router = moe.n_router_experts();
    let n_experts = packed.n_experts;
    let hidden = packed.hidden_rows;
    let ffn = packed.ffn_rows;
    let n_slots = n_tokens * top_k;

    let paths = IdPaths::of(
        packed,
        crate::few_row::IdOp {
            tokens: n_tokens,
            experts: n_router,
        },
    );

    moe_prefill_scratch_ex(
        device,
        n_tokens,
        n_slots,
        ffn,
        hidden,
        n_experts.max(n_router),
        top_k,
    )?;
    // A streamed layer's map and the rewritten ids it produces. Held to
    // the end of this function; the command buffer retains them past it.
    let slot_map = match moe.expert_slots {
        Some(map) => Some((
            crate::moe_slot_map::upload_u32(device, map)?,
            device
                .newBufferWithLength_options(n_slots * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        )),
        None => None,
    };

    TL_MOE_PREFILL.with(|cell| {
        let scratch = cell.borrow();
        let scratch = scratch.as_ref().ok_or(MetalError::CommandFailed)?;
        let logits = scratch.router_logits.as_ref();
        // The scratch is every layer's: ids the host gives have a buffer of
        // their own, or the next layer's would be there before this one ran.
        let given = match moe.gate {
            RouteGate::Scored { given, .. } => given,
            RouteGate::Softmax => None,
        };
        if given.is_some_and(|ids| ids.len() != n_slots) {
            return Err(MetalError::Unsupported("experts given for another batch"));
        }
        let given = given
            .map(|ids| crate::host_copy::upload(device, ids))
            .transpose()?;
        let route_ids = given.as_deref().unwrap_or(scratch.route_ids.as_ref());
        let route_w = scratch.route_w.as_ref();
        let tpe = scratch.mm_id_tpe.as_ref();
        let mm_ids = scratch.mm_id_ids.as_ref();
        let gate_buf = scratch.gate.as_ref();
        let up_buf = scratch.up.as_ref();
        let half_slots = scratch.half_in.as_ref();
        let expert_out = scratch.expert_out.as_ref();
        let f32_slots = scratch.act.as_ref();

        spans.span(cmd_buf, encoder, "moe_router")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        mrs.begin_op(enc, &[x_f32], &[logits]);
        encode_moe_router_mm_f32(
            enc,
            device,
            router_w,
            x_f32,
            logits,
            hidden as u32,
            n_router as u32,
            n_tokens as u32,
        )?;
        mrs.end_op(&[x_f32], &[logits]);
        spans.span(cmd_buf, encoder, "moe_topk")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        mrs.begin_op(enc, &[logits], &[route_ids, route_w]);
        match moe.gate {
            RouteGate::Softmax => encode_moe_topk_softmax_batch(
                enc,
                device,
                logits,
                IdsBinding::whole(route_ids),
                route_w,
                n_router as u32,
                top_k as u32,
                // gpt-oss's gating is a softmax over the winners alone
                // (`gpt_oss_route`), whatever the file's flag says.
                moe.renormalize || oai.is_some(),
                n_tokens as u32,
                // gpt-oss: `ffn_gate_inp.bias` on every token's logits.
                oai.map(|o| &*o.router_bias.buffer),
            )?,
            RouteGate::Scored {
                func,
                selection_bias,
                least_sum,
                scale,
                given,
            } => encode_moe_topk_score_batch(
                enc,
                device,
                logits,
                route_ids,
                route_w,
                n_router,
                top_k,
                n_tokens,
                selection_bias,
                moe.renormalize.then_some(least_sum),
                scale,
                func,
                given.is_some(),
            )?,
        }
        mrs.end_op(&[logits], &[route_ids, route_w]);
        // The ids the id GEMMs bucket by: the router's own, or (streamed)
        // the slots those experts sit in. `route_ids` keeps the experts.
        let plane_ids: &ProtocolObject<dyn MTLBuffer> = match &slot_map {
            None => route_ids,
            Some((map, slots)) => {
                spans.span(cmd_buf, encoder, "moe_ids_to_slots")?;
                let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
                mrs.begin_op(enc, &[route_ids], &[slots]);
                crate::moe_slot_map::encode_ids_to_slots(
                    enc, device, route_ids, map, slots, n_slots,
                )?;
                mrs.end_op(&[route_ids], &[slots]);
                slots
            }
        };
        if paths.any_gemm() {
            spans.span(cmd_buf, encoder, "moe_id_map")?;
            let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
            mrs.begin_op(enc, &[plane_ids], &[tpe, mm_ids]);
            encode_moe_mm_id_map0(
                enc,
                device,
                plane_ids,
                tpe,
                mm_ids,
                n_experts as u32,
                n_tokens as u32,
                top_k,
            )?;
            mrs.end_op(&[plane_ids], &[tpe, mm_ids]);
        }
        let slots = IdSlots {
            n_tokens,
            top_k,
            ids: plane_ids,
            tiles: tpe,
            lists: mm_ids,
        };

        spans.span(cmd_buf, encoder, "moe_gate_up")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        let (x, feed) = match paths.gate_up {
            IdPath::Gemm if f32_tiles::on() => (x_f32, Feed::GemmF32(x_f32)),
            IdPath::Gemm => {
                mrs.begin_op(enc, &[x_f32], &[x_half]);
                let n = (n_tokens * hidden) as u32;
                crate::elem::encode_f32_to_f16(enc, device, x_f32, x_half, n)?;
                mrs.end_op(&[x_f32], &[x_half]);
                (x_half, Feed::GemmHalf(x_half))
            }
            IdPath::PerSlot => (x_f32, Feed::PerSlot(x_f32)),
        };
        mrs.begin_op(enc, &[x, plane_ids, mm_ids, tpe], &[gate_buf, up_buf]);
        encode_id_plane(
            enc,
            device,
            packed,
            bound,
            Plane::Gate,
            feed,
            gate_buf,
            &slots,
        )?;
        encode_id_plane(enc, device, packed, bound, Plane::Up, feed, up_buf, &slots)?;
        mrs.end_op(&[x, plane_ids, mm_ids, tpe], &[gate_buf, up_buf]);
        spans.span(cmd_buf, encoder, "moe_act")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        // SwiGLU straight into what `down` reads: half for the GEMM, the
        // staging convert folded in, and f32 for the matvec.
        // gpt-oss's clamped form takes the expert biases with it.
        let (act, down_feed) = match paths.down {
            IdPath::Gemm if f32_tiles::on() => (f32_slots, Feed::GemmF32(f32_slots)),
            IdPath::Gemm => (half_slots, Feed::GemmHalf(half_slots)),
            IdPath::PerSlot => (f32_slots, Feed::PerSlot(f32_slots)),
        };
        match oai {
            Some(oai) => {
                mrs.begin_op(enc, &[gate_buf, up_buf, route_ids], &[act]);
                crate::moe_oai::encode_swiglu_oai_id(
                    enc,
                    device,
                    oai,
                    gate_buf,
                    up_buf,
                    IdsBinding::whole(route_ids),
                    act,
                    ffn,
                    n_slots,
                    matches!(down_feed, Feed::GemmHalf(_)),
                )?;
                mrs.end_op(&[gate_buf, up_buf, route_ids], &[act]);
            }
            None => {
                mrs.begin_op(enc, &[gate_buf, up_buf], &[act]);
                let n = (n_slots * ffn) as u32;
                let half = matches!(down_feed, Feed::GemmHalf(_));
                crate::elem::encode_swiglu(enc, device, gate_buf, up_buf, act, n, moe.clamp, half)?;
                mrs.end_op(&[gate_buf, up_buf], &[act]);
            }
        }
        spans.span(cmd_buf, encoder, "moe_down")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        mrs.begin_op(enc, &[act, plane_ids, mm_ids, tpe], &[expert_out]);
        encode_id_plane(
            enc,
            device,
            packed,
            bound,
            Plane::Down,
            down_feed,
            expert_out,
            &slots,
        )?;
        mrs.end_op(&[act, plane_ids, mm_ids, tpe], &[expert_out]);
        if let Some(oai) = oai {
            // `down`'s expert bias, before the routing weights scale it.
            mrs.begin_op(enc, &[expert_out, route_ids], &[expert_out]);
            crate::moe_oai::encode_add_id(
                enc,
                device,
                expert_out,
                IdsBinding::whole(route_ids),
                &oai.down_bias.buffer,
                hidden,
                n_slots,
            )?;
            mrs.end_op(&[expert_out, route_ids], &[expert_out]);
        }
        spans.span(cmd_buf, encoder, "moe_wsum")?;
        let enc: &ProtocolObject<dyn MTLComputeCommandEncoder> = encoder;
        mrs.begin_op(enc, &[expert_out, route_w], &[out]);
        encode_moe_prefill_weighted_sum(
            enc,
            device,
            expert_out,
            route_w,
            out,
            hidden as u32,
            top_k as u32,
            n_tokens as u32,
        )?;
        mrs.end_op(&[expert_out, route_w], &[out]);
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_prefill_weighted_sum(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    route_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    hidden_rows: u32,
    top_k: u32,
    n_tokens: u32,
) -> Result<(), MetalError> {
    const SUM_TG: usize = 256;
    let weighted_sum = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "moe_weighted_sum")?;
    encoder.setComputePipelineState(&weighted_sum.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(expert_out_buf), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(route_buf), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        let mut hr = hidden_rows;
        encoder.setBytes_length_atIndex(NonNull::new(&mut hr as *mut u32 as *mut _).unwrap(), 4, 3);
        let mut tk = top_k;
        encoder.setBytes_length_atIndex(NonNull::new(&mut tk as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut nt = n_tokens;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nt as *mut u32 as *mut _).unwrap(), 4, 5);
    }
    let sum_elems = (n_tokens as usize) * (hidden_rows as usize);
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
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mul_mm_id(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    fn_name: &'static str,
    w: &ResidentWeightBuffer,
    expert_stride: u32,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    ids_buf: &ProtocolObject<dyn MTLBuffer>,
    tpe_buf: &ProtocolObject<dyn MTLBuffer>,
    n_experts: u32,
    n_tokens: u32,
    top_k: u32,
    rows: u32,
    cols: u32,
    row_bytes: u32,
    src1_per_slot: u32,
) -> Result<(), MetalError> {
    let pipeline = ensure_pipeline(device, *K_QUANT_MUL_MM_SG_KERNEL_SRC, fn_name)?;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        enc.setBuffer_offset_atIndex(Some(ids_buf), 0, 3);
        enc.setBuffer_offset_atIndex(Some(tpe_buf), 0, 4);
        for (idx, mut v) in [
            (5usize, rows),
            (6, cols),
            (7, top_k),
            (8, n_tokens),
            (9, row_bytes),
            (10, expert_stride),
            (11, src1_per_slot),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex(f32_tiles::smem(8192), 0);
        dispatch_counted(
            enc,
            MTLSize {
                width: mm_id_max_tiles(n_tokens as usize * top_k as usize, n_experts as usize),
                height: (rows as usize).div_ceil(64),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(())
}
