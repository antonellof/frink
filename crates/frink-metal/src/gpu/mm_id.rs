//! `mul_mm_id`: a batch through the experts its rows were routed to.

use super::*;
use frink_quant::tie_order::TieOrder;

/// MoE indexed simdgroup GEMM (`kernel_mul_mm_id_*`).
pub fn mul_mm_id_meta(kind: &str) -> Option<(&'static str, usize, usize)> {
    match kind {
        "F32" => Some(("f32_mul_mm_id", 128, 32)),
        // Widened to f32 at load.
        "BF16" => Some(("f32_bf16_mul_mm_id", 128, 32)),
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

/// [`mul_mm_id_meta`]'s entry over half activations, or `None` for a kind
/// whose tiles are bfloat (BF16, MXFP4, NVFP4): half activations would
/// lose what that tile keeps.
pub fn mul_mm_id_f16_meta(kind: &str) -> Option<(&'static str, usize, usize)> {
    mul_mm_id_meta(kind).and_then(|(base, bb, be)| {
        Some((
            match base {
                "f32_mul_mm_id" => "f32_mul_mm_id_f16",
                "q4_k_mul_mm_id" => "q4_k_mul_mm_id_f16",
                "q8_0_mul_mm_id" => "q8_0_mul_mm_id_f16",
                "q4_0_mul_mm_id" => "q4_0_mul_mm_id_f16",
                "q5_0_mul_mm_id" => "q5_0_mul_mm_id_f16",
                "q2_k_mul_mm_id" => "q2_k_mul_mm_id_f16",
                "q3_k_mul_mm_id" => "q3_k_mul_mm_id_f16",
                "iq4_nl_mul_mm_id" => "iq4_nl_mul_mm_id_f16",
                "q5_k_mul_mm_id" => "q5_k_mul_mm_id_f16",
                "q6_k_mul_mm_id" => "q6_k_mul_mm_id_f16",
                "iq4_xs_mul_mm_id" => "iq4_xs_mul_mm_id_f16",
                _ => return crate::gen_kinds::f16_fn(base).map(|f| (f, bb, be)),
            },
            bb,
            be,
        ))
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
        1 => Some("moe_mm_id_map0_ne20_1"),
        2 => Some("moe_mm_id_map0_ne20_2"),
        4 => Some("moe_mm_id_map0_ne20_4"),
        6 => Some("moe_mm_id_map0_ne20_6"),
        8 => Some("moe_mm_id_map0_ne20_8"),
        10 => Some("moe_mm_id_map0_ne20_10"),
        _ => None,
    }
}

/// Whether [`encode_moe_mm_id_map0`] lists the slots of `top_k` experts a
/// token, for a model that says how many. One a token is left out: nothing
/// but ZAYA1 (`crate::zaya1`), which takes no other number, was held to
/// ggml-metal's answers with it.
pub(crate) fn routed_gemm_lists(top_k: usize) -> bool {
    top_k > 1 && moe_mm_id_map0_fn(top_k).is_some()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_mm_id_map0(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    route_ids: IdsBinding<'_>,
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
        enc.setBuffer_offset_atIndex(Some(route_ids.buf), route_ids.offset, 0);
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

/// What `moe_take_best` needs to have a score left at every call and a bit
/// for each: no more experts taken than there are, and no more of them than
/// llama.cpp's `LLAMA_MAX_EXPERTS`. The loader refuses both
/// (`frink_models::expert_counts`).
fn topk_fits(n: usize, k: usize) -> Result<(), MetalError> {
    if k > n {
        return Err(MetalError::Unsupported("more experts taken than there are"));
    }
    if n > 1024 {
        return Err(MetalError::Unsupported(
            "a router over more than 1024 experts",
        ));
    }
    Ok(())
}

/// Batched softmax top-k routing within [`topk_fits`], one simdgroup per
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
    // gpt-oss's router bias, `[n]`, added to every token's logits, which
    // then rank the experts, equal ones in this order. A plain softmax is
    // fused by ggml-metal and takes the lowest index.
    bias: Option<(&ProtocolObject<dyn MTLBuffer>, TieOrder)>,
) -> Result<(), MetalError> {
    topk_fits(n as usize, k as usize)?;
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
        if let Some((b, ties)) = bias {
            enc.setBuffer_offset_atIndex(Some(b), 0, 7);
            crate::score_order::bind_ties(enc, ties, n as usize, 8)?;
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
        // Metal takes threadgroup memory in multiples of 16 bytes.
        enc.setThreadgroupMemoryLength_atIndex((n as usize * 4).next_multiple_of(16), 0);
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
/// `sum` is what the weights are divided by, and
/// with `given` the experts are in `routes.ids` already.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_topk_score_batch(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    logits: &ProtocolObject<dyn MTLBuffer>,
    routes: Routes<'_>,
    n: usize,
    k: usize,
    n_tokens: usize,
    selection_bias: Option<&Arc<[f32]>>,
    sum: ScoreSum,
    scale: f32,
    func: ScoreFunc,
    given: bool,
    ties: TieOrder,
) -> Result<(), MetalError> {
    use crate::bind::{bind, size, u, At};
    if !given {
        topk_fits(n, k)?;
    }
    let pipe = ensure_pipeline(device, Q4_0_MOE_TOPK_KERNEL_SRC, "moe_topk_score_batch")?;
    enc.setComputePipelineState(&pipe.0);
    let bias = match selection_bias {
        Some(b) => Some(resident_f32_shared(device, b)?),
        None => None,
    };
    let ids = At {
        buf: routes.ids.buf,
        off: routes.ids.offset,
    };
    let (divide, by) = match sum {
        ScoreSum::Off => (0, 0.0),
        ScoreSum::AtLeast(least) => (1, least),
        ScoreSum::Plus(eps) => (2, eps),
    };
    bind(
        enc,
        &[At::of(logits), ids, routes.weights],
        &[u(n), u(k), u(divide), u(n_tokens)],
    );
    let mut has_bias = u32::from(bias.is_some());
    let mut norm = [by, scale];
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
    let ties = if given { TieOrder::LowestIndex } else { ties };
    crate::score_order::bind_ties(enc, ties, n, 12)?;
    dispatch_counted(enc, size(n_tokens, 1), size(32, 1));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_prefill_weighted_sum(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    route: crate::bind::At<'_>,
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
        encoder.setBuffer_offset_atIndex(Some(route.buf), route.off, 1);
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
