//! A routed layer in its parts: the router's choice ([`encode_route`]), the
//! chosen experts' products ([`encode_routed_products`]) and their weighted
//! sum. A resident layer encodes the three in a row
//! ([`encode_moe_prefill_ffn`]); a streamed one can stop between them
//! (`crate::deepseek4`).

use super::*;
use crate::bind::At;
use crate::glu::GluMetal;

/// A batch's choice: `[n_tokens, top_k]` experts, and their weights.
#[derive(Clone, Copy)]
pub(crate) struct Routes<'a> {
    pub(crate) ids: IdsBinding<'a>,
    pub(crate) weights: At<'a>,
}

/// The encoder a layer goes into, with what orders and times its parts.
pub(crate) struct Pass<'e> {
    pub(crate) encoder: &'e mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pub(crate) spans: &'e mut crate::kernel_timing::SpanClock,
    pub(crate) cmd_buf: &'e ProtocolObject<dyn MTLCommandBuffer>,
    pub(crate) mrs: &'e mut crate::mem_ranges::MemRanges,
    pub(crate) device: &'e Retained<ProtocolObject<dyn MTLDevice>>,
}

impl Pass<'_> {
    fn span(&mut self, label: &'static str) -> Result<(), MetalError> {
        self.spans.span(self.cmd_buf, self.encoder, label)
    }
}

/// This thread's scratch for `n_tokens` of `moe`, held apart from the cell
/// it lives in.
pub(crate) fn routed_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    moe: &PrefillMoeMetal<'_>,
    n_tokens: usize,
) -> Result<MoePrefillScratch, MetalError> {
    let p = &moe.packed;
    moe_prefill_scratch_ex(
        device,
        n_tokens,
        n_tokens * moe.top_k,
        p.ffn_rows,
        p.hidden_rows,
        p.n_experts.max(moe.n_router_experts()),
        moe.top_k,
    )?;
    let held = TL_MOE_PREFILL.with(|cell| cell.borrow().clone());
    held.ok_or(MetalError::CommandFailed)
}

/// The router over `n_tokens` rows of `x`, and its choice into `routes`,
/// where the experts are already if the gate has them given.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_route(
    pass: &mut Pass<'_>,
    moe: &PrefillMoeMetal<'_>,
    router_w: &ResidentWeightBuffer,
    oai: Option<&crate::moe_oai::MoeOaiResident>,
    x: &ProtocolObject<dyn MTLBuffer>,
    logits: &ProtocolObject<dyn MTLBuffer>,
    routes: Routes<'_>,
    n_tokens: usize,
) -> Result<(), MetalError> {
    let (n_router, top_k) = (moe.n_router_experts(), moe.top_k);
    pass.span("moe_router")?;
    let (enc, device) = (&**pass.encoder, pass.device);
    pass.mrs.begin_op(enc, &[x], &[logits]);
    // llama.cpp asks for f32 accumulation here in some graphs
    // (`ggml_prec_set_acc`), which ggml-metal does not read: the kernel is
    // its rule's, on half tiles above eight rows.
    encode_mul_mm_sg(enc, device, &moe.router, router_w, x, logits, n_tokens)?;
    pass.mrs.end_op(&[x], &[logits]);
    pass.span("moe_topk")?;
    let enc = &**pass.encoder;
    let written = [routes.ids.buf, routes.weights.buf];
    pass.mrs.begin_op(enc, &[logits], &written);
    match moe.gate {
        RouteGate::Softmax if routes.weights.off != 0 => {
            return Err(MetalError::Unsupported("softmax weights past a start"))
        }
        RouteGate::Softmax => encode_moe_topk_softmax_batch(
            enc,
            device,
            logits,
            routes.ids,
            routes.weights.buf,
            n_router as u32,
            top_k as u32,
            // gpt-oss's gating is a softmax over the winners alone
            // (`gpt_oss_route`), whatever the file's flag says.
            moe.renormalize || oai.is_some(),
            n_tokens as u32,
            // gpt-oss: `ffn_gate_inp.bias` on every token's logits.
            oai.map(|o| {
                let ties = crate::score_order::argsort_ties(device);
                (&*o.router_bias.buffer, ties)
            }),
        )?,
        RouteGate::Scored {
            func,
            selection_bias,
            sum,
            scale,
            ties,
            given,
        } => encode_moe_topk_score_batch(
            enc,
            device,
            logits,
            routes,
            n_router,
            top_k,
            n_tokens,
            selection_bias,
            sum,
            scale,
            func,
            given.is_some(),
            ties,
        )?,
    }
    pass.mrs.end_op(&[logits], &written);
    Ok(())
}

/// The experts of a layer as their products are taken.
pub(crate) struct Products<'a> {
    pub(crate) packed: &'a MoePackedQ4<'a>,
    /// Entries a token.
    pub(crate) top_k: usize,
    /// [`PrefillMoeMetal::act`].
    pub(crate) act: GluMetal,
    /// The batch they are part of, which decides the kernels.
    pub(crate) op: crate::few_row::IdOp,
}

impl<'a> Products<'a> {
    /// All of an `n_tokens` batch of `moe`.
    pub(crate) fn of(moe: &'a PrefillMoeMetal<'a>, n_tokens: usize) -> Self {
        Self {
            packed: &moe.packed,
            top_k: moe.top_k,
            act: moe.act,
            op: crate::few_row::IdOp {
                tokens: n_tokens,
                experts: moe.n_router_experts(),
            },
        }
    }

    fn paths(&self) -> IdPaths {
        IdPaths::of(self.packed, self.op)
    }

    /// Writes map0's lists for `ids`, which leave out a negative one, when
    /// some product takes the GEMM. Before the command buffer that reads
    /// them is committed, and with none in flight.
    pub(crate) fn list(&self, scratch: &MoePrefillScratch, ids: &[i32]) {
        if !self.paths().any_gemm() {
            return;
        }
        let n_tokens = ids.len() / self.top_k;
        let lists = moe_mm_id_map0(ids, n_tokens, self.top_k, self.packed.n_experts);
        write_mm_id_map0(&scratch.mm_id_tpe, &scratch.mm_id_ids, &lists, n_tokens);
    }
}

/// Which entries each matrix of the plane multiplies.
#[derive(Clone, Copy)]
pub(crate) struct PlaneSlots<'a> {
    /// Each entry's matrix in the plane: its expert, or a streamed one's
    /// slot.
    pub(crate) ids: IdsBinding<'a>,
    /// Each entry's expert, which the biases of gpt-oss go by.
    pub(crate) experts: IdsBinding<'a>,
    /// Whether map0's lists for `ids` are in the scratch already
    /// ([`Products::list`]). Otherwise the device makes them.
    pub(crate) listed: bool,
}

/// Every entry's expert output, `[n_tokens * top_k, hidden]`, into
/// `scratch.expert_out`: indexed gate and up, the activation, indexed down,
/// each matmul through the kernel [`crate::few_row::id_path`] names.
///
/// `x` is the f32 activation `[T, H]`, `x_half` room for it in halves, which
/// the GEMMs' input is staged in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_routed_products(
    pass: &mut Pass<'_>,
    of: &Products<'_>,
    bound: &MoePackedResident,
    oai: Option<&crate::moe_oai::MoeOaiResident>,
    x_f32: &ProtocolObject<dyn MTLBuffer>,
    x_half: &ProtocolObject<dyn MTLBuffer>,
    scratch: &MoePrefillScratch,
    plane: PlaneSlots<'_>,
    n_tokens: usize,
) -> Result<(), MetalError> {
    let (packed, top_k) = (of.packed, of.top_k);
    let (hidden, ffn) = (packed.hidden_rows, packed.ffn_rows);
    let n_slots = n_tokens * top_k;
    let paths = of.paths();
    let device = pass.device;
    let tpe = scratch.mm_id_tpe.as_ref();
    let mm_ids = scratch.mm_id_ids.as_ref();
    let gate_buf = scratch.gate.as_ref();
    let up_buf = scratch.up.as_ref();
    let half_slots = scratch.half_in.as_ref();
    let expert_out = scratch.expert_out.as_ref();
    let f32_slots = scratch.act.as_ref();
    let plane_ids = plane.ids.buf;

    if paths.any_gemm() && !plane.listed {
        pass.span("moe_id_map")?;
        let enc = &**pass.encoder;
        pass.mrs.begin_op(enc, &[plane_ids], &[tpe, mm_ids]);
        encode_moe_mm_id_map0(
            enc,
            device,
            plane.ids,
            tpe,
            mm_ids,
            packed.n_experts as u32,
            n_tokens as u32,
            top_k,
        )?;
        pass.mrs.end_op(&[plane_ids], &[tpe, mm_ids]);
    }
    let slots = IdSlots {
        n_tokens,
        top_k,
        ids: plane.ids,
        tiles: tpe,
        lists: mm_ids,
    };

    pass.span("moe_gate_up")?;
    let enc = &**pass.encoder;
    let mrs = &mut *pass.mrs;
    // Staged as half only for kernels whose tile is half.
    let half =
        |kinds: &[&str]| !f32_tiles::on() && kinds.iter().all(|k| mul_mm_id_f16_meta(k).is_some());
    let (x, feed) = match paths.gate_up {
        IdPath::Gemm if !half(&[packed.gate_kind, packed.up_kind]) => (x_f32, Feed::GemmF32(x_f32)),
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
    for (which, out) in [(Plane::Gate, gate_buf), (Plane::Up, up_buf)] {
        encode_id_plane(enc, device, packed, bound, which, feed, out, &slots)?;
    }
    mrs.end_op(&[x, plane_ids, mm_ids, tpe], &[gate_buf, up_buf]);
    pass.span("moe_act")?;
    let enc = &**pass.encoder;
    let mrs = &mut *pass.mrs;
    // SwiGLU straight into what `down` reads: half for the GEMM, the
    // staging convert folded in, and f32 for the matvec.
    // gpt-oss's clamped form takes the expert biases with it.
    let (act, down_feed) = match paths.down {
        IdPath::Gemm if !half(&[packed.down_kind]) => (f32_slots, Feed::GemmF32(f32_slots)),
        IdPath::Gemm => (half_slots, Feed::GemmHalf(half_slots)),
        IdPath::PerSlot => (f32_slots, Feed::PerSlot(f32_slots)),
    };
    let half = matches!(down_feed, Feed::GemmHalf(_));
    let experts = plane.experts;
    match oai {
        Some(oai) => {
            mrs.begin_op(enc, &[gate_buf, up_buf, experts.buf], &[act]);
            crate::moe_oai::encode_swiglu_oai_id(
                enc, device, oai, gate_buf, up_buf, experts, act, ffn, n_slots, half,
            )?;
            mrs.end_op(&[gate_buf, up_buf, experts.buf], &[act]);
        }
        None => {
            mrs.begin_op(enc, &[gate_buf, up_buf], &[act]);
            let n = (n_slots * ffn) as u32;
            crate::glu::encode_glu_act(enc, device, gate_buf, up_buf, act, n, of.act, half)?;
            mrs.end_op(&[gate_buf, up_buf], &[act]);
        }
    }
    pass.span("moe_down")?;
    let enc = &**pass.encoder;
    let mrs = &mut *pass.mrs;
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
        mrs.begin_op(enc, &[expert_out, experts.buf], &[expert_out]);
        crate::moe_oai::encode_add_id(
            enc,
            device,
            expert_out,
            experts,
            &oai.down_bias.buffer,
            hidden,
            n_slots,
        )?;
        mrs.end_op(&[expert_out, experts.buf], &[expert_out]);
    }
    Ok(())
}

/// Each token's `scratch.expert_out` rows by `weights`, summed in the
/// router's order into `out`, `[T, H]`.
pub(crate) fn encode_routed_sum(
    pass: &mut Pass<'_>,
    moe: &PrefillMoeMetal<'_>,
    scratch: &MoePrefillScratch,
    weights: At<'_>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_tokens: usize,
) -> Result<(), MetalError> {
    pass.span("moe_wsum")?;
    let enc = &**pass.encoder;
    let expert_out = scratch.expert_out.as_ref();
    pass.mrs.begin_op(enc, &[expert_out, weights.buf], &[out]);
    encode_moe_prefill_weighted_sum(
        enc,
        pass.device,
        expert_out,
        weights,
        out,
        moe.packed.hidden_rows as u32,
        moe.top_k as u32,
        n_tokens as u32,
    )?;
    pass.mrs.end_op(&[expert_out, weights.buf], &[out]);
    Ok(())
}

/// Routed-expert FFN for one layer of the fused prefill stack: GPU router
/// GEMM -> top-k -> the chosen experts -> weighted sum. Everything stays on
/// device, so a MoE layer costs the same *zero* extra command buffers a
/// dense layer does (llama.cpp `build_moe_ffn` shape).
///
/// `x_router` is the FFN-normed activation the router reads, kept f32
/// because top-k is tie-sensitive; `x_f32`, `[T, H]`, is what the experts
/// read, the same buffer but where they have a latent of their own;
/// `x_half` is scratch of `[T, H]` halves. `out` receives `[T, H]`.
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
    x_router: &ProtocolObject<dyn MTLBuffer>,
    x_f32: &ProtocolObject<dyn MTLBuffer>,
    x_half: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_tokens: usize,
) -> Result<(), MetalError> {
    let n_slots = n_tokens * moe.top_k;
    let scratch = routed_scratch(device, moe, n_tokens)?;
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
    // A streamed layer's map and the rewritten ids it produces. Held to
    // the end of this function; the command buffer retains them past it.
    let slot_map = match moe.experts_at {
        ExpertsAt::Held { .. } => {
            return Err(MetalError::Unsupported("experts whose slots are not named"))
        }
        ExpertsAt::Slots(map) => Some((
            crate::moe_slot_map::upload_u32(device, map)?,
            device
                .newBufferWithLength_options(n_slots * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        )),
        ExpertsAt::Index => None,
    };
    let reported = match &moe.report {
        Some(_) if given.is_some() => {
            return Err(MetalError::Unsupported("a report of experts the host gave"))
        }
        Some(slot) => Some(slot.buffer(device, n_slots)?),
        None => None,
    };
    let own = given.as_deref().or(reported.as_deref());
    let route_ids = own.unwrap_or(scratch.route_ids.as_ref());
    let routes = Routes {
        ids: IdsBinding::whole(route_ids),
        weights: At::of(&scratch.route_w),
    };
    let mut pass = Pass {
        encoder,
        spans,
        cmd_buf,
        mrs,
        device,
    };
    let logits = scratch.router_logits.as_ref();
    encode_route(
        &mut pass, moe, router_w, oai, x_router, logits, routes, n_tokens,
    )?;
    // The ids the id GEMMs bucket by: the router's own, or (streamed)
    // the slots those experts sit in. `route_ids` keeps the experts.
    let plane_ids: &ProtocolObject<dyn MTLBuffer> = match &slot_map {
        None => route_ids,
        Some((map, slots)) => {
            pass.span("moe_ids_to_slots")?;
            let enc = &**pass.encoder;
            pass.mrs.begin_op(enc, &[route_ids], &[slots]);
            crate::moe_slot_map::encode_ids_to_slots(enc, device, route_ids, map, slots, n_slots)?;
            pass.mrs.end_op(&[route_ids], &[slots]);
            slots
        }
    };
    let plane = PlaneSlots {
        ids: IdsBinding::whole(plane_ids),
        experts: IdsBinding::whole(route_ids),
        listed: false,
    };
    let products = Products::of(moe, n_tokens);
    encode_routed_products(
        &mut pass, &products, bound, oai, x_f32, x_half, &scratch, plane, n_tokens,
    )?;
    encode_routed_sum(&mut pass, moe, &scratch, routes.weights, out, n_tokens)
}

/// Row `i` of `x` through matrix `ids[i]` of `packed`, one output each, in a
/// command buffer of its own: part of the products of a wider batch `op`,
/// with the kernels that batch takes.
pub fn launch_routed_rows(
    x: &[f32],
    ids: &[i32],
    packed: &MoePackedQ4<'_>,
    act: GluMetal,
    op: crate::few_row::IdOp,
) -> Result<Vec<f32>, MetalError> {
    let (n, hidden) = (ids.len(), packed.hidden_rows);
    if n == 0 || x.len() != n * hidden || ids.iter().any(|&i| i as usize >= packed.n_experts) {
        return Err(MetalError::Unsupported("routed rows of another shape"));
    }
    let shared = shared_metal()?;
    let device = &shared.device;
    let of = Products {
        packed,
        top_k: 1,
        act,
        op,
    };
    moe_prefill_scratch(device, n, n, packed.ffn_rows, hidden, packed.n_experts)?;
    let scratch = TL_MOE_PREFILL.with(|cell| cell.borrow().clone());
    let scratch = scratch.ok_or(MetalError::CommandFailed)?;
    of.list(&scratch, ids);
    let bound = moe_packed_resident(device, packed)?;
    let (x_buf, ids_buf) = (
        crate::host_copy::upload(device, x)?,
        crate::host_copy::upload(device, ids)?,
    );
    let half = device
        .newBufferWithLength_options(n * hidden * 2, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let mut encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    let mut pass = Pass {
        encoder: &mut encoder,
        spans: &mut crate::kernel_timing::SpanClock::begin(device, 8),
        cmd_buf: &cmd_buf,
        mrs: &mut crate::mem_ranges::MemRanges::new(),
        device,
    };
    let plane = PlaneSlots {
        ids: IdsBinding::whole(&ids_buf),
        experts: IdsBinding::whole(&ids_buf),
        listed: true,
    };
    let encoded = encode_routed_products(
        &mut pass, &of, &bound, None, &x_buf, &half, &scratch, plane, n,
    );
    encoder.endEncoding();
    encoded?;
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    if cmd_buf.status() != objc2_metal::MTLCommandBufferStatus::Completed {
        return Err(MetalError::CommandFailed);
    }
    Ok(crate::host_copy::read(&scratch.expert_out, n * hidden))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::few_row::IdOp;

    /// A plane of more matrices than the device can list in one threadgroup,
    /// as a slab of thousands of slots is: experts far apart in it give the
    /// rows they give side by side in a small one, through the matvec and
    /// through the GEMM, whose lists the host writes.
    ///
    /// Sabotage: cut `experts` to 1024 in `Products::list`.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn an_expert_gives_its_rows_from_a_slab_of_thousands() {
        const D: usize = 64;
        const SLOTS: usize = 3000;
        // An exponent near 127 and 32 codes, a block.
        let stride = D * (D / 32 * 17);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as u8
        };
        let used: [i32; 5] = [2999, 0, 1024, 1023, 2047];
        let mut plane = || -> (Vec<u8>, Vec<u8>) {
            let mut large: Vec<u8> = (0..SLOTS * stride)
                .map(|i| if i % 17 == 0 { 0 } else { next() })
                .collect();
            let exponent = large.iter_mut().step_by(17);
            exponent
                .enumerate()
                .for_each(|(i, b)| *b = 124 + (i % 5) as u8);
            let row = |&e: &i32| large[e as usize * stride..][..stride].to_vec();
            let small = used.iter().flat_map(row).collect();
            (large, small)
        };
        let planes = [plane(), plane(), plane()];
        let packed = |large: bool| {
            let of = |i: usize| -> PlaneBytes<'_> {
                let (l, s) = &planes[i];
                if large { &l[..] } else { &s[..] }.into()
            };
            MoePackedQ4 {
                gate: of(0),
                up: of(1),
                down: of(2),
                gate_stride: stride,
                up_stride: stride,
                down_stride: stride,
                n_experts: if large { SLOTS } else { used.len() },
                ffn_rows: D,
                hidden_rows: D,
                gate_row_bytes: stride / D,
                up_row_bytes: stride / D,
                down_row_bytes: stride / D,
                gate_kind: "MXFP4",
                up_kind: "MXFP4",
                down_kind: "MXFP4",
                scales: Default::default(),
            }
        };
        let rows = 90;
        let x: Vec<f32> = (0..rows * D).map(|i| (i as f32 * 0.37).sin()).collect();
        let near: Vec<i32> = (0..rows as i32).map(|i| i * i % 5).collect();
        let far: Vec<i32> = near.iter().map(|&i| used[i as usize]).collect();
        for (tokens, path) in [(4, IdPath::PerSlot), (90, IdPath::Gemm)] {
            let op = IdOp {
                tokens,
                experts: 256,
            };
            assert_eq!(IdPaths::of(&packed(true), op).down, path);
            let run = |ids: &[i32], large| {
                launch_routed_rows(&x, ids, &packed(large), GluMetal::Clamped(10.0), op).unwrap()
            };
            let (got, want) = (run(&far, true), run(&near, false));
            assert!(
                want.iter().any(|v| v.abs() > 1e-3),
                "a zero compares nothing"
            );
            assert_eq!(got, want, "{path:?}");
        }
    }
}
