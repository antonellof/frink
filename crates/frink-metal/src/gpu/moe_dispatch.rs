//! What a mixture-of-experts dispatch takes, and its scratch.

use super::*;

/// One routed expert's launches + combine weight for [`launch_moe_topk_swiglu`].
pub struct MoeExpertLaunch<'a> {
    pub gate: MatvecLaunch<'a>,
    pub up: MatvecLaunch<'a>,
    pub down: MatvecLaunch<'a>,
    pub weight: f32,
}

impl MoeExpertLaunch<'_> {
    /// Whether a matrix of this expert has a [`MatvecLaunch::scale`],
    /// which the Q4_0 top-k kernels do not take.
    pub(crate) fn scaled(&self) -> bool {
        [&self.gate, &self.up, &self.down]
            .iter()
            .any(|m| m.scale.is_some())
    }
}

/// Contiguous packed expert tensors for llama-style `mul_mv_id` MoE.
#[derive(Clone, Copy)]
pub struct MoePackedQ4<'a> {
    pub gate: PlaneBytes<'a>,
    pub up: PlaneBytes<'a>,
    pub down: PlaneBytes<'a>,
    pub gate_stride: usize,
    pub up_stride: usize,
    pub down_stride: usize,
    pub n_experts: usize,
    pub ffn_rows: usize,
    pub hidden_rows: usize,
    pub gate_row_bytes: usize,
    /// One `up` row's bytes. Not `up_stride / ffn_rows`: a plane whose
    /// stride is a slab slot (gate, up and down of one expert) is wider
    /// than one matrix.
    pub up_row_bytes: usize,
    pub down_row_bytes: usize,
    pub gate_kind: &'static str,
    pub up_kind: &'static str,
    pub down_kind: &'static str,
    pub scales: PlaneScales<'a>,
}

impl MoePackedQ4<'_> {
    /// Whether both id kernels read all three planes' kinds.
    pub(crate) fn has_kernels(&self) -> bool {
        let kinds = [self.gate_kind, self.up_kind, self.down_kind];
        moe_packed_mul_mv_id_supported(kinds[0], kinds[1], kinds[2])
            && kinds.iter().all(|k| mul_mm_id_meta(k).is_some())
    }
}

/// What each expert's products are multiplied by (`<tensor>.scale`), one
/// value an expert of the plane, or `None` for a plane without scales.
/// At most [`crate::moe_matmul::MAX_SCALED_EXPERTS`].
#[derive(Clone, Copy, Default)]
pub struct PlaneScales<'a> {
    pub gate: Option<&'a [f32]>,
    pub up: Option<&'a [f32]>,
    pub down: Option<&'a [f32]>,
}

/// How a token's router logits choose and weigh its experts.
#[derive(Clone, Copy, Default)]
pub enum RouteGate<'a> {
    /// A softmax over the experts.
    #[default]
    Softmax,
    /// A score each, which a bias may choose by.
    Scored {
        func: ScoreFunc,
        /// `exp_probs_b`, `[n_experts]`: added to the score an expert is
        /// chosen by and not to its weight.
        selection_bias: Option<&'a std::sync::Arc<[f32]>>,
        /// What the chosen weights are divided by. This and not
        /// [`PrefillMoeMetal::renormalize`] says it for these.
        sum: ScoreSum,
        /// `expert_weights_scale`, 1 for none.
        scale: f32,
        /// Which of equal scores is taken: whether ggml-metal fuses this
        /// graph's router decides it (`frink_moe::RankedOn::router`).
        ties: frink_quant::tie_order::TieOrder,
        /// The batch's experts where the router does not choose them
        /// (`ffn_gate_tid2eid`), `[n_tokens][top_k]`: it weighs them alone.
        given: Option<&'a [i32]>,
    },
}

/// What [`RouteGate::Scored`] divides the chosen experts' scores by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScoreSum {
    Off,
    /// Their sum, or this where it is less.
    AtLeast(f32),
    /// Their sum and this.
    Plus(f32),
}

/// `expert_gating_func` of [`RouteGate::Scored`], by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreFunc {
    /// Of all the experts' logits. The bias, the floor of the sum and the
    /// scale apply as to the others, which [`RouteGate::Softmax`] has not.
    Softmax = 1,
    Sigmoid = 2,
    SqrtSoftplus = 4,
}

/// Routed-expert FFN description for one fused-prefill-stack layer
/// (`PrefillFfnMetal::Moe`). The experts come from the same packed planes
/// the host-routed `launch_moe_prefill_q4_0` path uses.
pub struct PrefillMoeMetal<'a> {
    /// `ffn_gate_inp`, `[n_experts, hidden]`, multiplied as any other
    /// matrix. The experts read `packed.hidden_rows`, which is another
    /// width in a latent of their own (`crate::gdn_prefill::ExpertLatent`).
    pub router: MulMmSgLaunch<'a>,
    pub top_k: usize,
    /// `norm_topk_prob`: renormalize the selected probabilities.
    pub renormalize: bool,
    pub gate: RouteGate<'a>,
    /// The experts' activation.
    pub act: crate::glu::GluMetal,
    pub packed: MoePackedQ4<'a>,
    /// gpt-oss's router bias, expert biases and clamped SwiGLU; `None`
    /// is the plain SwiGLU MoE.
    pub oai: Option<crate::moe_oai::MoeOaiMetal<'a>>,
    pub experts_at: ExpertsAt<'a>,
    /// Where the layer's choices go when somebody wants them, the experts'
    /// own numbers also on a streamed layer (`crate::routed_log`).
    pub report: Option<crate::routed_log::RoutedSlot<'a>>,
}

/// Where the router's experts sit in [`PrefillMoeMetal::packed`].
#[derive(Clone, Copy, Debug)]
pub enum ExpertsAt<'a> {
    /// Each at its own index: a resident layer.
    Index,
    /// Expert `e` at `slots[e]`, one entry per router row: a streamed
    /// layer, whose plane is the expert store's slot slab
    /// (`crate::moe_slot_map`). Every entry must name a slot the caller
    /// holds pinned until the command buffer completes.
    Slots(&'a [u32]),
    /// In the slab too, some of these `experts`; which and where is said
    /// batch by batch (`crate::deepseek4`).
    Held { experts: usize },
}

impl PrefillMoeMetal<'_> {
    /// Router rows: the experts the GPU top-k chooses among. The plane's
    /// own count when the ids index it directly.
    pub fn n_router_experts(&self) -> usize {
        match self.experts_at {
            ExpertsAt::Index => self.packed.n_experts,
            ExpertsAt::Slots(slots) => slots.len(),
            ExpertsAt::Held { experts } => experts,
        }
    }

    /// `true` when every piece this layer needs has a Metal kernel and
    /// the shapes are inside the routing kernels' limits.
    pub fn is_supported(&self) -> bool {
        // One map0 thread a plane entry, in one threadgroup
        // (llama.cpp asserts the same: `ne02 <= max threads`). For
        // a slab plane that is the slot count, so a slab of more
        // than 1024 slots keeps the stack off. The host writes the lists
        // of a layer whose slots it names.
        let listed = matches!(self.experts_at, ExpertsAt::Held { .. });
        (listed || self.packed.n_experts <= 1024)
            && self.top_k > 0
            && routed_gemm_lists(self.top_k)
            && self.router.rows == self.n_router_experts()
            && self.packed.has_kernels()
            && match self.gate {
                RouteGate::Softmax => true,
                RouteGate::Scored {
                    selection_bias,
                    given,
                    ..
                } => {
                    let experts = 0..self.n_router_experts() as i32;
                    given.is_none_or(|ids| ids.iter().all(|e| experts.contains(e)))
                        && self.oai.is_none()
                        && self.n_router_experts() >= self.top_k
                        && selection_bias.is_none_or(|b| b.len() == self.n_router_experts())
                }
            }
            && (self.act == crate::glu::GluMetal::Swiglu || self.oai.is_none())
            && match self.experts_at {
                ExpertsAt::Index => true,
                ExpertsAt::Held { .. } => self.oai.is_none(),
                // gpt-oss's expert biases are indexed by the ids the
                // kernels see, which here are slots, not experts.
                ExpertsAt::Slots(map) => {
                    self.oai.is_none() && map.iter().all(|&s| (s as usize) < self.packed.n_experts)
                }
            }
    }
}

pub(crate) struct MoeMatvecIdDispatch {
    pub(crate) kernel_src: &'static str,
    pub(crate) fn_name: &'static str,
    pub(crate) rows_per_tg: usize,
    pub(crate) tg_threads: (usize, usize, usize),
    pub(crate) tg_mem: usize,
}

pub(super) fn moe_matvec_id_dispatch(kind: &str) -> Option<MoeMatvecIdDispatch> {
    match kind {
        "Q4_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q4_0_MOE_TOPK_KERNEL_SRC,
            fn_name: "q4_0_moe_matvec_id",
            rows_per_tg: 8,
            tg_threads: (32, 2, 1),
            tg_mem: 0,
        }),
        "Q5_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q5_0_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q5_0_moe_matvec_id",
            rows_per_tg: 8,
            tg_threads: (32, 2, 1),
            tg_mem: 0,
        }),
        "Q4_K" => Some(MoeMatvecIdDispatch {
            kernel_src: Q4_K_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q4_k_moe_matvec_id",
            rows_per_tg: 4,
            tg_threads: (64, 1, 1),
            tg_mem: 0,
        }),
        "Q8_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q8_0_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q8_0_moe_matvec_id",
            rows_per_tg: 2,
            tg_threads: (128, 1, 1),
            tg_mem: 32,
        }),
        // Generated from each kind's decode matvec `_impl`.
        _ => crate::moe_mv_id::dispatch(kind, false),
    }
}

pub(super) fn moe_down_id_dispatch(kind: &str) -> Option<MoeMatvecIdDispatch> {
    match kind {
        "Q4_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q4_0_MOE_TOPK_KERNEL_SRC,
            fn_name: "q4_0_moe_down_id",
            rows_per_tg: 8,
            tg_threads: (32, 2, 1),
            tg_mem: 0,
        }),
        "Q5_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q5_0_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q5_0_moe_down_id",
            rows_per_tg: 8,
            tg_threads: (32, 2, 1),
            tg_mem: 0,
        }),
        "Q4_K" => Some(MoeMatvecIdDispatch {
            kernel_src: Q4_K_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q4_k_moe_down_id",
            rows_per_tg: 4,
            tg_threads: (64, 1, 1),
            tg_mem: 0,
        }),
        "Q8_0" => Some(MoeMatvecIdDispatch {
            kernel_src: Q8_0_MOE_MATVEC_ID_KERNEL_SRC,
            fn_name: "q8_0_moe_down_id",
            rows_per_tg: 2,
            tg_threads: (128, 1, 1),
            tg_mem: 32,
        }),
        _ => crate::moe_mv_id::dispatch(kind, true),
    }
}

pub(crate) fn moe_row_blocks(row_bytes: usize, kind: &str) -> Result<u32, MetalError> {
    let (_, _, block_bytes, _, _) = matvec_launch_meta(kind).ok_or(MetalError::CommandFailed)?;
    Ok((row_bytes / block_bytes) as u32)
}

pub(crate) fn moe_x_stride(row_bytes: usize, kind: &str) -> Result<u32, MetalError> {
    let (_, _, block_bytes, block_elems, _) =
        matvec_launch_meta(kind).ok_or(MetalError::CommandFailed)?;
    Ok(((row_bytes / block_bytes) * block_elems) as u32)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_matvec_id(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    kind: &str,
    w: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    ids: IdsBinding<'_>,
    row_bytes: u32,
    n_blocks: u32,
    n_rows: u32,
    top_k: u32,
    expert_stride: u32,
    n_tokens: u32,
    x_stride: u32,
    n_slots: usize,
) -> Result<(), MetalError> {
    let disp = moe_matvec_id_dispatch(kind).ok_or(MetalError::CommandFailed)?;
    let pipe = ensure_pipeline(device, disp.kernel_src, disp.fn_name)?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(x_buf), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(out), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(ids.buf), ids.offset, 3);
        let mut rb = row_bytes;
        encoder.setBytes_length_atIndex(NonNull::new(&mut rb as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut blocks = n_blocks;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut blocks as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut rows = n_rows;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut rows as *mut u32 as *mut _).unwrap(),
            4,
            6,
        );
        let mut tk = top_k;
        encoder.setBytes_length_atIndex(NonNull::new(&mut tk as *mut u32 as *mut _).unwrap(), 4, 7);
        let mut stride = expert_stride;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut stride as *mut u32 as *mut _).unwrap(),
            4,
            8,
        );
        let mut nt = n_tokens;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nt as *mut u32 as *mut _).unwrap(), 4, 9);
        let mut xs = x_stride;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut xs as *mut u32 as *mut _).unwrap(),
            4,
            10,
        );
        if disp.tg_mem > 0 {
            encoder.setThreadgroupMemoryLength_atIndex(disp.tg_mem, 0);
        }
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: (n_rows as usize).div_ceil(disp.rows_per_tg),
            height: 1,
            depth: n_slots,
        },
        MTLSize {
            width: disp.tg_threads.0,
            height: disp.tg_threads.1,
            depth: disp.tg_threads.2,
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_down_id(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    kind: &str,
    down_w: &ResidentWeightBuffer,
    act_buf: &ProtocolObject<dyn MTLBuffer>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    ids: IdsBinding<'_>,
    row_bytes: u32,
    n_blocks: u32,
    hidden_rows: u32,
    ffn_rows: u32,
    top_k: u32,
    expert_stride: u32,
    n_tokens: u32,
    n_slots: usize,
) -> Result<(), MetalError> {
    let disp = moe_down_id_dispatch(kind).ok_or(MetalError::CommandFailed)?;
    let pipe = ensure_pipeline(device, disp.kernel_src, disp.fn_name)?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&down_w.buffer), down_w.weight_offset, 0);
        encoder.setBuffer_offset_atIndex(Some(act_buf), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(expert_out_buf), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(ids.buf), ids.offset, 3);
        let mut rb = row_bytes;
        encoder.setBytes_length_atIndex(NonNull::new(&mut rb as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut blocks = n_blocks;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut blocks as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut hidden = hidden_rows;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut hidden as *mut u32 as *mut _).unwrap(),
            4,
            6,
        );
        let mut ffn = ffn_rows;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut ffn as *mut u32 as *mut _).unwrap(),
            4,
            7,
        );
        let mut tk = top_k;
        encoder.setBytes_length_atIndex(NonNull::new(&mut tk as *mut u32 as *mut _).unwrap(), 4, 8);
        let mut stride = expert_stride;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut stride as *mut u32 as *mut _).unwrap(),
            4,
            9,
        );
        let mut nt = n_tokens;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut nt as *mut u32 as *mut _).unwrap(),
            4,
            10,
        );
        if disp.tg_mem > 0 {
            encoder.setThreadgroupMemoryLength_atIndex(disp.tg_mem, 0);
        }
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: (hidden_rows as usize).div_ceil(disp.rows_per_tg),
            height: 1,
            depth: n_slots,
        },
        MTLSize {
            width: disp.tg_threads.0,
            height: disp.tg_threads.1,
            depth: disp.tg_threads.2,
        },
    );
    Ok(())
}

/// Prefill map0 on the host: each plane entry's slots, in order (llama
/// `kernel_mul_mm_id_map0`).
pub(crate) fn moe_mm_id_map0(
    ids: &[i32],
    n_tokens: usize,
    top_k: usize,
    n_experts: usize,
) -> Vec<Vec<i32>> {
    let mut per: Vec<Vec<i32>> = vec![Vec::new(); n_experts];
    for (slot, &id) in ids.iter().take(n_tokens * top_k).enumerate() {
        if let Some(list) = per.get_mut(id as usize) {
            list.push(slot as i32);
        }
    }
    per
}

/// Writes [`moe_mm_id_map0`]'s lists as the GEMM reads them: the tile
/// descriptors, and `n_tokens` slots an expert.
pub(crate) fn write_mm_id_map0(
    tpe: &ProtocolObject<dyn MTLBuffer>,
    lists: &ProtocolObject<dyn MTLBuffer>,
    per_expert: &[Vec<i32>],
    n_tokens: usize,
) {
    let counts: Vec<u32> = per_expert.iter().map(|l| l.len() as u32).collect();
    let tpe_host = mm_id_tiles(&counts);
    let mut lists_host = vec![0i32; per_expert.len() * n_tokens];
    for (row, list) in lists_host.chunks_exact_mut(n_tokens).zip(per_expert) {
        row[..list.len()].copy_from_slice(list);
    }
    assert!(tpe_host.len() * 4 <= tpe.length() && lists_host.len() * 4 <= lists.length());
    // SAFETY: both are shared buffers at least as long as what is copied
    // (asserted), and no GPU work that reads them is in flight: the one
    // launch that uses this scratch waits for its command buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(
            tpe_host.as_ptr(),
            tpe.contents().as_ptr() as *mut u32,
            tpe_host.len(),
        );
        std::ptr::copy_nonoverlapping(
            lists_host.as_ptr(),
            lists.contents().as_ptr() as *mut i32,
            lists_host.len(),
        );
    }
}

/// Reused MoE prefill scratch (avoids alloc+wait tax every layer). A clone
/// is the same buffers.
#[derive(Clone)]
pub(crate) struct MoePrefillScratch {
    n_slots: usize,
    ffn: usize,
    hidden: usize,
    n_tokens: usize,
    n_experts: usize,
    pub(crate) act: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) gate: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) up: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(crate) expert_out: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(super) out: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// GPU map0: the `mul_mm_id` tile descriptors ([`mm_id_tiles`]).
    pub(crate) mm_id_tpe: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// GPU map0: slot ids `[n_experts, n_tokens]`.
    pub(crate) mm_id_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// f16 activations for `mul_mm_id_f16` (size ≥ `n_slots * ffn`).
    pub(super) half_in: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// GPU router: logits `[n_tokens, n_experts]`.
    pub(crate) router_logits: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// GPU routing: expert ids `[n_tokens, top_k]`.
    pub(super) route_ids: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// GPU routing: combine weights `[n_tokens, top_k]`.
    pub(super) route_w: Retained<ProtocolObject<dyn MTLBuffer>>,
    top_k: usize,
}

thread_local! {
    pub(super) static TL_MOE_PREFILL: RefCell<Option<MoePrefillScratch>> = const { RefCell::new(None) };
}

/// Runs `encode` with `own` as this thread's [`MoePrefillScratch`], for a
/// command buffer nobody waits for here: the thread's own scratch is written
/// by the CPU too ([`write_mm_id_map0`]), and only between commands that have
/// completed.
pub(crate) fn with_moe_prefill_scratch<T>(
    own: &mut Option<MoePrefillScratch>,
    encode: impl FnOnce() -> T,
) -> T {
    /// Swaps back however `encode` leaves.
    struct Back<'a>(&'a mut Option<MoePrefillScratch>);
    impl Drop for Back<'_> {
        fn drop(&mut self) {
            TL_MOE_PREFILL.with(|cell| std::mem::swap(&mut *cell.borrow_mut(), self.0));
        }
    }
    TL_MOE_PREFILL.with(|cell| std::mem::swap(&mut *cell.borrow_mut(), own));
    let _back = Back(own);
    encode()
}

pub(super) fn moe_prefill_scratch(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n_tokens: usize,
    n_slots: usize,
    ffn: usize,
    hidden: usize,
    n_experts: usize,
) -> Result<(), MetalError> {
    moe_prefill_scratch_ex(device, n_tokens, n_slots, ffn, hidden, n_experts, 0)
}

/// [`moe_prefill_scratch`] plus the routing planes the fused stack needs
/// (`top_k > 0`: router logits, ids, combine weights).
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_prefill_scratch_ex(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    n_tokens: usize,
    n_slots: usize,
    ffn: usize,
    hidden: usize,
    n_experts: usize,
    top_k: usize,
) -> Result<(), MetalError> {
    TL_MOE_PREFILL.with(|cell| {
        let mut slot = cell.borrow_mut();
        let need = match slot.as_ref() {
            None => true,
            Some(s) => {
                s.n_slots < n_slots
                    || s.ffn < ffn
                    || s.hidden < hidden
                    || s.n_tokens < n_tokens
                    || s.n_experts < n_experts
                    || s.top_k < top_k
            }
        };
        if need {
            // Never shrink: a top_k=0 (host-routed) grow must not drop the
            // routing planes a previous fused-stack call allocated.
            let (n_slots, ffn, hidden, n_tokens, n_experts, top_k) = match slot.as_ref() {
                Some(s) => (
                    n_slots.max(s.n_slots),
                    ffn.max(s.ffn),
                    hidden.max(s.hidden),
                    n_tokens.max(s.n_tokens),
                    n_experts.max(s.n_experts),
                    top_k.max(s.top_k),
                ),
                None => (n_slots, ffn, hidden, n_tokens, n_experts, top_k),
            };
            let half_elems = (n_tokens * hidden).max(n_slots * ffn);
            let route_elems = (n_tokens * top_k).max(1);
            *slot = Some(MoePrefillScratch {
                n_slots,
                ffn,
                hidden,
                n_tokens,
                n_experts,
                top_k,
                act: device
                    .newBufferWithLength_options(
                        n_slots * ffn * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                gate: device
                    .newBufferWithLength_options(
                        n_slots * ffn * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                up: device
                    .newBufferWithLength_options(
                        n_slots * ffn * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                expert_out: device
                    .newBufferWithLength_options(
                        n_slots * hidden * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                out: device
                    .newBufferWithLength_options(
                        n_tokens * hidden * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                mm_id_tpe: device
                    .newBufferWithLength_options(
                        mm_id_tpe_words(n_slots, n_experts) * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                mm_id_ids: device
                    .newBufferWithLength_options(
                        n_experts * n_tokens * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                half_in: device
                    .newBufferWithLength_options(
                        half_elems * 2,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                router_logits: device
                    .newBufferWithLength_options(
                        n_tokens * n_experts * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                route_ids: device
                    .newBufferWithLength_options(
                        route_elems * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
                route_w: device
                    .newBufferWithLength_options(
                        route_elems * 4,
                        MTLResourceOptions::StorageModeShared,
                    )
                    .ok_or(MetalError::BufferAllocFailed)?,
            });
        }
        Ok(())
    })
}

/// Pre-bound packed expert planes (llama: experts stay in one MTLBuffer
/// after load; encode only rebinds ids/scratch). Keyed by the gate
/// plane's address and length, and a hit is only a hit while each of
/// the three entries still holds its plane (`PlaneBytes::is_held_by`):
/// an owned plane freed and another allocated at its address would
/// otherwise be served the first one's weights (#449).
pub(crate) struct MoePackedResident {
    key: (usize, usize),
    pub(crate) gate: Arc<ResidentWeightBuffer>,
    pub(crate) up: Arc<ResidentWeightBuffer>,
    pub(crate) down: Arc<ResidentWeightBuffer>,
}

thread_local! {
    /// Hoisted packed gate/up/down MTLBuffers — one resolve per layer,
    /// not per token (ROADMAP “expert residency hoist”).
    static TL_MOE_PACKED: RefCell<HashMap<(usize, usize), MoePackedResident>> =
        RefCell::new(HashMap::new());
}

pub(crate) fn moe_packed_resident(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    packed: &MoePackedQ4<'_>,
) -> Result<MoePackedResident, MetalError> {
    let key = packed.gate.key();
    if let Some(hit) = TL_MOE_PACKED.with(|c| {
        c.borrow()
            .get(&key)
            .filter(|r| {
                packed.gate.is_held_by(&r.gate)
                    && packed.up.is_held_by(&r.up)
                    && packed.down.is_held_by(&r.down)
            })
            .map(|r| MoePackedResident {
                key: r.key,
                gate: r.gate.clone(),
                up: r.up.clone(),
                down: r.down.clone(),
            })
    }) {
        return Ok(hit);
    }
    let gate = packed.gate.resident(device)?;
    let up = packed.up.resident(device)?;
    let down = packed.down.resident(device)?;
    let bound = MoePackedResident {
        key,
        gate,
        up,
        down,
    };
    TL_MOE_PACKED.with(|c| {
        c.borrow_mut().insert(
            key,
            MoePackedResident {
                key: bound.key,
                gate: bound.gate.clone(),
                up: bound.up.clone(),
                down: bound.down.clone(),
            },
        );
    });
    Ok(bound)
}

/// Concurrent-safe burst: packed `matvec_id(gate) ∥ matvec_id(up)`.
/// Caller must end the compute encoder (or barrier) before SiLU/down.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4_0_moe_gate_up_id(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    packed: &MoePackedQ4<'_>,
    ids: IdsBinding<'_>,
    gate_buf: &ProtocolObject<dyn MTLBuffer>,
    up_buf: &ProtocolObject<dyn MTLBuffer>,
    top_k: u32,
    n_tokens: u32,
) -> Result<(), MetalError> {
    assert_eq!(packed.gate_stride, packed.up_stride);
    assert!(n_tokens >= 1 && top_k >= 1);
    let bound = moe_packed_resident(device, packed)?;
    let x_stride = moe_x_stride(packed.gate_row_bytes, packed.gate_kind)?;
    let gate_blocks = moe_row_blocks(packed.gate_row_bytes, packed.gate_kind)?;
    let up_row_bytes = packed.up_row_bytes;
    let up_blocks = moe_row_blocks(up_row_bytes, packed.up_kind)?;
    let n_slots = (n_tokens as usize) * (top_k as usize);
    encode_moe_matvec_id(
        encoder,
        device,
        packed.gate_kind,
        &bound.gate,
        x_buf,
        gate_buf,
        ids,
        packed.gate_row_bytes as u32,
        gate_blocks,
        packed.ffn_rows as u32,
        top_k,
        packed.gate_stride as u32,
        n_tokens,
        x_stride,
        n_slots,
    )?;
    encode_moe_matvec_id(
        encoder,
        device,
        packed.up_kind,
        &bound.up,
        x_buf,
        up_buf,
        ids,
        up_row_bytes as u32,
        up_blocks,
        packed.ffn_rows as u32,
        top_k,
        packed.up_stride as u32,
        n_tokens,
        x_stride,
        n_slots,
    )?;
    for (plane, out) in [(Plane::Gate, gate_buf), (Plane::Up, up_buf)] {
        encode_plane_scale(encoder, device, packed, plane, out, ids, n_slots)?;
    }
    Ok(())
}

/// The packed `down` plane through `mul_mv_id`: `expert_out[k] =
/// down_k(act[k])` for one token's `top_k` slots. The same dispatch
/// [`encode_q4_0_moe_id`] makes, for a caller with a serial encoder of
/// its own (`crate::gdn_moe`).
pub(crate) fn encode_moe_down_id_planes(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    packed: &MoePackedQ4<'_>,
    act_buf: &ProtocolObject<dyn MTLBuffer>,
    expert_out_buf: &ProtocolObject<dyn MTLBuffer>,
    ids: IdsBinding<'_>,
    top_k: u32,
) -> Result<(), MetalError> {
    let bound = moe_packed_resident(device, packed)?;
    encode_moe_down_id(
        encoder,
        device,
        packed.down_kind,
        &bound.down,
        act_buf,
        expert_out_buf,
        ids,
        packed.down_row_bytes as u32,
        moe_row_blocks(packed.down_row_bytes, packed.down_kind)?,
        packed.hidden_rows as u32,
        packed.ffn_rows as u32,
        top_k,
        packed.down_stride as u32,
        1,
        top_k as usize,
    )?;
    encode_plane_scale(
        encoder,
        device,
        packed,
        Plane::Down,
        expert_out_buf,
        ids,
        top_k as usize,
    )
}
