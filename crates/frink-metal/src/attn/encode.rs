//! Choosing and encoding an attention kernel.

use super::score::ScoreArgs;
use super::*;
use crate::block_index::Own;

/// Bind an attention kernel's sink inputs: the per-head logits at
/// `buf_idx` and a `uint` flag at `flag_idx`. With no sinks the flag is
/// 0 and `dummy` (any buffer the dispatch already reads) fills the slot
/// the kernel never touches.
pub(crate) fn bind_sinks(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    sinks: Option<&ProtocolObject<dyn MTLBuffer>>,
    dummy: &ProtocolObject<dyn MTLBuffer>,
    buf_idx: usize,
    flag_idx: usize,
) {
    let mut flag = u32::from(sinks.is_some());
    // SAFETY: `setBytes` copies the local before returning; the bound
    // buffer outlives the command buffer (the caller holds it).
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(sinks.unwrap_or(dummy)), 0, buf_idx);
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut flag as *mut u32 as *mut _).unwrap(),
            4,
            flag_idx,
        );
    }
}

/// What a prefill attention dispatch applies beyond the causal mask and
/// the softcap: gpt-oss's per-head sink logits (one more logit in each
/// head's softmax, with no value) and a sliding window. Every prefill
/// kernel takes both, so a windowed or sinked layer is never served by
/// one that would drop them.
#[derive(Clone, Copy, Default)]
pub(crate) struct AttnMask<'a> {
    /// `[n_heads]` f32 logits, or `None`.
    pub sinks: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    /// Keys a query sees, itself included; 0 is full causal. llama's
    /// `LLAMA_SWA_TYPE_STANDARD`: query `p` sees keys `(p - window, p]`.
    pub window: u32,
    /// The position of the store's row 0, where the oldest rows were dropped:
    /// [`super::fa_batch`] goes by positions, as upstream's cells do.
    pub first: u32,
    /// Per query `qi`, the keys `[lo, hi)` it sees (a `uint2` each), in
    /// place of the causal range and the window: a vision encoder's
    /// bidirectional attention, whole or block-diagonal
    /// (docs/plans/multimodal.md, step 6b). Only the per-thread
    /// `gqa_prefill` kernel reads it, so [`encode_gqa_prefill`] serves a
    /// mask that carries one with that kernel and refuses to name another.
    pub visible: Option<&'a ProtocolObject<dyn MTLBuffer>>,
    /// The blocks of keys each query reads in place of the causal range
    /// (Qwen4's sparse attention). [`Self::visible`]'s kernel alone reads
    /// it too.
    pub blocks: Option<KeptBlocks<'a>>,
    /// Rows each query reads after those of the store, from another one
    /// (DeepSeek-V4's compressed history). The same kernel's alone, and not
    /// with [`Self::blocks`].
    pub more: Option<MoreRows<'a>>,
}

/// A second store, K and V in one row, of which a query at position `p`
/// reads the first `(p + 1) / ratio` rows, or with `kept` and more of them
/// than that its own `kept`.
#[derive(Clone, Copy)]
pub(crate) struct MoreRows<'a> {
    /// Half, as the first store.
    pub rows: &'a ProtocolObject<dyn MTLBuffer>,
    /// `[n_q][kept]` u32, and `kept`.
    pub kept: Option<(&'a ProtocolObject<dyn MTLBuffer>, u32)>,
    pub ratio: u32,
    /// The first query's position.
    pub start: u32,
}

/// What a query of a block-sparse layer reads: the `kept` blocks of
/// `block` keys at `ids[qi * kept..]`, and the keys past the last block
/// finished at or before it ([`Own`] says which those are). A query with no
/// more than `kept` of them reads every key up to itself, and its ids are
/// never read.
#[derive(Clone, Copy)]
pub(crate) struct KeptBlocks<'a> {
    /// `[n_q][kept]` u32, or with `by_kv_head` `[n_q][n_kv_heads][kept]`.
    pub ids: &'a ProtocolObject<dyn MTLBuffer>,
    pub kept: u32,
    pub block: u32,
    pub own: Own,
    /// Whether each K/V head of a query has blocks of its own.
    pub by_kv_head: bool,
}

impl AttnMask<'_> {
    /// Sinks at buffer 10, their flag at 11, the window at 12: the
    /// slots every prefill kernel declares. The visible ranges at 13 and
    /// their flag at 14, which only `gqa_prefill` declares (a slot a
    /// kernel does not declare is bound and never read).
    pub(crate) fn bind(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dummy: &ProtocolObject<dyn MTLBuffer>,
    ) {
        bind_sinks(encoder, self.sinks, dummy, 10, 11);
        bind_sinks(encoder, self.visible, dummy, 13, 14);
        let mut blocks = self.blocks.map_or([0u32; 4], |b| {
            let beyond = b.own.beyond(b.block as usize);
            // The kernel adds it as a uint, where -1 wraps to one less.
            let beyond = beyond as u32;
            [b.kept, b.block, beyond, u32::from(b.by_kv_head)]
        });
        let picked = self.more.and_then(|m| m.kept);
        let ids = self.blocks.map(|b| b.ids).or(picked.map(|k| k.0));
        // A `uint3` takes 16 bytes.
        let mut more = self.more.map_or([0u32; 4], |m| {
            [m.ratio, picked.map_or(0, |k| k.1), m.start, 0]
        });
        let mut w = self.window;
        // SAFETY: as in `bind_sinks`.
        unsafe {
            encoder.setBytes_length_atIndex(
                NonNull::new(&mut w as *mut u32 as *mut _).unwrap(),
                4,
                12,
            );
            encoder.setBuffer_offset_atIndex(Some(ids.unwrap_or(dummy)), 0, 15);
            encoder.setBuffer_offset_atIndex(Some(self.more.map_or(dummy, |m| m.rows)), 0, 17);
            encoder.setBytes_length_atIndex(
                NonNull::new(more.as_mut_ptr() as *mut _).unwrap(),
                16,
                18,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new(blocks.as_mut_ptr() as *mut _).unwrap(),
                16,
                16,
            );
        }
    }
}

/// Decode GQA against the layer's KV cache, hazard-tracked through `mrs`.
/// Same shared-f16-scratch caveat as [`encode_gqa_prefill_with_kv`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gqa_with_kv(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: &ProtocolObject<dyn MTLBuffer>,
    kv: &MetalKvBuffers,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    kv_start: u32,
    score: Score,
    sinks: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    if kv.dtype.needs_f16_scratch() {
        let elems = (seq_len as usize) * kv.elems_per_token();
        let q_elems = (n_heads as usize) * (head_dim as usize);
        let mut guard = borrow_q8_attn_scratch(device, elems, q_elems)?;
        let scratch = guard.as_mut().unwrap();
        let (sk, sv) = (scratch.k.as_ref(), scratch.v.as_ref());
        let (kk, vv) = (kv.k.as_ref(), kv.v.as_ref());
        mrs.begin_op(encoder, &[kk, vv], &[sk, sv]);
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.k, &scratch.k, elems as u32)?;
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.v, &scratch.v, elems as u32)?;
        mrs.end_op(&[kk, vv], &[sk, sv]);
        // A rotated store is only readable by a rotated query, and the
        // two are produced in the same block for that reason.
        let q = if kv.k_rotated {
            let sq = scratch.q.as_ref();
            mrs.begin_op(encoder, &[q], &[sq]);
            let r = crate::kv_wire::encode_rotate_q_q4(
                encoder,
                device,
                q.into(),
                &scratch.q,
                1,
                n_heads,
                n_kv_heads,
                head_dim,
            );
            mrs.end_op(&[q], &[sq]);
            r?;
            scratch.q.as_ref()
        } else {
            q
        };
        mrs.begin_op(encoder, &[q, sk, sv], &[out]);
        let res = encode_gqa(
            encoder, device, q, &scratch.k, &scratch.v, out, n_heads, n_kv_heads, head_dim,
            seq_len, kv_start, score, sinks,
        );
        mrs.end_op(&[q, sk, sv], &[out]);
        res
    } else {
        let (kk, vv) = (kv.k.as_ref(), kv.v.as_ref());
        mrs.begin_op(encoder, &[q, kk, vv], &[out]);
        let res = encode_gqa(
            encoder, device, q, &kv.k, &kv.v, out, n_heads, n_kv_heads, head_dim, seq_len,
            kv_start, score, sinks,
        );
        mrs.end_op(&[q, kk, vv], &[out]);
        res
    }
}

/// Where a dispatch's rows start in a buffer that holds every
/// sequence's.
#[derive(Clone, Copy)]
pub(crate) struct RowsAt<'a> {
    pub(crate) buf: &'a ProtocolObject<dyn MTLBuffer>,
    pub(crate) bytes: usize,
}

impl<'a> RowsAt<'a> {
    /// The rows after the first `elems` f32s.
    pub(crate) fn after_f32(buf: &'a ProtocolObject<dyn MTLBuffer>, elems: usize) -> Self {
        Self {
            buf,
            bytes: elems * 4,
        }
    }
}

impl<'a> From<&'a ProtocolObject<dyn MTLBuffer>> for RowsAt<'a> {
    fn from(buf: &'a ProtocolObject<dyn MTLBuffer>) -> Self {
        Self::after_f32(buf, 0)
    }
}

impl<'a> From<&'a Retained<ProtocolObject<dyn MTLBuffer>>> for RowsAt<'a> {
    fn from(buf: &'a Retained<ProtocolObject<dyn MTLBuffer>>) -> Self {
        Self::after_f32(buf, 0)
    }
}

/// One sequence's queries in an attention batch: `rows` of them from row
/// `first`, over the `held` rows its own cache has before them and the
/// `rows` appended to it.
#[derive(Clone, Copy)]
pub(crate) struct AttnLane<'a> {
    pub(crate) kv: &'a MetalKvBuffers,
    pub(crate) first: usize,
    pub(crate) rows: usize,
    pub(crate) held: usize,
}

impl<'a> AttnLane<'a> {
    /// A batch that is all one sequence's.
    pub(crate) fn whole(kv: &'a MetalKvBuffers, rows: usize) -> Self {
        Self {
            kv,
            first: 0,
            rows,
            held: kv.seq_len,
        }
    }
}

/// Every lane's K and V buffers.
fn caches_of<'a>(lanes: &[AttnLane<'a>]) -> Vec<&'a ProtocolObject<dyn MTLBuffer>> {
    lanes.iter().flat_map(|l| [&*l.kv.k, &*l.kv.v]).collect()
}

/// Appends every lane's K and V rows to its own cache, as one concurrent
/// set: they read disjoint rows and write different caches.
pub(crate) fn encode_kv_append_lanes(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    lanes: &[AttnLane<'_>],
) -> Result<(), MetalError> {
    let caches = caches_of(lanes);
    mrs.begin_op(encoder, &[k, v], &caches);
    for lane in lanes {
        let width = lane.kv.elems_per_token();
        encode_kv_store_append(
            encoder,
            device,
            RowsAt::after_f32(k, lane.first * width),
            RowsAt::after_f32(v, lane.first * width),
            lane.kv,
            (lane.held * width) as u32,
            (lane.rows * width) as u32,
        )?;
    }
    mrs.end_op(&[k, v], &caches);
    Ok(())
}

/// Prefill GQA of every lane against its own KV cache, hazard-tracked
/// through `mrs`.
///
/// The lanes write disjoint rows of `out` and run concurrently, unless
/// the caches are quantized: those are dequantized into a *shared,
/// process-wide* f16 scratch first, so one lane has to finish reading it
/// before the next fills it. That scratch is the one buffer in the
/// prefill layer that is not visible to the caller, so the tracking has
/// to happen in here: the next layer's dequant writes it again (WAR
/// against this layer's GQA read) and nothing outside would know to
/// order those.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gqa_prefill_with_kv(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: &ProtocolObject<dyn MTLBuffer>,
    lanes: &[AttnLane<'_>],
    out: &ProtocolObject<dyn MTLBuffer>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    score: Score,
    mask: AttnMask<'_>,
) -> Result<(), MetalError> {
    // Both hold an entry per query of the whole batch.
    assert!(mask.visible.is_none() && mask.blocks.is_none() || lanes.len() == 1);
    let q_width = (n_heads * head_dim) as usize;
    let attend = |lane: &AttnLane<'_>, q: RowsAt<'_>, k: _, v: _| {
        encode_gqa_prefill(
            encoder,
            device,
            q,
            k,
            v,
            RowsAt::after_f32(out, lane.first * q_width),
            n_heads,
            n_kv_heads,
            head_dim,
            lane.rows as u32,
            lane.held as u32,
            score,
            mask,
            PrefillAttnKernel::Auto,
            lane.kv.dtype,
        )
    };
    let at = |lane: &AttnLane<'_>| RowsAt::after_f32(q, lane.first * q_width);
    if !lanes.iter().any(|l| l.kv.dtype.needs_f16_scratch()) {
        let mut srcs = vec![q];
        srcs.extend(caches_of(lanes));
        mrs.begin_op(encoder, &srcs, &[out]);
        for lane in lanes {
            attend(lane, at(lane), &lane.kv.k, &lane.kv.v)?;
        }
        mrs.end_op(&srcs, &[out]);
        return Ok(());
    }
    // One borrow, at the longest lane's size: growing it between lanes
    // would replace buffers the encoder already refers to.
    let elems = |l: &AttnLane<'_>| (l.held + l.rows) * l.kv.elems_per_token();
    let most = |f: &dyn Fn(&AttnLane<'_>) -> usize| lanes.iter().map(f).max().unwrap_or(0);
    let mut guard = borrow_q8_attn_scratch(device, most(&elems), most(&|l| l.rows * q_width))?;
    let scratch = guard.as_mut().unwrap();
    let (sk, sv, sq) = (scratch.k.as_ref(), scratch.v.as_ref(), scratch.q.as_ref());
    for lane in lanes {
        let kv = lane.kv;
        let (kk, vv, n) = (kv.k.as_ref(), kv.v.as_ref(), elems(lane) as u32);
        mrs.begin_op(encoder, &[kk, vv], &[sk, sv]);
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.k, &scratch.k, n)?;
        encode_kv_dequant_to_f16(encoder, device, kv.dtype, &kv.v, &scratch.v, n)?;
        mrs.end_op(&[kk, vv], &[sk, sv]);
        let lane_q = if kv.k_rotated {
            mrs.begin_op(encoder, &[q], &[sq]);
            crate::kv_wire::encode_rotate_q_q4(
                encoder,
                device,
                at(lane),
                &scratch.q,
                lane.rows as u32,
                n_heads,
                n_kv_heads,
                head_dim,
            )?;
            mrs.end_op(&[q], &[sq]);
            RowsAt::from(sq)
        } else {
            at(lane)
        };
        // GQA must not race the dequant writes it just queued.
        mrs.begin_op(encoder, &[lane_q.buf, sk, sv], &[out]);
        attend(lane, lane_q, &scratch.k, &scratch.v)?;
        mrs.end_op(&[lane_q.buf, sk, sv], &[out]);
    }
    Ok(())
}

/// TG size for decode GQA: multiple of 32 with **power-of-two** N_SG
/// (cross-SG tree reduce). Compact TG mem after per-SG register reduce:
/// `(2 * nsg + nsg * head_dim) * 4`.
pub(super) fn gqa_decode_threadgroup_size(seq_len: u32, head_dim: u32) -> u32 {
    const TG_BUDGET_BYTES: u32 = 28 * 1024;
    const NW: u32 = 32;
    let per_sg = head_dim.saturating_add(2).saturating_mul(4).max(1);
    let max_nsg = (TG_BUDGET_BYTES / per_sg).clamp(1, 8);
    let raw = seq_len.div_ceil(NW).clamp(1, 4).min(max_nsg);
    // Power-of-two N_SG only (1/2/4) so the cross-SG tree reduce is complete.
    let nsg = if raw >= 4 && max_nsg >= 4 {
        4
    } else if raw >= 2 && max_nsg >= 2 {
        2
    } else {
        1
    };
    nsg * NW
}

/// Prefill FA-vec TG size. d=64 wastes half of each simdgroup on Q·K
/// (`D4=16` of 32 lanes), so prefer fewer simdgroups → more concurrent
/// TGs (one TG still owns one query). Measured on SmolLM2 Metal pp512.
fn gqa_prefill_fa_vec_threadgroup_size(head_dim: u32) -> u32 {
    match head_dim {
        // d=64: D4=16 → half of each SG idle on Q·K. Prefer 2 SG (64
        // threads) so more (head,query) TGs stay in flight on tiny pp512.
        64 => 64,
        96 => 128,
        _ => 256,
    }
}

/// Prefill GQA keeps the legacy per-thread TG-acc layout when FA-vec is
/// off or head_dim is unsupported; TG must be a power of two for its tree
/// reduce. Separate from decode so NeoX/prefill agents can evolve this
/// without fighting decode occupancy tweaks.
pub(super) fn gqa_prefill_threadgroup_size(seq_len: u32, head_dim: u32) -> u32 {
    const TG_BUDGET_BYTES: u32 = 28 * 1024;
    let per_thread = head_dim.saturating_add(2).saturating_mul(4).max(1);
    let max_by_mem = (TG_BUDGET_BYTES / per_thread).max(1);
    let want = seq_len.clamp(32, 128).min(max_by_mem).max(1);
    let mut tg = 1u32 << (31 - want.leading_zeros());
    while tg > max_by_mem && tg > 1 {
        tg >>= 1;
    }
    tg.max(1)
}

/// FA-vec prefill head dims: 64 (SmolLM2 / TinyLlama / Llama-3.2-1B),
/// 96, 128 (Llama-3), 256 (Gemma-2/3), 512 (Gemma-4 full attention).
/// Anything else falls back to the legacy per-thread-accumulator
/// `gqa_prefill`.
pub(super) fn gqa_prefill_fa_vec_supported(head_dim: u32) -> bool {
    matches!(head_dim, 64 | 96 | 128 | 256 | 512)
}

/// Binds a kernel's `ScoreArgs` at index 9.
///
/// # Safety
///
/// The pipeline set on `encoder` takes `ScoreArgs` at index 9.
pub(crate) unsafe fn bind_score(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    score: &ScoreArgs,
) {
    let mut args = *score;
    // SAFETY: Metal copies the bytes of this local before the call returns.
    unsafe {
        encoder.setBytes_length_atIndex(
            NonNull::from(&mut args).cast(),
            std::mem::size_of::<ScoreArgs>(),
            9,
        );
    }
}

/// llama `kernel_flash_attn_ext` dispatch: QN=8, C=64, NSG=4 (128 threads/TG).
///
/// `head_dim` must be 64, 128 or 256 — the three widths the MMA kernel is
/// instantiated at.
#[allow(clippy::too_many_arguments)]
fn encode_gqa_prefill_fa_ext(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: RowsAt<'_>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    out: RowsAt<'_>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_q: u32,
    kv_prefix_len: u32,
    score: ScoreArgs,
    mask: AttnMask<'_>,
) -> Result<(), MetalError> {
    const QN: u32 = 8;
    const C: u32 = 64;
    const NSG: u32 = 4;
    const SH: u32 = 2 * C;
    let d = head_dim;
    let pipe = match d {
        64 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_EXT_MMA_D64_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d64",
        )?,
        128 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_EXT_MMA_D128_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d128",
        )?,
        256 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_EXT_MMA_D256_KERNEL_SRC,
            "gqa_prefill_fa_ext_mma_d256",
        )?,
        _ => return Err(MetalError::CommandFailed),
    };
    encoder.setComputePipelineState(&pipe.0);
    let tg = 32 * NSG;
    // sq[QN,D] + so[QN,D] + ss[QN,SH], plus kpad[8,D]+vpad[8,D] as f16 for the
    // ≤7-row cache tail. 10 KiB at d=64, 16 KiB at d=128, 28 KiB at d=256 —
    // the last width under Apple's 32 KiB threadgroup limit.
    let tg_mem = ((2 * QN * d + QN * SH) * 4) as usize + (2 * 8 * d * 2) as usize;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(q.buf), q.bytes, 0);
        encoder.setBuffer_offset_atIndex(Some(k), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(v), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(out.buf), out.bytes, 3);
        let mut nh = n_heads;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nh as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut nkv = n_kv_heads;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut nkv as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut hd = d;
        encoder.setBytes_length_atIndex(NonNull::new(&mut hd as *mut u32 as *mut _).unwrap(), 4, 6);
        let mut nq = n_q;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nq as *mut u32 as *mut _).unwrap(), 4, 7);
        let mut prefix = kv_prefix_len;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut prefix as *mut u32 as *mut _).unwrap(),
            4,
            8,
        );
        bind_score(encoder, &score);
        mask.bind(encoder, q.buf);
        encoder.setThreadgroupMemoryLength_atIndex(tg_mem, 0);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n_heads as usize,
            height: n_q.div_ceil(QN) as usize,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// A layer's sliding window as the prefill kernels take it: `0` = full
/// causal. A window of zero keys would mask everything, so it is not a
/// window anyone can ask for.
pub(super) fn window_u32(window: Option<usize>) -> u32 {
    match window {
        Some(w) => {
            assert!(w > 0, "a sliding window of zero keys");
            u32::try_from(w).unwrap_or(u32::MAX)
        }
        None => 0,
    }
}

/// Which prefill attention kernel [`encode_gqa_prefill`] encodes.
///
/// Production only ever asks for [`PrefillAttnKernel::Auto`]: there is one
/// best kernel per shape and no reason to run a slower one. The variants
/// exist so the parity tests can name a kernel directly and check each
/// against the CPU reference and against its neighbour, rather than
/// steering the dispatch through an environment variable that would then
/// have to survive in shipped builds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PrefillAttnKernel {
    /// Best kernel for the shape. The only thing production asks for.
    Auto,
    /// llama `flash_attn_ext_tensor`, the Metal 4 tensor-API kernel
    /// (`crate::fa_tensor`). `head_dim` 64, 128, 256 or 512 on a device
    /// that runs the tensor API; anything else is an error, not a fallback.
    Tensor,
    /// llama `flash_attn_ext`, simdgroup-MMA score + P·V. `head_dim` 64,
    /// 128 or 256 with `n_q >= 8`; other shapes fall through to FA-vec.
    /// Never the tensor kernel, so tests can pin the half8x8 port on M5.
    FaExt,
    /// llama-style FA-vec, every `head_dim` with a specialized kernel.
    FaVec,
    /// The per-thread-accumulator `gqa_prefill`, what a width FA-vec does
    /// not cover (or `FRINK_METAL_FA_VEC=0`) runs.
    Legacy,
}

#[allow(clippy::too_many_arguments)]
fn encode_gqa_prefill_fa_vec(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: RowsAt<'_>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    out: RowsAt<'_>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_q: u32,
    kv_prefix_len: u32,
    score: ScoreArgs,
    mask: AttnMask<'_>,
    kernel: PrefillAttnKernel,
    kv_type: MetalKvDtype,
) -> Result<(), MetalError> {
    // llama flash_attn_ext_tensor where llama picks it (M5, a non-vec
    // batch, enough work; `fa_tensor::selected`).
    if kernel == PrefillAttnKernel::Auto
        && crate::fa_tensor::selected(head_dim, n_heads, n_q, kv_type.needs_f16_scratch())
    {
        return crate::fa_tensor::encode(
            encoder,
            device,
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            score,
            mask,
        );
    }
    // llama flash_attn_ext (MMA Q·Kᵀ + P·V, QN=8/C=64) for d=64, d=128 and
    // d=256 prefill; every other width stays on FA-vec. `Auto` comes here with
    // 20 queries or more: fewer are `fa_batch`'s.
    if kernel != PrefillAttnKernel::FaVec && matches!(head_dim, 64 | 128 | 256) && n_q >= 8 {
        return encode_gqa_prefill_fa_ext(
            encoder,
            device,
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            score,
            mask,
        );
    }
    let pipe = match head_dim {
        64 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_VEC_D64_KERNEL_SRC,
            "gqa_prefill_fa_vec_d64",
        )?,
        96 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_VEC_D96_KERNEL_SRC,
            "gqa_prefill_fa_vec_d96",
        )?,
        128 => ensure_pipeline(device, GQA_PREFILL_FA_VEC_KERNEL_SRC, "gqa_prefill_fa_vec")?,
        256 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_VEC_D256_KERNEL_SRC,
            "gqa_prefill_fa_vec_d256",
        )?,
        512 => ensure_pipeline(
            device,
            GQA_PREFILL_FA_VEC_D512_KERNEL_SRC,
            "gqa_prefill_fa_vec_d512",
        )?,
        _ => return Err(MetalError::CommandFailed),
    };
    encoder.setComputePipelineState(&pipe.0);
    let tg = gqa_prefill_fa_vec_threadgroup_size(head_dim);
    let nsg = tg / 32;
    // Q[D] + NSG * (C=32 scores + D output)
    let tg_mem = ((head_dim + nsg * (32 + head_dim)) * 4) as usize;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(q.buf), q.bytes, 0);
        encoder.setBuffer_offset_atIndex(Some(k), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(v), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(out.buf), out.bytes, 3);
        let mut nh = n_heads;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nh as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut nkv = n_kv_heads;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut nkv as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut hd = head_dim;
        encoder.setBytes_length_atIndex(NonNull::new(&mut hd as *mut u32 as *mut _).unwrap(), 4, 6);
        let mut nq = n_q;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nq as *mut u32 as *mut _).unwrap(), 4, 7);
        let mut prefix = kv_prefix_len;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut prefix as *mut u32 as *mut _).unwrap(),
            4,
            8,
        );
        bind_score(encoder, &score);
        mask.bind(encoder, q.buf);
        encoder.setThreadgroupMemoryLength_atIndex(tg_mem, 0);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n_heads as usize,
            height: n_q as usize,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// [`encode_gqa`] for `crate::kernel_bench`, which times the kernel the
/// decode stack picks for a shape without a `MetalKvBuffers`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gqa_for_bench(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: &ProtocolObject<dyn MTLBuffer>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    kv_start: u32,
    score: Score,
) -> Result<(), MetalError> {
    encode_gqa(
        encoder, device, q, k, v, out, n_heads, n_kv_heads, head_dim, seq_len, kv_start, score,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_gqa(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: &ProtocolObject<dyn MTLBuffer>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    kv_start: u32,
    score: Score,
    sinks: Option<&ProtocolObject<dyn MTLBuffer>>,
) -> Result<(), MetalError> {
    crate::dispatch::note_attention();
    let score = score.args(head_dim);
    // FA-vec supports SWA (`kv_start`) and softcap; use it whenever
    // head_dim has a specialized kernel.
    if metal_fa_vec_enabled() && gqa_fa_vec_supported(head_dim) {
        return encode_gqa_fa_vec(
            encoder, device, q, k, v, out, n_heads, n_kv_heads, head_dim, seq_len, kv_start, score,
            sinks, None,
        );
    }
    if head_dim > 256 {
        return Err(MetalError::CommandFailed);
    }
    let pipe = ensure_pipeline(device, GQA_DECODE_KERNEL_SRC, "gqa_decode")?;
    encoder.setComputePipelineState(&pipe.0);
    let tg = gqa_decode_threadgroup_size(seq_len, head_dim);
    let nsg = tg / 32;
    // m[nsg] + s[nsg] + acc[nsg * head_dim]
    let tg_mem = ((2 * nsg + nsg * head_dim) * 4) as usize;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(q), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(k), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(v), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(out), 0, 3);
        let mut nh = n_heads;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nh as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut nkv = n_kv_heads;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut nkv as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut hd = head_dim;
        encoder.setBytes_length_atIndex(NonNull::new(&mut hd as *mut u32 as *mut _).unwrap(), 4, 6);
        let mut sl = seq_len;
        encoder.setBytes_length_atIndex(NonNull::new(&mut sl as *mut u32 as *mut _).unwrap(), 4, 7);
        let mut ks = kv_start;
        encoder.setBytes_length_atIndex(NonNull::new(&mut ks as *mut u32 as *mut _).unwrap(), 4, 8);
        bind_score(encoder, &score);
        bind_sinks(encoder, sinks, q, 10, 11);
        encoder.setThreadgroupMemoryLength_atIndex(tg_mem, 0);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n_heads as usize,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gqa_prefill<'a>(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    q: impl Into<RowsAt<'a>>,
    k: &ProtocolObject<dyn MTLBuffer>,
    v: &ProtocolObject<dyn MTLBuffer>,
    out: impl Into<RowsAt<'a>>,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    n_q: u32,
    kv_prefix_len: u32,
    score: Score,
    mask: AttnMask<'_>,
    kernel: PrefillAttnKernel,
    kv_type: MetalKvDtype,
) -> Result<(), MetalError> {
    crate::dispatch::note_attention();
    let (q, out) = (q.into(), out.into());
    let score = score.args(head_dim);
    // Only `gqa_prefill` reads per-query keys (`AttnMask::visible`,
    // `AttnMask::blocks`, `AttnMask::more`): any other kernel would attend causally and
    // answer fluently wrong.
    let per_query = mask.visible.is_some() || mask.blocks.is_some() || mask.more.is_some();
    let kernel = match (per_query, kernel) {
        (true, PrefillAttnKernel::Auto | PrefillAttnKernel::Legacy) => PrefillAttnKernel::Legacy,
        (true, _) => {
            return Err(MetalError::Unsupported(
                "per-query key ranges on a kernel other than gqa_prefill",
            ))
        }
        (false, k) => k,
    };
    if kernel == PrefillAttnKernel::Tensor {
        return crate::fa_tensor::encode(
            encoder,
            device,
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            score,
            mask,
        );
    }
    if kernel == PrefillAttnKernel::Auto
        && metal_fa_vec_enabled()
        && fa_batch::selected(head_dim, n_q)
    {
        return fa_batch::encode(
            encoder,
            device,
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            score,
            mask,
            kv_type,
            None,
        );
    }
    if kernel != PrefillAttnKernel::Legacy
        && metal_fa_vec_enabled()
        && gqa_prefill_fa_vec_supported(head_dim)
    {
        return encode_gqa_prefill_fa_vec(
            encoder,
            device,
            q,
            k,
            v,
            out,
            n_heads,
            n_kv_heads,
            head_dim,
            n_q,
            kv_prefix_len,
            score,
            mask,
            kernel,
            kv_type,
        );
    }
    let pipe = ensure_pipeline(device, GQA_PREFILL_KERNEL_SRC, "gqa_prefill")?;
    encoder.setComputePipelineState(&pipe.0);
    let max_causal = kv_prefix_len + n_q;
    let tg = gqa_prefill_threadgroup_size(max_causal.max(1), head_dim);
    // Prefill kernel: per-thread TG acc — m[tg]|s[tg]|acc[tg*head_dim].
    let tg_mem = ((2 * tg + tg * head_dim) * 4) as usize;
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(q.buf), q.bytes, 0);
        encoder.setBuffer_offset_atIndex(Some(k), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(v), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(out.buf), out.bytes, 3);
        let mut nh = n_heads;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nh as *mut u32 as *mut _).unwrap(), 4, 4);
        let mut nkv = n_kv_heads;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut nkv as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut hd = head_dim;
        encoder.setBytes_length_atIndex(NonNull::new(&mut hd as *mut u32 as *mut _).unwrap(), 4, 6);
        let mut nq = n_q;
        encoder.setBytes_length_atIndex(NonNull::new(&mut nq as *mut u32 as *mut _).unwrap(), 4, 7);
        let mut prefix = kv_prefix_len;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut prefix as *mut u32 as *mut _).unwrap(),
            4,
            8,
        );
        bind_score(encoder, &score);
        mask.bind(encoder, q.buf);
        encoder.setThreadgroupMemoryLength_atIndex(tg_mem, 0);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: n_heads as usize,
            height: n_q as usize,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
