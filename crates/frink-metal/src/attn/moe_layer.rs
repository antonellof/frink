//! Whole mixture-of-experts layers in one command buffer.

use super::*;

/// One MoE layer's launches for [`launch_moe_decode_stack`].
///
/// The attention half carries what [`DenseLayerMetal`]'s does for the
/// features an MoE checkpoint has shipped with (per-layer RoPE, a
/// sliding window, and through `extras` the sinks and `wo`'s bias);
/// what it does not carry (the sandwich norms, a non-SwiGLU FFN) the
/// decoder keeps off this stack.
pub struct MoeLayerMetal<'a> {
    pub attn_norm_w: &'a Arc<[f32]>,
    pub ffn_norm_w: &'a Arc<[f32]>,
    pub q: MatvecLaunch<'a>,
    pub k: MatvecLaunch<'a>,
    pub v: MatvecLaunch<'a>,
    pub o: MatvecLaunch<'a>,
    pub router: MatvecLaunch<'a>,
    pub packed: MoePackedQ4<'a>,
    pub extras: AttnExtras<'a>,
    /// This layer's RoPE base AND divisors, `None` where the layer does
    /// not rotate; see [`DenseLayerMetal::rope`].
    pub rope: Option<LayerRope<'a>>,
    /// Sliding-window size for this layer (`None` = full causal).
    pub window: Option<usize>,
    /// gpt-oss's router bias, expert biases and clamped SwiGLU; `None`
    /// is the plain SwiGLU MoE.
    pub oai: Option<crate::moe_oai::MoeOaiMetal<'a>>,
}

/// Pre-bound MTLBuffers for one MoE layer (llama: bind weights once).
struct MoeLayerResident {
    attn_nw: std::sync::Arc<ResidentF32Buffer>,
    ffn_nw: std::sync::Arc<ResidentF32Buffer>,
    q_w: std::sync::Arc<ResidentWeightBuffer>,
    k_w: std::sync::Arc<ResidentWeightBuffer>,
    v_w: std::sync::Arc<ResidentWeightBuffer>,
    o_w: std::sync::Arc<ResidentWeightBuffer>,
    r_w: std::sync::Arc<ResidentWeightBuffer>,
}

/// Seven cache lookups, exactly as the dense stack does per layer per
/// token.
///
/// This used to memoise the seven behind a thread-local keyed on
/// `attn_norm_w.as_ptr()` -- an address, with no length beside it and
/// no check that the bytes were still that layer's. It was a second,
/// weaker copy of a decision [`crate::resident_cache`] already makes,
/// in front of the caches that make it, so a recycled address served a
/// whole layer of another model's weights past two caches that would
/// have caught it. Two structures deciding one thing, and only one of
/// them checking.
fn moe_layer_resident(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    layer: &MoeLayerMetal<'_>,
) -> Result<MoeLayerResident, MetalError> {
    Ok(MoeLayerResident {
        attn_nw: resident_f32_shared(device, layer.attn_norm_w)?,
        ffn_nw: resident_f32_shared(device, layer.ffn_norm_w)?,
        q_w: resident_weight_buffer(device, layer.q.weights)?,
        k_w: resident_weight_buffer(device, layer.k.weights)?,
        v_w: resident_weight_buffer(device, layer.v.weights)?,
        o_w: resident_weight_buffer(device, layer.o.weights)?,
        r_w: resident_weight_buffer(device, layer.router.weights)?,
    })
}

/// One MoE layer into a Concurrent encoder using llama-style [`MemRanges`]
/// barriers (only on SRC↔DST / DST↔DST conflicts). Same shape as dense
/// [`launch_decode_dense_stack`] and llama `ggml_metal_op` + `mem_ranges`.
///
/// Fused Concurrent groups (fewer barriers): Q∥K∥V, extras+RoPE, KV stores.
#[allow(clippy::too_many_arguments)]
fn encode_moe_layer_fused(
    encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    spans: &mut crate::kernel_timing::SpanClock,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    scratch: &MoeDecodeScratch,
    layer_idx: usize,
    layer: &MoeLayerMetal<'_>,
    kv: &MetalKvBuffers,
    top_k: usize,
    norm_topk_prob: bool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    hidden_dim: usize,
    rope_layout: MetalRope,
    ff_buf: Option<&ProtocolObject<dyn MTLBuffer>>,
    pos: usize,
    rms_eps: f32,
) -> Result<(), MetalError> {
    let bound = moe_layer_resident(device, layer)?;
    // The sinks and `wo`'s bias, resident; nothing for a layer with neither.
    let tail = resident_attn_extras(device, &layer.extras)?;
    let oai = layer
        .oai
        .as_ref()
        .map(|o| {
            o.check(
                layer.packed.n_experts,
                layer.packed.ffn_rows,
                layer.packed.hidden_rows,
            );
            crate::moe_oai::MoeOaiResident::new(device, o)
        })
        .transpose()?;
    let attn_nw = &bound.attn_nw;
    let ffn_nw = &bound.ffn_nw;
    let q_w = &bound.q_w;
    let k_w = &bound.k_w;
    let v_w = &bound.v_w;
    let o_w = &bound.o_w;
    let r_w = &bound.r_w;

    // attn_norm: h → x_attn
    spans.span(cmd_buf, encoder, "attn_norm")?;
    {
        let srcs = [scratch.h.as_ref()];
        let dsts = [scratch.x_attn.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_rms_norm(
            encoder,
            device,
            &scratch.h,
            &attn_nw.buffer,
            &scratch.x_attn,
            hidden_dim as u32,
            rms_eps,
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    // Q∥K∥V — one Concurrent set (shared src, disjoint dsts).
    spans.span(cmd_buf, encoder, "qkv")?;
    {
        let srcs = [scratch.x_attn.as_ref()];
        let dsts = [scratch.q.as_ref(), scratch.k.as_ref(), scratch.v.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_matvec(encoder, device, &layer.q, q_w, &scratch.x_attn, &scratch.q)?;
        encode_matvec(encoder, device, &layer.k, k_w, &scratch.x_attn, &scratch.k)?;
        encode_matvec(encoder, device, &layer.v, v_w, &scratch.x_attn, &scratch.v)?;
        mrs.end_op(&srcs, &dsts);
    }
    // extras + RoPE on q/k — fused group (one barrier before in-place chain).
    // A layer that does not rotate encodes no RoPE (see the dense stack).
    if let Some(layer_rope) = layer.rope {
        spans.span(cmd_buf, encoder, "extras_rope")?;
        let srcs = [scratch.q.as_ref(), scratch.k.as_ref(), scratch.v.as_ref()];
        let dsts = [scratch.q.as_ref(), scratch.k.as_ref(), scratch.v.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_attn_extras(
            encoder,
            device,
            &layer.extras,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            layer.q.rows,
            layer.k.rows,
            layer.v.rows,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_eps,
        )?;
        // Concurrent: barrier before RoPE reads q/k/v written by extras.
        memory_barrier_resources(
            encoder,
            &[scratch.q.as_ref(), scratch.k.as_ref(), scratch.v.as_ref()],
        );
        encode_rope(
            encoder,
            device,
            rope_layout,
            RopeTarget {
                vecs: &scratch.q,
                n_heads: n_heads as u32,
            },
            Some(RopeTarget {
                vecs: &scratch.k,
                n_heads: n_kv_heads as u32,
            }),
            head_dim as u32,
            layer_rope.theta,
            pos as u32,
            ff_buf,
        )?;
        mrs.end_op(&srcs, &dsts);
    } else if layer.extras.encodes_anything() {
        spans.span(cmd_buf, encoder, "attn_extras")?;
        let srcs = [scratch.q.as_ref(), scratch.k.as_ref(), scratch.v.as_ref()];
        mrs.begin_op(encoder, &srcs, &srcs);
        encode_attn_extras(
            encoder,
            device,
            &layer.extras,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            layer.q.rows,
            layer.k.rows,
            layer.v.rows,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_eps,
        )?;
        mrs.end_op(&srcs, &srcs);
    }
    let token_elems = (n_kv_heads * head_dim) as u32;
    // ROWS: the token lands after the slot's rows; `pos` only rotates.
    let row = kv.seq_len;
    let offset = (row * n_kv_heads * head_dim) as u32;
    spans.span(cmd_buf, encoder, "kv_append")?;
    {
        let srcs = [scratch.k.as_ref(), scratch.v.as_ref()];
        let dsts = [kv.k.as_ref(), kv.v.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        // RoPE must complete before KV store (begin_op may already barrier).
        encode_kv_store_append(
            encoder,
            device,
            &scratch.k,
            &scratch.v,
            kv,
            offset,
            token_elems,
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    // Attention, the sinks and the sliding window included.
    spans.span(cmd_buf, encoder, "gqa")?;
    {
        // `encode_gqa_with_kv` tracks itself: with a quantized KV cache it
        // also writes a shared f16 dequant scratch no caller can name.
        encode_gqa_with_kv(
            encoder,
            mrs,
            device,
            &scratch.q,
            kv,
            &scratch.attn,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            (row + 1) as u32,
            // Sliding window: the last `window` rows, this one included
            // (`causal_gqa_attention_windowed`). A windowed layer's rows
            // are its positions: no image reaches one.
            layer.window.map_or(0, |w| (row + 1).saturating_sub(w)) as u32,
            layer.extras.attn_logit_softcap,
            tail.sinks(),
        )?;
    }
    spans.span(cmd_buf, encoder, "o_proj")?;
    {
        let srcs = [scratch.attn.as_ref()];
        let dsts = [scratch.o.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_matvec(encoder, device, &layer.o, o_w, &scratch.attn, &scratch.o)?;
        mrs.end_op(&srcs, &dsts);
    }
    if layer.extras.o_bias.is_some() {
        spans.span(cmd_buf, encoder, "o_bias")?;
    }
    tail.encode_o_bias(encoder, mrs, device, &scratch.o, hidden_dim, 1)?;
    spans.span(cmd_buf, encoder, "add_ffn_norm")?;
    {
        let srcs = [scratch.h.as_ref(), scratch.o.as_ref()];
        let dsts = [scratch.h.as_ref(), scratch.x2.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_add_rms_norm(
            encoder,
            device,
            &scratch.h,
            &scratch.o,
            &ffn_nw.buffer,
            &scratch.x2,
            hidden_dim as u32,
            rms_eps,
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    spans.span(cmd_buf, encoder, "router")?;
    {
        let srcs = [scratch.x2.as_ref()];
        let dsts = [scratch.router.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_matvec(
            encoder,
            device,
            &layer.router,
            r_w,
            &scratch.x2,
            &scratch.router,
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    spans.span(cmd_buf, encoder, "topk")?;
    {
        let srcs = [scratch.router.as_ref()];
        let dsts = [scratch.ids.buffer(), scratch.route.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        // One token, but the *batch* kernel: it spreads the softmax and
        // each of the k selection passes over a simdgroup and keeps `probs`
        // in threadgroup memory. Its single-token twin ran the whole thing
        // on lane 0 out of a private `float[256]` and cost ~1.3-2.2 ms/tok
        // across 16 layers (see the plan's MoE decode diagnosis).
        encode_moe_topk_softmax_batch(
            encoder,
            device,
            &scratch.router,
            scratch.ids.binding(layer_idx),
            &scratch.route,
            layer.router.rows as u32,
            top_k as u32,
            // gpt-oss's `SOFTMAX_WEIGHT` gating is a softmax over the
            // winners alone, whatever the file's renormalize flag says
            // (`gpt_oss_route` on the host).
            norm_topk_prob || oai.is_some(),
            1,
            // gpt-oss: `ffn_gate_inp.bias` on the logits before selection.
            oai.as_ref().map(|o| &*o.router_bias.buffer),
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    spans.span(cmd_buf, encoder, "gate_up_id")?;
    {
        let srcs = [scratch.x2.as_ref(), scratch.ids.buffer()];
        let dsts = [scratch.gate.as_ref(), scratch.up.as_ref()];
        mrs.begin_op(encoder, &srcs, &dsts);
        encode_q4_0_moe_gate_up_id(
            encoder,
            device,
            &scratch.x2,
            &layer.packed,
            scratch.ids.binding(layer_idx),
            &scratch.gate,
            &scratch.up,
            top_k as u32,
            1,
        )?;
        mrs.end_op(&srcs, &dsts);
    }
    let srcs = [
        scratch.x2.as_ref(),
        scratch.ids.buffer(),
        scratch.route.as_ref(),
        scratch.gate.as_ref(),
        scratch.up.as_ref(),
        scratch.h.as_ref(),
    ];
    let dsts = [
        scratch.act.as_ref(),
        scratch.expert_out.as_ref(),
        scratch.h.as_ref(),
    ];
    mrs.begin_op(encoder, &srcs, &dsts);
    encode_q4_0_moe_id(
        encoder,
        spans,
        cmd_buf,
        device,
        &scratch.x2,
        &layer.packed,
        scratch.ids.binding(layer_idx),
        &scratch.route,
        &scratch.gate,
        &scratch.up,
        &scratch.act,
        &scratch.expert_out,
        &scratch.h,
        top_k as u32,
        1,
        true,
        true,
        oai.as_ref(),
    )?;
    mrs.end_op(&srcs, &dsts);
    Ok(())
}

/// One MoE layer, one CB (llama graph style): attn → residual → ffn_norm →
/// F32 router → GPU softmax top-k → packed Q4_0 experts → residual.
/// Returns selected expert ids (for hotness accounting). Updates `kv.seq_len`.
#[allow(clippy::too_many_arguments)]
pub fn launch_moe_decode_layer_fused(
    step: &mut MoeDecodeStep,
    attn_norm_w: &Arc<[f32]>,
    q_launch: &MatvecLaunch<'_>,
    k_launch: &MatvecLaunch<'_>,
    v_launch: &MatvecLaunch<'_>,
    o_launch: &MatvecLaunch<'_>,
    kv: &mut MetalKvBuffers,
    ffn_norm_w: &Arc<[f32]>,
    router_launch: &MatvecLaunch<'_>,
    packed: &MoePackedQ4<'_>,
    top_k: usize,
    norm_topk_prob: bool,
    n_heads: usize,
    rope_layout: MetalRope,
    // This layer's rotation, BOTH halves in one value. Two loose
    // parameters here is how a per-layer base ended up beside a
    // stack-wide divisor set at four call sites; see `LayerRope`.
    rope: LayerRope<'_>,
    pos: usize,
    rms_eps: f32,
    extras: &AttnExtras<'_>,
) -> Result<Vec<usize>, MetalError> {
    // No destructure here: this launch forwards the whole `LayerRope`
    // to the stack below, which is the point of it being one value.
    let layer = MoeLayerMetal {
        attn_norm_w,
        ffn_norm_w,
        q: MatvecLaunch {
            kernel_src: q_launch.kernel_src,
            fn_name: q_launch.fn_name,
            block_bytes: q_launch.block_bytes,
            block_elems: q_launch.block_elems,
            weights: q_launch.weights,
            rows: q_launch.rows,
            row_bytes: q_launch.row_bytes,
            rows_per_tg: q_launch.rows_per_tg,
        },
        k: MatvecLaunch {
            kernel_src: k_launch.kernel_src,
            fn_name: k_launch.fn_name,
            block_bytes: k_launch.block_bytes,
            block_elems: k_launch.block_elems,
            weights: k_launch.weights,
            rows: k_launch.rows,
            row_bytes: k_launch.row_bytes,
            rows_per_tg: k_launch.rows_per_tg,
        },
        v: MatvecLaunch {
            kernel_src: v_launch.kernel_src,
            fn_name: v_launch.fn_name,
            block_bytes: v_launch.block_bytes,
            block_elems: v_launch.block_elems,
            weights: v_launch.weights,
            rows: v_launch.rows,
            row_bytes: v_launch.row_bytes,
            rows_per_tg: v_launch.rows_per_tg,
        },
        o: MatvecLaunch {
            kernel_src: o_launch.kernel_src,
            fn_name: o_launch.fn_name,
            block_bytes: o_launch.block_bytes,
            block_elems: o_launch.block_elems,
            weights: o_launch.weights,
            rows: o_launch.rows,
            row_bytes: o_launch.row_bytes,
            rows_per_tg: o_launch.rows_per_tg,
        },
        router: MatvecLaunch {
            kernel_src: router_launch.kernel_src,
            fn_name: router_launch.fn_name,
            block_bytes: router_launch.block_bytes,
            block_elems: router_launch.block_elems,
            weights: router_launch.weights,
            rows: router_launch.rows,
            row_bytes: router_launch.row_bytes,
            rows_per_tg: router_launch.rows_per_tg,
        },
        packed: MoePackedQ4 {
            gate: packed.gate,
            up: packed.up,
            down: packed.down,
            gate_stride: packed.gate_stride,
            up_stride: packed.up_stride,
            down_stride: packed.down_stride,
            n_experts: packed.n_experts,
            ffn_rows: packed.ffn_rows,
            hidden_rows: packed.hidden_rows,
            gate_row_bytes: packed.gate_row_bytes,
            up_row_bytes: packed.up_row_bytes,
            down_row_bytes: packed.down_row_bytes,
            gate_kind: packed.gate_kind,
            up_kind: packed.up_kind,
            down_kind: packed.down_kind,
        },
        extras: AttnExtras {
            q_bias: extras.q_bias,
            k_bias: extras.k_bias,
            v_bias: extras.v_bias,
            q_norm: extras.q_norm,
            k_norm: extras.k_norm,
            v_norm: extras.v_norm,
            attn_logit_softcap: extras.attn_logit_softcap,
            sinks: extras.sinks,
            o_bias: extras.o_bias,
        },
        rope: Some(rope),
        window: None,
        oai: None,
    };
    let out = launch_moe_decode_stack(
        step,
        std::slice::from_ref(&layer),
        std::slice::from_mut(kv),
        top_k,
        norm_topk_prob,
        n_heads,
        rope_layout,
        pos,
        rms_eps,
        None,
        None,
        false,
        None,
    )?;
    Ok(out.1.into_iter().next().unwrap_or_default())
}

/// All MoE layers in **one** command buffer (one wait) — dense-stack
/// equivalent for OLMoE. Returns `(hidden_or_logits_or_argmax, per_layer_expert_ids)`.
/// The residual is `step`'s ([`MoeDecodeStep::seeded`]). When `embd` is
/// `Some`, gathers the token row into it on-GPU (no host seed upload).
///
/// With `final_norm_w` + `output`, folds lm_head on-GPU. `argmax_only`
/// downloads a 1-element `vec![token_id as f32]` (same contract as dense).
#[allow(clippy::too_many_arguments)]
pub fn launch_moe_decode_stack(
    step: &mut MoeDecodeStep,
    layers: &[MoeLayerMetal<'_>],
    kvs: &mut [MetalKvBuffers],
    top_k: usize,
    norm_topk_prob: bool,
    n_heads: usize,
    rope_layout: MetalRope,
    pos: usize,
    rms_eps: f32,
    final_norm_w: Option<&Arc<[f32]>>,
    output: Option<&MatvecLaunch<'_>>,
    argmax_only: bool,
    embd: Option<&EmbdGatherMetal<'_>>,
) -> Result<(Vec<f32>, Vec<Vec<usize>>), MetalError> {
    assert!(!layers.is_empty());
    assert_eq!(layers.len(), kvs.len());
    assert!(top_k > 0 && top_k <= 8);
    // Every layer's experts need an id kernel, checked before anything
    // is encoded: an encode that failed halfway used to leave the
    // command buffer half-built and return a bare `CommandFailed` (#448).
    for layer in layers {
        let p = &layer.packed;
        if let Some(kind) =
            crate::gpu::moe_packed_mul_mv_id_missing(p.gate_kind, p.up_kind, p.down_kind)
        {
            return Err(MetalError::NoMoeIdKernel(kind));
        }
    }
    let hidden_dim = layers[0].packed.hidden_rows;
    let head_dim = kvs[0].head_dim;
    let n_kv_heads = kvs[0].n_kv_heads;
    for kv in kvs.iter() {
        assert_eq!(kv.head_dim, head_dim);
        assert_eq!(kv.n_kv_heads, n_kv_heads);
        // `pos` is the token's RoPE position; it lands at row
        // `kv.seq_len` of every slot, past `pos` after an image.
        assert_eq!(kv.seq_len, kvs[0].seq_len, "every slot holds the same rows");
        if kv.seq_len >= kv.capacity {
            return Err(MetalError::CommandFailed);
        }
    }

    if let Some(e) = embd {
        assert_eq!(e.n_cols, hidden_dim);
        assert!(e.token_id < e.rows);
    }

    for layer in layers {
        assert_freq_factors_len(
            layer.rope.and_then(|r| r.freq_factors).map(|f| &f[..]),
            rope_layout,
            head_dim,
        );
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    // One resident buffer per layer, as the dense stack does: the cache
    // keys on (pointer, len), so a model's one or two divisor sets are
    // uploaded once and every other layer is a hit.
    let ff_resident = layers
        .iter()
        .map(|l| match l.rope.and_then(|r| r.freq_factors) {
            Some(ff) => resident_f32_shared(device, ff).map(Some),
            None => Ok(None),
        })
        .collect::<Result<Vec<_>, MetalError>>()?;

    step.launch(hidden_dim, |scratch| {
        let max_q = layers.iter().map(|l| l.q.rows).max().unwrap();
        let max_k = layers.iter().map(|l| l.k.rows).max().unwrap();
        let max_ffn = layers.iter().map(|l| l.packed.ffn_rows).max().unwrap();
        let max_router = layers.iter().map(|l| l.router.rows).max().unwrap();
        moe_scratch_ensure_caps(device, scratch, max_q, max_k, max_ffn, top_k, max_router)?;
        // One id slot per layer. Grow before encoding: the harvest below
        // reads it after the command buffer this call already waits on,
        // so recording hotness costs no dispatch and no extra sync.
        scratch.ids.ensure(device, top_k, layers.len())?;
        if let Some(out_l) = output {
            moe_scratch_ensure_logits(device, scratch, out_l.rows)?;
        }

        let clock = crate::timing::SubmitClock::start();
        let mut cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
        // llama.cpp / dense-stack: one Concurrent encoder for the full graph,
        // barriers only via MemRanges (ggml_mem_ranges).
        let mut encoder = compute_encoder_concurrent(&cmd_buf)?;
        let early = crate::timing::early_commit_layer(layers.len());
        let mut mrs = MemRanges::new();
        // `FRINK_METAL_KERNEL_TIMING=1`: one sampled encoder per op
        // group, as the dense stack does; a no-op otherwise, and never
        // beside the early split (`early_commit_layer` is `None` under
        // it). No layer opens more than 18 groups; gpt-oss opens 14.
        let mut spans = crate::kernel_timing::SpanClock::begin(device, 18 * layers.len() + 8);
        spans.span(&cmd_buf, &mut encoder, "(empty encoder)")?;

        let _embd_w = if let Some(e) = embd {
            let w = resident_weight_buffer(device, e.weights)?;
            let srcs: [&ProtocolObject<dyn MTLBuffer>; 0] = [];
            let dsts = [scratch.h.as_ref()];
            spans.span(&cmd_buf, &mut encoder, "embd_gather")?;
            mrs.begin_op(&encoder, &srcs, &dsts);
            encode_get_rows(
                &encoder,
                device,
                e.kind,
                &w,
                &scratch.h,
                e.row_bytes as u32,
                e.n_cols as u32,
                e.token_id as u32,
            )?;
            mrs.end_op(&srcs, &dsts);
            Some(w)
        } else {
            None
        };

        for (layer_idx, (layer, kv)) in layers.iter().zip(kvs.iter()).enumerate() {
            if early == Some(layer_idx) {
                encoder.endEncoding();
                cmd_buf.commit();
                cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
                encoder = compute_encoder_concurrent(&cmd_buf)?;
                mrs = MemRanges::new();
            }
            encode_moe_layer_fused(
                &mut encoder,
                &mut spans,
                &cmd_buf,
                &mut mrs,
                device,
                scratch,
                layer_idx,
                layer,
                kv,
                top_k,
                norm_topk_prob,
                n_heads,
                n_kv_heads,
                head_dim,
                hidden_dim,
                rope_layout,
                ff_resident[layer_idx].as_ref().map(|b| b.buffer.as_ref()),
                pos,
                rms_eps,
            )?;
        }

        // final_norm → optional lm_head → optional argmax (dense-stack parity).
        let (download_n, download_logits, download_argmax) = if let Some(fnw) = final_norm_w {
            assert_eq!(fnw.len(), hidden_dim);
            let fn_buf = resident_f32_shared(device, fnw)?;
            spans.span(&cmd_buf, &mut encoder, "final_norm")?;
            {
                let srcs = [scratch.h.as_ref()];
                let dsts = [scratch.x_attn.as_ref()];
                mrs.begin_op(&encoder, &srcs, &dsts);
                encode_rms_norm(
                    &encoder,
                    device,
                    &scratch.h,
                    &fn_buf.buffer,
                    &scratch.x_attn,
                    hidden_dim as u32,
                    rms_eps,
                )?;
                mrs.end_op(&srcs, &dsts);
            }
            if let Some(out_l) = output {
                let logits = scratch.logits.as_ref().ok_or(MetalError::CommandFailed)?;
                assert!(out_l.rows <= scratch.logits_cap);
                let out_w = resident_weight_buffer(device, out_l.weights)?;
                spans.span(&cmd_buf, &mut encoder, "lm_head")?;
                {
                    let srcs = [scratch.x_attn.as_ref()];
                    let dsts = [logits.as_ref()];
                    mrs.begin_op(&encoder, &srcs, &dsts);
                    encode_matvec(&encoder, device, out_l, &out_w, &scratch.x_attn, logits)?;
                    mrs.end_op(&srcs, &dsts);
                }
                if argmax_only {
                    spans.span(&cmd_buf, &mut encoder, "argmax")?;
                    {
                        let srcs = [logits.as_ref()];
                        let dsts = [scratch.argmax_idx.as_ref()];
                        mrs.begin_op(&encoder, &srcs, &dsts);
                        encode_argmax(
                            &encoder,
                            device,
                            logits,
                            &scratch.argmax_idx,
                            out_l.rows as u32,
                        )?;
                        mrs.end_op(&srcs, &dsts);
                    }
                    (1, false, true)
                } else {
                    (out_l.rows, true, false)
                }
            } else {
                (hidden_dim, false, false)
            }
        } else {
            assert!(output.is_none(), "MoE stack lm_head requires final_norm");
            (hidden_dim, false, false)
        };

        encoder.endEncoding();
        crate::timing::commit_wait_note(&cmd_buf, "moe-decode/tok", 32, clock);
        spans.finish(&cmd_buf, "moe-decode/tok", 32);

        for kv in kvs.iter_mut() {
            kv.seq_len += 1;
        }

        // Every layer's routed-expert selection, read once from the id log
        // after the wait above (no extra sync). This is what feeds
        // `MoeWeights::activation_counts`, and through it the expert
        // residency/placement plan -- which ranked every expert equal at
        // zero on Metal for as long as this returned empty vectors.
        let all_ids = scratch.ids.harvest(layers.len(), top_k);

        if download_argmax {
            let ptr = scratch.argmax_idx.contents();
            let idx = unsafe { *(ptr.as_ptr() as *const u32) as usize };
            return Ok((vec![idx as f32], all_ids));
        }

        let src: &ProtocolObject<dyn MTLBuffer> = if download_logits {
            scratch
                .logits
                .as_ref()
                .ok_or(MetalError::CommandFailed)?
                .as_ref()
        } else if final_norm_w.is_some() {
            scratch.x_attn.as_ref()
        } else {
            scratch.h.as_ref()
        };
        let n = if download_logits {
            download_n
        } else {
            hidden_dim
        };
        let out = unsafe {
            std::slice::from_raw_parts(src.contents().as_ptr() as *const f32, n).to_vec()
        };
        Ok((out, all_ids))
    })
}
