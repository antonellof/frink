//! Dense layers over a prompt batch.

use super::*;
use crate::altup::{AltupGuard, Planes, Step};

/// Per-layer `mul_mm_sg` launches for [`launch_prefill_dense_layer`] /
/// [`launch_prefill_dense_stack`].
pub struct PrefillDenseLayerMetal<'a> {
    pub attn_norm_w: &'a Arc<[f32]>,
    pub ffn_norm_w: &'a Arc<[f32]>,
    pub q: MulMmSgLaunch<'a>,
    /// This layer's own K/V projections and cache slot, or the slot of
    /// an earlier layer it attends over; see [`LayerKv`].
    pub kv: LayerKv<MulMmSgLaunch<'a>>,
    pub o: MulMmSgLaunch<'a>,
    /// Dense SwiGLU/GeGLU FFN, or a routed-expert MoE FFN. The attention
    /// half of the layer is identical either way.
    pub ffn: PrefillFfnMetal<'a>,
    pub post_attn_norm: Option<&'a Arc<[f32]>>,
    pub post_ffn_norm: Option<&'a Arc<[f32]>>,
    /// QKV bias / QK-norm (Qwen2.5, Qwen3, Gemma-3). Applied after GEMM,
    /// before RoPE — same order as the CPU / decode paths.
    pub extras: AttnExtras<'a>,
    /// This layer's RoPE base AND divisors, or `None` where this layer
    /// does not rotate at all; see [`LayerRope`].
    pub rope: Option<LayerRope<'a>>,
    /// Layer index for [`PrefillCbCache`] keying only.
    pub layer_idx: u32,
    /// Sliding-window size for this layer (`None` = full causal), applied
    /// per query inside the attention kernel ([`AttnMask`]): query at
    /// position `p` reads keys `(p - window, p]`, llama.cpp's
    /// `LLAMA_SWA_TYPE_STANDARD`. A chunked window is not this; see
    /// [`DenseLayerMetal::window`].
    pub window: Option<usize>,
    /// Gemma-4's per-layer embedding gate; see
    /// [`DenseLayerMetal::per_layer`].
    pub per_layer: Option<PerLayerGateMetal<'a, MulMmSgLaunch<'a>>>,
    /// Gemma-4's `layer_output_scale`.
    pub out_scale: Option<f32>,
    /// Gemma 3n's streams; see [`DenseLayerMetal::streams`].
    pub streams: Option<LayerAltupMetal<'a, MulMmSgLaunch<'a>>>,
}

/// FFN half of a fused-prefill-stack layer.
// One a layer, on the launch's stack and gone with it.
#[allow(clippy::large_enum_variant)]
pub enum PrefillFfnMetal<'a> {
    Dense {
        gate: MulMmSgLaunch<'a>,
        up: MulMmSgLaunch<'a>,
        down: MulMmSgLaunch<'a>,
    },
    /// Routed experts through the id kernels with the router and top-k run
    /// on the GPU, so the layer still adds no command buffer of its own.
    Moe(crate::gpu::PrefillMoeMetal<'a>),
}

impl<'a> PrefillFfnMetal<'a> {
    /// Intermediate FFN width (dense rows, or one expert's rows).
    fn ffn_rows(&self) -> usize {
        match self {
            Self::Dense { gate, .. } => gate.rows,
            Self::Moe(moe) => moe.packed.ffn_rows,
        }
    }

    fn hidden_out_rows(&self) -> usize {
        match self {
            Self::Dense { down, .. } => down.rows,
            Self::Moe(moe) => moe.packed.hidden_rows,
        }
    }

    pub(super) fn dense(
        &self,
    ) -> Option<(&MulMmSgLaunch<'a>, &MulMmSgLaunch<'a>, &MulMmSgLaunch<'a>)> {
        match self {
            Self::Dense { gate, up, down } => Some((gate, up, down)),
            Self::Moe(_) => None,
        }
    }
}

struct PrefillDenseLayerResident {
    attn_nw: std::sync::Arc<ResidentF32Buffer>,
    ffn_nw: std::sync::Arc<ResidentF32Buffer>,
    q_w: std::sync::Arc<ResidentWeightBuffer>,
    /// `None` on a layer that reads another layer's KV.
    kv_w: Option<(
        std::sync::Arc<ResidentWeightBuffer>,
        std::sync::Arc<ResidentWeightBuffer>,
    )>,
    o_w: std::sync::Arc<ResidentWeightBuffer>,
    ffn_w: PrefillFfnResident,
    post_attn_w: Option<std::sync::Arc<ResidentF32Buffer>>,
    post_ffn_w: Option<std::sync::Arc<ResidentF32Buffer>>,
    extras: AttnExtrasResident,
}

enum PrefillFfnResident {
    Dense {
        gate_w: std::sync::Arc<ResidentWeightBuffer>,
        up_w: std::sync::Arc<ResidentWeightBuffer>,
        down_w: std::sync::Arc<ResidentWeightBuffer>,
    },
    Moe {
        packed: crate::gpu::MoePackedResident,
        router_w: std::sync::Arc<ResidentWeightBuffer>,
        oai: Option<crate::moe_oai::MoeOaiResident>,
    },
}

fn resident_prefill_dense_layer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    layer: &PrefillDenseLayerMetal<'_>,
    hidden_dim: usize,
) -> Result<PrefillDenseLayerResident, MetalError> {
    let post_attn_w = if let Some(post) = layer.post_attn_norm {
        assert_eq!(post.len(), hidden_dim);
        Some(resident_f32_shared(device, post)?)
    } else {
        None
    };
    let post_ffn_w = if let Some(post) = layer.post_ffn_norm {
        assert_eq!(post.len(), hidden_dim);
        Some(resident_f32_shared(device, post)?)
    } else {
        None
    };
    let ffn_w = match &layer.ffn {
        PrefillFfnMetal::Dense { gate, up, down } => PrefillFfnResident::Dense {
            gate_w: resident_weight_buffer(device, gate.weights)?,
            up_w: resident_weight_buffer(device, up.weights)?,
            down_w: resident_weight_buffer(device, down.weights)?,
        },
        PrefillFfnMetal::Moe(moe) => PrefillFfnResident::Moe {
            packed: crate::gpu::moe_packed_resident(device, &moe.packed)?,
            router_w: crate::gpu::resident_weight_buffer(device, moe.router.weights)?,
            oai: moe
                .oai
                .as_ref()
                .map(|o| {
                    o.check(
                        moe.packed.n_experts,
                        moe.packed.ffn_rows,
                        moe.packed.hidden_rows,
                    );
                    crate::moe_oai::MoeOaiResident::new(device, o)
                })
                .transpose()?,
        },
    };
    Ok(PrefillDenseLayerResident {
        attn_nw: resident_f32_shared(device, layer.attn_norm_w)?,
        ffn_nw: resident_f32_shared(device, layer.ffn_norm_w)?,
        q_w: resident_weight_buffer(device, layer.q.weights)?,
        kv_w: match layer.kv.own() {
            Some((k, v)) => Some((
                resident_weight_buffer(device, k.weights)?,
                resident_weight_buffer(device, v.weights)?,
            )),
            None => None,
        },
        o_w: resident_weight_buffer(device, layer.o.weights)?,
        ffn_w,
        post_attn_w,
        post_ffn_w,
        extras: resident_attn_extras(device, &layer.extras)?,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_prefill_dense_layer(
    encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    spans: &mut crate::kernel_timing::SpanClock,
    cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    layer: &PrefillDenseLayerMetal<'_>,
    resident: &PrefillDenseLayerResident,
    scratch: &PrefillScratch,
    act: ActPlane<'_>,
    lanes: &[AttnLane<'_>],
    n_heads: usize,
    batch: usize,
    hidden_dim: usize,
    rope_layout: MetalRope,
    rope: EncodedRope<'_>,
    positions: EncodedPositions<'_>,
    rms_eps: f32,
    gelu_ffn: bool,
    score: Score,
    ple: Option<(
        &PleInputMetal<'_, MulMmSgLaunch<'_>>,
        &crate::ple::PleScratch,
    )>,
    planes: Option<Planes<'_>>,
) -> Result<(), MetalError> {
    // One geometry for every lane: `check_lanes`.
    let kv = lanes[0].kv;
    let n_kv_heads = kv.n_kv_heads;
    let head_dim = kv.head_dim;
    let own_kv = layer.kv.own().zip(resident.kv_w.as_ref());
    let h_buf = &*scratch.h;
    let x2_buf = &*scratch.x2;
    let q_buf = &*scratch.q;
    let k_buf = &*scratch.k;
    let v_buf = &*scratch.v;
    let attn_buf = &*scratch.attn;
    let o_buf = &*scratch.o;
    let gate_buf = &*scratch.gate;
    let up_buf = &*scratch.up;
    let down_buf = &*scratch.down;
    let act_buf = &*scratch.act;
    let streams = planes.zip(layer.streams.as_ref());
    // What a step of the streams encodes with, wherever the encoder is now.
    macro_rules! step {
        () => {
            &mut Step {
                enc: encoder,
                mrs,
                device,
                eps: rms_eps,
            }
        };
    }
    if let Some((p, l)) = streams {
        spans.span(cmd_buf, encoder, "pf_streams_predict")?;
        p.predict(step!(), l, h_buf, scratch.free())?;
    }

    // attn_norm: h → the activation plane, as half where only the GEMM
    // reads it.
    spans.span(cmd_buf, encoder, "pf_attn_norm")?;
    mrs.begin_op(encoder, &[h_buf], &[act_buf]);
    let attn_nw = &resident.attn_nw.buffer;
    act.rms_norm(encoder, device, h_buf, attn_nw, hidden_dim, rms_eps)?;
    mrs.end_op(&[h_buf], &[act_buf]);

    // Q ∥ K ∥ V — one Concurrent set (shared src, disjoint dsts). Q alone
    // on a layer that reads another layer's KV.
    spans.span(cmd_buf, encoder, "pf_qkv")?;
    let qkv: &[&ProtocolObject<dyn MTLBuffer>] = if own_kv.is_some() {
        &[q_buf, k_buf, v_buf]
    } else {
        &[q_buf]
    };
    mrs.begin_op(encoder, &[act_buf], qkv);
    act.matmul(encoder, device, &layer.q, &resident.q_w, act_buf, q_buf)?;
    if let Some(((k, v), (k_w, v_w))) = own_kv {
        act.matmul(encoder, device, k, k_w, act_buf, k_buf)?;
        act.matmul(encoder, device, v, v_w, act_buf, v_buf)?;
    }
    mrs.end_op(&[act_buf], qkv);

    // QKV bias / QK-norm, in place on q/k/v.
    spans.span(cmd_buf, encoder, "pf_attn_extras")?;
    mrs.begin_op(encoder, qkv, qkv);
    encode_attn_extras_batch(
        encoder,
        device,
        &layer.extras,
        q_buf,
        k_buf,
        v_buf,
        layer.q.rows,
        own_kv.map_or(0, |((k, _), _)| k.rows),
        own_kv.map_or(0, |((_, v), _)| v.rows),
        n_heads,
        n_kv_heads,
        head_dim,
        batch,
        rms_eps,
        &resident.extras,
    )?;
    mrs.end_op(qkv, qkv);

    // RoPE q ∥ RoPE k, in place (disjoint buffers, so they overlap).
    //
    // `None` = this layer does not rotate (llama.cpp's per-layer
    // `use_rope`), and then there is simply no dispatch: q and k reach
    // the KV store and the attention exactly as the projections left
    // them, which is what `ggml` does when the graph never builds the
    // `ggml_rope_ext` node.
    if let Some((rope_theta, ff_buf)) = rope {
        spans.span(cmd_buf, encoder, "pf_rope")?;
        let qk: &[&ProtocolObject<dyn MTLBuffer>] = if own_kv.is_some() {
            &[q_buf, k_buf]
        } else {
            &[q_buf]
        };
        mrs.begin_op(encoder, qk, qk);
        encode_rope_batch(
            encoder,
            device,
            rope_layout,
            q_buf,
            n_heads as u32,
            head_dim as u32,
            rope_theta,
            positions,
            batch as u32,
            ff_buf,
        )?;
        if own_kv.is_some() {
            encode_rope_batch(
                encoder,
                device,
                rope_layout,
                k_buf,
                n_kv_heads as u32,
                head_dim as u32,
                rope_theta,
                positions,
                batch as u32,
                ff_buf,
            )?;
        }
        mrs.end_op(qk, qk);
    }

    // A lane's `kv.seq_len` is its slot's length BEFORE this batch for
    // every layer of the stack: the counters advance once, after the
    // wait. So the owner appends at `kv.seq_len` and a layer sharing its
    // slot attends over the same `kv.seq_len + rows` rows the owner just
    // wrote. Rows, not positions: those are `positions`, and part after
    // an image.
    if own_kv.is_some() {
        spans.span(cmd_buf, encoder, "pf_kv_append")?;
        encode_kv_append_lanes(encoder, mrs, device, k_buf, v_buf, lanes)?;
    }

    spans.span(cmd_buf, encoder, "pf_attention")?;
    encode_gqa_prefill_with_kv(
        encoder,
        mrs,
        device,
        q_buf,
        lanes,
        attn_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        score,
        AttnMask {
            sinks: resident.extras.sinks(),
            window: window_u32(layer.window),
            visible: None,
            blocks: None,
            more: None,
        },
    )?;

    spans.span(cmd_buf, encoder, "pf_attn_to_f16")?;
    let attn_act = act.stage(encoder, mrs, device, attn_buf, layer.q.rows)?;

    spans.span(cmd_buf, encoder, "pf_o_proj")?;
    mrs.begin_op(encoder, &[attn_act], &[o_buf]);
    act.matmul(encoder, device, &layer.o, &resident.o_w, attn_act, o_buf)?;
    mrs.end_op(&[attn_act], &[o_buf]);
    resident
        .extras
        .encode_o_bias(encoder, mrs, device, o_buf, hidden_dim, batch)?;

    if let Some(pw) = resident.post_attn_w.as_ref() {
        mrs.begin_op(encoder, &[o_buf], &[o_buf]);
        encode_rms_norm_batch(
            encoder,
            device,
            o_buf,
            &pw.buffer,
            o_buf,
            hidden_dim as u32,
            batch as u32,
            rms_eps,
        )?;
        mrs.end_op(&[o_buf], &[o_buf]);
    }

    // FFN input staging. The dense FFN only reads the activation plane, so
    // residual-add + RMSNorm (+ the f32→f16 convert) collapse into one
    // dispatch. The MoE FFN also routes on the f32 activations, so it keeps
    // the f32 `x2` write, and its id GEMMs read half at every batch.
    let ffn_is_moe = matches!(layer.ffn, PrefillFfnMetal::Moe(_));
    spans.span(cmd_buf, encoder, "pf_ffn_norm")?;
    if resident.post_attn_w.is_none() && !ffn_is_moe {
        mrs.begin_op(encoder, &[h_buf, o_buf], &[h_buf, act_buf]);
        let ffn_nw = &resident.ffn_nw.buffer;
        act.add_rms_norm(encoder, device, h_buf, o_buf, ffn_nw, hidden_dim, rms_eps)?;
        mrs.end_op(&[h_buf, o_buf], &[h_buf, act_buf]);
    } else {
        if resident.post_attn_w.is_none() {
            mrs.begin_op(encoder, &[h_buf, o_buf], &[h_buf, x2_buf]);
            encode_add_rms_norm_batch(
                encoder,
                device,
                h_buf,
                o_buf,
                &resident.ffn_nw.buffer,
                x2_buf,
                hidden_dim as u32,
                batch as u32,
                rms_eps,
            )?;
            mrs.end_op(&[h_buf, o_buf], &[h_buf, x2_buf]);
        } else {
            if let Some((p, l)) = streams {
                // The plane still holds the normed rows, in f32 (`twins`).
                p.laurel(step!(), l, act_buf, gate_buf, down_buf)?;
                p.join(step!(), h_buf, o_buf, down_buf)?;
            } else {
                mrs.begin_op(encoder, &[h_buf, o_buf], &[h_buf]);
                encode_vec_add(encoder, device, h_buf, o_buf, (batch * hidden_dim) as u32)?;
                mrs.end_op(&[h_buf, o_buf], &[h_buf]);
            }
            if ffn_is_moe {
                mrs.begin_op(encoder, &[h_buf], &[x2_buf]);
                encode_rms_norm_batch(
                    encoder,
                    device,
                    h_buf,
                    &resident.ffn_nw.buffer,
                    x2_buf,
                    hidden_dim as u32,
                    batch as u32,
                    rms_eps,
                )?;
                mrs.end_op(&[h_buf], &[x2_buf]);
            } else {
                mrs.begin_op(encoder, &[h_buf], &[act_buf]);
                let ffn_nw = &resident.ffn_nw.buffer;
                act.rms_norm(encoder, device, h_buf, ffn_nw, hidden_dim, rms_eps)?;
                mrs.end_op(&[h_buf], &[act_buf]);
            }
        }
    }

    match (&layer.ffn, &resident.ffn_w) {
        (
            PrefillFfnMetal::Dense { gate, up, down },
            PrefillFfnResident::Dense {
                gate_w,
                up_w,
                down_w,
            },
        ) => {
            // gate ∥ up
            spans.span(cmd_buf, encoder, "pf_gate_up")?;
            mrs.begin_op(encoder, &[act_buf], &[gate_buf, up_buf]);
            act.matmul(encoder, device, gate, gate_w, act_buf, gate_buf)?;
            act.matmul(encoder, device, up, up_w, act_buf, up_buf)?;
            mrs.end_op(&[act_buf], &[gate_buf, up_buf]);
            if let Some((p, by)) = streams.and_then(|(p, l)| Some((p, l.sparse?))) {
                spans.span(cmd_buf, encoder, "pf_streams_sparsify")?;
                p.sparsify(step!(), by, gate_buf, gate.rows)?;
            }

            // SwiGLU/GeGLU straight into the plane `down` reads.
            let ffn_elems = (batch * gate.rows) as u32;
            spans.span(cmd_buf, encoder, "pf_glu")?;
            mrs.begin_op(encoder, &[gate_buf, up_buf], &[act_buf]);
            act.glu(encoder, device, gate_buf, up_buf, ffn_elems, gelu_ffn)?;
            mrs.end_op(&[gate_buf, up_buf], &[act_buf]);

            spans.span(cmd_buf, encoder, "pf_down")?;
            mrs.begin_op(encoder, &[act_buf], &[down_buf]);
            act.matmul(encoder, device, down, down_w, act_buf, down_buf)?;
            mrs.end_op(&[act_buf], &[down_buf]);
        }
        (
            PrefillFfnMetal::Moe(moe),
            PrefillFfnResident::Moe {
                packed,
                router_w,
                oai,
            },
        ) => {
            // Opens its own spans, one per part (`moe_router`, ...).
            crate::gpu::encode_moe_prefill_ffn(
                encoder,
                spans,
                cmd_buf,
                mrs,
                device,
                moe,
                packed,
                router_w,
                oai.as_ref(),
                x2_buf,
                x2_buf,
                act_buf,
                down_buf,
                batch,
            )?;
        }
        // resident_prefill_dense_layer builds the resident half from the
        // same enum, so the mixed arms are unreachable.
        _ => return Err(MetalError::CommandFailed),
    }
    if let Some(pw) = resident.post_ffn_w.as_ref() {
        mrs.begin_op(encoder, &[down_buf], &[down_buf]);
        encode_rms_norm_batch(
            encoder,
            device,
            down_buf,
            &pw.buffer,
            down_buf,
            hidden_dim as u32,
            batch as u32,
            rms_eps,
        )?;
        mrs.end_op(&[down_buf], &[down_buf]);
    }

    spans.span(cmd_buf, encoder, "pf_residual")?;
    mrs.begin_op(encoder, &[h_buf, down_buf], &[h_buf]);
    encode_vec_add(
        encoder,
        device,
        h_buf,
        down_buf,
        (batch * hidden_dim) as u32,
    )?;
    mrs.end_op(&[h_buf, down_buf], &[h_buf]);

    if let Some((p, l)) = streams {
        spans.span(cmd_buf, encoder, "pf_streams_correct")?;
        p.correct(step!(), l, h_buf, scratch.free())?;
    }
    if let Some(gate) = layer.per_layer.as_ref() {
        let (p, sc) = ple.expect("a per-layer gate with no PLE plane");
        spans.span(cmd_buf, encoder, "pf_per_layer_gate")?;
        gate.encode_prefill(
            encoder,
            mrs,
            device,
            sc,
            p.n_layer,
            &crate::ple::GateScratch {
                h: h_buf,
                gate: gate_buf,
                act: up_buf,
                out: down_buf,
                half: Some(act),
                streams: planes,
            },
            hidden_dim,
            batch,
            rms_eps,
        )?;
    }
    if let Some(scale) = layer.out_scale {
        spans.span(cmd_buf, encoder, "pf_out_scale")?;
        crate::ple::encode_out_scale(encoder, mrs, device, h_buf, scale, batch * hidden_dim)?;
    }
    Ok(())
}

/// A run of layers over one batch: what every launch of it checks and
/// encodes, whatever feeds its first layer and reads its last.
#[derive(Clone, Copy)]
pub(super) struct StackRun<'a> {
    pub(super) layers: &'a [PrefillDenseLayerMetal<'a>],
    pub(super) n_heads: usize,
    pub(super) batch: usize,
    /// Rows of the lane ahead of these that no layer here runs. They are
    /// in its caches ([`OutputRows`]).
    pub(super) skipped: usize,
    pub(super) rope_layout: MetalRope,
    pub(super) rms_eps: f32,
    pub(super) gelu_ffn: bool,
    pub(super) score: Score,
    pub(super) ple: Option<&'a PleInputMetal<'a, MulMmSgLaunch<'a>>>,
    pub(super) streams: Option<&'a AltupMetal<MulMmSgLaunch<'a>>>,
}

impl StackRun<'_> {
    pub(super) fn hidden_dim(&self) -> usize {
        self.layers[0].attn_norm_w.len()
    }

    /// The scratch the run needs. `Err` for a batch the lanes have no room
    /// for; panics on shapes that do not fit together.
    pub(super) fn check(
        &self,
        lanes: &[StackLane<'_>],
        positions: &RopePositions<'_>,
    ) -> Result<PrefillScratchCaps, MetalError> {
        let (layers, batch, ple) = (self.layers, self.batch, self.ple);
        // One row is one request's step in a continuous batch. A single
        // sequence's own decode step has its own launch
        // (`crate::few_row::takes_batch`, which its callers ask).
        assert!(batch > 0);
        assert!(!layers.is_empty());
        check_lanes(lanes, batch, positions)?;
        // The shape of every lane's caches.
        let kvs = &*lanes[0].kvs;
        let hidden_dim = self.hidden_dim();
        let owned = crate::decode_dense::check_layer_kv(
            layers.iter().map(|l| (l.kv, l.extras.touches_kv())),
            kvs.len(),
        );
        assert!(
            owned.iter().all(|o| *o),
            "a KV slot no layer of this stack writes"
        );
        if let Some(p) = ple {
            assert_eq!(p.model_proj.cols(), hidden_dim);
            p.check(batch, p.model_proj.rows);
        }
        if let Some(ends) = self.streams {
            crate::altup::check_ends(ends, hidden_dim);
        }
        for layer in layers.iter() {
            let kv = &kvs[layer.kv.slot()];
            let (head_dim, n_kv_heads) = (kv.head_dim, kv.n_kv_heads);
            assert_eq!(layer.attn_norm_w.len(), hidden_dim);
            assert_eq!(layer.ffn_norm_w.len(), hidden_dim);
            assert_eq!(layer.q.rows, self.n_heads * head_dim);
            if let Some((k, v)) = layer.kv.own() {
                assert_eq!(k.rows, n_kv_heads * head_dim);
                assert_eq!(v.rows, n_kv_heads * head_dim);
            }
            if layer.per_layer.is_some() {
                assert!(ple.is_some(), "a per-layer gate with no PLE plane");
            }
            assert_eq!(layer.streams.is_some(), self.streams.is_some());
            if let Some(l) = &layer.streams {
                assert!(layer.ffn.dense().is_some() && layer.post_attn_norm.is_some());
                crate::altup::check_layer(l, hidden_dim, layer.ffn.ffn_rows());
            }
            assert_eq!(layer.o.rows, hidden_dim);
            assert_eq!(layer.ffn.hidden_out_rows(), hidden_dim);
            if let PrefillFfnMetal::Dense { gate, up, .. } = &layer.ffn {
                assert_eq!(gate.rows, up.rows);
            }
            if let PrefillFfnMetal::Moe(moe) = &layer.ffn {
                if !moe.is_supported() {
                    return Err(MetalError::CommandFailed);
                }
            }
            assert_freq_factors_len(
                layer.rope.and_then(|r| r.freq_factors).map(|f| &f[..]),
                self.rope_layout,
                head_dim,
            );
        }
        let max_gate = layers
            .iter()
            .map(|l| {
                l.ffn
                    .ffn_rows()
                    .max(l.per_layer.as_ref().map_or(0, |p| p.gate.rows))
                    .max(l.streams.as_ref().map_or(0, crate::altup::wide))
            })
            .max()
            .unwrap();
        Ok(PrefillScratchCaps {
            batch,
            hidden: hidden_dim,
            max_q: layers.iter().map(|l| l.q.rows).max().unwrap(),
            max_kv: layers
                .iter()
                .filter_map(|l| l.kv.own().map(|(k, v)| k.rows.max(v.rows)))
                .max()
                .unwrap_or(1),
            max_gate,
            act: self.act_elem(),
        })
    }

    /// Whether every product the run's activation plane feeds is a GEMM that
    /// reads half once the batch is past the few-row kernels. A matrix too
    /// narrow for the GEMM reads f32 a row at a time in any batch. A layer
    /// with streams adds the normed rows to what it makes of them (Laurel),
    /// so its plane stays f32, and each product rounds for itself.
    fn twins(&self) -> bool {
        let one = |l: &MulMmSgLaunch<'_>| {
            l.cols() >= crate::few_row::GEMM_COLS_MIN
                && crate::gpu::mul_mm_sg_f16_fn(l.fn_name).is_some()
        };
        self.streams.is_none()
            && self.ple.is_none_or(|p| one(&p.model_proj))
            && self.layers.iter().all(|l| {
                one(&l.q)
                    && one(&l.o)
                    && l.kv.own().is_none_or(|(k, v)| one(k) && one(v))
                    && (l.ffn.dense()).is_none_or(|(g, u, d)| one(g) && one(u) && one(d))
                    && (l.per_layer.as_ref()).is_none_or(|p| one(&p.gate) && one(&p.proj))
            })
    }

    /// What the run's activations are staged as.
    fn act_elem(&self) -> ActElem {
        ActElem::of_batch(self.batch, self.twins())
    }

    /// The activation plane every step of the run stages into.
    pub(super) fn act_plane<'s>(&self, scratch: &'s PrefillScratch) -> ActPlane<'s> {
        ActPlane::new(&scratch.act, self.batch, self.act_elem())
    }

    /// `positions` on the device, and the pipelines of the run's shape.
    pub(super) fn prepare(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        kvs: &[MetalKvBuffers],
        positions: RopePositions<'_>,
    ) -> Result<ResidentPositions, MetalError> {
        let (layers, batch) = (self.layers, self.batch);
        // One band table for the run: embedding rows ride a stack of one
        // head width only (no such stack has two; Gemma-4's takes no image).
        let n_bands = rope_bands(self.rope_layout, kvs[0].head_dim);
        if !matches!(positions, RopePositions::Run(_))
            && kvs
                .iter()
                .any(|kv| rope_bands(self.rope_layout, kv.head_dim) != n_bands)
        {
            return Err(MetalError::CommandFailed);
        }
        let positions = positions.upload(device, batch, n_bands)?;
        let hidden_dim = self.hidden_dim();
        let first_kv = &kvs[layers[0].kv.slot()];
        let mut graph = metal_graph();
        if !graph.prefill_pipelines_warmed() {
            graph.warm_prefill_pipelines(
                device,
                PrefillWarmParams {
                    layer: &layers[0],
                    rope_layout: self.rope_layout,
                    head_dim: first_kv.head_dim as u32,
                    gelu_ffn: self.gelu_ffn,
                    kv_dtype: first_kv.dtype,
                },
            )?;
        }
        graph.prefill.note_stack(PrefillStackCbKey {
            start_layer: layers[0].layer_idx,
            depth: layers.len() as u32,
            batch: batch as u32,
            hidden: hidden_dim as u32,
        });
        for layer in layers {
            graph.prefill.note(PrefillCbKey {
                layer: layer.layer_idx,
                batch: batch as u32,
                hidden: hidden_dim as u32,
                ffn: layer.ffn.ffn_rows() as u32,
                q_rows: layer.q.rows as u32,
            });
        }
        Ok(positions)
    }

    /// Every layer, from the rows in `scratch.h` to the stream after the
    /// last one, in place.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_layers(
        &self,
        encoder: &mut Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
        spans: &mut crate::kernel_timing::SpanClock,
        cmd_buf: &ProtocolObject<dyn MTLCommandBuffer>,
        mrs: &mut MemRanges,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        scratch: &PrefillScratch,
        lanes: &[StackLane<'_>],
        positions: &ResidentPositions,
        ple_scratch: Option<&crate::ple::PleScratch>,
        planes: Option<Planes<'_>>,
    ) -> Result<(), MetalError> {
        let hidden_dim = self.hidden_dim();
        for layer in self.layers {
            let mut first = 0;
            let attn_lanes: Vec<AttnLane<'_>> = lanes
                .iter()
                .map(|lane| {
                    let at = first;
                    first += lane.rows;
                    AttnLane {
                        kv: &lane.kvs[layer.kv.slot()],
                        first: at,
                        rows: lane.rows - self.skipped,
                        held: lane.kvs[layer.kv.slot()].seq_len + self.skipped,
                    }
                })
                .collect();
            let resident = resident_prefill_dense_layer(device, layer, hidden_dim)?;
            // Per layer, cached on (pointer, len) -- see the same comment in
            // `launch_decode_dense_stack`.
            let ff = match layer.rope.and_then(|r| r.freq_factors) {
                Some(ff) => Some(resident_f32_shared(device, ff)?),
                None => None,
            };
            encode_prefill_dense_layer(
                encoder,
                spans,
                cmd_buf,
                mrs,
                device,
                layer,
                &resident,
                scratch,
                self.act_plane(scratch),
                &attn_lanes,
                self.n_heads,
                self.batch,
                hidden_dim,
                self.rope_layout,
                layer
                    .rope
                    .map(|r| (r.theta, ff.as_ref().map(|b| b.buffer.as_ref()))),
                positions.encoded(),
                self.rms_eps,
                self.gelu_ffn,
                self.score,
                self.ple.zip(ple_scratch),
                planes,
            )?;
        }
        Ok(())
    }
}

/// Consecutive dense prefill layers in **one** command buffer, over a
/// prompt's rows or rows of several sequences ([`StackLane`]). Everything but the KV append and
/// the attention runs over the whole batch at once.
///
/// Layer 0 copies `hidden` into scratch `h`; later layers leave `h` in
/// place after each residual add. Activations stay in [`PrefillScratch`]
/// across layers; host readback happens once at the end. Records
/// [`PrefillStackCbKey`] plus per-layer [`PrefillCbKey`] entries in the
/// process [`MetalGraph`].
///
/// `outputs` names the rows the caller reads, and those come back. The
/// layers past the last that writes K/V run on them alone, unless the run has
/// `streams`: `gemma3n.cpp` leaves rows out only after its last layer.
///
/// Timing: `FRINK_METAL_MM_TIMING=1` logs setup/gpu/readback totals.
#[allow(clippy::too_many_arguments)]
pub fn launch_prefill_dense_stack(
    hidden: &[f32],
    layers: &[PrefillDenseLayerMetal<'_>],
    lanes: &mut [StackLane<'_>],
    n_heads: usize,
    batch: usize,
    rope_layout: MetalRope,
    positions: RopePositions<'_>,
    rms_eps: f32,
    gelu_ffn: bool,
    score: Score,
    ple: Option<&PleInputMetal<'_, MulMmSgLaunch<'_>>>,
    streams: Option<&AltupMetal<MulMmSgLaunch<'_>>>,
    outputs: OutputRows,
) -> Result<Vec<f32>, MetalError> {
    let run = StackRun {
        layers,
        n_heads,
        batch,
        skipped: 0,
        rope_layout,
        rms_eps,
        gelu_ffn,
        score,
        ple,
        streams,
    };
    let caps = run.check(lanes, &positions)?;
    let hidden_dim = run.hidden_dim();
    assert_eq!(hidden.len(), batch * hidden_dim);

    let timing = std::env::var_os("FRINK_METAL_MM_TIMING").is_some();
    let t_setup = std::time::Instant::now();

    let shared = shared_metal()?;
    let device = &shared.device;

    let scratch_guard = borrow_prefill_scratch(device, caps)?;
    let scratch = scratch_guard.as_ref().expect("prefill scratch ensured");
    copy_f32_into(&scratch.h, hidden);
    // Held to the end of the call: the plane is read by every layer.
    let ple_guard = match ple {
        Some(p) => Some(crate::ple::borrow_ple_scratch(
            device,
            p.plane_elems(batch),
        )?),
        None => None,
    };
    let ple_scratch = ple_guard.as_ref().map(|g| g.as_ref().expect("ple scratch"));
    if let (Some(p), Some(sc)) = (ple, ple_scratch) {
        p.upload_tok(sc);
    }
    let streams_guard = match streams {
        Some(_) => Some(AltupGuard::borrow(device, hidden_dim, batch)?),
        None => None,
    };
    let planes = (streams_guard.as_ref()).map(|g| g.planes(hidden_dim, batch));
    let whole = match streams {
        Some(_) => layers.len(),
        None => outputs.whole_batch_layers(layers, lanes.len(), &positions),
    };
    // The layers past `whole` run on the last row, at its own position.
    let last_row = match positions {
        RopePositions::Run(start) if outputs == OutputRows::Last && whole < layers.len() => {
            Some(RopePositions::Run(start + batch - 1).upload(device, 1, 0)?)
        }
        _ => None,
    };
    let positions = run.prepare(device, lanes[0].kvs, positions)?;

    let setup_us = t_setup.elapsed().as_micros();
    let clock = crate::timing::SubmitClock::start();
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let mut encoder = compute_encoder_concurrent(&cmd_buf)?;
    // One tracker for the whole stack: layer N+1's first dispatch only
    // barriers when it actually touches something layer N left dirty.
    let mut mrs = MemRanges::new();
    let mut spans = crate::kernel_timing::SpanClock::begin(device, 27 * layers.len() + 5);
    spans.span(&cmd_buf, &mut encoder, "(empty encoder)")?;

    if let (Some(p), Some(sc)) = (ple, ple_scratch) {
        spans.span(&cmd_buf, &mut encoder, "pf_ple_inputs")?;
        p.encode_prefill(
            &encoder,
            &mut mrs,
            device,
            sc,
            &scratch.h,
            run.act_plane(scratch),
            batch,
            rms_eps,
        )?;
    }
    if let (Some(p), Some(ends)) = (planes, streams) {
        spans.span(&cmd_buf, &mut encoder, "pf_streams_open")?;
        let step = &mut Step {
            enc: &encoder,
            mrs: &mut mrs,
            device,
            eps: rms_eps,
        };
        p.open(step, ends, &scratch.h, scratch.free())?;
    }
    let (head, tail) = layers.split_at(whole);
    let on_the_batch = StackRun {
        layers: head,
        ..run
    };
    on_the_batch.encode_layers(
        &mut encoder,
        &mut spans,
        &cmd_buf,
        &mut mrs,
        device,
        scratch,
        lanes,
        &positions,
        ple_scratch,
        planes,
    )?;
    if let Some(at) = &last_row {
        spans.span(&cmd_buf, &mut encoder, "pf_output_row")?;
        let mut planes = vec![(&*scratch.h, hidden_dim)];
        planes.extend(
            ple.zip(ple_scratch)
                .map(|(p, sc)| (&*sc.plane, p.plane_elems(1))),
        );
        output_rows::encode_keep_last(&encoder, &mut mrs, device, &planes, batch)?;
        let on_the_last = StackRun {
            layers: tail,
            batch: 1,
            skipped: batch - 1,
            ..run
        };
        on_the_last.encode_layers(
            &mut encoder,
            &mut spans,
            &cmd_buf,
            &mut mrs,
            device,
            scratch,
            lanes,
            at,
            ple_scratch,
            None,
        )?;
    }
    // Nobody reads the mean of a chunk with more of the prompt behind it.
    if let (Some(p), Some(ends), true) = (planes, streams, outputs != OutputRows::None) {
        spans.span(&cmd_buf, &mut encoder, "pf_streams_close")?;
        let step = &mut Step {
            enc: &encoder,
            mrs: &mut mrs,
            device,
            eps: rms_eps,
        };
        p.close(step, ends, &scratch.h, scratch.free())?;
    }

    encoder.endEncoding();
    let gpu_us =
        crate::timing::commit_wait_note(&cmd_buf, "prefill-dense-stack", 1, clock).as_micros();
    spans.finish(&cmd_buf, "prefill-dense-stack", 1);

    for lane in lanes.iter_mut() {
        lane.advance();
    }
    drop((ple_guard, streams_guard));

    let t_read = std::time::Instant::now();
    let mut out = match outputs {
        OutputRows::None => Vec::new(),
        OutputRows::Last if last_row.is_some() => {
            crate::host_copy::read::<f32>(&scratch.h, hidden_dim)
        }
        OutputRows::All | OutputRows::Last => {
            crate::host_copy::read::<f32>(&scratch.h, batch * hidden_dim)
        }
    };
    if outputs == OutputRows::Last {
        out.drain(..out.len() - hidden_dim);
    }
    if timing {
        crate::timing::mm_timing_add(setup_us, gpu_us, t_read.elapsed().as_micros());
    }
    Ok(out)
}

/// One dense prefill layer in **one** command buffer.
///
/// Encodes: attn RMSNorm (per row) → Q∥K∥V `mul_mm_sg` → RoPE → KV append →
/// causal GQA → O `mul_mm_sg` → residual → FFN RMSNorm → gate∥up → act →
/// down → residual. Activations stay in [`PrefillScratch`]; barriers match
/// the decode-stack Concurrent pattern. Records a [`PrefillCbKey`] in the
/// process [`MetalGraph`] and warms prefill pipelines on the first call
/// (llama.cpp `ggml_metal_graph_compute` residency; CB replay still TODO).
///
/// Rejects a batch of one row and models that need QKV bias / QK-norm on this path
/// (caller should fall back to host proj + [`launch_prefill_attn_block`]).
///
/// Timing: `FRINK_METAL_MM_TIMING=1` logs setup/gpu/readback like mul_mm_sg.
#[allow(clippy::too_many_arguments)]
pub fn launch_prefill_dense_layer(
    hidden: &[f32],
    layer: &PrefillDenseLayerMetal<'_>,
    kv: &mut MetalKvBuffers,
    n_heads: usize,
    batch: usize,
    rope_layout: MetalRope,
    positions: RopePositions<'_>,
    rms_eps: f32,
    gelu_ffn: bool,
    score: Score,
) -> Result<Vec<f32>, MetalError> {
    launch_prefill_dense_stack(
        hidden,
        std::slice::from_ref(layer),
        &mut [StackLane {
            kvs: std::slice::from_mut(kv),
            rows: batch,
        }],
        n_heads,
        batch,
        rope_layout,
        positions,
        rms_eps,
        gelu_ffn,
        score,
        None,
        None,
        OutputRows::All,
    )
}
