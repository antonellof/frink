//! QK norms, biases and the other steps around attention.

use super::*;

/// Encode the optional QKV bias adds + QK-RMSNorms (CPU-path order:
/// bias → norm → RoPE). Per-head (`weight.len() == head_dim`) or
/// whole-vector (`weight.len() == q_rows` / `k_rows`, OLMoE). No-ops
/// when `extras` is empty. Single-token path used by decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_attn_extras(
    encoder: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    device: &objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
    extras: &AttnExtras<'_>,
    q_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    k_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    v_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rms_eps: f32,
) -> Result<(), MetalError> {
    let resident = resident_attn_extras(device, extras)?;
    encode_attn_extras_batch(
        encoder, device, extras, q_buf, k_buf, v_buf, q_rows, k_rows, v_rows, n_heads, n_kv_heads,
        head_dim, 1, rms_eps, &resident,
    )
}

/// Prefill (`batch ≥ 1`) extras using already-resident bias/norm buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_attn_extras_batch(
    encoder: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    device: &objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
    extras: &AttnExtras<'_>,
    q_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    k_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    v_buf: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    batch: usize,
    rms_eps: f32,
    resident: &AttnExtrasResident,
) -> Result<(), MetalError> {
    if batch == 0 {
        return Ok(());
    }
    if let Some(bb) = resident.q_bias.as_ref() {
        debug_assert_eq!(extras.q_bias.map(|b| b.len()), Some(q_rows));
        encode_vec_add_rows(
            encoder,
            device,
            q_buf,
            &bb.buffer,
            q_rows as u32,
            batch as u32,
        )?;
    }
    if let Some(bb) = resident.k_bias.as_ref() {
        debug_assert_eq!(extras.k_bias.map(|b| b.len()), Some(k_rows));
        encode_vec_add_rows(
            encoder,
            device,
            k_buf,
            &bb.buffer,
            k_rows as u32,
            batch as u32,
        )?;
    }
    if let Some(bb) = resident.v_bias.as_ref() {
        debug_assert_eq!(extras.v_bias.map(|b| b.len()), Some(v_rows));
        encode_vec_add_rows(
            encoder,
            device,
            v_buf,
            &bb.buffer,
            v_rows as u32,
            batch as u32,
        )?;
    }
    // The norms read what the biases wrote, and three callers encode into a
    // concurrent pass, where a bracket around both orders neither.
    let both: Vec<_> = [
        (&resident.q_bias, &resident.q_norm, q_buf),
        (&resident.k_bias, &resident.k_norm, k_buf),
        (&resident.v_bias, &resident.v_norm, v_buf),
    ]
    .into_iter()
    .filter(|(bias, norm, _)| bias.is_some() && norm.is_some())
    .map(|(_, _, buf)| buf)
    .collect();
    if !both.is_empty() {
        memory_barrier_resources(encoder, &both);
    }
    // Q/K norm style is inferred from the weight LENGTH, and that is
    // sound rather than a guess: `loader.rs`'s `refined_qk_norm` derives
    // `ModelConfig::qk_norm_style` from exactly this rule
    // (`len == head_dim` is PerHead, `len == n_heads * head_dim` is
    // WholeVector, anything else is a load error), so the host enum and
    // this length check cannot disagree about a checkpoint that loaded.
    // `AttnExtras` therefore does not carry the discriminator.
    //
    // The two rules agreeing is pinned host-side by
    // `the_metal_qk_norm_length_rule_is_the_one_the_loader_derives_the_style_from`.
    if let (Some(w), Some(wb)) = (extras.q_norm, resident.q_norm.as_ref()) {
        if w.len() == head_dim {
            encode_rms_norm_per_head_batch(
                encoder,
                device,
                q_buf,
                &wb.buffer,
                n_heads as u32,
                head_dim as u32,
                batch as u32,
                rms_eps,
            )?;
        } else {
            debug_assert_eq!(w.len(), q_rows, "Q norm weight must be head_dim or q_rows");
            encode_rms_norm_batch(
                encoder,
                device,
                q_buf,
                &wb.buffer,
                q_buf,
                q_rows as u32,
                batch as u32,
                rms_eps,
            )?;
        }
    }
    if let (Some(w), Some(wb)) = (extras.k_norm, resident.k_norm.as_ref()) {
        if w.len() == head_dim {
            encode_rms_norm_per_head_batch(
                encoder,
                device,
                k_buf,
                &wb.buffer,
                n_kv_heads as u32,
                head_dim as u32,
                batch as u32,
                rms_eps,
            )?;
        } else {
            debug_assert_eq!(w.len(), k_rows, "K norm weight must be head_dim or k_rows");
            encode_rms_norm_batch(
                encoder,
                device,
                k_buf,
                &wb.buffer,
                k_buf,
                k_rows as u32,
                batch as u32,
                rms_eps,
            )?;
        }
    }
    // V is normed per head only: the one model that norms it (Gemma-4)
    // does so on the `[head_dim, n_kv_heads]` view.
    if let (Some(w), Some(wb)) = (extras.v_norm, resident.v_norm.as_ref()) {
        assert_eq!(w.len(), head_dim, "V norm weight must be head_dim");
        debug_assert_eq!(v_rows, n_kv_heads * head_dim);
        encode_rms_norm_per_head_batch(
            encoder,
            device,
            v_buf,
            &wb.buffer,
            n_kv_heads as u32,
            head_dim as u32,
            batch as u32,
            rms_eps,
        )?;
    }
    Ok(())
}

pub(crate) struct AttnExtrasResident {
    q_bias: Option<std::sync::Arc<ResidentF32Buffer>>,
    k_bias: Option<std::sync::Arc<ResidentF32Buffer>>,
    v_bias: Option<std::sync::Arc<ResidentF32Buffer>>,
    q_norm: Option<std::sync::Arc<ResidentF32Buffer>>,
    k_norm: Option<std::sync::Arc<ResidentF32Buffer>>,
    v_norm: Option<std::sync::Arc<ResidentF32Buffer>>,
    sinks: Option<std::sync::Arc<ResidentF32Buffer>>,
    o_bias: Option<std::sync::Arc<ResidentF32Buffer>>,
}

impl AttnExtrasResident {
    /// The sink logits, for the attention dispatch.
    pub(crate) fn sinks(&self) -> Option<&ProtocolObject<dyn MTLBuffer>> {
        self.sinks.as_ref().map(|b| b.buffer.as_ref())
    }

    /// `o += wo_bias` on `batch` rows of `rows`, hazard-tracked. Nothing
    /// is encoded (and no barrier taken) for a layer with no bias.
    pub(crate) fn encode_o_bias(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        mrs: &mut MemRanges,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        o: &ProtocolObject<dyn MTLBuffer>,
        rows: usize,
        batch: usize,
    ) -> Result<(), MetalError> {
        let Some(b) = self.o_bias.as_ref() else {
            return Ok(());
        };
        mrs.begin_op(encoder, &[o], &[o]);
        let r = encode_vec_add_rows(encoder, device, o, &b.buffer, rows as u32, batch as u32);
        mrs.end_op(&[o], &[o]);
        r
    }
}

pub(crate) fn resident_attn_extras(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    extras: &AttnExtras<'_>,
) -> Result<AttnExtrasResident, MetalError> {
    Ok(AttnExtrasResident {
        q_bias: extras
            .q_bias
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        k_bias: extras
            .k_bias
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        v_bias: extras
            .v_bias
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        q_norm: extras
            .q_norm
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        k_norm: extras
            .k_norm
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        v_norm: extras
            .v_norm
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        sinks: extras
            .sinks
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
        o_bias: extras
            .o_bias
            .map(|b| resident_f32_shared(device, b))
            .transpose()?,
    })
}

/// Fused Q/K/V matvec → RoPE → KV append → GQA → O matvec.
/// Returns the O-projection output on the host. Updates `kv.seq_len`.
#[allow(clippy::too_many_arguments)]
pub fn launch_decode_attn_block(
    x: &[f32],
    q_launch: &MatvecLaunch<'_>,
    k_launch: &MatvecLaunch<'_>,
    v_launch: &MatvecLaunch<'_>,
    o_launch: &MatvecLaunch<'_>,
    kv: &mut MetalKvBuffers,
    n_heads: usize,
    rope_layout: MetalRope,
    // This layer's rotation, BOTH halves in one value. Two loose
    // parameters here is how a per-layer base ended up beside a
    // stack-wide divisor set at four call sites; see `LayerRope`.
    rope: LayerRope<'_>,
    pos: usize,
    extras: &AttnExtras<'_>,
    rms_eps: f32,
) -> Result<Vec<f32>, MetalError> {
    // A per-layer launch: sinks and `wo`'s bias are the stacks' alone.
    extras.refuse_stack_only()?;
    // Exhaustive destructure, no `..`: adding a third half to a
    // layer's rotation must break every launch that ropes.
    let rope_layout = rope_layout.on(&rope);
    let LayerRope {
        theta: rope_theta,
        freq_factors,
        attn_factor: _,
    } = rope;
    let head_dim = kv.head_dim;
    let n_kv_heads = kv.n_kv_heads;
    for l in [q_launch, k_launch, v_launch] {
        assert_eq!(l.row_bytes / l.block_bytes * l.block_elems, x.len());
    }
    assert_eq!(q_launch.rows, n_heads * head_dim);
    assert_eq!(k_launch.rows, n_kv_heads * head_dim);
    assert_eq!(v_launch.rows, n_kv_heads * head_dim);
    // `wo` READS the attention width and WRITES the residual's; it
    // used to assert its output was the attention width, which holds
    // only where the two coincide, and panicked on every model whose
    // `n_heads * head_dim` is not `n_embd` (GLM-4.5, ERNIE-4.5-MoE,
    // Bailing, MiniMax-M2; #630).
    assert_eq!(
        o_launch.row_bytes / o_launch.block_bytes * o_launch.block_elems,
        n_heads * head_dim
    );
    // `pos` is the token's RoPE position; it lands at row `kv.seq_len`,
    // past `pos` after an image (`crate::rope_positions`).
    if kv.seq_len >= kv.capacity {
        return Err(MetalError::CommandFailed);
    }
    assert_freq_factors_len(freq_factors.map(|f| &f[..]), rope_layout, head_dim);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let x_buf = upload_f32(device, x)?;
    let q_w = resident_weight_buffer(device, q_launch.weights)?;
    let k_w = resident_weight_buffer(device, k_launch.weights)?;
    let v_w = resident_weight_buffer(device, v_launch.weights)?;
    let o_w = resident_weight_buffer(device, o_launch.weights)?;

    let q_buf = alloc_f32_buffer(device, q_launch.rows)?;
    let k_buf = alloc_f32_buffer(device, k_launch.rows)?;
    let v_buf = alloc_f32_buffer(device, v_launch.rows)?;
    let attn_buf = alloc_f32_buffer(device, n_heads * head_dim)?;
    let o_buf = alloc_f32_buffer(device, o_launch.rows)?;
    let ff_buf = match freq_factors {
        Some(ff) => Some(upload_f32(device, ff)?),
        None => None,
    };

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;

    encode_matvec(&encoder, device, q_launch, &q_w, &x_buf, &q_buf)?;
    encode_matvec(&encoder, device, k_launch, &k_w, &x_buf, &k_buf)?;
    encode_matvec(&encoder, device, v_launch, &v_w, &x_buf, &v_buf)?;
    encode_attn_extras(
        &encoder,
        device,
        extras,
        &q_buf,
        &k_buf,
        &v_buf,
        q_launch.rows,
        k_launch.rows,
        v_launch.rows,
        n_heads,
        n_kv_heads,
        head_dim,
        rms_eps,
    )?;

    encode_rope(
        &encoder,
        device,
        rope_layout,
        RopeTarget {
            vecs: &q_buf,
            n_heads: n_heads as u32,
        },
        Some(RopeTarget {
            vecs: &k_buf,
            n_heads: n_kv_heads as u32,
        }),
        head_dim as u32,
        rope_theta,
        pos as u32,
        ff_buf.as_deref(),
    )?;

    let token_elems = (n_kv_heads * head_dim) as u32;
    let offset = (kv.seq_len * n_kv_heads * head_dim) as u32;
    encode_kv_store_append(&encoder, device, &k_buf, &v_buf, kv, offset, token_elems)?;

    let new_seq = (kv.seq_len + 1) as u32;
    encode_gqa_with_kv(
        &encoder,
        &mut MemRanges::new(),
        device,
        &q_buf,
        kv,
        &attn_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        new_seq,
        0,
        extras.score,
        None,
    )?;

    // O matvec reads attn_buf as activation `x`.
    encode_matvec(&encoder, device, o_launch, &o_w, &attn_buf, &o_buf)?;

    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    kv.seq_len += 1;

    let out = crate::host_copy::read::<f32>(&o_buf, o_launch.rows);
    Ok(out)
}
