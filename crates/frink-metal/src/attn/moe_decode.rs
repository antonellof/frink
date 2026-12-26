//! A mixture-of-experts decode step in two launches.

use super::*;

/// Phase 1 (llama mul_mat_id graph style): on-device
/// `rms_attn → QKV→RoPE→KV→GQA→O → h+=o → rms_ffn → router`.
/// Downloads **only** router logits. Residual + FFN-normed stay resident.
#[allow(clippy::too_many_arguments)]
pub fn launch_moe_decode_pre(
    step: &mut MoeDecodeStep,
    attn_norm_w: &Arc<[f32]>,
    q_launch: &MatvecLaunch<'_>,
    k_launch: &MatvecLaunch<'_>,
    v_launch: &MatvecLaunch<'_>,
    o_launch: &MatvecLaunch<'_>,
    kv: &mut MetalKvBuffers,
    ffn_norm_w: &Arc<[f32]>,
    router_launch: &MatvecLaunch<'_>,
    n_heads: usize,
    rope_layout: MetalRope,
    // This layer's rotation, BOTH halves in one value. Two loose
    // parameters here is how a per-layer base ended up beside a
    // stack-wide divisor set at four call sites; see `LayerRope`.
    rope: LayerRope<'_>,
    pos: usize,
    rms_eps: f32,
    extras: &AttnExtras<'_>,
) -> Result<Vec<f32>, MetalError> {
    // A per-layer launch: sinks and `wo`'s bias are the stacks' alone.
    extras.refuse_stack_only()?;
    // Exhaustive destructure, no `..`: adding a third half to a
    // layer's rotation must break every launch that ropes.
    let LayerRope {
        theta: rope_theta,
        freq_factors,
    } = rope;
    let head_dim = kv.head_dim;
    let n_kv_heads = kv.n_kv_heads;
    let hidden_dim = attn_norm_w.len();
    assert_eq!(ffn_norm_w.len(), hidden_dim);
    assert_eq!(q_launch.rows, n_heads * head_dim);
    assert_eq!(k_launch.rows, n_kv_heads * head_dim);
    assert_eq!(v_launch.rows, n_kv_heads * head_dim);
    assert_eq!(o_launch.rows, hidden_dim);
    // `pos` is the token's RoPE position; it lands at row `kv.seq_len`,
    // past `pos` after an image (`crate::rope_positions`).
    if kv.seq_len >= kv.capacity {
        return Err(MetalError::CommandFailed);
    }
    assert_freq_factors_len(freq_factors.map(|f| &f[..]), rope_layout, head_dim);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    step.launch(hidden_dim, |scratch| {
        moe_scratch_ensure_caps(
            device,
            scratch,
            q_launch.rows,
            k_launch.rows,
            1, // ffn sized in experts phase
            1,
            router_launch.rows,
        )?;

        let attn_nw = resident_f32_shared(device, attn_norm_w)?;
        let ffn_nw = resident_f32_shared(device, ffn_norm_w)?;
        let q_w = resident_weight_buffer(device, q_launch.weights)?;
        let k_w = resident_weight_buffer(device, k_launch.weights)?;
        let v_w = resident_weight_buffer(device, v_launch.weights)?;
        let o_w = resident_weight_buffer(device, o_launch.weights)?;
        let r_w = resident_weight_buffer(device, router_launch.weights)?;
        let ff_buf = match freq_factors {
            Some(ff) => Some(upload_f32(device, ff)?),
            None => None,
        };

        let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?;

        encode_rms_norm(
            &encoder,
            device,
            &scratch.h,
            &attn_nw.buffer,
            &scratch.x_attn,
            hidden_dim as u32,
            rms_eps,
        )?;
        encode_matvec(
            &encoder,
            device,
            q_launch,
            &q_w,
            &scratch.x_attn,
            &scratch.q,
        )?;
        encode_matvec(
            &encoder,
            device,
            k_launch,
            &k_w,
            &scratch.x_attn,
            &scratch.k,
        )?;
        encode_matvec(
            &encoder,
            device,
            v_launch,
            &v_w,
            &scratch.x_attn,
            &scratch.v,
        )?;
        encode_attn_extras(
            &encoder,
            device,
            extras,
            &scratch.q,
            &scratch.k,
            &scratch.v,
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
                vecs: &scratch.q,
                n_heads: n_heads as u32,
            },
            Some(RopeTarget {
                vecs: &scratch.k,
                n_heads: n_kv_heads as u32,
            }),
            head_dim as u32,
            rope_theta,
            pos as u32,
            ff_buf.as_deref(),
        )?;
        let token_elems = (n_kv_heads * head_dim) as u32;
        let offset = (kv.seq_len * n_kv_heads * head_dim) as u32;
        encode_kv_store_append(
            &encoder,
            device,
            &scratch.k,
            &scratch.v,
            kv,
            offset,
            token_elems,
        )?;
        let new_seq = (kv.seq_len + 1) as u32;
        encode_gqa_with_kv(
            &encoder,
            &mut MemRanges::new(),
            device,
            &scratch.q,
            kv,
            &scratch.attn,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            new_seq,
            0,
            extras.attn_logit_softcap,
            None,
        )?;
        encode_matvec(&encoder, device, o_launch, &o_w, &scratch.attn, &scratch.o)?;
        encode_add_rms_norm(
            &encoder,
            device,
            &scratch.h,
            &scratch.o,
            &ffn_nw.buffer,
            &scratch.x2,
            hidden_dim as u32,
            rms_eps,
        )?;
        encode_matvec(
            &encoder,
            device,
            router_launch,
            &r_w,
            &scratch.x2,
            &scratch.router,
        )?;

        encoder.endEncoding();
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);
        kv.seq_len += 1;

        let ptr = scratch.router.contents();
        let logits = unsafe {
            std::slice::from_raw_parts(ptr.as_ptr() as *const f32, router_launch.rows).to_vec()
        };
        Ok(logits)
    })
}

/// Phase 2: batched MoE SwiGLU on resident FFN-normed `x2`, then `h += moe`.
/// Prefers the Q4_0 top-k kernels (≤8 experts); otherwise falls back to
/// host [`crate::gpu::launch_moe_topk_swiglu`] + upload/add (slower).
pub fn launch_moe_decode_experts(
    step: &mut MoeDecodeStep,
    experts: &[MoeExpertLaunch<'_>],
) -> Result<(), MetalError> {
    if experts.is_empty() {
        return Ok(());
    }
    let hidden = experts[0].down.rows;
    let ffn = experts[0].gate.rows;
    let q4_0_batched = experts.len() <= 8
        && experts.iter().all(|ex| {
            ex.gate.fn_name == "q4_0_matvec"
                && ex.up.fn_name == "q4_0_matvec"
                && ex.down.fn_name == "q4_0_matvec"
                && ex.gate.block_bytes == 18
                && ex.up.block_bytes == 18
                && ex.down.block_bytes == 18
        });

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    step.launch(hidden, |scratch| {
        if q4_0_batched {
            moe_scratch_ensure_caps(
                device,
                scratch,
                scratch.q_rows,
                scratch.k_rows,
                ffn,
                experts.len(),
                scratch.n_router,
            )?;
            let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
            let encoder = cmd_buf
                .computeCommandEncoder()
                .ok_or(MetalError::CommandFailed)?;
            encode_q4_0_moe_topk(
                &encoder,
                device,
                &scratch.x2,
                experts,
                &scratch.act,
                &scratch.expert_out,
                &scratch.moe_out,
            )?;
            encode_vec_add(
                &encoder,
                device,
                &scratch.h,
                &scratch.moe_out,
                hidden as u32,
            )?;
            encoder.endEncoding();
            cmd_buf.commit();
            crate::dispatch::wait_counted(&cmd_buf);
            return Ok(());
        }

        // Generic path: download x2, run existing fuse, upload + add.
        let x2 = unsafe {
            std::slice::from_raw_parts(scratch.x2.contents().as_ptr() as *const f32, hidden)
                .to_vec()
        };
        let moe = crate::gpu::launch_moe_topk_swiglu(&x2, experts)?;
        let moe_buf = upload_f32(device, &moe)?;
        let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?;
        encode_vec_add(&encoder, device, &scratch.h, &moe_buf, hidden as u32)?;
        encoder.endEncoding();
        cmd_buf.commit();
        crate::dispatch::wait_counted(&cmd_buf);
        Ok(())
    })
}
