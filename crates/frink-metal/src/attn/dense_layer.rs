//! One dense decode layer.

use super::*;
use crate::glu::encode_silu_mul;

/// Full dense decode layer on one CB: RMSNorm → QKV→RoPE→KV→GQA→O →
/// residual → RMSNorm → gate/up → SiLU×up → down → residual.
/// Returns the updated residual `hidden` on the host. Updates `kv.seq_len`.
#[allow(clippy::too_many_arguments)]
pub fn launch_decode_dense_layer(
    hidden: &[f32],
    attn_norm_w: &Arc<[f32]>,
    q_launch: &MatvecLaunch<'_>,
    k_launch: &MatvecLaunch<'_>,
    v_launch: &MatvecLaunch<'_>,
    o_launch: &MatvecLaunch<'_>,
    kv: &mut MetalKvBuffers,
    ffn_norm_w: &Arc<[f32]>,
    gate_launch: &MatvecLaunch<'_>,
    up_launch: &MatvecLaunch<'_>,
    down_launch: &MatvecLaunch<'_>,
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
    let rope_layout = rope_layout.on(&rope);
    let LayerRope {
        theta: rope_theta,
        freq_factors,
        attn_factor: _,
    } = rope;
    let head_dim = kv.head_dim;
    let n_kv_heads = kv.n_kv_heads;
    let hidden_dim = hidden.len();
    assert_eq!(attn_norm_w.len(), hidden_dim);
    assert_eq!(ffn_norm_w.len(), hidden_dim);
    assert_eq!(q_launch.rows, n_heads * head_dim);
    assert_eq!(k_launch.rows, n_kv_heads * head_dim);
    assert_eq!(v_launch.rows, n_kv_heads * head_dim);
    assert_eq!(o_launch.rows, hidden_dim);
    assert_eq!(down_launch.rows, hidden_dim);
    assert_eq!(gate_launch.rows, up_launch.rows);
    // `pos` is the token's RoPE position; it lands at row `kv.seq_len`,
    // past `pos` after an image (`crate::rope_positions`).
    if kv.seq_len >= kv.capacity {
        return Err(MetalError::CommandFailed);
    }
    assert_freq_factors_len(freq_factors.map(|f| &f[..]), rope_layout, head_dim);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let h_buf = upload_f32(device, hidden)?;
    let attn_nw = resident_f32_shared(device, attn_norm_w)?;
    let ffn_nw = resident_f32_shared(device, ffn_norm_w)?;
    let x_buf = alloc_f32_buffer(device, hidden_dim)?;
    let x2_buf = alloc_f32_buffer(device, hidden_dim)?;

    let q_w = resident_weight_buffer(device, q_launch.weights)?;
    let k_w = resident_weight_buffer(device, k_launch.weights)?;
    let v_w = resident_weight_buffer(device, v_launch.weights)?;
    let o_w = resident_weight_buffer(device, o_launch.weights)?;
    let gate_w = resident_weight_buffer(device, gate_launch.weights)?;
    let up_w = resident_weight_buffer(device, up_launch.weights)?;
    let down_w = resident_weight_buffer(device, down_launch.weights)?;

    let q_buf = alloc_f32_buffer(device, q_launch.rows)?;
    let k_buf = alloc_f32_buffer(device, k_launch.rows)?;
    let v_buf = alloc_f32_buffer(device, v_launch.rows)?;
    let attn_buf = alloc_f32_buffer(device, n_heads * head_dim)?;
    let o_buf = alloc_f32_buffer(device, o_launch.rows)?;
    let gate_buf = alloc_f32_buffer(device, gate_launch.rows)?;
    let up_buf = alloc_f32_buffer(device, up_launch.rows)?;
    let act_buf = alloc_f32_buffer(device, gate_launch.rows)?;
    let down_buf = alloc_f32_buffer(device, down_launch.rows)?;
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
        &h_buf,
        &attn_nw.buffer,
        &x_buf,
        hidden_dim as u32,
        rms_eps,
    )?;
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
    encode_matvec(&encoder, device, o_launch, &o_w, &attn_buf, &o_buf)?;
    encode_add_rms_norm(
        &encoder,
        device,
        &h_buf,
        &o_buf,
        &ffn_nw.buffer,
        &x2_buf,
        hidden_dim as u32,
        rms_eps,
    )?;
    encode_matvec(&encoder, device, gate_launch, &gate_w, &x2_buf, &gate_buf)?;
    encode_matvec(&encoder, device, up_launch, &up_w, &x2_buf, &up_buf)?;
    encode_silu_mul(
        &encoder,
        device,
        &gate_buf,
        &up_buf,
        &act_buf,
        gate_launch.rows as u32,
    )?;
    encode_matvec(&encoder, device, down_launch, &down_w, &act_buf, &down_buf)?;
    encode_vec_add(&encoder, device, &h_buf, &down_buf, hidden_dim as u32)?;

    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    kv.seq_len += 1;

    Ok(crate::host_copy::read::<f32>(&h_buf, hidden_dim))
}
