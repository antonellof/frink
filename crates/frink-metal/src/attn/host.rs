//! Attention over a cache that the host holds.

use super::*;

/// Host-upload GQA only (parity testing / fallback probe).
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_decode_host(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_gqa_decode_host_ex(
        q, k_cache, v_cache, n_heads, n_kv_heads, head_dim, seq_len, 0, None,
    )
}

/// Host-upload GQA with optional sliding-window start and logit softcap.
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_decode_host_ex(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_start: usize,
    score: impl Into<Score>,
) -> Result<Vec<f32>, MetalError> {
    launch_gqa_decode_host_sinks(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        kv_start,
        score.into(),
        None,
    )
}

/// [`launch_gqa_decode_host_ex`] with per-head attention sinks.
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_decode_host_sinks(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_start: usize,
    score: impl Into<Score>,
    sinks: Option<&[f32]>,
) -> Result<Vec<f32>, MetalError> {
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_len * n_kv_heads * head_dim);
    assert!(kv_start <= seq_len);

    let shared = shared_metal()?;
    let device = &shared.device;
    let q_buf = upload_f32(device, q)?;
    let k_buf = upload_f16_from_f32(device, k_cache)?;
    let v_buf = upload_f16_from_f32(device, v_cache)?;
    let out_buf = alloc_f32_buffer(device, n_heads * head_dim)?;
    let sinks_buf = sinks
        .map(|s| {
            assert_eq!(s.len(), n_heads);
            upload_f32(device, s)
        })
        .transpose()?;

    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    encode_gqa(
        &encoder,
        device,
        &q_buf,
        &k_buf,
        &v_buf,
        &out_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        seq_len as u32,
        kv_start as u32,
        score.into(),
        sinks_buf.as_deref(),
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    Ok(crate::host_copy::read::<f32>(&out_buf, n_heads * head_dim))
}

/// One decode query against an f16 K/V store with an additive bias per
/// head and key, read from the relative table `[n_heads, extent + 1]`
/// (row `min(distance, extent)`, added to the scaled score before the
/// softmax, as ggml's indexed flash-attention bias) and per-head sinks.
/// Keys before `kv_start` are outside the window. Only the wide FA-vec
/// kernel reads a bias, so a head width other than 128, 256 or 512 is
/// refused.
///
/// The bias kernel's test harness. Inkling 2 attends inside its device
/// run over the resident store (`crate::inkling`, #746); nothing uploads
/// a K/V store per call any more.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_gqa_decode_host_biased(
    q: &[f32],
    k_cache: &[half::f16],
    v_cache: &[half::f16],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    kv_start: usize,
    table: &[f32],
    extent: usize,
    sinks: Option<&[f32]>,
) -> Result<Vec<f32>, MetalError> {
    assert_eq!(q.len(), n_heads * head_dim);
    assert_eq!(k_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), seq_len * n_kv_heads * head_dim);
    assert_eq!(table.len(), n_heads * (extent + 1));
    assert!(kv_start <= seq_len);
    if !matches!(head_dim, 128 | 256 | 512) {
        return Err(MetalError::CommandFailed);
    }
    let shared = shared_metal()?;
    let device = &shared.device;
    let q_buf = upload_f32(device, q)?;
    let k_buf = upload_f16(device, k_cache)?;
    let v_buf = upload_f16(device, v_cache)?;
    let bias_buf = upload_f32(device, table)?;
    let out_buf = alloc_f32_buffer(device, n_heads * head_dim)?;
    let sinks_buf = sinks
        .map(|s| {
            assert_eq!(s.len(), n_heads);
            upload_f32(device, s)
        })
        .transpose()?;
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    encode_gqa_fa_vec(
        &encoder,
        device,
        &q_buf,
        &k_buf,
        &v_buf,
        &out_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        seq_len as u32,
        kv_start as u32,
        Score::default().args(head_dim as u32),
        sinks_buf.as_deref(),
        Some(crate::fa_vec_decode::FaRelBias {
            table: (&bias_buf).into(),
            extent: extent as u32,
        }),
    )?;
    encoder.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);
    Ok(crate::host_copy::read::<f32>(&out_buf, n_heads * head_dim))
}

/// Which keys of a batch a query sees, besides the resident prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchAttention<'a> {
    /// Itself and the rows before it: the causal mask.
    Causal,
    /// The keys `[lo, hi)` each query sees, one range per query over the
    /// resident rows and the batch's: a batch whose rows see ahead (an
    /// image with `causal_attn` off, a text through an embedding model).
    Visible(&'a [(u32, u32)]),
}

/// Multi-token RoPE → batch KV append → GQA prefill.
///
/// `q`/`k`/`v` are **pre-RoPE**, packed `[n_q, n_heads|n_kv_heads, head_dim]`.
/// The rows are rotated at `positions` and appended at `kv.seq_len`, after
/// the prefix already resident on Metal, and attend as `attention` says
/// (`crate::rope_positions`: rows and positions part after an image). Returns
/// attention output `[n_q, n_heads, head_dim]` and RoPE'd K/V for host
/// [`KvCache`] sync. Updates `kv.seq_len` by `n_q`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn launch_prefill_attn_block(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv: &mut MetalKvBuffers,
    n_heads: usize,
    n_q: usize,
    rope_layout: MetalRope,
    // This layer's rotation, BOTH halves in one value. Two loose
    // parameters here is how a per-layer base ended up beside a
    // stack-wide divisor set at four call sites; see `LayerRope`.
    rope: LayerRope<'_>,
    positions: RopePositions<'_>,
    score: impl Into<Score>,
    // Sliding window (`None` = full causal); see
    // [`PrefillDenseLayerMetal::window`].
    window: Option<usize>,
    attention: BatchAttention<'_>,
    return_kv: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), MetalError> {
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
    let q_width = n_heads * head_dim;
    let kv_width = n_kv_heads * head_dim;
    assert_eq!(q.len(), n_q * q_width);
    assert_eq!(k.len(), n_q * kv_width);
    assert_eq!(v.len(), n_q * kv_width);
    if kv.seq_len + n_q > kv.capacity {
        return Err(MetalError::CommandFailed);
    }
    assert_freq_factors_len(freq_factors.map(|f| &f[..]), rope_layout, head_dim);
    if n_q == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let q_buf = upload_f32(device, q)?;
    let k_buf = upload_f32(device, k)?;
    let v_buf = upload_f32(device, v)?;
    let attn_buf = alloc_f32_buffer(device, answer_len(n_heads, head_dim, &[n_q]))?;
    let ff_buf = match freq_factors {
        Some(ff) => Some(upload_f32(device, ff)?),
        None => None,
    };
    let positions = positions.upload(device, n_q, rope_bands(rope_layout, head_dim))?;

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;

    encode_rope_batch(
        &encoder,
        device,
        rope_layout,
        &q_buf,
        n_heads as u32,
        head_dim as u32,
        rope_theta,
        positions.encoded(),
        n_q as u32,
        ff_buf.as_deref(),
    )?;
    encode_rope_batch(
        &encoder,
        device,
        rope_layout,
        &k_buf,
        n_kv_heads as u32,
        head_dim as u32,
        rope_theta,
        positions.encoded(),
        n_q as u32,
        ff_buf.as_deref(),
    )?;

    let token_elems = (n_q * kv_width) as u32;
    let offset = (kv.seq_len * kv_width) as u32;
    encode_kv_store_append(&encoder, device, &k_buf, &v_buf, kv, offset, token_elems)?;

    let visible = match attention {
        BatchAttention::Causal => None,
        BatchAttention::Visible(ranges) => {
            assert_eq!(ranges.len(), n_q);
            let flat: Vec<u32> = ranges.iter().flat_map(|&(lo, hi)| [lo, hi]).collect();
            Some(crate::moe_slot_map::upload_u32(device, &flat)?)
        }
    };
    let prefill_result = encode_gqa_prefill_with_kv(
        &encoder,
        &mut MemRanges::new(),
        device,
        &q_buf,
        &[AttnLane::whole(kv, n_q)],
        &attn_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        score.into(),
        AttnMask {
            sinks: None,
            window: window_u32(window),
            first: 0,
            visible: visible.as_deref(),
            blocks: None,
            more: None,
        },
    );
    encoder.endEncoding();
    prefill_result?;
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    kv.seq_len += n_q;

    let attn = crate::host_copy::read::<f32>(&attn_buf, n_q * q_width);
    if !return_kv {
        return Ok((attn, Vec::new(), Vec::new()));
    }
    let k_roped = crate::host_copy::read::<f32>(&k_buf, n_q * kv_width);
    let v_roped = crate::host_copy::read::<f32>(&v_buf, n_q * kv_width);
    Ok((attn, k_roped, v_roped))
}

/// Host-upload multi-query causal GQA (parity testing).
/// `q` is `[n_q, n_heads, head_dim]`; K/V are full caches of length
/// `kv_prefix_len + n_q` (already including the new tokens).
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_prefill_host(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix_len: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_gqa_prefill_host_ex(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
        None,
        None,
    )
}

/// [`launch_gqa_prefill_host`] with an attention-logit softcap and a
/// sliding window, so the Gemma prefill path can be checked against the
/// CPU reference. Query `i` sits at cache index `kv_prefix_len + i`.
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_prefill_host_ex(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix_len: usize,
    score: impl Into<Score>,
    window: Option<usize>,
) -> Result<Vec<f32>, MetalError> {
    launch_gqa_prefill_host_kernel(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
        score.into(),
        window,
        PrefillAttnKernel::Auto,
    )
}

/// [`launch_gqa_prefill_host_ex`] against one named kernel.
///
/// The dispatch picks the fastest kernel for the shape and there is no way
/// to ask it for a different one, which is correct for production and
/// useless for a parity test: `Auto` would silently send every d=64 case
/// with `n_q >= 20` to `fa_ext` and leave FA-vec unchecked at that width.
/// Naming the kernel here is how the tests reach both, without a switch
/// that shipped builds would also honour.
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_prefill_host_kernel(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix_len: usize,
    score: impl Into<Score>,
    window: Option<usize>,
    kernel: PrefillAttnKernel,
) -> Result<Vec<f32>, MetalError> {
    launch_gqa_prefill_host_masked(
        q,
        k_cache,
        v_cache,
        n_heads,
        n_kv_heads,
        head_dim,
        n_q,
        kv_prefix_len,
        score.into(),
        kernel,
        None,
        window,
    )
}

/// [`launch_gqa_prefill_host_kernel`] with per-head attention sinks; see
/// [`AttnMask`].
#[allow(clippy::too_many_arguments)]
pub fn launch_gqa_prefill_host_masked(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    n_q: usize,
    kv_prefix_len: usize,
    score: impl Into<Score>,
    kernel: PrefillAttnKernel,
    sinks: Option<&[f32]>,
    window: Option<usize>,
) -> Result<Vec<f32>, MetalError> {
    let total_seq = kv_prefix_len + n_q;
    assert_eq!(q.len(), n_q * n_heads * head_dim);
    assert_eq!(k_cache.len(), total_seq * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), total_seq * n_kv_heads * head_dim);
    if n_q == 0 {
        return Ok(Vec::new());
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let q_buf = upload_f32(device, q)?;
    let k_buf = upload_f16_from_f32(device, k_cache)?;
    let v_buf = upload_f16_from_f32(device, v_cache)?;
    let out_buf = alloc_f32_buffer(device, answer_len(n_heads, head_dim, &[n_q]))?;
    let sinks_buf = sinks
        .map(|s| {
            assert_eq!(s.len(), n_heads);
            upload_f32(device, s)
        })
        .transpose()?;
    let mask = AttnMask {
        sinks: sinks_buf.as_deref(),
        window: window_u32(window),
        ..AttnMask::default()
    };

    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    let enc_result = encode_gqa_prefill(
        &encoder,
        device,
        &q_buf,
        &k_buf,
        &v_buf,
        &out_buf,
        n_heads as u32,
        n_kv_heads as u32,
        head_dim as u32,
        n_q as u32,
        kv_prefix_len as u32,
        score.into(),
        mask,
        kernel,
        crate::kv_wire::MetalKvDtype::F16,
    );
    encoder.endEncoding();
    enc_result?;
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    Ok(crate::host_copy::read::<f32>(
        &out_buf,
        n_q * n_heads * head_dim,
    ))
}
