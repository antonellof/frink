//! A matvec fused with what follows it, and the dense FFN.

use super::*;

/// One quantized matvec to encode into a fused Metal command buffer
/// (shared activation `x`, one `waitUntilCompleted` for the batch).
#[derive(Clone, Copy)]
pub struct MatvecLaunch<'a> {
    pub kernel_src: &'static str,
    pub fn_name: &'static str,
    pub block_bytes: usize,
    pub block_elems: usize,
    pub weights: &'a [u8],
    pub rows: usize,
    pub row_bytes: usize,
    /// Output rows owned by one threadgroup (`1` = legacy; `2` = Q5_K; `4` = Q4_K/Q6_K).
    pub rows_per_tg: usize,
}

/// What runs over every output vector after the matvecs, in the same
/// command buffer, before the wait.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MatvecEpilogue {
    /// Gemma-2's `final_logit_softcapping`: `y = cap * tanh(y / cap)`.
    pub softcap: Option<f32>,
}

/// Encodes every launch into a single compute command buffer sharing
/// one uploaded `x`, then waits once. Independent projections that
/// share an activation (e.g. Q/K/V) should use this instead of N
/// separate `launch_*_matvec` calls.
pub fn launch_matvec_fused(
    x: &[f32],
    launches: &[MatvecLaunch<'_>],
) -> Result<Vec<Vec<f32>>, MetalError> {
    launch_matvec_fused_with(x, launches, MatvecEpilogue::default())
}

/// One matvec of the kind named as `matvec_launch_meta` names it, with
/// an epilogue: the lm_head of a sampled Gemma-2 decode token, softcap
/// included, so the host never touches the 256k logits before sampling
/// them. `None` when the kind has no Metal matvec.
pub fn launch_matvec_kind_with(
    kind: &str,
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
    epilogue: MatvecEpilogue,
) -> Option<Result<Vec<f32>, MetalError>> {
    let (kernel_src, fn_name, block_bytes, block_elems, rows_per_tg) = matvec_launch_meta(kind)?;
    let launch = MatvecLaunch {
        kernel_src,
        fn_name,
        block_bytes,
        block_elems,
        weights,
        rows,
        row_bytes,
        rows_per_tg,
    };
    Some(launch_matvec_fused_with(x, &[launch], epilogue).map(|mut outs| outs.pop().unwrap()))
}

/// [`launch_matvec_fused`] with an [`MatvecEpilogue`] applied to every
/// output in the same command buffer.
pub fn launch_matvec_fused_with(
    x: &[f32],
    launches: &[MatvecLaunch<'_>],
    epilogue: MatvecEpilogue,
) -> Result<Vec<Vec<f32>>, MetalError> {
    launch_matvec_fused_folded(x, launches, epilogue, None)
}

/// [`launch_matvec_fused_with`], with PrismML's folded Hadamard applied
/// to `x` on the device first (`crate::hadamard`).
///
/// One command buffer for the rotation AND the matvecs it feeds: the
/// host used to run the butterfly itself and hand down a fresh vector,
/// which is a CPU pass and an upload per projection. The fold is shared
/// by every launch here for the same reason `x` is -- they are the same
/// activation, and a caller with two different folds has two different
/// activations and must make two calls.
pub fn launch_matvec_fused_folded(
    x: &[f32],
    launches: &[MatvecLaunch<'_>],
    epilogue: MatvecEpilogue,
    fold: Option<&crate::hadamard::FoldPlan<'_>>,
) -> Result<Vec<Vec<f32>>, MetalError> {
    if launches.is_empty() {
        return Ok(Vec::new());
    }
    for launch in launches {
        let n_blocks_per_row = launch.row_bytes / launch.block_bytes;
        assert_eq!(
            launch.weights.len(),
            launch.rows * launch.row_bytes,
            "weights must be exactly rows * row_bytes"
        );
        assert_eq!(
            x.len(),
            n_blocks_per_row * launch.block_elems,
            "x must have exactly n_blocks_per_row * block_elems elements"
        );
    }

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    // Reuses the dense stack's own `x` buffer when `x` IS the vector
    // that stack just returned, and uploads otherwise. One helper, not
    // one copy per consumer: see `crate::resident_act`.
    //
    // A fold rewrites the activation IN PLACE, and the reused buffer
    // belongs to the shared decode scratch, so a folded launch takes a
    // private copy instead. That is the same single upload the host
    // path already paid -- what it saves is the butterfly, not the copy.
    let clock = crate::timing::SubmitClock::start();
    let x_buf = match fold {
        None => crate::resident_act::upload_or_reuse(device, x)?,
        Some(plan) => {
            plan.check(x.len())?;
            crate::resident_act::upload_private(device, x)?
        }
    };
    // Signs live as long as the fold does and never change, so the
    // weight cache holds them for free rather than re-uploading 70 KB
    // per projection.
    let signs_buf = match fold.and_then(|p| p.signs) {
        None => None,
        Some(signs) => {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    signs.as_ptr() as *const u8,
                    std::mem::size_of_val(signs),
                )
            };
            Some(resident_weight_buffer(device, bytes)?)
        }
    };

    let mut weight_bufs = Vec::with_capacity(launches.len());
    let mut out_bufs = Vec::with_capacity(launches.len());
    for launch in launches {
        weight_bufs.push(resident_weight_buffer(device, launch.weights)?);
        out_bufs.push(
            device
                .newBufferWithLength_options(launch.rows * 4, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?,
        );
    }

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    // Unretained references were measured here and are NOT kept: 7.00
    // tok/s against 7.1 on Bonsai, i.e. nothing, for an `unsafe` whose
    // invariant is that every bound buffer outlives the wait.
    // One compute encoder for the whole fused batch — creating an
    // encoder per matvec (previous behavior) paid Metal encoder setup
    // cost N times and is a large share of the ~14× gap vs ggml-metal.
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    // The rotation runs first on a serial encoder, so every matvec
    // below reads the rotated vector without a barrier of its own.
    if let Some(plan) = fold {
        crate::hadamard::encode_fold(
            &encoder,
            device,
            &x_buf,
            x.len(),
            plan,
            signs_buf.as_ref().map(|b| &*b.buffer),
        )?;
    }
    for (i, launch) in launches.iter().enumerate() {
        encode_matvec(
            &encoder,
            device,
            launch,
            &weight_bufs[i],
            &x_buf,
            &out_bufs[i],
        )?;
    }
    // A serial encoder: the epilogue reads what the matvecs wrote
    // without a barrier of its own.
    if let Some(cap) = epilogue.softcap {
        for (i, launch) in launches.iter().enumerate() {
            crate::elem::encode_softcap(&encoder, device, &out_bufs[i], launch.rows as u32, cap)?;
        }
    }
    encoder.endEncoding();
    // The lm_head of every sampled (non-greedy) decode token runs here,
    // in a SECOND command buffer after the dense stack. Untimed, its GPU
    // time read as host time (GitHub issue #149).
    crate::timing::commit_wait_note(&cmd_buf, "matvec-fused", 32, clock);

    let mut outs = Vec::with_capacity(launches.len());
    for (i, launch) in launches.iter().enumerate() {
        let out_ptr = out_bufs[i].contents();
        let out_slice =
            unsafe { std::slice::from_raw_parts(out_ptr.as_ptr() as *const f32, launch.rows) };
        outs.push(out_slice.to_vec());
    }
    Ok(outs)
}

/// Dense SwiGLU FFN on Metal with device-resident activations:
/// one upload of `x`, gate+up matvecs → SiLU×up → down, one download.
/// Matches CUDA [`frink_cuda::gpu::launch_dense_ffn_swiglu`] for MoE
/// experts; weights stay in the resident cache across calls.
pub fn launch_dense_ffn_swiglu(
    gate: &MatvecLaunch<'_>,
    up: &MatvecLaunch<'_>,
    down: &MatvecLaunch<'_>,
    x: &[f32],
) -> Result<Vec<f32>, MetalError> {
    launch_dense_ffn_swiglu_folded(gate, up, down, x, None, None)
}

/// [`launch_dense_ffn_swiglu`] with PrismML's folded rotation applied on
/// the device to each of the two activations the FFN reads: `x` before
/// gate/up, and the SwiGLU output before `down`
/// (`crate::hadamard`).
///
/// The whole FFN is one command buffer either way; the folds are what
/// let a Bonsai layer take it at all, and the layer drops from two
/// submissions to one.
pub fn launch_dense_ffn_swiglu_folded(
    gate: &MatvecLaunch<'_>,
    up: &MatvecLaunch<'_>,
    down: &MatvecLaunch<'_>,
    x: &[f32],
    fold_x: Option<&crate::hadamard::FoldPlan<'_>>,
    fold_act: Option<&crate::hadamard::FoldPlan<'_>>,
) -> Result<Vec<f32>, MetalError> {
    assert_eq!(gate.rows, up.rows, "gate/up row counts must match");
    assert!(down.rows > 0);
    let n_blocks_gate = gate.row_bytes / gate.block_bytes;
    assert_eq!(
        x.len(),
        n_blocks_gate * gate.block_elems,
        "x length must match gate cols"
    );
    assert_eq!(
        up.row_bytes / up.block_bytes * up.block_elems,
        x.len(),
        "up cols must match x"
    );
    let n_blocks_down = down.row_bytes / down.block_bytes;
    assert_eq!(
        n_blocks_down * down.block_elems,
        gate.rows,
        "down cols must equal gate rows (SwiGLU width)"
    );

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;
    // Timed like every other submission: an untimed command buffer's
    // GPU time reads as host time in the ledger, which is the exact
    // confusion issue #149 was. This path carries a whole FFN, so it
    // was the largest thing the ledger could not see.
    let clock = crate::timing::SubmitClock::start();

    // A rotation rewrites the activation in place, so a folded launch
    // takes a private copy rather than the shared decode scratch (see
    // `launch_matvec_fused_folded`).
    let x_buf = match fold_x {
        None => crate::resident_act::upload_or_reuse(device, x)?,
        Some(plan) => {
            plan.check(x.len())?;
            crate::resident_act::upload_private(device, x)?
        }
    };
    if let Some(plan) = fold_act {
        plan.check(gate.rows)?;
    }
    let signs_buf = |plan: Option<&crate::hadamard::FoldPlan<'_>>| match plan.and_then(|p| p.signs)
    {
        None => Ok(None),
        Some(signs) => {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    signs.as_ptr() as *const u8,
                    std::mem::size_of_val(signs),
                )
            };
            resident_weight_buffer(device, bytes).map(Some)
        }
    };
    let x_signs = signs_buf(fold_x)?;
    let act_signs = signs_buf(fold_act)?;

    let gate_w = resident_weight_buffer(device, gate.weights)?;
    let up_w = resident_weight_buffer(device, up.weights)?;
    let down_w = resident_weight_buffer(device, down.weights)?;
    let gate_buf = device
        .newBufferWithLength_options(gate.rows * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;
    let up_buf = device
        .newBufferWithLength_options(up.rows * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;
    let act_buf = device
        .newBufferWithLength_options(gate.rows * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;
    let out_buf = device
        .newBufferWithLength_options(down.rows * 4, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let encoder = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;
    if let Some(plan) = fold_x {
        crate::hadamard::encode_fold(
            &encoder,
            device,
            &x_buf,
            x.len(),
            plan,
            x_signs.as_ref().map(|b| &*b.buffer),
        )?;
    }
    encode_matvec(&encoder, device, gate, &gate_w, &x_buf, &gate_buf)?;
    encode_matvec(&encoder, device, up, &up_w, &x_buf, &up_buf)?;
    crate::elem::encode_silu_mul(
        &encoder,
        device,
        &gate_buf,
        &up_buf,
        &act_buf,
        gate.rows as u32,
    )?;
    if let Some(plan) = fold_act {
        crate::hadamard::encode_fold(
            &encoder,
            device,
            &act_buf,
            gate.rows,
            plan,
            act_signs.as_ref().map(|b| &*b.buffer),
        )?;
    }
    encode_matvec(&encoder, device, down, &down_w, &act_buf, &out_buf)?;
    encoder.endEncoding();
    crate::timing::commit_wait_note(&cmd_buf, "dense-ffn", 32, clock);

    let out_ptr = out_buf.contents();
    Ok(unsafe { std::slice::from_raw_parts(out_ptr.as_ptr() as *const f32, down.rows).to_vec() })
}
