//! A prefill RUN: consecutive layers of one sequence's prompt batch in
//! ONE command buffer, the hidden batch uploaded once and read back
//! once. Every recurrent kind rides in it (the gated delta-net,
//! `crate::gdn_prefill`; Mamba-1, Mamba-2 and LFM2's short convolution,
//! `crate::ssm_prefill`) and so does the attention between them
//! (`crate::gdn_prefill_attn`), Falcon-H1's with its Mamba-2 block and
//! Quark's with its convolution beside it.

use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

use crate::attn::MetalKvBuffers;
use crate::gdn_prefill::{
    encode_layer, encode_wo_tail, slot, stream_lens, Enc, PrefillAttnTail, PrefillFfn,
    PrefillGdnLayer, PrefillGdnState, RunOptions, RunResidual,
};
use crate::gdn_prefill_attn::PrefillAttnLayer;
use crate::gpu::{shared_metal, MatvecLaunch, MetalError, MulMmSgLaunch};
use crate::ssm_prefill::{
    PrefillBeside, PrefillConvBlock, PrefillConvLayer, PrefillConvState, PrefillMamba1,
    PrefillMamba2, PrefillMambaLayer, SsmNeed,
};
use crate::value_anchor::{anchors_fit, ValueAnchorMetal};

/// One layer of a run: a recurrent layer with its state, or an
/// attention layer whole with the sequence's device KV mirror, which the
/// run appends this batch to.
pub enum PrefillRunLayer<'a, 'k> {
    Gdn(PrefillGdnLayer<'a>, PrefillGdnState),
    Attn(PrefillAttnLayer<'a>, &'k mut MetalKvBuffers),
    /// LFM2's short convolution, its history in and out.
    Conv(PrefillConvLayer<'a>, PrefillConvState<'k>),
    /// A Mamba-1 block where attention would be. The block holds its
    /// state (`crate::ssm_decode::Mamba1Mixer::new`).
    Mamba1(PrefillMambaLayer<'a, PrefillMamba1<'a>>),
    Mamba2(PrefillMambaLayer<'a, PrefillMamba2<'a>>),
    /// Attention and another block over the same normed rows.
    Parallel(
        PrefillAttnLayer<'a>,
        PrefillBeside<'a, 'k>,
        &'k mut MetalKvBuffers,
    ),
}

impl<'a> PrefillRunLayer<'a, '_> {
    /// Has a layer with routed experts write what it chose to `slot`.
    pub fn report(&mut self, slot: crate::routed_log::RoutedSlot<'a>) {
        let ffn = match self {
            Self::Gdn(g, _) => Some(&mut g.ffn),
            Self::Attn(a, _) | Self::Parallel(a, ..) => Some(&mut a.ffn),
            Self::Conv(c, _) => c.ffn.as_mut(),
            Self::Mamba1(m) => m.ffn.as_mut(),
            Self::Mamba2(m) => m.ffn.as_mut(),
        };
        if let Some(routed) = ffn.and_then(|f| f.block.routed.as_mut()) {
            routed.moe.report = Some(slot);
        }
    }
}

impl<'a, 'k> PrefillRunLayer<'a, 'k> {
    /// The layer's convolution with its history, alone or beside attention.
    fn conv(&self) -> Option<(&PrefillConvBlock<'a>, &PrefillConvState<'k>)> {
        match self {
            Self::Conv(c, s) => Some((&c.block, s)),
            Self::Parallel(_, PrefillBeside::ShortConv(c, _, s), _) => Some((c, s)),
            _ => None,
        }
    }

    fn conv_sink(&mut self) -> Option<&mut PrefillConvState<'k>> {
        match self {
            Self::Conv(_, s) | Self::Parallel(_, PrefillBeside::ShortConv(_, _, s), _) => Some(s),
            _ => None,
        }
    }

    /// The layer's part in the value residual, and its K/V heads.
    fn anchor(&self) -> (Option<&ValueAnchorMetal<'a, MulMmSgLaunch<'a>>>, usize) {
        match self {
            Self::Attn(a, kv) | Self::Parallel(a, _, kv) => {
                (a.block.value_anchor.as_ref(), kv.n_kv_heads)
            }
            _ => (None, 0),
        }
    }

    fn hidden(&self) -> usize {
        match self {
            Self::Gdn(l, _) => l.attn_norm.len(),
            Self::Attn(l, _) | Self::Parallel(l, ..) => l.attn_norm.len(),
            Self::Conv(l, _) => l.attn_norm.len(),
            Self::Mamba1(l) => l.attn_norm.len(),
            Self::Mamba2(l) => l.attn_norm.len(),
        }
    }

    fn is_supported(&self, rows: usize, start_pos: usize) -> bool {
        match self {
            Self::Gdn(l, _) => l.is_supported(),
            Self::Attn(l, kv) => l.is_supported(kv, rows, start_pos),
            Self::Parallel(l, m, kv) => {
                let n = l.attn_norm.len();
                // The block reads the normed rows before any rotation.
                l.block.fold_x.is_none() && m.is_supported(n) && l.is_supported(kv, rows, start_pos)
            }
            Self::Conv(l, s) => l.is_supported(s),
            Self::Mamba1(l) => l.is_supported(),
            Self::Mamba2(l) => l.is_supported(),
        }
    }

    fn ffn(&self) -> Option<&PrefillFfn<'_>> {
        match self {
            Self::Gdn(g, _) => Some(&g.ffn),
            Self::Attn(a, _) | Self::Parallel(a, ..) => Some(&a.ffn),
            Self::Conv(c, _) => c.ffn.as_ref(),
            Self::Mamba1(m) => m.ffn.as_ref(),
            Self::Mamba2(m) => m.ffn.as_ref(),
        }
    }

    fn ssm_need(&self) -> SsmNeed {
        match self {
            Self::Conv(c, _) => SsmNeed::of_conv(&c.block),
            Self::Mamba1(m) => SsmNeed::of_mamba1(&m.block),
            Self::Mamba2(m) => SsmNeed::of_mamba2(&m.block),
            Self::Parallel(_, PrefillBeside::Mamba2(m), _) => SsmNeed::of_mamba2(m),
            Self::Parallel(_, PrefillBeside::ShortConv(c, ..), _) => SsmNeed::of_conv(c),
            Self::Gdn(..) | Self::Attn(..) => SsmNeed::default(),
        }
    }
}

/// The model's output head on the batch's LAST row, when the run ends
/// the stack: `rms_norm(h) * norm`, then `lm_head`, in the run's own
/// command buffer. A prefill only samples from the last row, and as a
/// second submission this cost LFM2-1.2B's 512-token prompt 0.5 ms of
/// its 33 for 0.2 ms of GPU work. Raw logits: the caller applies what
/// its host head would after the matvec (`decoder::lm_head`). With a
/// head the run returns the logits INSTEAD of the hidden batch, which a
/// caller sampling the last row has no use for (4 MB read back there).
pub struct PrefillOutputHead<'a> {
    pub norm: &'a std::sync::Arc<[f32]>,
    pub eps: f32,
    pub lm_head: MatvecLaunch<'a>,
}

impl PrefillOutputHead<'_> {
    fn is_supported(&self, hidden: usize) -> bool {
        self.norm.len() == hidden
            && self.lm_head.rows > 0
            && self.lm_head.row_bytes / self.lm_head.block_bytes * self.lm_head.block_elems
                == hidden
    }
}

/// [`launch_prefill_run_with_head`] without an output head.
///
/// # Safety
///
/// As [`launch_prefill_run_with_head`]'s.
pub unsafe fn launch_prefill_run(
    hidden_batch: &[f32],
    rows: usize,
    start_pos: usize,
    head: Option<&PrefillAttnTail<'_>>,
    layers: &mut [PrefillRunLayer<'_, '_>],
    opts: RunOptions<'_>,
) -> Result<Vec<f32>, MetalError> {
    // SAFETY: the caller's contract, forwarded.
    unsafe { launch_prefill_run_with_head(hidden_batch, rows, start_pos, head, layers, opts, None) }
        .map(|(h, _)| h)
}

/// `rows` tokens of one sequence, at positions `start_pos..`, through
/// `layers`, in order, in ONE command buffer, the hidden batch uploaded
/// once and read back once. Returns the batch as it leaves the last
/// layer, or with `output` the last row's raw logits and no batch; each
/// attention layer's mirror has then grown by `rows`, and each conv
/// layer's `bx_out` has been handed its new history rows.
///
/// Every layer is checked before anything is encoded, so an `Err` has
/// touched no state.
///
/// # Safety
///
/// Each recurrent state's two pointers must address that many
/// readable-writable, page-aligned bytes, held exclusively by the
/// caller across the call, which waits for the GPU: the GPU writes
/// those very bytes.
pub unsafe fn launch_prefill_run_with_head(
    hidden_batch: &[f32],
    rows: usize,
    start_pos: usize,
    head: Option<&PrefillAttnTail<'_>>,
    layers: &mut [PrefillRunLayer<'_, '_>],
    opts: RunOptions<'_>,
    output: Option<&PrefillOutputHead<'_>>,
) -> Result<(Vec<f32>, Option<Vec<f32>>), MetalError> {
    let hidden = match (head, layers.first()) {
        (Some(t), _) => t.o_proj.rows,
        (None, Some(first)) => first.hidden(),
        (None, None) => return Err(MetalError::CommandFailed),
    };
    if rows == 0
        || hidden_batch.len() != rows * hidden
        || head.is_some_and(|t| !t.is_supported(rows, hidden))
        || output.is_some_and(|o| !o.is_supported(hidden))
        || layers
            .iter()
            .any(|l| !l.is_supported(rows, start_pos) || l.hidden() != hidden)
        || !anchors_fit(layers.iter().map(PrefillRunLayer::anchor), hidden)
        || !opts.residual.covers(layers.len(), head.is_some())
    {
        return Err(MetalError::CommandFailed);
    }
    let mut lens = stream_lens(rows, hidden);
    if let Some(t) = head {
        lens[slot::BRANCH] = t.branch.len();
        t.ffn.block.raise_lens(&mut lens, rows);
    }
    for l in layers.iter() {
        if let Some(f) = l.ffn() {
            f.block.raise_lens(&mut lens, rows);
        }
        match l {
            PrefillRunLayer::Gdn(g, _) => g.block.raise_lens(&mut lens, rows),
            PrefillRunLayer::Attn(a, kv) | PrefillRunLayer::Parallel(a, _, kv) => {
                a.block.raise_lens(kv, &mut lens, rows)
            }
            _ => {}
        }
    }
    let ssm = layers
        .iter()
        .map(PrefillRunLayer::ssm_need)
        .fold(SsmNeed::default(), SsmNeed::max);
    for (i, n) in ssm.lens(rows) {
        lens[i] = n;
    }
    let parallel = layers
        .iter()
        .any(|l| matches!(l, PrefillRunLayer::Parallel(..)));
    lens[slot::SSM_OUT] = if parallel { rows * hidden } else { 1 };
    // Each conv layer's history region, `[l_cache - 1 + rows][n]`, in
    // layer order.
    let hist_at: Vec<usize> = layers
        .iter()
        .scan(0usize, |at, l| {
            let here = *at;
            *at += l.conv().map_or(0, |(c, _)| c.hist_len(rows));
            Some(here)
        })
        .collect();
    lens[slot::CONV_HIST] = layers
        .iter()
        .filter_map(PrefillRunLayer::conv)
        .map(|(c, _)| c.hist_len(rows))
        .sum::<usize>()
        .max(1);
    lens[slot::HEAD_X] = output.map_or(1, |_| hidden);
    lens[slot::LOGITS] = output.map_or(1, |o| o.lm_head.rows);

    let shared = shared_metal()?;
    let device = &shared.device;
    let sc =
        crate::scratch_pool::Scratch::take(device, &lens).ok_or(MetalError::BufferAllocFailed)?;
    sc.write(slot::H, hidden_batch)
        .ok_or(MetalError::CommandFailed)?;
    // Each conv layer's window ahead of the rows the run appends.
    let hist_ptr = sc.buf(slot::CONV_HIST).contents().as_ptr() as *mut f32;
    for (l, &at) in layers.iter().zip(&hist_at) {
        if let Some((_, s)) = l.conv() {
            // SAFETY: shared storage of `lens[CONV_HIST]` floats, which
            // holds this layer's `hist_len(rows)` floats from `at`, and
            // no command buffer that uses it has been committed yet.
            unsafe {
                std::ptr::copy_nonoverlapping(s.window.as_ptr(), hist_ptr.add(at), s.window.len())
            };
        }
    }
    let cmd_buf = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let mut enc = Enc {
        encoder: cmd_buf
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?,
        spans: crate::kernel_timing::SpanClock::begin(device, 26 * (layers.len() + 1)),
        cmd: cmd_buf.clone(),
        // The tail's, if there is one; each layer sets its own.
        residual: match opts.residual {
            RunResidual::Every(s) => s,
            RunResidual::Each(_) => Default::default(),
        },
    };
    let encoded = (|| {
        if let Some(t) = head {
            let branch = sc
                .write(slot::BRANCH, t.branch)
                .ok_or(MetalError::CommandFailed)?;
            encode_wo_tail(
                &mut enc,
                device,
                &t.o_proj,
                t.fold.as_ref(),
                &t.ffn,
                t.eps,
                branch,
                &sc,
                rows,
            )?;
        }
        for (i, (layer, &at)) in layers.iter().zip(&hist_at).enumerate() {
            enc.residual = opts.residual.of(i);
            match layer {
                PrefillRunLayer::Gdn(l, state) => {
                    // SAFETY: the caller's contract, forwarded per layer.
                    unsafe { encode_layer(&mut enc, device, l, state, &sc, rows) }?
                }
                PrefillRunLayer::Attn(l, kv) => crate::gdn_prefill_attn::encode_attn_layer(
                    &mut enc, device, l, None, kv, &sc, rows, start_pos,
                )?,
                PrefillRunLayer::Parallel(l, m, kv) => crate::gdn_prefill_attn::encode_attn_layer(
                    &mut enc,
                    device,
                    l,
                    Some((m, at)),
                    kv,
                    &sc,
                    rows,
                    start_pos,
                )?,
                PrefillRunLayer::Conv(l, _) => {
                    crate::ssm_prefill::encode_conv_layer(&mut enc, device, l, at, &sc, rows)?
                }
                PrefillRunLayer::Mamba1(l) => {
                    crate::ssm_prefill::encode_mamba1_layer(&mut enc, device, l, &sc, rows)?
                }
                PrefillRunLayer::Mamba2(l) => {
                    crate::ssm_prefill::encode_mamba2_layer(&mut enc, device, l, &sc, rows)?
                }
            }
        }
        if let Some(o) = output {
            encode_output_head(&mut enc, device, o, &sc, rows, hidden)?;
        }
        Ok(())
    })();
    // Ended either way; on an error nothing is committed and the buffer
    // is dropped unsubmitted, so no state has moved.
    enc.encoder.endEncoding();
    encoded?;
    let clock = crate::timing::SubmitClock::start();
    crate::timing::commit_wait_note(&cmd_buf, "gdn-prefill", 16, clock);
    enc.spans.finish(&cmd_buf, "gdn-prefill", 4);
    if cmd_buf.status() != objc2_metal::MTLCommandBufferStatus::Completed {
        return Err(MetalError::CommandFailed);
    }
    for (layer, &at) in layers.iter_mut().zip(&hist_at) {
        if let PrefillRunLayer::Attn(_, kv) | PrefillRunLayer::Parallel(_, _, kv) = layer {
            kv.seq_len += rows;
        }
        if let Some(s) = layer.conv_sink() {
            // SAFETY: this layer's region of the shared history slot, the
            // window and then `rows` rows as wide, written by the command
            // buffer waited for above.
            let bx = unsafe {
                std::slice::from_raw_parts(hist_ptr.add(at + s.window.len()), rows * hidden)
            };
            (s.bx_out)(bx);
        }
    }
    // SAFETY: shared storage of `rows * hidden` floats (and of the
    // head's `lm_head.rows`), written by the kernels this call waited for.
    unsafe {
        let read = |i: usize, n: usize| {
            std::slice::from_raw_parts(sc.buf(i).contents().as_ptr() as *const f32, n).to_vec()
        };
        Ok(match output {
            // The caller asked for the logits, not the stream.
            Some(o) => (Vec::new(), Some(read(slot::LOGITS, o.lm_head.rows))),
            None => (read(slot::H, rows * hidden), None),
        })
    }
}

/// The last row of the residual stream normed into `HEAD_X`, and
/// `lm_head` of it into `LOGITS`.
fn encode_output_head(
    enc: &mut Enc,
    device: &objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>>,
    o: &PrefillOutputHead<'_>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
    hidden: usize,
) -> Result<(), MetalError> {
    let norm = crate::gpu::resident_f32_shared(device, o.norm)?;
    let w = crate::gpu::resident_weight_buffer(device, o.lm_head.weights)?;
    let encoder = enc.span("pf_output_norm")?;
    crate::norm::encode_rms_norm_at(
        encoder,
        device,
        sc.buf(slot::H),
        (rows - 1) * hidden * 4,
        &norm.buffer,
        sc.buf(slot::HEAD_X),
        0,
        hidden as u32,
        o.eps,
    )?;
    let encoder = enc.span("pf_lm_head")?;
    crate::gpu::encode_matvec(
        encoder,
        device,
        &o.lm_head,
        &w,
        sc.buf(slot::HEAD_X),
        sc.buf(slot::LOGITS),
    )
}
