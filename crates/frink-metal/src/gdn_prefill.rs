//! A RUN of recurrent prefill layers on the device: every row of a
//! batch through `attn_norm`, the four projections, the convolution,
//! the gates, the delta rule, the gated norm, `ssm_out`, the
//! residual, the FFN and the second residual, with the hidden batch
//! resident from the first layer of the run to the last. The attention
//! layers between them ride in the same run whole
//! (`crate::gdn_prefill_attn`), so a hybrid's prompt batch is one
//! command buffer. The Mamba and short-convolution layers ride in it the
//! same way (`crate::ssm_prefill`).
//!
//! # Why
//!
//! Issue #540. A Bonsai-2-27B `pp512` on an M5 Max spent 3.7 s against
//! the reference fork's 0.71, and the GPU part of it was about a
//! second: the rest was a recurrent layer coming back to the host five
//! times (the two projection launches, the host convolution and gates,
//! the chunk launch, `ssm_out`) and its FFN three more, each with the
//! activations downloaded and uploaded again and the convolution and
//! the gate projections run single-threaded or on six cores. This is
//! the decode path's `crate::gdn_branch` with a batch in place of a
//! token: GEMMs where it has matvecs, the batch recurrence
//! (`crate::gdn_chunk`) where it has the row step, and the same head
//! kernels stepping a row at a time inside one dispatch.
//!
//! The GEMMs read f32 activations, the input the per-launch path gives
//! them, so the projections round exactly as they did; what moves is
//! where the small ops run, and those are pinned against the host body
//! by `frink_models`' prefill test.

use crate::glu::GluMetal;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLComputeCommandEncoder, MTLDevice, MTLSize};
use std::ptr::NonNull;
use std::sync::Arc;

use crate::gdn::{buffer_no_copy, encode_gated_norm, DeltaShape, GateAct};
use crate::gdn_chunk::{encode_delta_chunk, ChunkInputs, Decay};
use crate::gdn_head::{
    encode_conv_silu_rows, encode_gates_rows, encode_l2_norm_heads_rows, HeadShape,
};
use crate::gpu::{
    encode_mul_mm_sg, ensure_pipeline, resident_f32_shared, resident_weight_buffer, MetalError,
    MulMmSgLaunch,
};
use crate::hadamard::FoldPlan;

/// The two gate projections, `[n_out][cols]` f32 weights each, over
/// `rows` activations, f32 throughout, as the host's `matmul_f32` does
/// them. They are 48 outputs wide on Bonsai, far too narrow for a GEMM
/// tile and too small to round to half for one.
///
/// A simdgroup takes a `GP_ROWS x GP_OUTS` tile, so each float4 of an
/// activation row is loaded once for eight outputs and each of a
/// weight row once for eight rows. Every output still accumulates
/// lane `i`'s float4s `i, i + 32, ...` in order and then `simd_sum`s,
/// exactly as one simdgroup per (output, row) did: the tile changes
/// the traffic and not one bit of the answer. That version read the
/// weights once per row and measured 412 us a Bonsai layer at 512 rows.
const GATE_PROJ_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define GP_ROWS 8
#define GP_OUTS 8

kernel void gdn_gate_proj_rows(
    device const float* x [[buffer(0)]],
    device const float* w_beta [[buffer(1)]],
    device const float* w_alpha [[buffer(2)]],
    device float* beta [[buffer(3)]],
    device float* alpha [[buffer(4)]],
    constant uint3& dims [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint cols = dims.x;
    const uint n_out = dims.y;
    const uint rows = dims.z;
    const uint o0 = tg.x * GP_OUTS;
    const uint r0 = tg.y * GP_ROWS;
    // Out-of-range outputs and rows read output 0 / row 0 and are not
    // stored, so every loop below runs to its compile-time bound.
    device const float4* w[GP_OUTS];
    for (uint a = 0; a < GP_OUTS; ++a) {
        const uint o = (o0 + a < 2 * n_out) ? o0 + a : 0;
        const bool is_alpha = o >= n_out;
        const uint row = is_alpha ? o - n_out : o;
        w[a] = (device const float4*)((is_alpha ? w_alpha : w_beta) + (size_t)row * cols);
    }
    device const float4* xr[GP_ROWS];
    for (uint b = 0; b < GP_ROWS; ++b) {
        const uint r = (r0 + b < rows) ? r0 + b : 0;
        xr[b] = (device const float4*)(x + (size_t)r * cols);
    }
    float acc[GP_ROWS][GP_OUTS];
    for (uint b = 0; b < GP_ROWS; ++b) {
        for (uint a = 0; a < GP_OUTS; ++a) {
            acc[b][a] = 0.0f;
        }
    }
    for (uint i = lane; i < cols / 4; i += 32) {
        float4 wv[GP_OUTS];
        for (uint a = 0; a < GP_OUTS; ++a) {
            wv[a] = w[a][i];
        }
        for (uint b = 0; b < GP_ROWS; ++b) {
            const float4 xv = xr[b][i];
            for (uint a = 0; a < GP_OUTS; ++a) {
                acc[b][a] += dot(wv[a], xv);
            }
        }
    }
    for (uint b = 0; b < GP_ROWS; ++b) {
        for (uint a = 0; a < GP_OUTS; ++a) {
            const float s = simd_sum(acc[b][a]);
            const uint o = o0 + a;
            const uint r = r0 + b;
            if (lane == 0 && o < 2 * n_out && r < rows) {
                const bool is_alpha = o >= n_out;
                (is_alpha ? alpha : beta)[(size_t)r * n_out + (is_alpha ? o - n_out : o)] = s;
            }
        }
    }
}
"#;

/// The tile [`GATE_PROJ_SRC`] gives a simdgroup: `(rows, outputs)`.
const GATE_PROJ_TILE: (usize, usize) = (8, 8);

/// One recurrent layer as the prefill run takes it: a pre-norm, the
/// block, and the FFN. Built by the caller once per layer, and checked by
/// [`Self::is_supported`] before anything is encoded.
pub struct PrefillGdnLayer<'a> {
    /// `blk.N.attn_norm.weight`, at the block's epsilon.
    pub attn_norm: &'a Arc<[f32]>,
    pub block: PrefillGdnBlock<'a>,
    pub ffn: PrefillFfn<'a>,
}

/// The gated delta net alone, from its input in `slot::XN` to
/// `ssm_out`'s in `slot::OUT`: what a graph with another residual than
/// `h += block(norm(h))` runs (`crate::qwen4exp`).
pub struct PrefillGdnBlock<'a> {
    pub shape: DeltaShape,
    pub head: HeadShape,
    /// The model's RMS epsilon, which the l2 norms and the gated norm use.
    pub eps: f32,
    pub qkv: MulMmSgLaunch<'a>,
    pub z: MulMmSgLaunch<'a>,
    /// The rotation `qkv` and `z` share on their input. The gate
    /// projections are stored unfolded and read `attn_norm(x)` before it.
    pub fold_x: Option<FoldPlan<'a>>,
    /// `blk.N.ssm_beta.weight` / `ssm_alpha.weight`, `[n_v_heads][hidden]`.
    pub gates: GateProj<'a>,
    pub conv1d: &'a Arc<[f32]>,
    pub dt_bias: &'a Arc<[f32]>,
    pub a: &'a Arc<[f32]>,
    pub ssm_norm: &'a Arc<[f32]>,
    pub out_gate: GateAct,
    pub out_proj: MulMmSgLaunch<'a>,
    pub fold_y: Option<FoldPlan<'a>>,
}

/// The two gate projections, as the checkpoint stores them.
pub enum GateProj<'a> {
    /// Unquantized (Bonsai): both in one dispatch, [`GATE_PROJ_SRC`].
    F32 { beta: &'a [f32], alpha: &'a [f32] },
    /// Quantized (a Q4_K_M Qwen3.5 stores them Q8_0): the run's own
    /// GEMM, once each, as `qkv` and `z` are.
    Gemm {
        beta: MulMmSgLaunch<'a>,
        alpha: MulMmSgLaunch<'a>,
    },
}

impl GateProj<'_> {
    fn fits(&self, n_v_heads: usize, hidden: usize) -> bool {
        match self {
            GateProj::F32 { beta, alpha } => {
                beta.len() == n_v_heads * hidden && alpha.len() == n_v_heads * hidden
            }
            GateProj::Gemm { beta, alpha } => [beta, alpha]
                .iter()
                .all(|m| m.rows == n_v_heads && cols_of(m) == hidden),
        }
    }
}

/// The dense half of the layer: `h += ffn(n)` with
/// `n = rms_norm(h + branch)`.
pub struct PrefillFfn<'a> {
    pub norm: &'a Arc<[f32]>,
    pub block: PrefillFfnBlock<'a>,
}

/// `down(silu(gate(n)) * up(n))` alone, from `slot::XN` to `slot::OUT`,
/// and on a routed layer the experts' sum in `slot::MOE_OUT`.
pub struct PrefillFfnBlock<'a> {
    pub gate: MulMmSgLaunch<'a>,
    pub up: MulMmSgLaunch<'a>,
    pub down: MulMmSgLaunch<'a>,
    pub fold_x: Option<FoldPlan<'a>>,
    pub fold_act: Option<FoldPlan<'a>>,
    pub act: GluMetal,
    /// A routed layer's experts, when `gate`, `up` and `down` are its
    /// one SHARED expert (`crate::gdn_moe` is the decode twin).
    pub routed: Option<PrefillRouted<'a>>,
}

/// The routed half of a prefill FFN: the experts through the id
/// kernels as the dense prefill stack runs them
/// (`crate::gpu::encode_moe_prefill_ffn`), and the shared expert's
/// sigmoid gate.
pub struct PrefillRouted<'a> {
    pub moe: crate::gpu::PrefillMoeMetal<'a>,
    /// `blk.N.ffn_gate_inp_shexp.weight`, `[hidden]`.
    pub shared_gate: Option<&'a Arc<[f32]>>,
    pub latent: Option<ExpertLatent<'a>>,
}

/// The matrices between the model's width and one of the experts' own, and
/// the norm of the experts' sum in it, with its epsilon.
pub struct ExpertLatent<'a> {
    pub down: MulMmSgLaunch<'a>,
    pub norm: Option<(&'a Arc<[f32]>, f32)>,
    pub up: MulMmSgLaunch<'a>,
}

impl ExpertLatent<'_> {
    fn fits(&self, hidden: usize, width: usize) -> bool {
        self.down.rows == width
            && cols_of(&self.down) == hidden
            && self.norm.is_none_or(|(w, _)| w.len() == width)
            && self.up.rows == hidden
            && cols_of(&self.up) == width
    }
}

impl PrefillFfn<'_> {
    pub(crate) fn fits(&self, hidden: usize) -> bool {
        self.norm.len() == hidden && self.block.fits(hidden)
    }
}

impl PrefillFfnBlock<'_> {
    /// Whether the widths agree with each other and with `hidden`. A
    /// routed FFN takes no rotation: the router and the shared gate read
    /// the normed input in the basis the experts do.
    pub(crate) fn fits(&self, hidden: usize) -> bool {
        self.gate.rows == self.up.rows
            && cols_of(&self.gate) == hidden
            && cols_of(&self.up) == hidden
            && self.down.rows == hidden
            && cols_of(&self.down) == self.gate.rows
            && fold_ok(self.fold_x.as_ref(), hidden)
            && fold_ok(self.fold_act.as_ref(), self.gate.rows)
            && self.routed.as_ref().is_none_or(|r| {
                r.moe.oai.is_none()
                    && r.moe.is_supported()
                    && r.moe.router_cols == hidden
                    && match &r.latent {
                        None => r.moe.packed.hidden_rows == hidden,
                        Some(l) => l.fits(hidden, r.moe.packed.hidden_rows),
                    }
                    && r.shared_gate.is_none_or(|g| g.len() == hidden)
                    && self.fold_x.is_none()
                    && self.fold_act.is_none()
            })
    }

    /// Raises `lens` to what `rows` rows of this block need, over the
    /// stream's own slots ([`stream_lens`]).
    pub(crate) fn raise_lens(&self, lens: &mut [usize], rows: usize) {
        raise(lens, slot::GATE, rows * self.gate.rows);
        raise(lens, slot::UP, rows * self.gate.rows);
        if let Some(r) = &self.routed {
            // Half the floats would hold the f16 copy; a whole width
            // keeps the pool's sizes few.
            raise(lens, slot::XN16, rows * r.moe.packed.hidden_rows);
            if r.latent.is_some() {
                let width = r.moe.packed.hidden_rows;
                raise(lens, slot::LATENT, rows * width);
                raise(lens, slot::LATENT_SUM, rows * width);
            }
            raise(lens, slot::MOE_OUT, rows * self.down.rows);
        }
    }
}

pub(crate) fn raise(lens: &mut [usize], slot: usize, n: usize) {
    lens[slot] = lens[slot].max(n);
}

/// The lengths of a run's scratch before any layer has raised them: the
/// residual stream's slots, and one float for a slot no layer uses.
pub(crate) fn stream_lens(rows: usize, hidden: usize) -> [usize; slot::COUNT] {
    let mut lens = [1; slot::COUNT];
    for s in [slot::H, slot::XN, slot::OUT] {
        lens[s] = rows * hidden;
    }
    lens
}

/// One layer's recurrent state as the host owns it: two page-aligned
/// allocations the GPU reads and writes in place.
pub struct PrefillGdnState {
    pub ssm_ptr: *mut f32,
    pub ssm_bytes: usize,
    pub conv_ptr: *mut f32,
    pub conv_bytes: usize,
    pub conv_len: usize,
}

pub(crate) fn cols_of(m: &MulMmSgLaunch<'_>) -> usize {
    (m.row_bytes / m.block_bytes) * m.block_elems
}

pub(crate) fn fold_ok(plan: Option<&FoldPlan<'_>>, width: usize) -> bool {
    plan.is_none_or(|p| p.check(width).is_ok())
}

impl PrefillGdnLayer<'_> {
    pub fn is_supported(&self) -> bool {
        let hidden = self.attn_norm.len();
        self.block.is_supported(hidden) && self.ffn.fits(hidden)
    }
}

impl PrefillGdnBlock<'_> {
    /// Whether every width agrees with every other and with what the
    /// kernels serve, so a run is refused before it encodes anything
    /// rather than halfway through a state it has already advanced.
    pub fn is_supported(&self, hidden: usize) -> bool {
        let h = self.head;
        let (conv_dim, value_dim) = (h.conv_dim(), h.value_dim());
        h.n_k_heads > 0
            && h.n_v_heads > 0
            && h.head_dim.is_power_of_two()
            && h.head_dim <= crate::gdn_chunk::MAX_HEAD_DIM
            && h.d_conv >= 2
            && h.d_conv <= 8
            && h.n_v_heads.is_multiple_of(h.n_k_heads)
            && self.shape.n_k_heads == h.n_k_heads
            && self.shape.n_v_heads == h.n_v_heads
            && self.shape.head_dim == h.head_dim
            && hidden > 0
            && hidden.is_multiple_of(4)
            && self.qkv.rows == conv_dim
            && cols_of(&self.qkv) == hidden
            && self.z.rows == value_dim
            && cols_of(&self.z) == hidden
            && self.gates.fits(h.n_v_heads, hidden)
            && self.conv1d.len() == conv_dim * h.d_conv
            && self.dt_bias.len() == h.n_v_heads
            && self.a.len() == h.n_v_heads
            && self.ssm_norm.len() == h.head_dim
            && self.out_proj.rows == hidden
            && cols_of(&self.out_proj) == value_dim
            && fold_ok(self.fold_x.as_ref(), hidden)
            && fold_ok(self.fold_y.as_ref(), value_dim)
    }

    /// As [`PrefillFfnBlock::raise_lens`].
    pub(crate) fn raise_lens(&self, lens: &mut [usize], rows: usize) {
        let h = self.head;
        for (width, slots) in [
            (h.conv_dim(), &[slot::QKV, slot::CONV][..]),
            (h.value_dim(), &[slot::Z, slot::O, slot::Y]),
            (
                h.n_v_heads,
                &[slot::BETA_IN, slot::ALPHA_IN, slot::BETA, slot::G],
            ),
        ] {
            slots.iter().for_each(|&s| raise(lens, s, rows * width));
        }
    }
}

/// Buffer indices into the run's scratch: sized for its widest layer
/// and reused by every layer of it, because a serial encoder orders the
/// dispatches and the next layer's writes wait for this one's reads.
pub(crate) mod slot {
    pub const H: usize = 0;
    pub const XN: usize = 1;
    pub const QKV: usize = 2;
    pub const Z: usize = 3;
    pub const BETA_IN: usize = 4;
    pub const ALPHA_IN: usize = 5;
    pub const BETA: usize = 6;
    pub const G: usize = 7;
    pub const CONV: usize = 8;
    pub const O: usize = 9;
    pub const Y: usize = 10;
    pub const OUT: usize = 11;
    pub const GATE: usize = 12;
    pub const UP: usize = 13;
    pub const BRANCH: usize = 14;
    // An attention layer's (`crate::gdn_prefill_attn`): `wq`'s output as
    // the GEMM writes it, Q, the gate split off it, K, V, the attention.
    pub const AQ: usize = 15;
    pub const AQR: usize = 16;
    pub const AG: usize = 17;
    pub const AK: usize = 18;
    pub const AV: usize = 19;
    pub const AATT: usize = 20;
    // A routed FFN's input in f16 (the experts' GEMM input) and its
    // weighted sum.
    pub const XN16: usize = 21;
    pub const MOE_OUT: usize = 22;
    // A Mamba or short-conv layer's (`crate::ssm_prefill`): `in_proj`'s
    // output, the conv's, `x_proj`'s, `dt`, `dt`'s contiguous input, the
    // scan's (or the conv's gated) output, Falcon-H1's block beside its
    // attention, and every conv layer's history, in layer order.
    pub const SSM_IN: usize = 23;
    pub const SSM_CONV: usize = 24;
    pub const SSM_XDB: usize = 25;
    pub const SSM_DT: usize = 26;
    pub const SSM_DTLOW: usize = 27;
    pub const SSM_Y: usize = 28;
    pub const SSM_OUT: usize = 29;
    pub const CONV_HIST: usize = 30;
    // The output head's normed last row and its logits
    // (`crate::prefill_run::PrefillOutputHead`).
    pub const HEAD_X: usize = 31;
    pub const LOGITS: usize = 32;
    // The routed experts' input and sum in a latent of their own.
    pub const LATENT: usize = 33;
    pub const LATENT_SUM: usize = 34;
    pub const COUNT: usize = 35;
}

fn signs_buffer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    plan: Option<&FoldPlan<'_>>,
) -> Result<Option<std::sync::Arc<crate::gpu::ResidentWeightBuffer>>, MetalError> {
    match plan.and_then(|p| p.signs) {
        None => Ok(None),
        Some(signs) => {
            let bytes = crate::host_copy::bytes_of(signs);
            resident_weight_buffer(device, bytes).map(Some)
        }
    }
}

pub(crate) fn encode_fold(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    buf: &ProtocolObject<dyn MTLBuffer>,
    width: usize,
    rows: usize,
    plan: Option<&FoldPlan<'_>>,
) -> Result<(), MetalError> {
    let Some(plan) = plan else {
        return Ok(());
    };
    let signs = signs_buffer(device, Some(plan))?;
    crate::hadamard::encode_fold_rows(
        encoder,
        device,
        buf,
        width,
        rows,
        plan,
        signs.as_ref().map(|b| &*b.buffer),
    )
}

pub(crate) fn encode_gemm(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    m: &MulMmSgLaunch<'_>,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    rows: usize,
) -> Result<(), MetalError> {
    let w = resident_weight_buffer(device, m.weights)?;
    encode_mul_mm_sg(encoder, device, m, &w, x, out, rows)
}

#[allow(clippy::too_many_arguments)]
fn encode_gate_proj(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x: &ProtocolObject<dyn MTLBuffer>,
    w_beta: &crate::gpu::ResidentWeightBuffer,
    w_alpha: &crate::gpu::ResidentWeightBuffer,
    beta: &ProtocolObject<dyn MTLBuffer>,
    alpha: &ProtocolObject<dyn MTLBuffer>,
    cols: usize,
    n_out: usize,
    rows: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, GATE_PROJ_SRC, "gdn_gate_proj_rows")?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: arguments bound as `crate::host_copy` says.
    unsafe {
        let bound = [
            (x, 0),
            (&*w_beta.buffer, w_beta.weight_offset),
            (&*w_alpha.buffer, w_alpha.weight_offset),
            (beta, 0),
            (alpha, 0),
        ];
        for (idx, (buf, off)) in bound.into_iter().enumerate() {
            encoder.setBuffer_offset_atIndex(Some(buf), off, idx);
        }
        let mut dims: [u32; 4] = [cols as u32, n_out as u32, rows as u32, 0];
        encoder.setBytes_length_atIndex(NonNull::new(dims.as_mut_ptr() as *mut _).unwrap(), 16, 5);
    }
    crate::dispatch::dispatch_counted(
        encoder,
        MTLSize {
            width: (2 * n_out).div_ceil(GATE_PROJ_TILE.1),
            height: rows.div_ceil(GATE_PROJ_TILE.0),
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// The run's encoder, and the clock that splits it into `pf_*` spans
/// under `FRINK_METAL_KERNEL_TIMING` (serial spans: the steps rely on a
/// serial encoder's ordering). Off, `span` hands back the one encoder.
pub(crate) struct Enc {
    pub(crate) encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pub(crate) spans: crate::kernel_timing::SpanClock,
    pub(crate) cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// [`RunOptions::residual_scale`], read by every residual add.
    pub(crate) residual_scale: Option<f32>,
}

/// What the whole run applies, model-wide.
#[derive(Clone, Copy, Default)]
pub struct RunOptions {
    /// Granite's `residual_scale`: every branch output (the mixer's and
    /// the FFN's) multiplied by it before its residual add
    /// (`granite-hybrid.cpp:236-238` and after the FFN).
    pub residual_scale: Option<f32>,
}

impl Enc {
    pub(crate) fn span(
        &mut self,
        label: &'static str,
    ) -> Result<&ProtocolObject<dyn MTLComputeCommandEncoder>, MetalError> {
        self.spans
            .span_serial(&self.cmd, &mut self.encoder, label)?;
        Ok(&self.encoder)
    }
}

/// One layer into `encoder`, reading and writing the run's residual
/// stream in `sc.buf(slot::H)`.
///
/// # Safety
///
/// As [`crate::prefill_run::launch_prefill_run`] for this layer's `state`.
pub(crate) unsafe fn encode_layer(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    w: &PrefillGdnLayer<'_>,
    state: &PrefillGdnState,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
) -> Result<(), MetalError> {
    let hidden = w.attn_norm.len();
    if state.conv_len != w.block.head.conv_state_len() {
        return Err(MetalError::CommandFailed);
    }
    // SAFETY: the caller's contract, forwarded.
    let ssm_buf = unsafe { buffer_no_copy(device, state.ssm_ptr, state.ssm_bytes) }
        .ok_or(MetalError::BufferAllocFailed)?;
    // SAFETY: the caller's contract, forwarded.
    let conv_state = unsafe { buffer_no_copy(device, state.conv_ptr, state.conv_bytes) }
        .ok_or(MetalError::BufferAllocFailed)?;
    let attn_norm = resident_f32_shared(device, w.attn_norm)?;
    let encoder = enc.span("pf_attn_norm")?;
    crate::norm::encode_rms_norm_batch(
        encoder,
        device,
        sc.buf(slot::H),
        &attn_norm.buffer,
        sc.buf(slot::XN),
        hidden as u32,
        rows as u32,
        w.block.eps,
    )?;
    encode_gdn_block(enc, device, &w.block, &ssm_buf, &conv_state, sc, rows)?;
    encode_ffn_tail(enc, device, &w.ffn, w.block.eps, sc, rows, hidden)
}

/// The block over `rows` rows of `slot::XN` into `slot::OUT`, advancing
/// the layer's recurrent state in the two buffers.
pub(crate) fn encode_gdn_block(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    w: &PrefillGdnBlock<'_>,
    ssm: &ProtocolObject<dyn MTLBuffer>,
    conv_state: &ProtocolObject<dyn MTLBuffer>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
) -> Result<(), MetalError> {
    let h = w.head;
    let hidden = w.out_proj.rows;
    let (key_dim, value_dim, conv_dim) = (h.key_dim(), h.value_dim(), h.conv_dim());
    let taps = resident_f32_shared(device, w.conv1d)?;
    let dt = resident_f32_shared(device, w.dt_bias)?;
    let a = resident_f32_shared(device, w.a)?;
    let ssm_norm = resident_f32_shared(device, w.ssm_norm)?;
    let b = |i: usize| sc.buf(i);
    let eps = w.eps;

    let encoder = enc.span("pf_gdn_gate_proj")?;
    // BEFORE the rotation: the gate projections are stored unfolded
    // and read `attn_norm(x)` in the primal basis; the fold below
    // rewrites that buffer in place.
    match &w.gates {
        GateProj::F32 { beta, alpha } => {
            let w_beta = crate::gpu::resident_f32_matrix(device, beta)?;
            let w_alpha = crate::gpu::resident_f32_matrix(device, alpha)?;
            encode_gate_proj(
                encoder,
                device,
                b(slot::XN),
                &w_beta,
                &w_alpha,
                b(slot::BETA_IN),
                b(slot::ALPHA_IN),
                hidden,
                h.n_v_heads,
                rows,
            )?;
        }
        GateProj::Gemm { beta, alpha } => {
            encode_gemm(encoder, device, beta, b(slot::XN), b(slot::BETA_IN), rows)?;
            encode_gemm(encoder, device, alpha, b(slot::XN), b(slot::ALPHA_IN), rows)?;
        }
    }
    let encoder = enc.span("pf_fold_x")?;
    encode_fold(
        encoder,
        device,
        b(slot::XN),
        hidden,
        rows,
        w.fold_x.as_ref(),
    )?;
    let encoder = enc.span("pf_gdn_qkv_z")?;
    encode_gemm(encoder, device, &w.qkv, b(slot::XN), b(slot::QKV), rows)?;
    encode_gemm(encoder, device, &w.z, b(slot::XN), b(slot::Z), rows)?;
    let encoder = enc.span("pf_gdn_gates")?;
    encode_gates_rows(
        encoder,
        device,
        h.n_v_heads,
        rows,
        b(slot::BETA_IN),
        b(slot::ALPHA_IN),
        &dt.buffer,
        &a.buffer,
        b(slot::BETA),
        b(slot::G),
    )?;
    let encoder = enc.span("pf_gdn_conv")?;
    encode_conv_silu_rows(
        encoder,
        device,
        h,
        conv_state,
        &taps.buffer,
        b(slot::QKV),
        b(slot::CONV),
        rows,
    )?;
    let encoder = enc.span("pf_gdn_l2")?;
    // Q and K of every row in one dispatch: the first `2 * n_k_heads`
    // heads of each `[q | k | v]` row the convolution wrote.
    encode_l2_norm_heads_rows(
        encoder,
        device,
        b(slot::CONV),
        0,
        h.head_dim,
        2 * h.n_k_heads,
        rows,
        conv_dim,
        eps,
    )?;
    let encoder = enc.span("pf_gdn_chunk")?;
    encode_delta_chunk(
        encoder,
        device,
        w.shape,
        rows,
        ssm,
        ChunkInputs {
            q: (b(slot::CONV), 0),
            k: (b(slot::CONV), key_dim),
            v: (b(slot::CONV), 2 * key_dim),
            row_stride: conv_dim,
            decay: Decay::PerHead,
        },
        b(slot::G),
        b(slot::BETA),
        b(slot::O),
    )?;
    let encoder = enc.span("pf_gdn_gated_norm")?;
    encode_gated_norm(
        encoder,
        device,
        rows * h.n_v_heads,
        h.head_dim,
        eps,
        w.out_gate,
        b(slot::O),
        b(slot::Z),
        &ssm_norm.buffer,
        b(slot::Y),
    )?;
    let encoder = enc.span("pf_fold_y")?;
    encode_fold(
        encoder,
        device,
        b(slot::Y),
        value_dim,
        rows,
        w.fold_y.as_ref(),
    )?;
    let encoder = enc.span("pf_gdn_out")?;
    encode_gemm(encoder, device, &w.out_proj, b(slot::Y), b(slot::OUT), rows)
}

/// `h += out; h += down(silu(gate(n)) * up(n))` with `n = rms_norm(h)`,
/// reading the branch's projection from `slot::OUT`. The ONE FFN tail:
/// a recurrent layer ends with it, and so does an attention layer's
/// tail ([`PrefillAttnTail`]), which has the same shape after `wo`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_ffn_tail(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    f: &PrefillFfn<'_>,
    eps: f32,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
    hidden: usize,
) -> Result<(), MetalError> {
    let b = |i: usize| sc.buf(i);
    let ffn_norm = resident_f32_shared(device, f.norm)?;
    encode_residual_scale(enc, device, b(slot::OUT), rows * hidden)?;
    let encoder = enc.span("pf_ffn_norm")?;
    crate::norm::encode_add_rms_norm_batch(
        encoder,
        device,
        b(slot::H),
        b(slot::OUT),
        &ffn_norm.buffer,
        b(slot::XN),
        hidden as u32,
        rows as u32,
        eps,
    )?;
    encode_ffn_block(enc, device, &f.block, sc, rows, hidden)?;
    let parts: &[usize] = match f.block.routed {
        None => &[slot::OUT],
        Some(_) => &[slot::OUT, slot::MOE_OUT],
    };
    for &part in parts {
        encode_residual_scale(enc, device, b(part), rows * hidden)?;
        let encoder = enc.span("pf_residual")?;
        crate::elem::encode_vec_add(encoder, device, b(slot::H), b(part), (rows * hidden) as u32)?;
    }
    Ok(())
}

/// The dense or the shared expert over `rows` rows of `slot::XN`, into
/// `slot::OUT`.
pub(crate) fn encode_glu(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    f: &PrefillFfnBlock<'_>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
    hidden: usize,
) -> Result<(), MetalError> {
    let b = |i: usize| sc.buf(i);
    let encoder = enc.span("pf_fold_ffn")?;
    encode_fold(
        encoder,
        device,
        b(slot::XN),
        hidden,
        rows,
        f.fold_x.as_ref(),
    )?;
    let encoder = enc.span("pf_gate_up")?;
    encode_gemm(encoder, device, &f.gate, b(slot::XN), b(slot::GATE), rows)?;
    encode_gemm(encoder, device, &f.up, b(slot::XN), b(slot::UP), rows)?;
    let encoder = enc.span("pf_glu")?;
    // In place: elementwise, each element read before it is written.
    crate::glu::encode_glu_act(
        encoder,
        device,
        b(slot::GATE),
        b(slot::UP),
        b(slot::GATE),
        (rows * f.gate.rows) as u32,
        f.act,
        false,
    )?;
    let encoder = enc.span("pf_fold_act")?;
    encode_fold(
        encoder,
        device,
        b(slot::GATE),
        f.gate.rows,
        rows,
        f.fold_act.as_ref(),
    )?;
    let encoder = enc.span("pf_down")?;
    encode_gemm(encoder, device, &f.down, b(slot::GATE), b(slot::OUT), rows)?;
    if let Some(g) = f.routed.as_ref().and_then(|r| r.shared_gate) {
        let encoder = enc.span("pf_shared_gate")?;
        crate::gdn_moe::encode_shared_gate(encoder, device, g, b(slot::XN), b(slot::OUT), rows)?;
    }
    Ok(())
}

/// The FFN over `rows` rows of `slot::XN`: [`encode_glu`], and a routed
/// layer's experts into `slot::MOE_OUT`.
pub(crate) fn encode_ffn_block(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    f: &PrefillFfnBlock<'_>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
    hidden: usize,
) -> Result<(), MetalError> {
    encode_glu(enc, device, f, sc, rows, hidden)?;
    let b = |i: usize| sc.buf(i);
    let Some(r) = &f.routed else {
        return Ok(());
    };
    let (x, sum) = match &r.latent {
        None => (b(slot::XN), b(slot::MOE_OUT)),
        Some(l) => {
            let encoder = enc.span("pf_latent_down")?;
            encode_gemm(encoder, device, &l.down, b(slot::XN), b(slot::LATENT), rows)?;
            (b(slot::LATENT), b(slot::LATENT_SUM))
        }
    };
    let bound = crate::gpu::moe_packed_resident(device, &r.moe.packed)?;
    let router_w = crate::gpu::resident_f32_matrix(device, r.moe.router_w)?;
    // Opens its own spans, one per part (`moe_router`, ...); the run's
    // encoder is serial, so the hazard tracker only adds barriers it
    // would not need.
    crate::gpu::encode_moe_prefill_ffn(
        &mut enc.encoder,
        &mut enc.spans,
        &enc.cmd,
        &mut crate::mem_ranges::MemRanges::new(),
        device,
        &r.moe,
        &bound,
        &router_w,
        None,
        b(slot::XN),
        x,
        b(slot::XN16),
        sum,
        rows,
    )?;
    let Some(l) = &r.latent else {
        return Ok(());
    };
    let encoder = enc.span("pf_latent_up")?;
    let normed = match l.norm {
        None => sum,
        Some((weight, eps)) => {
            let weight = resident_f32_shared(device, weight)?;
            // The experts' input has been read.
            let (out, width) = (b(slot::LATENT), l.down.rows as u32);
            let n = rows as u32;
            crate::norm::encode_rms_norm_batch(
                encoder,
                device,
                sum,
                &weight.buffer,
                out,
                width,
                n,
                eps,
            )?;
            out
        }
    };
    encode_gemm(encoder, device, &l.up, normed, b(slot::MOE_OUT), rows)
}

/// `buf[..n] *= residual_scale`, when the run has one.
fn encode_residual_scale(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    buf: &ProtocolObject<dyn MTLBuffer>,
    n: usize,
) -> Result<(), MetalError> {
    let Some(s) = enc.residual_scale else {
        return Ok(());
    };
    let encoder = enc.span("pf_residual_scale")?;
    crate::elem::encode_scale(encoder, device, buf, s, n as u32)
}

/// After a branch has left its output in `slot::OUT`: the FFN tail, or
/// on a layer with none (a pure Mamba model's, `mamba.cpp:110-117`)
/// the residual add alone.
pub(crate) fn encode_tail(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    ffn: Option<&PrefillFfn<'_>>,
    eps: f32,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
    hidden: usize,
) -> Result<(), MetalError> {
    if let Some(f) = ffn {
        return encode_ffn_tail(enc, device, f, eps, sc, rows, hidden);
    }
    encode_residual_scale(enc, device, sc.buf(slot::OUT), rows * hidden)?;
    let encoder = enc.span("pf_residual")?;
    crate::elem::encode_vec_add(
        encoder,
        device,
        sc.buf(slot::H),
        sc.buf(slot::OUT),
        (rows * hidden) as u32,
    )
}

/// `wo` over an attention branch in `branch`, then the FFN tail: the
/// half an attention layer shares whether its attention ran on the host
/// ([`PrefillAttnTail`]) or in the run
/// (`crate::gdn_prefill_attn::PrefillAttnLayer`). The fold rewrites
/// `branch` in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_wo_tail(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    o_proj: &MulMmSgLaunch<'_>,
    fold: Option<&FoldPlan<'_>>,
    ffn: &PrefillFfn<'_>,
    eps: f32,
    branch: &ProtocolObject<dyn MTLBuffer>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
) -> Result<(), MetalError> {
    encode_wo(enc, device, o_proj, fold, branch, sc, rows)?;
    encode_ffn_tail(enc, device, ffn, eps, sc, rows, o_proj.rows)
}

/// `wo` over `branch`, folded in place first, into `slot::OUT`.
pub(crate) fn encode_wo(
    enc: &mut Enc,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    o_proj: &MulMmSgLaunch<'_>,
    fold: Option<&FoldPlan<'_>>,
    branch: &ProtocolObject<dyn MTLBuffer>,
    sc: &crate::scratch_pool::Scratch,
    rows: usize,
) -> Result<(), MetalError> {
    let encoder = enc.span("pf_fold_o")?;
    encode_fold(encoder, device, branch, cols_of(o_proj), rows, fold)?;
    let encoder = enc.span("pf_o_proj")?;
    encode_gemm(encoder, device, o_proj, branch, sc.buf(slot::OUT), rows)
}

/// The widths [`encode_wo_tail`] serves: `wo` writes the stream and the
/// FFN reads and writes it.
pub(crate) fn wo_tail_supported(
    o_proj: &MulMmSgLaunch<'_>,
    fold: Option<&FoldPlan<'_>>,
    f: &PrefillFfn<'_>,
    hidden: usize,
) -> bool {
    o_proj.rows == hidden && fold_ok(fold, cols_of(o_proj)) && f.fits(hidden)
}

/// An ATTENTION layer's tail at the head of a run: `wo` over the
/// attention branch (gated, before `wo`), then the FFN tail. A hybrid's
/// attention layer feeds the recurrent layers after it a residual
/// stream the host never looks at, so it rides in their command buffer.
pub struct PrefillAttnTail<'a> {
    /// `[rows][o_proj cols]`, the branch as `attn_branch_rows` leaves it.
    pub branch: &'a [f32],
    pub o_proj: MulMmSgLaunch<'a>,
    pub fold: Option<FoldPlan<'a>>,
    pub ffn: PrefillFfn<'a>,
    pub eps: f32,
}

impl PrefillAttnTail<'_> {
    pub(crate) fn is_supported(&self, rows: usize, hidden: usize) -> bool {
        self.branch.len() == rows * cols_of(&self.o_proj)
            && wo_tail_supported(&self.o_proj, self.fold.as_ref(), &self.ffn, hidden)
    }
}
