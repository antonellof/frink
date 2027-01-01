//! Inkling 2 whole on the device (#746), a batch of tokens at a time
//! (#1191).
//!
//! Before this, a decode token of `inkling2_loop` (Inkling-2-Mini)
//! round-tripped to the host many times per layer: every quantized
//! matvec was its own command buffer and wait, the attention uploaded
//! the slot's whole f16 K/V per call, and the short convolutions, the
//! depth mix, the MoE routing and the loop controllers ran on the CPU
//! between them. This module keeps the request's state on the device and
//! encodes a batch, of which a decode token is one of one row, into ONE
//! command buffer with one wait:
//!
//! - [`InklingDevice`] holds each cache slot's K/V mirror
//!   ([`MetalKvBuffers`], f16, appended on the device) and its four
//!   conv histories, a pool of activations, and the scratch.
//! - [`InklingRun`] is one batch: [`InklingRun::embed`], then
//!   [`InklingRun::layer`] per cache slot in the engine's walk order
//!   (with [`InklingRun::messages`] before a looped pass's layers), then
//!   [`InklingRun::finish`], which encodes the output, commits, waits
//!   once and returns the last token's logits.
//!
//! The walk itself (which slot runs which layer, the residual blocks,
//! the loop's passes and banks) stays in the engine, generic over where
//! a layer runs, so the host and the device take the same walk (ADR
//! 0004). An activation is a [`Row`] of the pool here ([`pool`]) and a
//! `Vec<f32>` there.
//!
//! The kernels: every product goes through the crate's own encoders,
//! which take the kernel ggml-metal would for the batch
//! ([`crate::few_row`]), the attention's two among them ([`attend`]);
//! where those round nothing the attention is the wide FA-vec decode
//! kernel with the relative-bias table (`FaRelBias`). The norms, the
//! gate's sigmoid, the embedding gather and the softcap are the crate's;
//! the ops only this graph has are [`kernels`].

mod attend;
pub(crate) mod kernels;
mod pool;
mod run;
#[cfg(test)]
mod tests;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::attn::{MetalKvBuffers, MetalKvDtype};
use crate::embd::EmbdKind;
use crate::few_row::{id_path, IdOp, IdPath};
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};

pub use pool::{Row, RowPool};
pub use run::{InklingFailed, InklingRun};

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The model-wide shapes and constants the run sizes its buffers from
/// and every layer is checked against.
#[derive(Clone, Debug)]
pub struct InklingSpec {
    pub n_embd: usize,
    /// `shortconv.l_cache`.
    pub n_conv: usize,
    /// `attention.relative_length`.
    pub n_rel: usize,
    /// Per cache slot: the attention of the layer the slot runs.
    pub slots: Vec<SlotShape>,
    /// The activations alive at once in the engine's walk
    /// ([`RowPool::peak`]).
    pub activations: usize,
    pub n_expert: usize,
    pub max_top_k: usize,
    pub max_ff: usize,
    /// Rows of a full layer's dynamic-tap projection.
    pub max_dyn: usize,
    /// `loop.gate_rank`, 0 without a loop.
    pub gate_rank: usize,
    pub n_vocab_padded: usize,
    /// The logits returned (`vocab_size_unpadded`).
    pub n_vocab: usize,
    pub rms_eps: f32,
    /// The eps of the weightless norms: the depth mix and the
    /// controllers (`inkling2.cpp:182,266`).
    pub mix_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// 0 when absent; 0 and 1 scale nothing.
    pub expert_weights_scale: f32,
    /// 0 when absent.
    pub final_softcap: f32,
}

/// One cache slot's attention geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotShape {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub extent: usize,
    /// The sliding window, on a sliding layer.
    pub window: Option<usize>,
}

impl InklingSpec {
    fn max_by(&self, f: impl Fn(&SlotShape) -> usize) -> usize {
        self.slots.iter().map(f).max().unwrap_or(0)
    }
}

/// The norms and dynamic taps that differ between the two layer kinds.
/// Built per token and borrowed, so the full variant's two launches stay
/// inline rather than boxed per layer.
#[allow(clippy::large_enum_variant)]
pub enum InklingInputs<'a> {
    Sliding {
        attn_norm: &'a [f32],
    },
    Full {
        q_norm: &'a [f32],
        k_norm: &'a [f32],
        v_norm: &'a [f32],
        k_conv_proj: MulMmSgLaunch<'a>,
        v_conv_proj: MulMmSgLaunch<'a>,
    },
}

/// The routed experts of a layer as two contiguous planes: the merged
/// gate/up (`[2 n_ff, n_embd]` per expert, gate rows first) and down.
pub struct InklingExperts<'a> {
    pub gate_up: &'a [u8],
    pub gate_up_kind: &'static str,
    pub gate_up_row_bytes: usize,
    pub gate_up_stride: usize,
    pub down: &'a [u8],
    pub down_kind: &'static str,
    pub down_row_bytes: usize,
    pub down_stride: usize,
    pub n_ff: usize,
}

/// One physical layer as the run takes it. Built by the engine per
/// token, borrowing its weights.
pub struct InklingLayerMetal<'a> {
    pub is_swa: bool,
    /// The first layer of a residual block (`ip % attn_res.block_size`).
    pub block_start: bool,
    pub inputs: InklingInputs<'a>,
    pub wq: MulMmSgLaunch<'a>,
    pub wk: MulMmSgLaunch<'a>,
    pub wv: MulMmSgLaunch<'a>,
    pub wo: MulMmSgLaunch<'a>,
    pub w_gate: MulMmSgLaunch<'a>,
    pub sink_proj: MulMmSgLaunch<'a>,
    pub rel: MulMmSgLaunch<'a>,
    /// `[n_head, head_dim]`.
    pub q_clip: &'a [f32],
    /// `[n_head, n_rel]`.
    pub rel_clip: &'a [f32],
    /// `[extent, n_rel]`.
    pub rel_bias_rows: &'a [f32],
    pub k_conv: &'a [f32],
    pub v_conv: &'a [f32],
    pub attn_post_conv: &'a [f32],
    pub ffn_post_conv: &'a [f32],
    pub attn_res_query: Option<&'a [f32]>,
    pub ffn_res_query: &'a [f32],
    pub ffn_norm: &'a [f32],
    /// `ffn_gate_inp`, F32.
    pub router: MulMmSgLaunch<'a>,
    pub exp_probs_b: Option<&'a [f32]>,
    /// Which of equal scores the router takes.
    pub ties: frink_quant::tie_order::TieOrder,
    pub experts: InklingExperts<'a>,
    pub top_k: usize,
    /// Where the layer's choices go when somebody wants them
    /// (`crate::routed_log`), a pass at a time.
    pub report: Option<crate::routed_log::RoutedSlot<'a>>,
}

/// A looped core layer's message query and its four controllers (Q, K,
/// V, FFN), each `down` `[rank, 2 n_embd]`, `gain` and `forget`
/// `[n_embd, rank]`.
pub struct InklingLoopMetal<'a> {
    pub msg_query: &'a [f32],
    pub down: [MulMmSgLaunch<'a>; 4],
    pub gain: [MulMmSgLaunch<'a>; 4],
    pub forget: [MulMmSgLaunch<'a>; 4],
}

/// The embedding and the output head.
pub struct InklingHeadMetal<'a> {
    pub tok_embd: &'a [u8],
    pub tok_embd_kind: EmbdKind,
    pub tok_embd_row_bytes: usize,
    pub tok_norm: &'a [f32],
    pub output: MulMmSgLaunch<'a>,
    pub output_norm: &'a [f32],
    pub output_res_query: &'a [f32],
}

/// Whether `m` is `rows x cols`.
fn is_shape(m: &MulMmSgLaunch<'_>, rows: usize, c: usize) -> bool {
    m.rows == rows && m.cols() == c && m.weights.len() == rows * m.row_bytes
}

impl InklingLayerMetal<'_> {
    /// Every width against every other, the spec and what the kernels
    /// serve, for the slot `shape`; `Err` names the first that is not.
    pub fn check(&self, spec: &InklingSpec, shape: &SlotShape) -> Result<(), MetalError> {
        let n = spec.n_embd;
        let SlotShape {
            n_head,
            n_head_kv,
            head_dim: hd,
            extent,
            window,
        } = *shape;
        let (q_w, kv_w) = (n_head * hd, n_head_kv * hd);
        let refuse = |what: &'static str| Err(MetalError::Unsupported(what));
        if !matches!(hd, 128 | 256 | 512) {
            return refuse("inkling head width (FA-vec bias kernel: 128, 256, 512)");
        }
        if window.is_some() != self.is_swa || window == Some(0) {
            return refuse("inkling sliding window");
        }
        if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) || extent == 0 {
            return refuse("inkling head counts or relative extent");
        }
        let nc = spec.n_conv;
        let full_ok = match &self.inputs {
            InklingInputs::Sliding { attn_norm } => attn_norm.len() == n,
            InklingInputs::Full {
                q_norm,
                k_norm,
                v_norm,
                k_conv_proj,
                v_conv_proj,
            } => {
                let taps = k_conv_proj.rows;
                q_norm.len() == n
                    && k_norm.len() == n
                    && v_norm.len() == n
                    && taps > 0
                    && taps <= spec.max_dyn
                    && taps.is_multiple_of(nc)
                    && kv_w.is_multiple_of(taps / nc)
                    && is_shape(k_conv_proj, taps, n)
                    && is_shape(v_conv_proj, taps, n)
            }
        };
        if !full_ok {
            return refuse("inkling input norms or dynamic taps");
        }
        if !(is_shape(&self.wq, q_w, n)
            && is_shape(&self.wk, kv_w, n)
            && is_shape(&self.wv, kv_w, n)
            && is_shape(&self.wo, n, q_w)
            && is_shape(&self.w_gate, q_w, n)
            && is_shape(&self.sink_proj, n_head, n)
            && is_shape(&self.rel, n_head * spec.n_rel, n))
        {
            return refuse("inkling attention projections");
        }
        if self.q_clip.len() != q_w
            || self.rel_clip.len() != n_head * spec.n_rel
            || self.rel_bias_rows.len() != extent * spec.n_rel
            || self.k_conv.len() != kv_w * nc
            || self.v_conv.len() != kv_w * nc
            || self.attn_post_conv.len() != n * nc
            || self.ffn_post_conv.len() != n * nc
            || self
                .attn_res_query
                .is_some_and(|q| q.len() != n * if self.is_swa { 1 } else { 3 })
            || self.ffn_res_query.len() != n
            || self.ffn_norm.len() != n
        {
            return refuse("inkling layer vectors");
        }
        let e = &self.experts;
        let ff = e.n_ff;
        let id_ok = |k: &str| {
            crate::gpu::moe_packed_mul_mv_id_supported(k, k, k)
                && crate::gpu::mul_mm_id_meta(k).is_some()
        };
        if !(is_shape(&self.router, spec.n_expert, n)
            && self.router.fn_name == "f32_mul_mm_sg"
            && self.exp_probs_b.is_none_or(|b| b.len() == spec.n_expert)
            && self.top_k >= 1
            && self.top_k <= spec.max_top_k
            && self.top_k <= kernels::MAX_TOP_K
            && ff >= 1
            && ff <= spec.max_ff
            && id_ok(e.gate_up_kind)
            && id_ok(e.down_kind)
            && e.gate_up_stride == 2 * ff * e.gate_up_row_bytes
            && e.down_stride == n * e.down_row_bytes
            && e.gate_up.len() == spec.n_expert * e.gate_up_stride
            && e.down.len() == spec.n_expert * e.down_stride
            && plane_cols(e.gate_up_kind, e.gate_up_row_bytes) == Some(n)
            && plane_cols(e.down_kind, e.down_row_bytes) == Some(ff))
        {
            return refuse("inkling experts");
        }
        // A prompt's experts go through the routed GEMM, whose slot lists
        // are made for some counts only.
        let longest = IdOp {
            tokens: usize::MAX,
            experts: spec.n_expert,
        };
        if id_paths(e, n, longest).contains(&IdPath::Gemm)
            && !crate::gpu::routed_gemm_lists(self.top_k)
        {
            return refuse("inkling experts a token (the routed GEMM lists 2, 4, 6, 8 or 10)");
        }
        Ok(())
    }
}

/// The kernels of the gate/up and the down product.
fn id_paths(e: &InklingExperts<'_>, n_embd: usize, op: IdOp) -> [IdPath; 2] {
    [
        id_path(e.gate_up_kind, n_embd, op),
        id_path(e.down_kind, e.n_ff, op),
    ]
}

fn plane_cols(kind: &str, row_bytes: usize) -> Option<usize> {
    let (_, _, bb, be, _) = crate::gpu::matvec_launch_meta(kind)?;
    row_bytes.is_multiple_of(bb).then_some(row_bytes / bb * be)
}

impl InklingLoopMetal<'_> {
    pub fn check(&self, spec: &InklingSpec) -> Result<(), MetalError> {
        let (n, r) = (spec.n_embd, spec.gate_rank);
        let ok = self.msg_query.len() == 4 * n
            && r > 0
            && self.down.iter().all(|m| is_shape(m, r, 2 * n))
            && self.gain.iter().all(|m| is_shape(m, n, r))
            && self.forget.iter().all(|m| is_shape(m, n, r));
        if ok {
            Ok(())
        } else {
            Err(MetalError::Unsupported("inkling loop controllers"))
        }
    }
}

impl InklingHeadMetal<'_> {
    pub fn check(&self, spec: &InklingSpec) -> Result<(), MetalError> {
        let n = spec.n_embd;
        let ok = plane_cols(self.tok_embd_kind.kind_name(), self.tok_embd_row_bytes) == Some(n)
            && n.is_multiple_of(16)
            && self.tok_embd.len() == spec.n_vocab_padded * self.tok_embd_row_bytes
            && self.tok_norm.len() == n
            && is_shape(&self.output, spec.n_vocab_padded, n)
            && spec.n_vocab <= spec.n_vocab_padded
            && self.output_norm.len() == n
            && self.output_res_query.len() == n;
        if ok {
            Ok(())
        } else {
            Err(MetalError::Unsupported("inkling embedding or output head"))
        }
    }
}

/// One cache slot's device state.
pub(crate) struct SlotDevice {
    pub(crate) kv: MetalKvBuffers,
    /// K, V, attention output, FFN output histories, each `[n_conv - 1,
    /// channels]`, oldest first.
    pub(crate) conv: [Buf; 4],
}

/// The scratch one batch reuses layer after layer. A serial encoder
/// orders every dispatch after the one before it, so a buffer is free
/// again as soon as the next layer starts. Every buffer holds `rows`
/// tokens' values, those with several rows a token (`inp`, `ctl`, `msgs`)
/// as `[j][token][n_embd]`.
pub(crate) struct Scratch {
    pub(crate) rows: usize,
    /// The activations, `[place][token][n_embd]`.
    pub(crate) pool: Buf,
    /// The token ids.
    pub(crate) tokens: Buf,
    /// What the GEMM's attention needs, in a batch that takes it.
    pub(crate) attend: Option<attend::AttendScratch>,
    pub(crate) inp: Buf,
    pub(crate) ctl: Buf,
    pub(crate) msgs: Buf,
    pub(crate) g2: Buf,
    pub(crate) gr: Buf,
    pub(crate) gain: Buf,
    pub(crate) forget: Buf,
    pub(crate) qin: Buf,
    pub(crate) kin: Buf,
    pub(crate) vin: Buf,
    pub(crate) kdyn: Buf,
    pub(crate) vdyn: Buf,
    pub(crate) q: Buf,
    pub(crate) kraw: Buf,
    pub(crate) vraw: Buf,
    pub(crate) k: Buf,
    pub(crate) v: Buf,
    pub(crate) r: Buf,
    pub(crate) sinks: Buf,
    pub(crate) gate: Buf,
    /// The relative table before the sinks, where the GEMM multiplies it.
    pub(crate) rel: Buf,
    pub(crate) table: Buf,
    pub(crate) attn: Buf,
    pub(crate) o: Buf,
    pub(crate) ao: Buf,
    pub(crate) xm: Buf,
    pub(crate) xc: Buf,
    pub(crate) xn: Buf,
    pub(crate) logits_e: Buf,
    pub(crate) ids: Buf,
    /// The routed GEMM's tiles and each expert's slots.
    pub(crate) tiles: Buf,
    pub(crate) lists: Buf,
    pub(crate) w: Buf,
    pub(crate) gu: Buf,
    pub(crate) act: Buf,
    pub(crate) eo: Buf,
    pub(crate) moe: Buf,
    pub(crate) ffn: Buf,
    pub(crate) e: Buf,
    pub(crate) logits: Buf,
    /// Bytes of all of these but `attend`.
    pub(crate) bytes: usize,
    /// Zeros, one per head: the graph's zero sinks (the sink logit is
    /// folded into the bias, `inkling2.cpp:376-386`).
    pub(crate) zero_sinks: Buf,
    /// Ones, `max(n_embd, head_dim)`: the weight of a weightless norm.
    pub(crate) ones: Buf,
}

/// A request's state on the device: the cache slots and the scratch of
/// the last batch. Built by [`InklingDevice::new`] from the spec; every
/// token of the request runs through [`InklingRun`].
pub struct InklingDevice {
    pub(crate) spec: InklingSpec,
    pub(crate) slots: Vec<SlotDevice>,
    pub(crate) scratch: Scratch,
}

// SAFETY: the shared-mode buffers are created once and touched only by
// the thread that drives this request's tokens, one token at a time
// (the same justification as `MetalKvBuffers`).
unsafe impl Send for InklingDevice {}
// SAFETY: as for `Send`.
unsafe impl Sync for InklingDevice {}

/// The K/V rows a slot starts with room for; it doubles as it fills.
const INITIAL_KV_CAPACITY: usize = 256;

fn zeroed(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    floats: usize,
) -> Result<Buf, MetalError> {
    let bytes = floats.max(1) * 4;
    let buf = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or(MetalError::BufferAllocFailed)?;
    // SAFETY: a fresh shared buffer of `bytes` bytes, not yet bound to
    // any command buffer.
    unsafe { std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, bytes) };
    Ok(buf)
}

fn filled(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    floats: usize,
    v: f32,
) -> Result<Buf, MetalError> {
    let buf = zeroed(device, floats)?;
    // SAFETY: `zeroed` allocated at least `floats` f32s of shared
    // storage, not yet bound to any command buffer.
    let s = unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut f32, floats) };
    s.fill(v);
    Ok(buf)
}

impl InklingDevice {
    pub fn new(spec: InklingSpec) -> Result<Self, MetalError> {
        let shared = shared_metal()?;
        let dev = &shared.device;
        let n = spec.n_embd;
        let h = spec.n_conv.saturating_sub(1);
        if !(2..=kernels::MAX_CONV).contains(&spec.n_conv) || spec.slots.is_empty() {
            return Err(MetalError::Unsupported("inkling conv width or slot count"));
        }
        let slots = spec
            .slots
            .iter()
            .map(|s| {
                let kv_w = s.n_head_kv * s.head_dim;
                Ok(SlotDevice {
                    kv: MetalKvBuffers::with_capacity_dtype(
                        s.n_head_kv,
                        s.head_dim,
                        INITIAL_KV_CAPACITY,
                        MetalKvDtype::F16,
                    )?,
                    conv: [
                        zeroed(dev, h * kv_w)?,
                        zeroed(dev, h * kv_w)?,
                        zeroed(dev, h * n)?,
                        zeroed(dev, h * n)?,
                    ],
                })
            })
            .collect::<Result<Vec<_>, MetalError>>()?;
        if slots.iter().any(|s| s.kv.dtype() != MetalKvDtype::F16) {
            return Err(MetalError::Unsupported("inkling K/V store not f16"));
        }
        let scratch = Scratch::new(dev, &spec, 1)?;
        Ok(Self {
            spec,
            slots,
            scratch,
        })
    }

    /// Bytes of everything the request holds on the device: the caches as
    /// allocated, the conv histories, and the last batch's scratch.
    pub fn bytes(&self) -> usize {
        let slots = self.slots.iter().map(|s| {
            let conv: usize = s.conv.iter().map(|b| b.length()).sum();
            s.kv.k.length() + s.kv.v.length() + conv
        });
        slots.sum::<usize>() + self.scratch.bytes + self.attention_bytes()
    }

    /// The part of [`Self::bytes`] that is the attention's own scratch: the
    /// scores and the transposed values of a prompt's batch.
    pub fn attention_bytes(&self) -> usize {
        self.scratch.attend.as_ref().map_or(0, |a| a.bytes())
    }

    pub fn spec(&self) -> &InklingSpec {
        &self.spec
    }

    /// Tokens the device cache holds (every slot holds the same count).
    pub fn seq_len(&self) -> usize {
        self.slots.first().map_or(0, |s| s.kv.seq_len)
    }

    /// Slot `i`'s state copied to the host: its K and V rows as stored
    /// (f16, `[seq_len, n_head_kv * head_dim]`) and its four conv
    /// histories. For handing a request back to the host body; only
    /// between tokens, when no command buffer is in flight.
    #[allow(clippy::type_complexity)]
    pub fn slot_to_host(&self, i: usize) -> (Vec<half::f16>, Vec<half::f16>, [Vec<f32>; 4]) {
        let s = &self.slots[i];
        let (k, v) =
            s.kv.tokens_f16(0, s.kv.seq_len)
                .expect("the inkling store is f16 (checked at construction)");
        let conv = std::array::from_fn(|j| {
            let buf = &s.conv[j];
            let floats = buf.length() / 4;
            // SAFETY: a shared buffer of `floats` f32s that no command
            // buffer is writing (the caller is between tokens).
            unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const f32, floats) }
                .to_vec()
        });
        (k.to_vec(), v.to_vec(), conv)
    }

    /// Room for `rows` more tokens in every slot, and the scratch for a
    /// batch of them: the last batch's where it fits, else its own, so a
    /// decode token does not keep a prompt's.
    fn reserve(&mut self, rows: usize) -> Result<(), MetalError> {
        let dev = &shared_metal()?.device;
        let pos = self.seq_len();
        self.slots.iter_mut().try_for_each(|s| s.kv.reserve(rows))?;
        if self.scratch.rows != rows {
            self.scratch = Scratch::new(dev, &self.spec, rows)?;
        }
        let mut gemm = false;
        for s in &self.spec.slots {
            gemm |= attend::takes_gemm(s.head_dim, pos + rows, rows)?;
        }
        if gemm {
            let need = attend::floats(&self.spec.slots, pos, rows);
            if !self.scratch.attend.as_ref().is_some_and(|a| a.holds(need)) {
                // The old one goes first: both are large.
                self.scratch.attend = None;
                self.scratch.attend = Some(attend::AttendScratch::new(dev, need)?);
            }
        }
        Ok(())
    }
}

impl Scratch {
    fn new(
        dev: &Retained<ProtocolObject<dyn MTLDevice>>,
        spec: &InklingSpec,
        rows: usize,
    ) -> Result<Self, MetalError> {
        let n = spec.n_embd;
        let q_w = spec.max_by(|s| s.n_head * s.head_dim);
        let kv_w = spec.max_by(|s| s.n_head_kv * s.head_dim);
        let heads = spec.max_by(|s| s.n_head);
        let table = spec.max_by(|s| s.n_head * (s.extent + 1));
        let hd = spec.max_by(|s| s.head_dim);
        let (k, ff) = (spec.max_top_k, spec.max_ff);
        let bytes = std::cell::Cell::new(0);
        let once = |floats: usize| {
            let buf = zeroed(dev, floats)?;
            bytes.set(bytes.get() + buf.length());
            Ok::<_, MetalError>(buf)
        };
        let z = |floats: usize| once(rows * floats);
        let ones = filled(dev, n.max(hd), 1.0)?;
        bytes.set(ones.length());
        Ok(Self {
            rows,
            pool: z(spec.activations * n)?,
            tokens: z(1)?,
            attend: None,
            inp: z(3 * n)?,
            ctl: z(3 * n)?,
            msgs: z(4 * n)?,
            g2: z(2 * n)?,
            gr: z(spec.gate_rank)?,
            gain: z(n)?,
            forget: z(n)?,
            qin: z(n)?,
            kin: z(n)?,
            vin: z(n)?,
            kdyn: z(spec.max_dyn)?,
            vdyn: z(spec.max_dyn)?,
            q: z(q_w)?,
            kraw: z(kv_w)?,
            vraw: z(kv_w)?,
            k: z(kv_w)?,
            v: z(kv_w)?,
            r: z(heads * spec.n_rel)?,
            sinks: z(heads)?,
            gate: z(q_w)?,
            rel: z(table)?,
            table: z(table)?,
            attn: z(q_w)?,
            o: z(n)?,
            ao: z(n)?,
            xm: z(n)?,
            xc: z(n)?,
            xn: z(n)?,
            logits_e: z(spec.n_expert)?,
            ids: z(k)?,
            tiles: once(crate::gpu::mm_id_tpe_words(rows * k, spec.n_expert))?,
            lists: z(spec.n_expert)?,
            w: z(k)?,
            gu: z(k * 2 * ff)?,
            act: z(k * ff)?,
            eo: z(k * n)?,
            moe: z(n)?,
            ffn: z(n)?,
            e: z(n)?,
            logits: once(spec.n_vocab_padded)?,
            zero_sinks: once(heads)?,
            ones,
            bytes: bytes.get(),
        })
    }
}
