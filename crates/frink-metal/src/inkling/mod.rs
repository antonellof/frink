//! Inkling 2's decode step whole on the device (#746).
//!
//! Before this, a decode token of `inkling2_loop` (Inkling-2-Mini)
//! round-tripped to the host many times per layer: every quantized
//! matvec was its own command buffer and wait, the attention uploaded
//! the slot's whole f16 K/V per call, and the short convolutions, the
//! depth mix, the MoE routing and the loop controllers ran on the CPU
//! between them. This module keeps the request's state on the device and
//! encodes the token into ONE command buffer with one wait:
//!
//! - [`InklingDevice`] holds each cache slot's K/V mirror
//!   ([`MetalKvBuffers`], f16, appended on the device) and its four
//!   conv histories, a pool of activation rows, and the scratch.
//! - [`InklingRun`] is one token: [`InklingRun::embed`], then
//!   [`InklingRun::layer`] per cache slot in the engine's walk order
//!   (with [`InklingRun::messages`] before a looped pass's layers), then
//!   [`InklingRun::finish`], which encodes the output, commits, waits
//!   once and returns the logits.
//!
//! The walk itself (which slot runs which layer, the residual blocks,
//! the loop's passes and banks) stays in the engine, generic over where
//! a layer runs, so the host and the device take the same walk (ADR
//! 0004). An activation is a [`Row`] of the pool here and a `Vec<f32>`
//! there; rows are written once and never reused within a token, so a
//! block or bank keeps a row by its index.
//!
//! The kernels: the quantized and F32 products are the crate's matvecs
//! and `mul_mv_id`; the attention is the wide FA-vec decode kernel with
//! the relative-bias table (`FaRelBias`); the norms, the gate's
//! sigmoid, the embedding gather and the softcap are the crate's; the
//! ops only this graph has are [`kernels`].

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::attn::{MetalKvBuffers, MetalKvDtype};
use crate::embd::EmbdKind;
use crate::gpu::{shared_metal, MatvecLaunch, MetalError};

pub use run::InklingRun;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// An activation row of the run's pool: `n_embd` floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row(u32);

/// The model-wide shapes and constants the run sizes its buffers from
/// and every layer is checked against.
#[derive(Clone, Debug)]
pub struct InklingSpec {
    pub n_embd: usize,
    /// `shortconv.l_cache`.
    pub n_conv: usize,
    /// `attention.relative_length`.
    pub n_rel: usize,
    /// Per cache slot: `(n_head, n_head_kv, head_dim, extent)` of the
    /// layer the slot runs.
    pub slots: Vec<SlotShape>,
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
}

impl InklingSpec {
    fn max_by(&self, f: impl Fn(&SlotShape) -> usize) -> usize {
        self.slots.iter().map(f).max().unwrap_or(0)
    }

    /// Activation rows one token writes: the embedding, then two per
    /// layer visit (the FFN input and the layer output).
    fn pool_rows(&self) -> usize {
        1 + 2 * self.slots.len()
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
        k_conv_proj: MatvecLaunch<'a>,
        v_conv_proj: MatvecLaunch<'a>,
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
    /// The sliding window, on a sliding layer.
    pub window: Option<usize>,
    /// The first layer of a residual block (`ip % attn_res.block_size`).
    pub block_start: bool,
    pub inputs: InklingInputs<'a>,
    pub wq: MatvecLaunch<'a>,
    pub wk: MatvecLaunch<'a>,
    pub wv: MatvecLaunch<'a>,
    pub wo: MatvecLaunch<'a>,
    pub w_gate: MatvecLaunch<'a>,
    pub sink_proj: MatvecLaunch<'a>,
    pub rel: MatvecLaunch<'a>,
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
    pub router: MatvecLaunch<'a>,
    pub exp_probs_b: Option<&'a [f32]>,
    pub experts: InklingExperts<'a>,
    pub top_k: usize,
}

/// A looped core layer's message query and its four controllers (Q, K,
/// V, FFN), each `down` `[rank, 2 n_embd]`, `gain` and `forget`
/// `[n_embd, rank]`.
pub struct InklingLoopMetal<'a> {
    pub msg_query: &'a [f32],
    pub down: [MatvecLaunch<'a>; 4],
    pub gain: [MatvecLaunch<'a>; 4],
    pub forget: [MatvecLaunch<'a>; 4],
}

/// The embedding and the output head.
pub struct InklingHeadMetal<'a> {
    pub tok_embd: &'a [u8],
    pub tok_embd_kind: EmbdKind,
    pub tok_embd_row_bytes: usize,
    pub tok_norm: &'a [f32],
    pub output: MatvecLaunch<'a>,
    pub output_norm: &'a [f32],
    pub output_res_query: &'a [f32],
}

fn cols(m: &MatvecLaunch<'_>) -> usize {
    m.row_bytes / m.block_bytes * m.block_elems
}

/// Whether `m` is `rows x cols`.
fn is_shape(m: &MatvecLaunch<'_>, rows: usize, c: usize) -> bool {
    m.rows == rows && cols(m) == c && m.weights.len() == rows * m.row_bytes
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
        } = *shape;
        let (q_w, kv_w) = (n_head * hd, n_head_kv * hd);
        let refuse = |what: &'static str| Err(MetalError::Unsupported(what));
        if !matches!(hd, 128 | 256 | 512) {
            return refuse("inkling head width (FA-vec bias kernel: 128, 256, 512)");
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
        let id_ok = |k: &str| crate::gpu::moe_packed_mul_mv_id_supported(k, k, k);
        if !(is_shape(&self.router, spec.n_expert, n)
            && self.router.fn_name == "f32_matvec"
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
        Ok(())
    }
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

/// The scratch one token reuses layer after layer. A serial encoder
/// orders every dispatch after the one before it, so a buffer is free
/// again as soon as the next layer starts.
pub(crate) struct Scratch {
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
    pub(crate) table: Buf,
    pub(crate) attn: Buf,
    pub(crate) o: Buf,
    pub(crate) ao: Buf,
    pub(crate) xm: Buf,
    pub(crate) xc: Buf,
    pub(crate) xn: Buf,
    pub(crate) logits_e: Buf,
    pub(crate) ids: Buf,
    pub(crate) w: Buf,
    pub(crate) gu: Buf,
    pub(crate) act: Buf,
    pub(crate) eo: Buf,
    pub(crate) moe: Buf,
    pub(crate) ffn: Buf,
    pub(crate) e: Buf,
    pub(crate) logits: Buf,
    /// Zeros, one per head: the graph's zero sinks (the sink logit is
    /// folded into the bias, `inkling2.cpp:376-386`).
    pub(crate) zero_sinks: Buf,
    /// Ones, `max(n_embd, head_dim)`: the weight of a weightless norm.
    pub(crate) ones: Buf,
}

/// A request's state on the device: the cache slots, the activation
/// pool and the scratch. Built by [`InklingDevice::new`] from the spec;
/// every token of the request runs through [`InklingRun`].
pub struct InklingDevice {
    pub(crate) spec: InklingSpec,
    pub(crate) slots: Vec<SlotDevice>,
    pub(crate) pool: Buf,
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
        let q_w = spec.max_by(|s| s.n_head * s.head_dim);
        let kv_w = spec.max_by(|s| s.n_head_kv * s.head_dim);
        let heads = spec.max_by(|s| s.n_head);
        let table = spec.max_by(|s| s.n_head * (s.extent + 1));
        let hd = spec.max_by(|s| s.head_dim);
        let (k, ff) = (spec.max_top_k, spec.max_ff);
        let z = |floats: usize| zeroed(dev, floats);
        let scratch = Scratch {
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
            table: z(table)?,
            attn: z(q_w)?,
            o: z(n)?,
            ao: z(n)?,
            xm: z(n)?,
            xc: z(n)?,
            xn: z(n)?,
            logits_e: z(spec.n_expert)?,
            ids: z(k)?,
            w: z(k)?,
            gu: z(k * 2 * ff)?,
            act: z(k * ff)?,
            eo: z(k * n)?,
            moe: z(n)?,
            ffn: z(n)?,
            e: z(n)?,
            logits: z(spec.n_vocab_padded)?,
            zero_sinks: z(heads)?,
            ones: filled(dev, n.max(hd), 1.0)?,
        };
        let pool = z(spec.pool_rows() * n)?;
        Ok(Self {
            spec,
            slots,
            pool,
            scratch,
        })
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

    /// Room for one more token in every slot: a full slot's store is
    /// reallocated at twice its capacity and its rows copied over. The
    /// copy is device memory to device memory through the shared
    /// mapping (unified memory), between tokens.
    fn reserve_one(&mut self) -> Result<(), MetalError> {
        for s in &mut self.slots {
            let kv = &mut s.kv;
            if kv.seq_len < kv.capacity() {
                continue;
            }
            let mut grown = MetalKvBuffers::with_capacity_dtype(
                kv.n_kv_heads,
                kv.head_dim,
                (kv.capacity() * 2).max(INITIAL_KV_CAPACITY),
                MetalKvDtype::F16,
            )?;
            let bytes = kv.seq_len * kv.n_kv_heads * kv.head_dim * 2;
            // SAFETY: both stores are shared f16 buffers; the old one
            // holds `seq_len` rows (`bytes` bytes) and the new one has
            // room for at least as many; no command buffer is in flight
            // between tokens, and the two allocations are distinct.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    kv.k.contents().as_ptr() as *const u8,
                    grown.k.contents().as_ptr() as *mut u8,
                    bytes,
                );
                std::ptr::copy_nonoverlapping(
                    kv.v.contents().as_ptr() as *const u8,
                    grown.v.contents().as_ptr() as *mut u8,
                    bytes,
                );
            }
            grown.seq_len = kv.seq_len;
            grown.host_rows_real = kv.host_rows_real;
            *kv = grown;
        }
        Ok(())
    }
}
