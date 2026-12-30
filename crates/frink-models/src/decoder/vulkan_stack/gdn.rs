//! A gated delta-net layer in the Vulkan stack (#720): the block
//! `crate::gdn` runs on the host, as dispatches of the run's one
//! submission.
//!
//! ```text
//! qkv, z, beta, alpha = the four projections of the normed input   matvecs
//! beta, g             = sigmoid(beta), softplus(alpha + dt) * a     gdn_gates
//! q | k | v           = silu(conv(qkv)), the window from the state  gdn_conv
//! o                   = delta rule over l2(q), l2(k), v             gdn_delta
//! y                   = rms_norm(o per head, ssm_norm) * silu(z)    rms_norm, glu
//! branch              = ssm_out(y)                                  matvec
//! ```
//!
//! The state is the host's (`KvCache::recurrent`), as the KV is: the conv
//! window and the delta state are written to the device before the run
//! (zeros for a sequence's first token, as `ssm_state_step` creates
//! them) and read back after it, so a checkpoint, a truncate to zero
//! and the host body all see what the device left. The conv and the
//! delta rule walk a prefill batch's positions in order, one step per
//! token as ggml-vulkan's `gated_delta_net.comp` does, where the host
//! prefill takes the chunked form (`frink_core::gdn_chunk`): the same
//! recurrence summed in another order.

use frink_core::cache::KvCache;
use frink_core::gdn::HeadMap;
use frink_core::kernel_registry as reg;
use frink_core::recurrent_state::RecurrentState;
use frink_vulkan::device::VulkanError;
use frink_vulkan::runtime::ops::{Batch, DeltaShape, DeviceBuf};
use frink_vulkan::runtime::{MatvecJob, Runtime};
use frink_vulkan::shaders::{GDN_MAX_HEAD_DIM, GDN_MAX_TAPS};

use super::job;
use crate::decoder::LayerWeights;
use crate::gdn::{BetaAlpha, Gdn};
use crate::ssm_block::SsmBlock;

/// The dispatches a gated delta-net mixer records after its pre-norm:
/// four projections, the gates, the conv, the delta rule, the norm, the
/// gate, `ssm_out`, and the residual add.
pub(super) const GDN_OPS: usize = 11;

/// A gated delta-net block's weights as the stack runs them.
pub(super) struct GdnMixer<'a> {
    gdn: &'a Gdn,
    qkv: MatvecJob<'a>,
    z: MatvecJob<'a>,
    beta: MatvecJob<'a>,
    alpha: MatvecJob<'a>,
    out: MatvecJob<'a>,
}

/// One gated delta-net layer's buffers for a run.
pub(super) struct GdnBound {
    taps: DeviceBuf,
    dt: DeviceBuf,
    a: DeviceBuf,
    norm: DeviceBuf,
    qkv: DeviceBuf,
    z: DeviceBuf,
    /// beta from word 0, alpha (then g) from `alpha_off`.
    logits: DeviceBuf,
    normed: DeviceBuf,
    y: DeviceBuf,
    /// The conv window from word 0, the conv outputs from `conv_off`.
    conv: DeviceBuf,
    /// The delta state from word 0, the rule's outputs from `o_off`.
    ssm: DeviceBuf,
    alpha_off: usize,
    conv_off: usize,
    o_off: usize,
    conv_len: usize,
    ssm_len: usize,
}

impl<'a> GdnMixer<'a> {
    /// The layer's block as the stack runs it, or `None`: a recurrent
    /// block that is not the gated delta net, an output gate the shaders
    /// do not compute, a conv wider or a head wider than they hold, a cache that is not at `pos`, a
    /// state of another size, or a projection with no shader.
    pub(super) fn of(layer: &'a LayerWeights, cache: &KvCache, pos: usize) -> Option<Self> {
        let Some(SsmBlock::Gdn(gdn)) = layer.attn.ssm.as_ref() else {
            return None;
        };
        let h = gdn.h;
        if h.out_gate != crate::gdn_out_gate::OutGate::Silu {
            return None;
        }
        if h.d_conv > GDN_MAX_TAPS || h.head_dim > GDN_MAX_HEAD_DIM || cache.positions() != pos {
            return None;
        }
        if let Some(st) = &cache.recurrent {
            let (conv, ssm) = h.state_floats();
            if st.conv.len() != conv || st.ssm.len() != ssm {
                return None;
            }
        }
        let BetaAlpha { beta, alpha } = &gdn.beta_alpha;
        Some(Self {
            gdn,
            qkv: job(&gdn.qkv)?,
            z: job(&gdn.z_proj)?,
            beta: job(beta)?,
            alpha: job(alpha)?,
            out: job(&gdn.out_proj)?,
        })
    }

    fn shape(&self) -> DeltaShape {
        let h = self.gdn.h;
        DeltaShape {
            n_k: h.n_k_heads,
            n_v: h.n_v_heads,
            head_dim: h.head_dim,
            grouped: h.map == HeadMap::Grouped,
        }
    }

    /// The layer's buffers for `batch` positions, run slot `i`, with
    /// the sequence's state (or zeros) written in.
    pub(super) fn bind(
        &self,
        rt: &mut Runtime,
        i: usize,
        batch: usize,
        state: Option<&RecurrentState>,
    ) -> Result<GdnBound, VulkanError> {
        let h = self.gdn.h;
        let (conv_len, ssm_len) = h.state_floats();
        let (n_v, conv_dim, value_dim) = (h.n_v_heads, h.conv_dim(), h.value_dim());
        let (conv_off, o_off) = (rt.align_f32(conv_len), rt.align_f32(ssm_len));
        let alpha_off = rt.align_f32(batch * n_v);
        let conv = rt.scratch("gdn_conv", i, conv_off + batch * conv_dim)?;
        let ssm = rt.scratch("gdn_ssm", i, o_off + batch * value_dim)?;
        match state {
            Some(st) => {
                rt.write_f32(conv, 0, &st.conv)?;
                rt.write_f32(ssm, 0, &st.ssm)?;
            }
            None => {
                rt.write_f32(conv, 0, &vec![0.0; conv_len])?;
                rt.write_f32(ssm, 0, &vec![0.0; ssm_len])?;
            }
        }
        Ok(GdnBound {
            taps: rt.constant_f32(&self.gdn.conv1d)?,
            dt: rt.constant_f32(&self.gdn.dt_bias)?,
            a: rt.constant_f32(&self.gdn.a)?,
            norm: rt.constant_f32(&self.gdn.norm)?,
            qkv: rt.scratch("gdn_qkv", 0, batch * conv_dim)?,
            z: rt.scratch("gdn_z", 0, batch * value_dim)?,
            logits: rt.scratch("gdn_logits", 0, alpha_off + batch * n_v)?,
            normed: rt.scratch("gdn_normed", 0, batch * value_dim)?,
            y: rt.scratch("gdn_y", 0, batch * value_dim)?,
            conv,
            ssm,
            alpha_off,
            conv_off,
            o_off,
            conv_len,
            ssm_len,
        })
    }

    /// The block's ops from its normed input `x` to its branch in `out`,
    /// before any post-norm (`crate::gdn::Gdn::forward_rows`).
    pub(super) fn record(
        &self,
        ops: &mut Batch<'a>,
        b: &GdnBound,
        x: DeviceBuf,
        out: DeviceBuf,
        eps: f32,
    ) {
        let h = self.gdn.h;
        let (n_v, value_dim) = (h.n_v_heads, h.value_dim());
        ops.matvec(self.qkv, (x, 0), (b.qkv, 0));
        ops.matvec(self.z, (x, 0), (b.z, 0));
        ops.matvec(self.beta, (x, 0), (b.logits, 0));
        ops.matvec(self.alpha, (x, 0), (b.logits, b.alpha_off));
        // qwen35.cpp:251-262.
        ops.gdn_gates(b.dt, b.a, b.logits, n_v, b.alpha_off);
        // :266-273.
        ops.gdn_conv(b.taps, b.qkv, b.conv, b.conv_off, h.conv_dim(), h.d_conv);
        // :296-308, the l2 norms at the RMS epsilon (a literal in
        // `clover-moe.cpp:369-370`, `crate::gdn_l2_eps`).
        ops.gdn_delta(
            b.logits,
            b.alpha_off,
            (b.conv, b.conv_off),
            b.ssm,
            b.o_off,
            self.shape(),
            h.l2_eps.value(eps),
        );
        // :311-313: rms_norm(o, ssm_norm) per head, times silu(z), which
        // the combine computes as silu(z) * normed, the same product.
        ops.rms_norm_at(b.norm, (b.ssm, b.o_off), b.normed, h.head_dim, n_v, eps);
        ops.glu(b.z, b.normed, b.y, value_dim, false);
        // :315.
        ops.matvec(self.out, (b.y, 0), (out, 0));
        record_hits();
    }
}

impl GdnBound {
    /// The state the run left, read back for the host cache.
    pub(super) fn read_state(&self, rt: &Runtime) -> Result<RecurrentState, VulkanError> {
        let mut st = RecurrentState::zeros(self.conv_len, self.ssm_len);
        st.conv
            .copy_from_slice(&rt.read_f32(self.conv, 0, self.conv_len)?);
        st.ssm
            .copy_from_slice(&rt.read_f32(self.ssm, 0, self.ssm_len)?);
        Ok(st)
    }
}

/// The kernel registry's record that the conv and the delta rule ran on
/// Vulkan, per layer recorded: after the first, a shared read lock and
/// one relaxed add.
fn record_hits() {
    for op in [reg::op::SSM_CONV, reg::op::GATED_DELTA_NET] {
        reg::hit(reg::Lookup::new(reg::Backend::Vulkan, op, None).with_role("vulkan_stack"));
    }
}
