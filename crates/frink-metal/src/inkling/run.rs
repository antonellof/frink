//! One Inkling 2 token, encoded into one command buffer.
//!
//! Every method encodes into the run's SERIAL encoder, so each dispatch
//! reads what the one before it wrote and the scratch is reused layer
//! after layer without barriers. An encode error is kept and the rest of
//! the token encodes nothing; [`InklingRun::finish`] then returns it
//! without committing, so the device state (K/V, conv histories) is
//! exactly what it was before the token and the caller can take the
//! token elsewhere.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice,
};

use super::kernels::{self, At};
use super::{
    InklingDevice, InklingHeadMetal, InklingInputs, InklingLayerMetal, InklingLoopMetal, Row,
};
use crate::fa_vec_decode::{encode_gqa_fa_vec, FaRelBias};
use crate::gpu::{
    encode_matvec_with_offsets, resident_weight_buffer, shared_metal, MatvecLaunch, MetalError,
    ResidentWeightBuffer,
};
use crate::moe_ids::IdsBinding;

type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;
type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

/// One token in flight. See the module docs.
pub struct InklingRun<'d> {
    dev: &'d mut InklingDevice,
    device: Dev,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<Enc>,
    ended: bool,
    next_row: usize,
    tau: f32,
    /// Slots this token appended to, in visit order.
    visited: Vec<usize>,
    err: Option<MetalError>,
}

/// An F32 vector's resident buffer (copied once, found by address after).
fn f32_buf(dev: &Dev, v: &[f32]) -> Result<std::sync::Arc<ResidentWeightBuffer>, MetalError> {
    let bytes = crate::host_copy::bytes_of(v);
    resident_weight_buffer(dev, bytes)
}

fn at(w: &ResidentWeightBuffer) -> At<'_> {
    At {
        buf: &w.buffer,
        off: w.weight_offset,
    }
}

impl<'d> InklingRun<'d> {
    /// Starts a token at the log position scale `tau` (`inkling2.cpp:289-293`).
    pub fn begin(dev: &'d mut InklingDevice, tau: f32) -> Result<Self, MetalError> {
        dev.reserve_one()?;
        let shared = shared_metal()?;
        let cmd = shared
            .queue
            .commandBuffer()
            .ok_or(MetalError::CommandFailed)?;
        let enc = cmd
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?;
        Ok(Self {
            dev,
            device: shared.device.clone(),
            cmd,
            enc,
            ended: false,
            next_row: 0,
            tau,
            visited: Vec::new(),
            err: None,
        })
    }

    fn alloc_row(&mut self) -> Result<Row, MetalError> {
        if self.next_row >= self.dev.spec.pool_rows() {
            return Err(MetalError::Unsupported("inkling activation pool exhausted"));
        }
        self.next_row += 1;
        Ok(Row((self.next_row - 1) as u32))
    }

    fn row_at(&self, r: Row) -> At<'_> {
        At::row(&self.dev.pool, r.0 as usize, self.dev.spec.n_embd)
    }

    /// Runs `f` unless an earlier step failed, keeping its error.
    fn guarded<T: Copy>(
        &mut self,
        dummy: T,
        f: impl FnOnce(&mut Self) -> Result<T, MetalError>,
    ) -> T {
        if self.err.is_some() {
            return dummy;
        }
        match f(self) {
            Ok(v) => v,
            Err(e) => {
                self.err = Some(e);
                dummy
            }
        }
    }

    /// `y = m . x` into `out`.
    fn matvec(&self, m: &MatvecLaunch<'_>, x: At<'_>, out: At<'_>) -> Result<(), MetalError> {
        let w = resident_weight_buffer(&self.device, m.weights)?;
        encode_matvec_with_offsets(
            &self.enc,
            &self.device,
            m,
            &w,
            x.buf,
            x.off,
            out.buf,
            out.off,
        )
    }

    /// `rms_norm(x) * weight` into `out`; `weight` `None` is the
    /// weightless norm (a weight of ones is the same arithmetic).
    fn rms_norm(
        &self,
        x: At<'_>,
        weight: Option<&[f32]>,
        out: At<'_>,
        eps: f32,
    ) -> Result<(), MetalError> {
        let n = self.dev.spec.n_embd;
        let w = match weight {
            Some(w) => Some(f32_buf(&self.device, w)?),
            None => None,
        };
        let wbuf = match &w {
            // The norm kernels bind their weight at offset 0.
            Some(w) if w.weight_offset != 0 => {
                return Err(MetalError::Unsupported("inkling norm weight at an offset"))
            }
            Some(w) => &*w.buffer,
            None => &*self.dev.scratch.ones,
        };
        crate::norm::encode_rms_norm_at(
            &self.enc,
            &self.device,
            x.buf,
            x.off,
            wbuf,
            out.buf,
            out.off,
            n as u32,
            eps,
        )
    }

    /// The depth mix of `[blocks reversed..., cur]` under `query`
    /// (`[n_q, n_embd]`) into `out`.
    fn mix(&self, blocks: &[Row], cur: Row, query: &[f32], out: At<'_>) -> Result<(), MetalError> {
        let n = self.dev.spec.n_embd;
        let rows: Vec<u32> = blocks.iter().rev().chain([&cur]).map(|r| r.0).collect();
        let q = f32_buf(&self.device, query)?;
        kernels::encode_mix(
            &self.enc,
            &self.device,
            &self.dev.pool,
            &rows,
            at(&q),
            out,
            n,
            query.len() / n,
            self.dev.spec.mix_eps,
        )
    }

    /// `control` (`inkling2.cpp:262-273`) of controller `ctrl`.
    fn control(
        &self,
        x: At<'_>,
        msg: At<'_>,
        lp: &InklingLoopMetal<'_>,
        ctrl: usize,
        out: At<'_>,
    ) -> Result<(), MetalError> {
        let n = self.dev.spec.n_embd;
        let sc = &self.dev.scratch;
        let eps = self.dev.spec.mix_eps;
        self.rms_norm(x, None, At::row(&sc.g2, 0, n), eps)?;
        self.rms_norm(msg, None, At::row(&sc.g2, 1, n), eps)?;
        self.matvec(&lp.down[ctrl], At::of(&sc.g2), At::of(&sc.gr))?;
        self.matvec(&lp.gain[ctrl], At::of(&sc.gr), At::of(&sc.gain))?;
        self.matvec(&lp.forget[ctrl], At::of(&sc.gr), At::of(&sc.forget))?;
        kernels::encode_control(
            &self.enc,
            &self.device,
            x,
            msg,
            At::of(&sc.gain),
            At::of(&sc.forget),
            out,
            n,
        )
    }

    /// The token embedding through `token_embd_norm` (`:282-287`).
    pub fn embed(&mut self, head: &InklingHeadMetal<'_>, token: usize) -> Row {
        self.guarded(Row(0), |run| {
            let row = run.alloc_row()?;
            let w = resident_weight_buffer(&run.device, head.tok_embd)?;
            let n = run.dev.spec.n_embd;
            crate::embd::encode_get_rows(
                &run.enc,
                &run.device,
                head.tok_embd_kind,
                &w,
                &run.dev.scratch.e,
                head.tok_embd_row_bytes as u32,
                n as u32,
                crate::embd::RowIds::One(token as u32),
            )?;
            run.rms_norm(
                At::of(&run.dev.scratch.e),
                Some(head.tok_norm),
                run.row_at(row),
                run.dev.spec.rms_eps,
            )?;
            Ok(row)
        })
    }

    /// A looped pass's messages (`inkling2-loop.cpp:95-110`): the mix of
    /// the previous pass's `bank` and its output under the layer's
    /// message query, read by the next [`Self::layer`] call.
    pub fn messages(&mut self, bank: &[Row], bank_out: Row, lp: &InklingLoopMetal<'_>) {
        self.guarded((), |run| {
            run.mix(bank, bank_out, lp.msg_query, At::of(&run.dev.scratch.msgs))
        })
    }

    /// One layer visit (`build_layer`, `:298-438`): cache slot `slot`
    /// runs `l`; on a looped pass `looped` is the layer's controllers and
    /// the messages are the last [`Self::messages`]. The layer's input
    /// joins `blocks` when it starts a block. Returns the layer output.
    pub fn layer(
        &mut self,
        l: &InklingLayerMetal<'_>,
        slot: usize,
        cur: Row,
        blocks: &mut Vec<Row>,
        looped: Option<&InklingLoopMetal<'_>>,
    ) -> Row {
        if l.block_start {
            blocks.push(cur);
        }
        // The blocks the layer's mixes see: with this layer's input
        // pushed when it starts a block, as `blocks` is after
        // `:397-403`. The attention inputs' mix reads the blocks before.
        let before = &blocks[..blocks.len() - usize::from(l.block_start)];
        let before = before.to_vec();
        let after = blocks.clone();
        self.guarded(Row(0), |run| {
            run.layer_inner(l, slot, cur, &before, &after, looped)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn layer_inner(
        &mut self,
        l: &InklingLayerMetal<'_>,
        slot: usize,
        cur: Row,
        before: &[Row],
        after: &[Row],
        looped: Option<&InklingLoopMetal<'_>>,
    ) -> Result<Row, MetalError> {
        if self.visited.contains(&slot) {
            return Err(MetalError::Unsupported(
                "inkling slot visited twice in a token",
            ));
        }
        // The two rows the layer writes: the FFN input and its output.
        let ffn_inp = self.alloc_row()?;
        let out = self.alloc_row()?;
        self.visited.push(slot);
        let spec = &self.dev.spec;
        let shape = *spec
            .slots
            .get(slot)
            .ok_or(MetalError::Unsupported("inkling slot index"))?;
        l.check(spec, &shape)?;
        if let Some(lp) = looped {
            lp.check(spec)?;
        }
        let (n, nc, n_rel) = (spec.n_embd, spec.n_conv, spec.n_rel);
        let (eps, qk_clip, rel_clip) = (spec.rms_eps, spec.qk_clip, spec.rel_clip);
        let (n_head, n_kv, hd, extent) =
            (shape.n_head, shape.n_head_kv, shape.head_dim, shape.extent);
        let (q_w, kv_w) = (n_head * hd, n_kv * hd);
        let tau = if l.is_swa { 1.0 } else { self.tau };
        let (enc, dev) = (&*self.enc, &self.device);
        let sc = &self.dev.scratch;
        let cur_at = self.row_at(cur);

        // The attention inputs: one mix on a sliding layer, three on a full one.
        let mut inputs = [cur_at; 3];
        if let Some(query) = l.attn_res_query {
            self.mix(before, cur, query, At::of(&sc.inp))?;
            for (j, input) in inputs.iter_mut().enumerate() {
                let col = if l.is_swa { 0 } else { j };
                *input = At::row(&sc.inp, col, n);
            }
        }
        if let Some(lp) = looped {
            for (j, input) in inputs.iter_mut().enumerate() {
                let out = At::row(&sc.ctl, j, n);
                self.control(*input, At::row(&sc.msgs, j, n), lp, j, out)?;
                *input = out;
            }
        }
        let (qin, kin, vin) = (At::of(&sc.qin), At::of(&sc.kin), At::of(&sc.vin));
        let (qin, kin, vin) = match &l.inputs {
            InklingInputs::Sliding { attn_norm } if looped.is_some() => {
                self.rms_norm(inputs[0], Some(attn_norm), qin, eps)?;
                self.rms_norm(inputs[1], Some(attn_norm), kin, eps)?;
                self.rms_norm(inputs[2], Some(attn_norm), vin, eps)?;
                (qin, kin, vin)
            }
            InklingInputs::Sliding { attn_norm } => {
                self.rms_norm(inputs[0], Some(attn_norm), qin, eps)?;
                (qin, qin, qin)
            }
            InklingInputs::Full {
                q_norm,
                k_norm,
                v_norm,
                ..
            } => {
                self.rms_norm(inputs[0], Some(q_norm), qin, eps)?;
                self.rms_norm(inputs[1], Some(k_norm), kin, eps)?;
                self.rms_norm(inputs[2], Some(v_norm), vin, eps)?;
                (qin, kin, vin)
            }
        };
        let dynamic = match &l.inputs {
            InklingInputs::Full {
                k_conv_proj,
                v_conv_proj,
                ..
            } => {
                self.matvec(k_conv_proj, kin, At::of(&sc.kdyn))?;
                self.matvec(v_conv_proj, vin, At::of(&sc.vdyn))?;
                let per_head = kv_w / (k_conv_proj.rows / nc);
                Some(per_head)
            }
            InklingInputs::Sliding { .. } => None,
        };

        // The projections, the K/V convolutions, the clips (`:340-372`).
        self.matvec(&l.wq, qin, At::of(&sc.q))?;
        self.matvec(&l.wk, kin, At::of(&sc.kraw))?;
        self.matvec(&l.wv, vin, At::of(&sc.vraw))?;
        self.matvec(&l.rel, qin, At::of(&sc.r))?;
        self.matvec(&l.sink_proj, qin, At::of(&sc.sinks))?;
        self.matvec(&l.w_gate, qin, At::of(&sc.gate))?;
        let slot_dev = &self.dev.slots[slot];
        let [k_hist, v_hist, attn_hist, ffn_hist] = &slot_dev.conv;
        let k_conv = f32_buf(dev, l.k_conv)?;
        let v_conv = f32_buf(dev, l.v_conv)?;
        kernels::encode_conv(
            enc,
            dev,
            At::of(&sc.kraw),
            at(&k_conv),
            At::of(k_hist),
            dynamic.map(|p| (At::of(&sc.kdyn), p)),
            At::of(&sc.k),
            kv_w,
            nc,
        )?;
        kernels::encode_conv(
            enc,
            dev,
            At::of(&sc.vraw),
            at(&v_conv),
            At::of(v_hist),
            dynamic.map(|p| (At::of(&sc.vdyn), p)),
            At::of(&sc.v),
            kv_w,
            nc,
        )?;
        let q_clip = f32_buf(dev, l.q_clip)?;
        let r_clip = f32_buf(dev, l.rel_clip)?;
        kernels::encode_clip(
            enc,
            dev,
            At::of(&sc.q),
            Some(at(&q_clip)),
            n_head,
            hd,
            qk_clip,
            tau,
        )?;
        kernels::encode_clip(enc, dev, At::of(&sc.k), None, n_kv, hd, qk_clip, 1.0)?;
        crate::norm::encode_rms_norm_per_head(
            enc,
            dev,
            &sc.v,
            &sc.ones,
            n_kv as u32,
            hd as u32,
            eps,
        )?;
        kernels::encode_clip(
            enc,
            dev,
            At::of(&sc.r),
            Some(at(&r_clip)),
            n_head,
            n_rel,
            rel_clip,
            tau,
        )?;

        // The cache append, the relative table, the attention (`:374-388`).
        let kv = &slot_dev.kv;
        let pos = kv.seq_len;
        crate::kv_wire::encode_kv_store_append(
            enc,
            dev,
            &sc.k,
            &sc.v,
            kv,
            (pos * kv_w) as u32,
            kv_w as u32,
        )?;
        let rel_rows = f32_buf(dev, l.rel_bias_rows)?;
        kernels::encode_rel_table(
            enc,
            dev,
            at(&rel_rows),
            At::of(&sc.r),
            At::of(&sc.sinks),
            At::of(&sc.table),
            n_head,
            extent,
            n_rel,
        )?;
        let seq_len = pos + 1;
        let kv_start = l.window.map_or(0, |w| seq_len.saturating_sub(w));
        encode_gqa_fa_vec(
            enc,
            dev,
            &sc.q,
            &kv.k,
            &kv.v,
            &sc.attn,
            n_head as u32,
            n_kv as u32,
            hd as u32,
            seq_len as u32,
            kv_start as u32,
            crate::attn::Score::per_head_width(None).args(hd as u32),
            Some(&sc.zero_sinks),
            Some(FaRelBias {
                table: &sc.table,
                extent: extent as u32,
            }),
        )?;
        crate::elem::encode_sigmoid_mul(enc, dev, &sc.attn, &sc.gate, q_w as u32)?;
        self.matvec(&l.wo, At::of(&sc.attn), At::of(&sc.o))?;
        let post = f32_buf(dev, l.attn_post_conv)?;
        kernels::encode_conv(
            enc,
            dev,
            At::of(&sc.o),
            at(&post),
            At::of(attn_hist),
            None,
            At::of(&sc.ao),
            n,
            nc,
        )?;

        // The residual, the FFN's mix and norm (`:397-414`).
        let residual = (!l.block_start).then_some(cur_at);
        kernels::encode_add(enc, dev, residual, At::of(&sc.ao), self.row_at(ffn_inp), n)?;
        self.mix(after, ffn_inp, l.ffn_res_query, At::of(&sc.xm))?;
        let mut x = At::of(&sc.xm);
        if let Some(lp) = looped {
            self.control(x, At::row(&sc.msgs, 3, n), lp, 3, At::of(&sc.xc))?;
            x = At::of(&sc.xc);
        }
        self.rms_norm(x, Some(l.ffn_norm), At::of(&sc.xn), eps)?;

        // The routed experts (`:415-428`).
        let spec = &self.dev.spec;
        let k = l.top_k;
        self.matvec(&l.router, At::of(&sc.xn), At::of(&sc.logits_e))?;
        let bias = match l.exp_probs_b {
            Some(b) => Some(f32_buf(dev, b)?),
            None => None,
        };
        let own = match &l.report {
            Some(slot) => Some(slot.buffer(dev, k)?),
            None => None,
        };
        let ids_buf = own.as_ref().unwrap_or(&sc.ids);
        kernels::encode_route(
            enc,
            dev,
            At::of(&sc.logits_e),
            bias.as_deref().map(at),
            At::of(ids_buf),
            At::of(&sc.w),
            spec.n_expert,
            k,
            spec.expert_weights_scale,
        )?;
        let e = &l.experts;
        let gu_w = resident_weight_buffer(dev, e.gate_up)?;
        let down_w = resident_weight_buffer(dev, e.down)?;
        let ids = IdsBinding::whole(ids_buf);
        crate::gpu::encode_moe_matvec_id(
            enc,
            dev,
            e.gate_up_kind,
            &gu_w,
            &sc.xn,
            &sc.gu,
            ids,
            e.gate_up_row_bytes as u32,
            crate::gpu::moe_row_blocks(e.gate_up_row_bytes, e.gate_up_kind)?,
            (2 * e.n_ff) as u32,
            k as u32,
            e.gate_up_stride as u32,
            1,
            crate::gpu::moe_x_stride(e.gate_up_row_bytes, e.gate_up_kind)?,
            k,
        )?;
        kernels::encode_situ(
            enc,
            dev,
            At::of(&sc.gu),
            At::of(&sc.act),
            e.n_ff,
            k,
            spec.situ_beta,
            spec.situ_linear_beta,
        )?;
        crate::gpu::encode_moe_down_id(
            enc,
            dev,
            e.down_kind,
            &down_w,
            &sc.act,
            &sc.eo,
            ids,
            e.down_row_bytes as u32,
            crate::gpu::moe_row_blocks(e.down_row_bytes, e.down_kind)?,
            n as u32,
            e.n_ff as u32,
            k as u32,
            e.down_stride as u32,
            1,
            k,
        )?;
        kernels::encode_moe_sum(
            enc,
            dev,
            At::of(&sc.eo),
            At::of(&sc.w),
            At::of(&sc.moe),
            n,
            k,
        )?;
        let post = f32_buf(dev, l.ffn_post_conv)?;

        kernels::encode_conv(
            enc,
            dev,
            At::of(&sc.moe),
            at(&post),
            At::of(ffn_hist),
            None,
            At::of(&sc.ffn),
            n,
            nc,
        )?;
        kernels::encode_add(
            enc,
            dev,
            Some(self.row_at(ffn_inp)),
            At::of(&sc.ffn),
            self.row_at(out),
            n,
        )?;
        Ok(out)
    }

    /// The output (`:440-468`): the last depth mix, the final norm, the
    /// head and the softcap; then the one commit and wait of the token.
    /// Returns the first `n_vocab` logits. On an encode error nothing
    /// was committed and the device state is as it was.
    pub fn finish(
        mut self,
        head: &InklingHeadMetal<'_>,
        cur: Row,
        blocks: &[Row],
    ) -> Result<Vec<f32>, MetalError> {
        let spec_n_vocab = self.dev.spec.n_vocab;
        self.guarded((), |run| {
            head.check(&run.dev.spec)?;
            let sc = &run.dev.scratch;
            run.mix(blocks, cur, head.output_res_query, At::of(&sc.xm))?;
            run.rms_norm(
                At::of(&sc.xm),
                Some(head.output_norm),
                At::of(&sc.xn),
                run.dev.spec.rms_eps,
            )?;
            run.matvec(&head.output, At::of(&sc.xn), At::of(&sc.logits))?;
            crate::elem::encode_softcap(
                &run.enc,
                &run.device,
                &sc.logits,
                run.dev.spec.n_vocab_padded as u32,
                run.dev.spec.final_softcap,
            )
        });
        self.enc.endEncoding();
        self.ended = true;
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        self.cmd.commit();
        crate::dispatch::wait_counted(&self.cmd);
        for &s in &self.visited {
            self.dev.slots[s].kv.seq_len += 1;
        }
        let buf = &self.dev.scratch.logits;
        // SAFETY: a shared buffer of `n_vocab_padded >= n_vocab` f32s,
        // written by the command buffer just waited for.
        let logits = unsafe {
            std::slice::from_raw_parts(buf.contents().as_ptr() as *const f32, spec_n_vocab)
        };
        Ok(logits.to_vec())
    }
}

impl Drop for InklingRun<'_> {
    /// A run dropped before [`InklingRun::finish`] (a panic in the
    /// caller's walk) still ends its encoder: Metal asserts on an
    /// encoder released open. Nothing is committed.
    fn drop(&mut self) {
        if !self.ended {
            self.enc.endEncoding();
        }
    }
}
