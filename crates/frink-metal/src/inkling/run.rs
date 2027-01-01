//! One batch of Inkling 2 tokens, encoded into one command buffer. A
//! decode token is a batch of one.
//!
//! Every method encodes into the run's SERIAL encoder, so each dispatch
//! reads what the one before it wrote and the scratch is reused layer
//! after layer without barriers. An encode error is kept and the rest of
//! the batch encodes nothing; [`InklingRun::finish`] then returns it
//! without committing, so the device state (K/V, conv histories) is
//! exactly what it was before the batch and the caller can take the
//! batch elsewhere.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDevice,
};

use super::attend::{self, Attend};
use super::kernels::{self, At, Tokens};
use super::{
    id_paths, InklingDevice, InklingHeadMetal, InklingInputs, InklingLayerMetal, InklingLoopMetal,
    Row, RowPool,
};
use crate::attn::RowsAt;
use crate::fa_vec_decode::{encode_gqa_fa_vec, FaRelBias};
use crate::few_row::{IdOp, IdPath};
use crate::gpu::{
    encode_mul_mm_sg, resident_weight_buffer, shared_metal, MetalError, MulMmSgLaunch,
    ResidentWeightBuffer,
};
use crate::moe_ids::IdsBinding;
use crate::moe_matmul::{encode_id_product, Feed, IdPlane, IdSlots};

type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;
type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

/// Why a batch has no logits.
#[derive(Debug)]
pub enum InklingFailed {
    /// Nothing was committed: the state is what it was before the batch.
    NotEncoded(MetalError),
    /// The device did not finish the batch, so the state is not to be read.
    Device,
}

impl std::fmt::Display for InklingFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotEncoded(e) => write!(f, "{e}"),
            Self::Device => write!(f, "the command buffer of a batch did not complete"),
        }
    }
}

/// One batch in flight. See the module docs.
pub struct InklingRun<'d> {
    dev: &'d mut InklingDevice,
    device: Dev,
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<Enc>,
    ended: bool,
    pool: RowPool,
    /// The log position scale of each token.
    taus: Vec<f32>,
    /// Slots this batch appended to, in visit order.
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
    /// Starts a batch of `taus.len()` tokens after what the device holds,
    /// each at its log position scale (`inkling2.cpp:289-293`).
    pub fn begin(dev: &'d mut InklingDevice, taus: Vec<f32>) -> Result<Self, MetalError> {
        if taus.is_empty() {
            return Err(MetalError::Unsupported("inkling batch of no tokens"));
        }
        dev.reserve(taus.len())?;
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
            pool: RowPool::default(),
            taus,
            visited: Vec::new(),
            err: None,
        })
    }

    fn rows(&self) -> usize {
        self.taus.len()
    }

    /// The place of an activation, which the walk may not have asked for
    /// more of than [`super::InklingSpec::activations`].
    fn act(&self, r: &Row) -> Result<At<'_>, MetalError> {
        if r.at() >= self.dev.spec.activations {
            return Err(MetalError::Unsupported("inkling activation pool exhausted"));
        }
        Ok(self.nth(&self.dev.scratch.pool, r.at()))
    }

    /// The `j`th `[rows, n_embd]` of a buffer.
    fn nth<'b>(&self, buf: &'b ProtocolObject<dyn MTLBuffer>, j: usize) -> At<'b> {
        At::row(buf, j, self.rows() * self.dev.spec.n_embd)
    }

    /// Runs `f` unless an earlier step failed, keeping its error.
    fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), MetalError>) {
        if self.err.is_none() {
            self.err = f(self).err();
        }
    }

    /// `y = m . x` for every token, through the kernel ggml-metal takes
    /// for the batch ([`crate::few_row::mat_path`]).
    fn product(
        &self,
        m: &MulMmSgLaunch<'_>,
        x: &ProtocolObject<dyn MTLBuffer>,
        out: &ProtocolObject<dyn MTLBuffer>,
    ) -> Result<(), MetalError> {
        let w = resident_weight_buffer(&self.device, m.weights)?;
        encode_mul_mm_sg(&self.enc, &self.device, m, &w, x, out, self.rows())
    }

    /// `rms_norm(x) * weight` of every token into `out`; `weight` `None` is the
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
        crate::norm::encode_rms_norm_rows_at(
            &self.enc,
            &self.device,
            (x.buf, x.off),
            wbuf,
            (out.buf, out.off),
            n as u32,
            self.rows() as u32,
            eps,
        )
    }

    /// The depth mix of `[blocks reversed..., cur]` under `query`
    /// (`[n_q, n_embd]`) into `out`, of the last `tokens` of the batch.
    fn mix(
        &self,
        blocks: &[Row],
        cur: &Row,
        query: &[f32],
        out: At<'_>,
        tokens: usize,
    ) -> Result<(), MetalError> {
        let n = self.dev.spec.n_embd;
        let states: Vec<u32> = blocks
            .iter()
            .rev()
            .chain([cur])
            .map(|r| self.act(r).map(|_| r.at() as u32))
            .collect::<Result<_, _>>()?;
        let q = f32_buf(&self.device, query)?;
        kernels::encode_mix(
            &self.enc,
            &self.device,
            &self.dev.scratch.pool,
            &states,
            at(&q),
            out,
            n,
            query.len() / n,
            self.dev.spec.mix_eps,
            Tokens {
                first: self.rows() - tokens,
                n: tokens,
                of: self.rows(),
            },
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
        let rows = self.rows();
        let pair = [x, msg, At::of(&sc.g2)];
        kernels::encode_pair(&self.enc, &self.device, pair, n, rows)?;
        crate::norm::encode_rms_norm_per_head_batch(
            &self.enc,
            &self.device,
            &sc.g2,
            &sc.ones,
            2,
            n as u32,
            rows as u32,
            self.dev.spec.mix_eps,
        )?;
        self.product(&lp.down[ctrl], &sc.g2, &sc.gr)?;
        self.product(&lp.gain[ctrl], &sc.gr, &sc.gain)?;
        self.product(&lp.forget[ctrl], &sc.gr, &sc.forget)?;
        kernels::encode_control(
            &self.enc,
            &self.device,
            x,
            msg,
            At::of(&sc.gain),
            At::of(&sc.forget),
            out,
            rows * n,
        )
    }

    /// The token embeddings through `token_embd_norm` (`:282-287`).
    pub fn embed(&mut self, head: &InklingHeadMetal<'_>, tokens: &[usize]) -> Row {
        let row = self.pool.take();
        self.guarded(|run| {
            let (n, rows) = (run.dev.spec.n_embd, run.rows());
            if tokens.len() != rows || tokens.iter().any(|&t| t >= run.dev.spec.n_vocab_padded) {
                return Err(MetalError::Unsupported("inkling token ids"));
            }
            let sc = &run.dev.scratch;
            for (i, &t) in tokens.iter().enumerate() {
                // SAFETY: a shared buffer of `rows` 4-byte ids that no
                // command buffer in flight reads.
                unsafe {
                    (sc.tokens.contents().as_ptr() as *mut u32)
                        .add(i)
                        .write(t as u32)
                };
            }
            let w = resident_weight_buffer(&run.device, head.tok_embd)?;
            crate::embd::encode_get_rows(
                &run.enc,
                &run.device,
                head.tok_embd_kind,
                &w,
                &sc.e,
                head.tok_embd_row_bytes as u32,
                n as u32,
                crate::embd::RowIds::Buffer(&sc.tokens, rows),
            )?;
            let (out, eps) = (run.act(&row)?, run.dev.spec.rms_eps);
            run.rms_norm(At::of(&sc.e), Some(head.tok_norm), out, eps)
        });
        row
    }

    /// A looped pass's messages (`inkling2-loop.cpp:95-110`): the mix of
    /// the previous pass's `bank` and its output under the layer's
    /// message query, read by the next [`Self::layer`] call.
    pub fn messages(&mut self, bank: &[Row], bank_out: &Row, lp: &InklingLoopMetal<'_>) {
        self.guarded(|run| {
            let out = At::of(&run.dev.scratch.msgs);
            run.mix(bank, bank_out, lp.msg_query, out, run.rows())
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
            blocks.push(cur.clone());
        }
        // The FFN's mix sees the layer's input pushed when it starts a
        // block, as `blocks` is after `:397-403`; the attention inputs'
        // reads the blocks before.
        let before = blocks.len() - usize::from(l.block_start);
        let [ffn_inp, out] = self.pool.take_layer();
        self.guarded(|run| {
            run.layer_inner(l, slot, [&cur, &ffn_inp, &out], blocks, before, looped)
        });
        out
    }

    #[allow(clippy::too_many_lines)]
    fn layer_inner(
        &mut self,
        l: &InklingLayerMetal<'_>,
        slot: usize,
        [cur, ffn_inp, out]: [&Row; 3],
        blocks: &[Row],
        before: usize,
        looped: Option<&InklingLoopMetal<'_>>,
    ) -> Result<(), MetalError> {
        if self.visited.contains(&slot) {
            return Err(MetalError::Unsupported(
                "inkling slot visited twice in a token",
            ));
        }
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
        let rows = self.rows();
        let ones = vec![1.0; rows];
        let taus = if l.is_swa { &ones } else { &self.taus };
        let (enc, dev) = (&*self.enc, &self.device);
        let sc = &self.dev.scratch;
        let (cur_at, inp_at, out_at) = (self.act(cur)?, self.act(ffn_inp)?, self.act(out)?);

        // The attention inputs: one mix on a sliding layer, three on a full one.
        let mut inputs = [cur_at; 3];
        if let Some(query) = l.attn_res_query {
            self.mix(&blocks[..before], cur, query, At::of(&sc.inp), rows)?;
            for (j, input) in inputs.iter_mut().enumerate() {
                let col = if l.is_swa { 0 } else { j };
                *input = self.nth(&sc.inp, col);
            }
        }
        if let Some(lp) = looped {
            for (j, input) in inputs.iter_mut().enumerate() {
                let out = self.nth(&sc.ctl, j);
                self.control(*input, self.nth(&sc.msgs, j), lp, j, out)?;
                *input = out;
            }
        }
        let normed = [&sc.qin, &sc.kin, &sc.vin];
        let norm = |j: usize, w: &[f32]| self.rms_norm(inputs[j], Some(w), At::of(normed[j]), eps);
        let [qin, kin, vin] = match &l.inputs {
            InklingInputs::Sliding { attn_norm } if looped.is_some() => {
                (0..3).try_for_each(|j| norm(j, attn_norm))?;
                normed
            }
            InklingInputs::Sliding { attn_norm } => {
                norm(0, attn_norm)?;
                [&sc.qin; 3]
            }
            InklingInputs::Full {
                q_norm,
                k_norm,
                v_norm,
                ..
            } => {
                norm(0, q_norm)?;
                norm(1, k_norm)?;
                norm(2, v_norm)?;
                normed
            }
        };
        let dynamic = match &l.inputs {
            InklingInputs::Full {
                k_conv_proj,
                v_conv_proj,
                ..
            } => {
                self.product(k_conv_proj, kin, &sc.kdyn)?;
                self.product(v_conv_proj, vin, &sc.vdyn)?;
                let per_head = kv_w / (k_conv_proj.rows / nc);
                Some(per_head)
            }
            InklingInputs::Sliding { .. } => None,
        };

        // The projections, the K/V convolutions, the clips (`:340-372`).
        self.product(&l.wq, qin, &sc.q)?;
        self.product(&l.wk, kin, &sc.kraw)?;
        self.product(&l.wv, vin, &sc.vraw)?;
        self.product(&l.rel, qin, &sc.r)?;
        self.product(&l.sink_proj, qin, &sc.sinks)?;
        self.product(&l.w_gate, qin, &sc.gate)?;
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
            rows,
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
            rows,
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
            taus,
        )?;
        kernels::encode_clip(enc, dev, At::of(&sc.k), None, n_kv, hd, qk_clip, &ones)?;
        crate::norm::encode_rms_norm_per_head_batch(
            enc,
            dev,
            &sc.v,
            &sc.ones,
            n_kv as u32,
            hd as u32,
            rows as u32,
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
            taus,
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
            (rows * kv_w) as u32,
        )?;
        let rel_rows = f32_buf(dev, l.rel_bias_rows)?;
        // A product a token, its rows the heads. The kernel multiplies in
        // f32 what ggml-metal does not give the GEMM.
        let multiplied = crate::gpu::f32_takes_gemm(n_rel, n_head);
        if multiplied {
            let t = crate::gpu::f32_mul_mm_sg_launch(l.rel_bias_rows, extent, n_rel, false)
                .ok_or(MetalError::Unsupported("inkling relative table"))?;
            crate::gpu::encode_gemm_tiles(enc, dev, &t, &rel_rows, &sc.r, &sc.rel, rows * n_head)?;
        }
        kernels::encode_rel_table(
            enc,
            dev,
            if multiplied {
                At::of(&sc.rel)
            } else {
                at(&rel_rows)
            },
            At::of(&sc.r),
            At::of(&sc.sinks),
            At::of(&sc.table),
            rows * n_head,
            extent,
            n_rel,
            multiplied,
        )?;
        if attend::takes_gemm(hd, pos + rows, rows)? {
            let scratch = sc
                .attend
                .as_ref()
                .ok_or(MetalError::Unsupported("inkling attention scratch"))?;
            Attend {
                shape,
                kv,
                pos,
                rows,
                q: At::of(&sc.q),
                table: At::of(&sc.table),
                out: At::of(&sc.attn),
            }
            .encode(enc, dev, scratch, attend::QUERIES)?;
        } else {
            for i in 0..rows {
                let seq_len = pos + i + 1;
                let kv_start = shape.window.map_or(0, |w| seq_len.saturating_sub(w));
                encode_gqa_fa_vec(
                    enc,
                    dev,
                    RowsAt::after_f32(&sc.q, i * q_w),
                    &kv.k,
                    &kv.v,
                    RowsAt::after_f32(&sc.attn, i * q_w),
                    n_head as u32,
                    n_kv as u32,
                    hd as u32,
                    seq_len as u32,
                    kv_start as u32,
                    crate::attn::Score::per_head_width(None).args(hd as u32),
                    Some(&sc.zero_sinks),
                    Some(FaRelBias {
                        table: RowsAt::after_f32(&sc.table, i * n_head * (extent + 1)),
                        extent: extent as u32,
                    }),
                )?;
            }
        }
        crate::elem::encode_sigmoid_mul(enc, dev, &sc.attn, &sc.gate, (rows * q_w) as u32)?;
        self.product(&l.wo, &sc.attn, &sc.o)?;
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
            rows,
        )?;

        // The residual, the FFN's mix and norm (`:397-414`).
        let residual = (!l.block_start).then_some(cur_at);
        kernels::encode_add(enc, dev, residual, At::of(&sc.ao), inp_at, rows * n)?;
        self.mix(blocks, ffn_inp, l.ffn_res_query, At::of(&sc.xm), rows)?;
        let mut x = At::of(&sc.xm);
        if let Some(lp) = looped {
            self.control(x, self.nth(&sc.msgs, 3), lp, 3, At::of(&sc.xc))?;
            x = At::of(&sc.xc);
        }
        self.rms_norm(x, Some(l.ffn_norm), At::of(&sc.xn), eps)?;

        // The routed experts (`:415-428`).
        let spec = &self.dev.spec;
        let k = l.top_k;
        self.product(&l.router, &sc.xn, &sc.logits_e)?;
        let bias = match l.exp_probs_b {
            Some(b) => Some(f32_buf(dev, b)?),
            None => None,
        };
        let own = match &l.report {
            Some(slot) => Some(slot.buffer(dev, rows * k)?),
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
            l.ties,
            rows,
        )?;
        let e = &l.experts;
        let gu_w = resident_weight_buffer(dev, e.gate_up)?;
        let down_w = resident_weight_buffer(dev, e.down)?;
        let op = IdOp {
            tokens: rows,
            experts: spec.n_expert,
        };
        let paths = id_paths(e, n, op);
        let slots = IdSlots {
            n_tokens: rows,
            top_k: k,
            ids: IdsBinding::whole(ids_buf),
            tiles: &sc.tiles,
            lists: &sc.lists,
        };
        if paths.contains(&IdPath::Gemm) {
            crate::gpu::encode_moe_mm_id_map0(
                enc,
                dev,
                slots.ids,
                &sc.tiles,
                &sc.lists,
                spec.n_expert as u32,
                rows as u32,
                k,
            )?;
        }
        let experts = |plane: &IdPlane<'_>, path, x, out| {
            let feed = match path {
                IdPath::Gemm => Feed::GemmF32(x),
                IdPath::PerSlot => Feed::PerSlot(x),
            };
            encode_id_product(enc, dev, plane, feed, out, &slots)
        };
        let gate_up = IdPlane {
            kind: e.gate_up_kind,
            w: &gu_w,
            stride: e.gate_up_stride,
            row_bytes: e.gate_up_row_bytes,
            rows: 2 * e.n_ff,
            n: spec.n_expert,
            scales: None,
            x_per_slot: false,
        };
        experts(&gate_up, paths[0], &sc.xn, &sc.gu)?;
        kernels::encode_situ(
            enc,
            dev,
            At::of(&sc.gu),
            At::of(&sc.act),
            e.n_ff,
            rows * k,
            spec.situ_beta,
            spec.situ_linear_beta,
        )?;
        let down = IdPlane {
            kind: e.down_kind,
            w: &down_w,
            stride: e.down_stride,
            row_bytes: e.down_row_bytes,
            rows: n,
            x_per_slot: true,
            ..gate_up
        };
        experts(&down, paths[1], &sc.act, &sc.eo)?;
        kernels::encode_moe_sum(
            enc,
            dev,
            At::of(&sc.eo),
            At::of(&sc.w),
            At::of(&sc.moe),
            n,
            k,
            rows,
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
            rows,
        )?;
        kernels::encode_add(enc, dev, Some(inp_at), At::of(&sc.ffn), out_at, rows * n)
    }

    /// The output (`:440-468`) of the batch's last token: the last depth
    /// mix, the final norm, the head and the softcap; then the one commit
    /// and wait of the batch. Returns the first `n_vocab` logits.
    pub fn finish(
        mut self,
        head: &InklingHeadMetal<'_>,
        cur: Row,
        blocks: &[Row],
    ) -> Result<Vec<f32>, InklingFailed> {
        self.guarded(|run| {
            let (spec, sc) = (&run.dev.spec, &run.dev.scratch);
            head.check(spec)?;
            run.mix(blocks, &cur, head.output_res_query, At::of(&sc.xm), 1)?;
            let norm = f32_buf(&run.device, head.output_norm)?;
            if norm.weight_offset != 0 {
                return Err(MetalError::Unsupported("inkling norm weight at an offset"));
            }
            let n = spec.n_embd as u32;
            crate::norm::encode_rms_norm(
                &run.enc,
                &run.device,
                &sc.xm,
                &norm.buffer,
                &sc.xn,
                n,
                spec.rms_eps,
            )?;
            let w = resident_weight_buffer(&run.device, head.output.weights)?;
            encode_mul_mm_sg(
                &run.enc,
                &run.device,
                &head.output,
                &w,
                &sc.xn,
                &sc.logits,
                1,
            )?;
            crate::elem::encode_softcap(
                &run.enc,
                &run.device,
                &sc.logits,
                spec.n_vocab_padded as u32,
                spec.final_softcap,
            )
        });
        self.enc.endEncoding();
        self.ended = true;
        if let Some(e) = self.err.take() {
            return Err(InklingFailed::NotEncoded(e));
        }
        self.cmd.commit();
        crate::dispatch::wait_counted(&self.cmd);
        if self.cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(InklingFailed::Device);
        }
        let rows = self.rows();
        for &s in &self.visited {
            self.dev.slots[s].kv.seq_len += rows;
        }
        Ok(crate::host_copy::read(
            &self.dev.scratch.logits,
            self.dev.spec.n_vocab,
        ))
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
